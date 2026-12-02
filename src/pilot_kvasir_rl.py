"""Small, video-disjoint Kvasir pilot; imports the original Rainbow grid components.

No original training scripts are modified. Run prepare, train, finalize in order.
Test labels are used only in finalize, after all validation choices are locked.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import rl_localize_grid as grid
from package_paths import EXPERIMENTS, KVASIR, TORCH_HUB, load_manifest, portable_manifest

ROOT = Path(__file__).resolve().parent
OUT = EXPERIMENTS / 'pilot_small_20261015'
PATHOLOGY = {'Angiectasia', 'Blood - fresh', 'Blood - hematin', 'Erosion', 'Erythema',
             'Foreign Body', 'Lymphangiectasia', 'Polyp', 'Ulcer'}
DEV = 'cuda'
METHODS = ('baseline', 'dense', 'dense_demo')


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def seed(n=0):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    torch.set_num_threads(4)


def score(box, gts):
    return max((grid.iou(box, gt) for gt in gts), default=0.)


def metrics(preds, items):
    vals = np.array([score(b, x['boxes']) for b, x in zip(preds, items)])
    per_video = defaultdict(list)
    for v, x in zip(vals, items):
        per_video[x['video']].append(float(v))
    return {'n': len(items), 'mean_iou': float(vals.mean()), 'success_05': float((vals >= .5).mean()),
            'hits_05': int((vals >= .5).sum()),
            'video_macro_iou': float(np.mean([np.mean(v) for v in per_video.values()])),
            'per_video': {k: {'n': len(v), 'mean_iou': float(np.mean(v)),
                             'success_05': float(np.mean(np.array(v) >= .5))} for k, v in per_video.items()}}


def prepare_manifest(cap):
    paths = {p.name: p for p in (KVASIR / 'labelled_images').rglob('*.jpg')}
    records = {}
    meta = KVASIR / 'metadata.csv'
    for row in csv.DictReader(meta.open(encoding='utf-8-sig'), delimiter=';'):
        if row['finding_class'] not in PATHOLOGY or not (row.get('x1') or '').strip():
            continue
        name = row['filename']
        if name not in paths:
            raise FileNotFoundError(name)
        xs = [float(row[f'x{i}']) for i in range(1,5)]
        ys = [float(row[f'y{i}']) for i in range(1,5)]
        box = [max(0,min(xs)), max(0,min(ys)), min(336,max(xs)), min(336,max(ys))]
        if min(box[2]-box[0], box[3]-box[1]) < 4:
            continue
        x = records.setdefault(name, {'filename':name, 'path':str(paths[name]), 'video':row['video_id'],
                                     'frame':int(row['frame_number']), 'classes':[], 'boxes':[]})
        if box not in x['boxes']: x['boxes'].append(box)
        if row['finding_class'] not in x['classes']: x['classes'].append(row['finding_class'])
    vids = sorted({x['video'] for x in records.values()})
    np.random.RandomState(0).shuffle(vids)
    ntest = max(3, int(.25*len(vids)))
    test, val = set(vids[:ntest]), set(vids[ntest:ntest+3])
    selected = []
    for vid in vids:
        # Round-robin through classes, selecting evenly spaced temporal positions within each class.
        by_class = defaultdict(list)
        for x in records.values():
            if x['video'] == vid: by_class[x['classes'][0]].append(x)
        queues = []
        for c in sorted(by_class):
            arr = sorted(by_class[c], key=lambda x:x['frame'])
            idx = np.linspace(0,len(arr)-1,min(cap,len(arr))).round().astype(int)
            queues.append(deque(arr[i] for i in idx))
        chosen = []
        while len(chosen) < cap and any(queues):
            for q in queues:
                if q and len(chosen)<cap: chosen.append(q.popleft())
        for x in chosen:
            x['split'] = 'test' if vid in test else 'val' if vid in val else 'train'
            selected.append(x)
    assert all(not ({x['video'] for x in selected if x['split']==a} &
                    {x['video'] for x in selected if x['split']==b})
               for a,b in [('train','val'),('train','test'),('val','test')])
    manifest = {'metadata_sha256':hashlib.sha256(meta.read_bytes()).hexdigest(),
                'seed':0, 'cap_per_video':cap, 'items':selected,
                'counts':{s:{'images':sum(x['split']==s for x in selected),
                             'videos':len({x['video'] for x in selected if x['split']==s})}
                          for s in ('train','val','test')}}
    save('manifest.json', portable_manifest(manifest))
    return manifest


def detector_model():
    torch.hub.set_dir(str(TORCH_HUB))
    net = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                    trainable_backbone_layers=3, min_size=336, max_size=336)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features,2)
    return net.to(DEV)


def read_image(item):
    with Image.open(item['path']) as im:
        return torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.uint8).copy()).permute(2,0,1).float()/255


def prepare(args):
    seed(); start=time.time(); manifest=prepare_manifest(args.cap)
    items=manifest['items']; ims=[read_image(x) for x in items]
    ids={s:[i for i,x in enumerate(items) if x['split']==s] for s in ('train','val','test')}
    print('MANIFEST', manifest['counts'], flush=True)
    net=detector_model()
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=5e-5,weight_decay=5e-4)
    best=-1; curve=[]
    @torch.no_grad()
    def evaluate(which):
        net.eval(); boxes=[]
        for j in range(0,len(which),4):
            pred=net([ims[i].to(DEV) for i in which[j:j+4]])
            boxes.extend(p['boxes'][0].cpu().tolist() if len(p['boxes']) else [0,0,0,0] for p in pred)
        return metrics(boxes,[items[i] for i in which])
    for epoch in range(1,args.det_epochs+1):
        net.train(); order=np.random.permutation(ids['train']); losses=[]
        for j in range(0,len(order),4):
            batch=[]; targets=[]
            for i in order[j:j+4]:
                im=ims[i].clone(); b=torch.tensor(items[i]['boxes'],dtype=torch.float32)
                if random.random()<.5:
                    im=im.flip(2); b[:,[0,2]]=336-b[:,[2,0]]
                if random.random()<.3:
                    im=im.flip(1); b[:,[1,3]]=336-b[:,[3,1]]
                im=(im*random.uniform(.85,1.15)).clamp(0,1)
                batch.append(im.to(DEV)); targets.append({'boxes':b.to(DEV),'labels':torch.ones(len(b),dtype=torch.long,device=DEV)})
            loss=sum(net(batch,targets).values())
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite detector loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),10); opt.step()
            losses.append(float(loss.detach()))
        val=evaluate(ids['val']); curve.append({'epoch':epoch,'loss':float(np.mean(losses)),'val':val})
        if val['mean_iou']>best:
            best=val['mean_iou']; torch.save(net.state_dict(),OUT/'backbone_detector_best.pth'); best_epoch=epoch
        print('DETECTOR epoch %d loss %.3f val IoU %.3f success %.1f%% elapsed %.1fs' %
              (epoch,np.mean(losses),val['mean_iou'],100*val['success_05'],time.time()-start),flush=True)
        save('prepare_metrics.json',{'curve':curve,'best_epoch':best_epoch,'seconds':time.time()-start})
    net.load_state_dict(torch.load(OUT/'backbone_detector_best.pth',map_location=DEV,weights_only=True));net.eval()
    # Features are computed from images only. Normalize exactly as detector training does.
    fm=[]; mean=torch.tensor(net.transform.image_mean,device=DEV).view(1,3,1,1)
    std=torch.tensor(net.transform.image_std,device=DEV).view(1,3,1,1)
    with torch.no_grad():
        for j in range(0,len(ims),8):
            x=torch.stack(ims[j:j+8]).to(DEV)
            fm.append(F.adaptive_avg_pool2d(net.backbone((x-mean)/std)['0'],(21,21)).cpu().half())
    torch.save(torch.cat(fm),OUT/'features.pt')
    save('prepare_metrics.json',{'curve':curve,'best_epoch':best_epoch,'seconds':time.time()-start,
                                'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)})
    print('PREPARE COMPLETE',flush=True)


class Env(grid.GridEnv):
    def __init__(self,cfg,method):
        super().__init__(cfg); self.method=method
    def reset_multi(self,gts=None):
        self.gts=gts
        lab=None if gts is None else np.maximum.reduce([grid.cell_labels(g,self.cfg) for g in gts])
        super().reset(lab,None)
    def background(self,box):
        # Excess enclosing-box area relative to the best-overlapping single GT; normalized by image area.
        if not self.gts: return 0.
        area=max(0,box[2]-box[0])*max(0,box[3]-box[1])
        inter=max(max(0,min(box[2],g[2])-max(box[0],g[0]))*
                  max(0,min(box[3],g[3])-max(box[1],g[1])) for g in self.gts)
        return (area-inter)/(336*336)
    def step(self,a):
        before=self.box(); old=score(before,self.gts) if self.gts is not None else 0.
        rw,done=super().step(a)
        if self.gts is not None:
            new=score(self.box(),self.gts)
            if self.method!='baseline':
                rw+=2*(new-old)-.02-.5*max(0,self.background(self.box())-self.background(before))
            if done: rw+=5*new
        return rw,done


def features(manifest,cfg):
    fm=F.adaptive_avg_pool2d(torch.load(OUT/'features.pt',weights_only=True).float(),(cfg.G,cfg.G))
    tr=[i for i,x in enumerate(manifest['items']) if x['split']=='train']
    mu=fm[tr].mean((0,2,3)); sd=fm[tr].std((0,2,3)).clamp_min(1e-5)
    return ((fm-mu[None,:,None,None])/sd[None,:,None,None]).to(DEV),mu,sd


@torch.no_grad()
def rollout(net,fm,cfg,method):
    # Crucial: no GT / reward labels are provided during inference.
    env=Env(cfg,method);env.reset_multi(None); trajectory=[]
    for _ in range(cfg.MAXSTEP):
        a=int(grid.q_values(net,fm,env).argmax(1));_,done=env.step(a)
        trajectory.append({'action':a,'box':env.box()})
        if done:break
    return env.box(),trajectory


def project_distribution(tp,r,d):
    z=grid.ZSUP; n=grid.NATOMS; dz=(grid.VMAX-grid.VMIN)/(n-1)
    target=(r[:,None]+(grid.GAMMA**grid.NSTEP)*(1-d[:,None])*z).clamp(grid.VMIN,grid.VMAX)
    b=((target-grid.VMIN)/dz).clamp(0,n-1);lo=b.floor().long();hi=b.ceil().long()
    out=torch.zeros_like(tp); off=torch.arange(len(tp),device=DEV)[:,None]*n
    out.view(-1).index_add_(0,(lo+off).flatten(),(tp*(hi.float()-b+(hi==lo).float())).flatten())
    out.view(-1).index_add_(0,(hi+off).flatten(),(tp*(b-lo.float())).flatten())
    return out


def train(args):
    seed(); start=time.time(); method=args.method
    manifest=load_manifest(OUT/'manifest.json');items=manifest['items']
    cfg=grid.Cfg(6,.25,'jump');fm,mu,sd=features(manifest,cfg)
    tr=[i for i,x in enumerate(items) if x['split']=='train'];va=[i for i,x in enumerate(items) if x['split']=='val']
    net=grid.make_net(fm.shape[1],cfg).to(DEV);tgt=copy.deepcopy(net).eval()
    opt=torch.optim.Adam(net.parameters(),lr=1e-4,eps=1.5e-4)
    mem=grid.Replay(20000,cfg); env=Env(cfg,method); nbuf=deque()
    batch=32; step=0; updates=0; curve=[]; best=-1; best_ep=0
    rundir=OUT/method;rundir.mkdir(exist_ok=True)
    def push(force):
        while len(nbuf)>=grid.NSTEP or (force and nbuf):
            n=min(grid.NSTEP,len(nbuf));ret=sum(grid.GAMMA**j*nbuf[j][3] for j in range(n));last=nbuf[n-1]
            mem.add(nbuf[0][0],nbuf[0][1],nbuf[0][2],ret,last[4],last[5]);nbuf.popleft()
    def get_state(k,idx):
        p=mem.POS[k,idx]
        x=grid.make_input(fm[torch.as_tensor(mem.ID[idx],device=DEV)],p[:,0].tolist(),p[:,1].tolist(),
                          list(mem.SEL[k,idx]),cfg)
        return x,torch.as_tensor(mem.SC[k,idx],device=DEV)
    def learn(beta):
        nonlocal updates
        idx,w=mem.sample(batch,beta);x,sc=get_state(0,idx);nx,nsc=get_state(1,idx)
        a=torch.as_tensor(mem.A[idx],device=DEV);r=torch.as_tensor(mem.R[idx],device=DEV);d=torch.as_tensor(mem.D[idx],device=DEV)
        valid=torch.as_tensor(grid.valid_mask(mem.SEL[1,idx],cfg),device=DEV)
        with torch.no_grad():
            net.reset_noise();nq=(net(nx,nsc).exp()*grid.ZSUP).sum(2).masked_fill(~valid,-1e9)
            ta=nq.argmax(1);tp=tgt(nx,nsc).exp()[torch.arange(batch,device=DEV),ta]
            target=project_distribution(tp,r,d)
        net.reset_noise();logp=net(x,sc)[torch.arange(batch,device=DEV),a]
        loss_i=-(target*logp).sum(1);loss=(torch.as_tensor(w,device=DEV)*loss_i).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
        mem.update(idx,loss_i.detach().cpu().numpy());updates+=1
    def snapshot(ep):
        nonlocal best,best_ep
        net.eval();preds=[];trs=[]
        for i in va:
            p,t=rollout(net,fm[i:i+1],cfg,method);preds.append(p);trs.append(t)
        m=metrics(preds,[items[i] for i in va]);m.update(episode=ep,steps=step,updates=updates,seconds=time.time()-start)
        curve.append(m)
        torch.save({'state':net.state_dict(),'mu':mu,'sd':sd,'G':6,'method':method,'episode':ep},rundir/f'ep_{ep:04d}.pth')
        save(f'{method}/val_ep_{ep:04d}.json',{'indices':va,'boxes':preds,'trajectories':trs,'metrics':m})
        if m['mean_iou']>best:
            best=m['mean_iou'];best_ep=ep
        save(f'{method}/training.json',{'method':method,'curve':curve,'best_episode':best_ep,'seconds':time.time()-start,
                                      'demo_transitions':demo_count,'episodes':args.episodes})
        print('%s ep %d val IoU %.3f success %.1f%% step %d updates %d elapsed %.1fs'%
              (method,ep,m['mean_iou'],100*m['success_05'],step,updates,time.time()-start),flush=True)
        net.train()
    # Optional training-only demonstration replay. No test or validation GT participates.
    demo_count=0
    if method=='dense_demo':
        for i in tr:
            env.reset_multi(items[i]['boxes']);nbuf.clear()
            for _ in range(cfg.MAXSTEP):
                candidates=[]
                for a in np.flatnonzero(env.valid()):
                    temp=copy.deepcopy(env);_,done=temp.step(int(a))
                    # Prefer stopping on tied IoU, avoiding unnecessary enlargement.
                    candidates.append((score(temp.box(),items[i]['boxes']),int(a)==cfg.G**2,-int(a),int(a)))
                a=max(candidates)[-1];o0=grid.obs(env);r,d=env.step(a)
                nbuf.append((i,o0,a,r,grid.obs(env),d));push(d)
                if d:break
        demo_count=mem.n
    snapshot(0)
    if method=='dense_demo':
        for _ in range(100):learn(.4)
        tgt.load_state_dict(net.state_dict())
    for ep in range(1,args.episodes+1):
        i=random.choice(tr);env.reset_multi(items[i]['boxes']);nbuf.clear()
        eps=max(.02,.3*(1-ep/(.3*args.episodes)))
        for _ in range(cfg.MAXSTEP):
            net.reset_noise();o0=grid.obs(env)
            if random.random()<eps:a=int(random.choice(np.flatnonzero(env.valid())))
            else:
                with torch.no_grad():a=int(grid.q_values(net,fm[i:i+1],env).argmax(1))
            r,d=env.step(a);nbuf.append((i,o0,a,r,grid.obs(env),d));push(d);step+=1
            if mem.n>=256 and step%4==0:learn(min(1.,.4+.6*ep/args.episodes))
            if step%500==0:tgt.load_state_dict(net.state_dict())
            if d:break
        if ep%args.eval_every==0 or ep==args.episodes:snapshot(ep)
    print('TRAIN COMPLETE',method,flush=True)


def finalize(args):
    seed();manifest=load_manifest(OUT/'manifest.json');items=manifest['items']
    cfg=grid.Cfg(6,.25,'jump');fm,_,_=features(manifest,cfg)
    te=[i for i,x in enumerate(items) if x['split']=='test'];test_items=[items[i] for i in te]
    results={};choices={};validation_scores={}
    # Lock ALL model choices before any test evaluation.
    for method in METHODS:
        history=json.loads((OUT/method/'training.json').read_text(encoding='utf-8'))
        choices[method]=history['best_episode']
        validation_scores[method]=max(x['mean_iou'] for x in history['curve'])
    save('locked_choices.json',{'episodes':choices,'validation_scores':validation_scores,
                                'selected_method':max(validation_scores,key=validation_scores.get)})
    for method in METHODS:
        net=grid.make_net(fm.shape[1],cfg).to(DEV).eval()
        state=torch.load(OUT/method/f'ep_{choices[method]:04d}.pth',map_location=DEV,weights_only=True)
        net.load_state_dict(state['state']);preds=[];trajectories=[]
        for i in te:
            p,t=rollout(net,fm[i:i+1],cfg,method);preds.append(p);trajectories.append(t)
        results[method]={'metrics':metrics(preds,test_items),'episode':choices[method],
                         'indices':te,'boxes':preds,'trajectories':trajectories}
        train_indices=[i for i,x in enumerate(items) if x['split']=='train']
        train_preds=[rollout(net,fm[i:i+1],cfg,method)[0] for i in train_indices]
        results[method]['train_metrics']=metrics(train_preds,[items[i] for i in train_indices])
        print('TEST',method,results[method]['metrics'],flush=True)
    # Prespecified reference baselines, evaluated on exactly the same test frames.
    results['full_frame']={'metrics':metrics([[0,0,336,336]]*len(te),test_items)}
    train_items=[x for x in items if x['split']=='train']
    med=np.median([g for x in train_items for g in x['boxes']],axis=0).tolist()
    results['train_median_box']={'metrics':metrics([med]*len(te),test_items),'box':med}
    rng=np.random.RandomState(123);rnd=[]
    for i in te:
        vals=[]
        for rep in range(20):
            env=Env(cfg,'baseline');env.reset_multi(None)
            for _ in range(cfg.MAXSTEP):
                if env.step(int(rng.choice(np.flatnonzero(env.valid()))))[1]:break
            vals.append(score(env.box(),items[i]['boxes']))
        rnd.append(vals)
    results['random']={'mean_iou':float(np.mean(rnd)),'success_05':float((np.asarray(rnd)>=.5).mean()),'rollouts_per_image':20}
    grid_boxes=[[x0*56,y0*56,x1*56,y1*56] for x0 in range(6) for x1 in range(x0+1,7)
                for y0 in range(6) for y1 in range(y0+1,7)]
    oracle=[max(grid_boxes,key=lambda b:score(b,item['boxes'])) for item in test_items]
    results['oracle_grid']={'metrics':metrics(oracle,test_items),
                            'note':'GT-only geometric upper bound over all grid-aligned rectangles, not model inference'}
    # Best feature-training detector, selected using validation only.
    net=detector_model();net.load_state_dict(torch.load(OUT/'backbone_detector_best.pth',weights_only=True,map_location=DEV));net.eval()
    pred=[]
    with torch.no_grad():
        for k in range(0,len(te),4):
            outs=net([read_image(items[i]).to(DEV) for i in te[k:k+4]])
            pred.extend(o['boxes'][0].cpu().tolist() if len(o['boxes']) else [0,0,0,0] for o in outs)
    results['detector']={'metrics':metrics(pred,test_items),'indices':te,'boxes':pred}
    save('final_results.json',results)
    print('FINAL EVALUATION COMPLETE',flush=True)


def selftest():
    cfg=grid.Cfg(6,.25,'jump')
    assert score([0,0,10,10],[[20,20,30,30],[0,0,10,10]])==1
    original=grid.GridEnv(cfg); original.reset(grid.cell_labels([0,0,56,56],cfg),[0,0,56,56])
    adapted=Env(cfg,'baseline'); adapted.reset_multi([[0,0,56,56]])
    for action in [0,1,6,36]:
        a=original.step(action);b=adapted.step(action)
        assert abs(a[0]-b[0])<1e-6 and a[1]==b[1] and original.box()==adapted.box()
    for method in METHODS:
        env=Env(cfg,method);env.reset_multi([[0,0,56,56]])
        assert not env.valid()[-1]
        r,d=env.step(0); assert env.valid()[-1] and score(env.box(),env.gts)==1
        r,d=env.step(36);assert d and r>=4.9
        env.reset_multi(None);env.step(0);env.step(36)
    prob=torch.softmax(torch.randn(4,grid.NATOMS,device=DEV),1)
    dist=project_distribution(prob,torch.tensor([0.,1.,10.,-10.],device=DEV),torch.tensor([1.,0.,1.,1.],device=DEV))
    assert torch.allclose(dist.sum(1),torch.ones(4,device=DEV),atol=1e-5)
    assert (dist>=0).all()
    print('SELFTEST PASS: original reward parity, multi-GT matching, STOP mask, GT-free inference, C51 probability mass',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','finalize','selftest'])
    p.add_argument('--cap',type=int,default=12);p.add_argument('--det-epochs',type=int,default=5)
    p.add_argument('--method',choices=METHODS,default='baseline');p.add_argument('--episodes',type=int,default=1500)
    p.add_argument('--eval-every',type=int,default=500);args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    globals()[args.stage](args) if args.stage!='selftest' else selftest()
