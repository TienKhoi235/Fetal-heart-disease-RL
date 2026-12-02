"""Small-data runner for the actual vg_fixmiss3 code from commit 664c65c.

Imports original Net3/state/reset/reward/train/rollout. Does not replace the agent.
Only dataset size, detector epoch budget, and RL iteration budget are reduced.
All relative vg_* data paths are isolated under data/latest_vg_small_run/.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import inspect
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import detect_kvasir_oof as oof
import vg_precompute as vp
import vg_fixmiss3 as f3
import vg_fixmiss as fx
import vg_refine as vr
from package_paths import EXPERIMENTS, KVASIR, TORCH_HUB, load_manifest, portable_manifest

ROOT=Path(__file__).resolve().parent
RUN=EXPERIMENTS/'latest_vg_small_run'
DATA=RUN/'data'
DEVICE='cuda'

def write(name,value):
    (RUN/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def read(name):
    path = RUN / name
    return load_manifest(path) if name == 'manifest.json' else json.loads(path.read_text(encoding='utf-8'))
def seed(n=0):
    torch.set_num_threads(4);torch.manual_seed(n);random.seed(n);np.random.seed(n)
    torch.hub.set_dir(str(TORCH_HUB))
def images(items):
    out=[]
    for x in items:
        with Image.open(x['path']) as im:
            out.append(torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()/255)
    return torch.stack(out).to(DEVICE)

def manifest(cap):
    oof.META=str(KVASIR/'metadata.csv');oof.ROOT=str(KVASIR/'labelled_images')
    all_items=oof.lesion_items();test,folds=oof.folds(all_items)
    output=[];excluded=0
    for v,group in all_items.items():
        counts=Counter(p for p,b in group)
        group=[(p,b) for p,b in group if counts[p]==1]
        excluded+=sum(n>1 for n in counts.values())
        group.sort(key=lambda x:int(Path(x[0]).stem.rsplit('_',1)[1]))
        runs=[];cur=[];prev=-100
        for p,b in group:
            fn=int(Path(p).stem.rsplit('_',1)[1])
            if fn!=prev+1 and cur:runs.append(cur);cur=[]
            cur.append((p,b,fn));prev=fn
        if cur:runs.append(cur)
        # Longest true consecutive labelled run; centered crop, no quality-dependent selection.
        chosen=max(runs,key=len);start=max(0,(len(chosen)-cap)//2);chosen=chosen[start:start+cap]
        fold=next((k for k,f in enumerate(folds) if v in f),-1)
        for p,b,fn in chosen:
            output.append({'path':p,'filename':Path(p).name,'video':v,'frame':fn,'box':b,
                           'class':Path(p).parent.name,'split':int(v in test),'fold':fold})
    output.sort(key=lambda x:(x['fold'],x['video'],x['frame']))
    m={'items':output,'cap':cap,'seed':0,'test_videos':test,'folds':folds,
       'excluded_multi_gt_images':excluded,'commit':'664c65c9979d9232c3fb29b39f9c11d0e50687f3',
       'counts':{'all':len(output),'train_rl':sum(x['split']==0 and x['fold']!=0 for x in output),
                 'val_rl':sum(x['fold']==0 for x in output),'test':sum(x['split']==1 for x in output)}}
    write('manifest.json',portable_manifest(m));return m

def detector(args):
    seed();m=manifest(args.cap);items=m['items'];times=[]
    for fold in [-1,0,1,2,3]:
        label='main' if fold<0 else f'oof{fold}'
        target=DATA/f'kvasir_detector_v3{("_oof"+str(fold)) if fold>=0 else ""}.pth'
        if target.exists():
            print('EXISTING',label,flush=True);continue
        seed(max(0,fold));start=time.time()
        train=[x for x in items if x['split']==0 and (fold<0 or x['fold']!=fold)]
        net=oof.fasterrcnn_resnet50_fpn_v2(weights='DEFAULT',trainable_backbone_layers=3)
        net.roi_heads.box_predictor=oof.FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features,2)
        net.to(DEVICE)
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=5e-5,weight_decay=5e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.det_epochs)
        # Original dataset augmentation and detector input transform (800px) retained.
        # Microbatch 2 x accumulation 3 gives the original effective batch of 6 on 8GB GPU.
        ds=oof.DS([(x['path'],x['box']) for x in train],True)
        scaler=torch.amp.GradScaler('cuda');curve=[]
        for ep in range(1,args.det_epochs+1):
            net.train();order=np.random.permutation(len(ds));losses=[]
            for start_batch in range(0,len(order),6):
                ids=order[start_batch:start_batch+6];opt.zero_grad()
                for pos in range(0,len(ids),2):
                    chunk=[ds[int(i)] for i in ids[pos:pos+2]]
                    ims=[im.to(DEVICE) for im,t in chunk];tgts=[{k:v.to(DEVICE) for k,v in t.items()} for im,t in chunk]
                    with torch.autocast('cuda',dtype=torch.float16):loss=sum(net(ims,tgts).values())
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite detector loss')
                    scaler.scale(loss*len(chunk)/len(ids)).backward();losses.append(float(loss.detach()))
                scaler.step(opt);scaler.update()
            sch.step();curve.append(float(np.mean(losses)))
            print('DETECTOR %s epoch %d/%d loss %.3f elapsed %.1fs'%(label,ep,args.det_epochs,curve[-1],time.time()-start),flush=True)
        torch.save(net.cpu().state_dict(),target)
        entry={'model':label,'epochs':args.det_epochs,'train_images':len(train),'loss':curve,'seconds':time.time()-start}
        write(f'detector_{label}.json',entry);times.append(entry)
        del net,opt,scaler;torch.cuda.empty_cache()
    print('DETECTORS COMPLETE',flush=True)

def prepare(args):
    seed();m=read('manifest.json');items=m['items'];n=len(items);start=time.time()
    os.chdir(RUN)
    with h5py.File(DATA/'vg_frames.h5','w') as h, h5py.File(DATA/'vg_refine_fm.h5','w') as r:
        ds={k:h.create_dataset(k,shape,dtype) for k,shape,dtype in [
            ('boxes',(n,10,4),np.float32),('scores',(n,10),np.float32),('grid',(n,256,8,8),np.float16),
            ('roi',(n,10,1024),np.float16),('gfeat',(n,256),np.float16)]}
        rf=r.create_dataset('fm',(n,256,28,28),np.float16);r.create_dataset('row',data=np.arange(n,dtype=np.int64))
        for key in ('vid','cls'):
            h.create_dataset(key,data=np.array([x['video' if key=='vid' else 'class'] for x in items],dtype='S'))
        for key in ('fn','split','fold','isp','hasgt'):
            h.create_dataset(key,data=np.array([x[{'fn':'frame'}.get(key,key)] if key not in ('isp','hasgt') else 1 for x in items],np.int32))
        h.create_dataset('gt',data=np.array([x['box'] for x in items],np.float32))
        for fold in [-1,0,1,2,3]:
            ids=[i for i,x in enumerate(items) if x['fold']==fold]
            name=f'kvasir_detector_v3{("_oof"+str(fold)) if fold>=0 else ""}.pth'
            det=vp.load_det(str(DATA/name))
            mean=torch.tensor(det.transform.image_mean,device=DEVICE).view(1,3,1,1)
            std=torch.tensor(det.transform.image_std,device=DEVICE).view(1,3,1,1)
            with torch.no_grad():
                for j in range(0,len(ids),2):
                    chunk=ids[j:j+2];x=images([items[i] for i in chunk])
                    arrays=vp.run_batch(det,x)
                    for key,arr in zip(ds,arrays):ds[key][chunk]=arr
                    rf[chunk]=F.adaptive_avg_pool2d(det.backbone((x-mean)/std)['0'],(28,28)).half().cpu().numpy()
            del det;torch.cuda.empty_cache();print('FEATURES fold',fold,len(ids),'frames',flush=True)
    d=f3.Data3(3,False,0.);d.set_fold(0)
    write('preparation.json',{'seconds':time.time()-start,'mean_neighbors':float(d.nbm.sum(1).mean()),
                             'train':len(d.tr),'val':len(d.va),'test':len(d.te)})
    print('PREPARATION COMPLETE; actual neighbors',float(d.nbm.sum(1).mean()),flush=True)

def train(args):
    seed();os.chdir(RUN);start=time.time();tag=f'temporal{args.temporal}'
    print('ORIGINAL TRAIN FUNCTION',inspect.getsourcefile(f3.train),flush=True)
    d=f3.Data3(args.temporal,False,0.);d.set_fold(0);folder=RUN/tag;folder.mkdir(exist_ok=True)
    rows=read('manifest.json')['items'];curve=[];scores={};checkpoints=[]
    # Use original train function, all original optimizer/replay/action/reward settings.
    def hook(it,net,msg):
        torch.save(net.state_dict(),folder/f'iter_{it:04d}.pth');checkpoints.append(it)
        entries=[]
        for delta in f3.DELTAS:
            traj,steps,jump=f3.rollout(d,[net],d.va,delta)
            metric=fx.metrics(d,d.va,traj[-1],steps,jump);scores[(it,delta)]=metric['net']
            entries.append({'delta':delta,**metric})
        raw,steps,jump=f3.rollout(d,[net],d.va,0.)
        write(f'{tag}/val_{it:04d}.json',{'indices':d.va.tolist(),'trajectory':raw.cpu().tolist(),
                                        'steps':steps.cpu().tolist(),'by_delta':entries})
        best=max(entries,key=lambda x:x['net']);curve.append({'iteration':it,'best_val':best,'message':msg})
        write(f'{tag}/training.json',{'iterations':args.iters,'temporal':args.temporal,'curve':curve,
                                     'seconds':time.time()-start,'source':'vg_fixmiss3.train'})
        print('%s iter %d VAL fixed %d broken %d net %+d delta %.2f | %s'%
              (tag,it,best['fixed'],best['broken'],best['net'],best['delta'],msg),flush=True)
    f3.train(d,args.iters,hook,every=args.every,seed=0)
    (it,delta),value=max(scores.items(),key=lambda kv:(kv[1],-kv[0][0]))
    write(f'{tag}/choice.json',{'iteration':it,'delta':delta,'validation_net':value,'fallback':value<=0})
    write(f'{tag}/runtime.json',{'seconds':time.time()-start})
    print('TRAIN COMPLETE',tag,flush=True)

def finalize(args):
    seed();os.chdir(RUN);results={};choices={tag:read(f'{tag}/choice.json') for tag in ('temporal0','temporal3')}
    write('locked_choices.json',choices)
    for tag in choices:
        temporal=int(tag[-1]);d=f3.Data3(temporal,False,0.);d.set_fold(0);choice=choices[tag]
        # When the original selection rule rejects RL, inspect the final trained agent separately.
        raw_iteration=read(f'{tag}/training.json')['iterations'] if choice['fallback'] else choice['iteration']
        raw_delta=0. if choice['fallback'] else choice['delta']
        net=f3.Net3(d).to(DEVICE);net.load_state_dict(torch.load(RUN/tag/f"iter_{raw_iteration:04d}.pth",map_location=DEVICE,weights_only=True));net.eval()
        # Raw selected agent shown as well as the fallback-protected pipeline.
        action_log=[]
        raw,st,jp=f3.rollout(d,[net],d.te,raw_delta,log=action_log)
        raw_m=fx.metrics(d,d.te,raw[-1],st,jp)
        if choice['fallback']:
            final=d.props[torch.from_numpy(d.te).to(DEVICE),0]
            deployed=fx.metrics(d,d.te,final,torch.zeros(len(d.te)),torch.zeros(len(d.te)))
        else:final=raw[-1];deployed=raw_m
        saved_gt=d.gt.clone();d.gt.zero_()
        blind,_,_=f3.rollout(d,[net],d.te,raw_delta);d.gt=saved_gt
        assert torch.equal(blind,raw), 'Inference must not depend on GT'
        results[tag]={'choice':choice,'deployed':deployed,'raw_agent':raw_m,'raw_iteration':raw_iteration,
                      'raw_delta':raw_delta,'indices':d.te.tolist(),
                      'initial_boxes':d.props[torch.from_numpy(d.te).to(DEVICE),0].cpu().tolist(),
                      'final_boxes':final.cpu().tolist(),'raw_trajectory':raw.cpu().tolist(),
                      'actions':[a.cpu().tolist() for a in action_log],'gt_free_inference_checked':True}
        idx=torch.from_numpy(d.te).to(DEVICE)
        best_prop=vr.iou_t(d.props[idx],d.gt[idx,None]).max(1).values
        results[tag]['proposal_oracle_hits']=int((best_prop>=.5).sum())
        print('FINAL',tag,'choice',choice,'deployed',deployed,'raw',raw_m,flush=True)
    write('results.json',results)
    write('sources.json',{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                          for name in ['vg_fixmiss3.py','vg_fixmiss.py','vg_refine.py','vg_precompute.py','detect_kvasir_oof.py']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['detector','prepare','train','finalize'])
    p.add_argument('--cap',type=int,default=12);p.add_argument('--det-epochs',type=int,default=3)
    p.add_argument('--temporal',type=int,choices=[0,3],default=0);p.add_argument('--iters',type=int,default=1000)
    p.add_argument('--every',type=int,default=250);args=p.parse_args()
    DATA.mkdir(parents=True,exist_ok=True);globals()[args.stage](args)
