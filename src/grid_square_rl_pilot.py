"""Independent square-grid localization pilot. No changes to legacy agents.

Frozen ImageNet ResNet18 -> 14x14 box-coverage map -> connected region ->
optional 24/12px Double+Dueling DQN boundary refinement. GT-free inference.
Split is inherited verbatim; all learning/normalization uses RL-train only.
"""
from pathlib import Path
import argparse, copy, json, random, time, hashlib
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops import roi_align
from package_paths import EXPERIMENTS, TORCH_HUB, load_manifest, portable_manifest

ROOT=Path(__file__).resolve().parent
OLD=EXPERIMENTS/'latest_vg_small_run'
RUN=EXPERIMENTS/'grid_square_rl_pilot'
DEV='cuda'; W=336.; G=14; STOP=24; NA=25; HORIZON=12
BASE=torch.tensor([[-1,0,-1,0],[1,0,1,0],[0,-1,0,-1],[0,1,0,1],
                   [-1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1],
                   [1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,-1]],dtype=torch.float32,device=DEV)
DELTA=torch.cat([BASE*24,BASE*12,torch.zeros(1,4,device=DEV)])
INV=torch.tensor([1,0,3,2,8,9,10,11,4,5,6,7],device=DEV)
THRESHOLDS=(.3,.5,.7); MARGINS=(0.,.1,.25,.5,1.)

def save(name,obj):
    (RUN/name).parent.mkdir(parents=True,exist_ok=True)
    (RUN/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def read(name):return json.loads((RUN/name).read_text(encoding='utf-8'))
def seed():
    torch.manual_seed(0);np.random.seed(0);random.seed(0);torch.set_num_threads(4)
    torch.hub.set_dir(str(TORCH_HUB))
def split():
    m=load_manifest(OLD/'manifest.json');xs=m['items']
    tr=np.array([i for i,x in enumerate(xs) if x['split']==0 and x['fold']!=0])
    va=np.array([i for i,x in enumerate(xs) if x['fold']==0]);te=np.array([i for i,x in enumerate(xs) if x['split']==1])
    groups=[set(xs[i]['video'] for i in ids) for ids in (tr,va,te)]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    return m,tr,va,te

def iou(a,b):
    inter=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    union=(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter
    return inter/union.clamp_min(1e-6)
def giou(a,b):
    inter=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    union=(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter
    enc=(torch.maximum(a[...,2:],b[...,2:])-torch.minimum(a[...,:2],b[...,:2])).prod(-1).clamp_min(1e-6)
    return inter/union.clamp_min(1e-6)-(enc-union)/enc
def metric(box,gt,initial=None):
    v=iou(box,gt);out={'n':len(v),'hits':int((v>=.5).sum()),'success':float((v>=.5).float().mean()),'mean_iou':float(v.mean())}
    if initial is not None:
        old=iou(initial,gt);out.update(fixed=int(((old<.5)&(v>=.5)).sum()),broken=int(((old>=.5)&(v<.5)).sum()))
        out['net']=out['fixed']-out['broken']
    return out
def coverage(gt):
    edges=torch.arange(G+1,device=DEV)*W/G
    x=(torch.minimum(gt[:,2,None],edges[None,1:])-torch.maximum(gt[:,0,None],edges[None,:-1])).clamp_min(0)/(W/G)
    y=(torch.minimum(gt[:,3,None],edges[None,1:])-torch.maximum(gt[:,1,None],edges[None,:-1])).clamp_min(0)/(W/G)
    return y[:,:,None]*x[:,None,:]

def boxes_from_heat(heat,threshold):
    """4-connected component with greatest summed heat; max-cell fallback."""
    out=[]
    for h in np.asarray(heat):
        active=h>=threshold;seen=np.zeros_like(active);components=[]
        for y,x in zip(*np.where(active)):
            if seen[y,x]:continue
            todo=[(y,x)];seen[y,x]=True;comp=[]
            while todo:
                yy,xx=todo.pop();comp.append((yy,xx))
                for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
                    ny,nx=yy+dy,xx+dx
                    if 0<=ny<G and 0<=nx<G and active[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True;todo.append((ny,nx))
            components.append(comp)
        if not components:
            components=[[(int(h.argmax()//G),int(h.argmax()%G))]]
        comp=max(components,key=lambda c:sum(h[y,x] for y,x in c))
        yy,xx=np.array(comp).T;out.append([xx.min()*24,yy.min()*24,(xx.max()+1)*24,(yy.max()+1)*24])
    return torch.tensor(out,dtype=torch.float32,device=DEV)

class GridHead(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Sequential(nn.Conv2d(384,64,1),nn.GroupNorm(8,64),nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU())
        self.out=nn.Conv2d(64,1,1)
    def forward(self,x):
        f=self.body(x);return self.out(f).squeeze(1),f

def grid(args):
    seed();m,tr,va,te=split();save('manifest.json',portable_manifest(m))
    save('protocol.json',{'grid':14,'cell_px':24,'thresholds':THRESHOLDS,'rl_margins':MARGINS,
        'grid_epochs':args.epochs,'rl_iters':args.iters,'warm_steps':400,'seed':0,
        'selection':'validation hits, then mean IoU; earliest exact tie; no test tuning',
        'normalization':'RL train only','encoder':'frozen ImageNet ResNet18 layer2+layer3',
        'train':len(tr),'val':len(va),'test':len(te)})
    gt=torch.tensor([x['box'] for x in m['items']],device=DEV,dtype=torch.float32)
    start=time.time();cache=RUN/'encoder_features.pt'
    if cache.exists():feat=torch.load(cache,weights_only=True).to(DEV)
    else:
        enc=resnet18(weights=ResNet18_Weights.DEFAULT).to(DEV).eval();parts=[]
        mean=torch.tensor([.485,.456,.406],device=DEV)[None,:,None,None]
        sd=torch.tensor([.229,.224,.225],device=DEV)[None,:,None,None]
        with torch.no_grad():
            for s in range(0,len(gt),16):
                ims=[]
                for item in m['items'][s:s+16]:
                    with Image.open(item['path']) as im:ims.append(torch.from_numpy(np.asarray(im.convert('RGB').resize((336,336))).copy()).permute(2,0,1))
                x=(torch.stack(ims).to(DEV).float()/255-mean)/sd
                x=enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))));x=enc.layer1(x);f2=enc.layer2(x);f3=enc.layer3(f2)
                parts.append(torch.cat([F.adaptive_avg_pool2d(f2,(G,G)),F.adaptive_avg_pool2d(f3,(G,G))],1).half())
        feat=torch.cat(parts);torch.save(feat.cpu(),cache);del enc
    feat=feat.float();mu=feat[tr].mean((0,2,3),keepdim=True);sd=feat[tr].std((0,2,3),keepdim=True).clamp_min(.01)
    feat=(feat-mu)/sd;lab=coverage(gt);net=GridHead().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    best=(-1,-1.);curve=[];pw=((1-lab[tr]).mean()/lab[tr].mean()).clamp(1,6)
    for ep in range(1,args.epochs+1):
        net.train();losses=[]
        for ids in np.array_split(np.random.permutation(tr),int(np.ceil(len(tr)/16))):
            x=feat[ids];y=lab[ids]
            if random.random()<.5:x=x.flip(-1);y=y.flip(-1)
            logit,_=net(x);p=logit.sigmoid()
            bce=F.binary_cross_entropy_with_logits(logit,y,pos_weight=pw)
            dice=1-(2*(p*y).sum((1,2))+1)/((p+y).sum((1,2))+1)
            loss=bce+dice.mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        if ep%10==0 or ep==1:
            net.eval()
            with torch.no_grad():heat=net(feat[va])[0].sigmoid().cpu().numpy()
            vals=[]
            for threshold in THRESHOLDS:
                b=boxes_from_heat(heat,threshold);q=metric(b,gt[va]);vals.append({'threshold':threshold,**q})
                if (q['hits'],q['mean_iou'])>best:
                    best=(q['hits'],q['mean_iou']);torch.save(net.state_dict(),RUN/'grid_best.pt')
                    save('grid_choice.json',{'epoch':ep,'threshold':threshold,'validation':q})
            curve.append({'epoch':ep,'loss':float(np.mean(losses)),'validation':vals})
            np.savez_compressed(RUN/f'grid_val_ep{ep:03d}.npz',heat=heat,indices=va)
            save('grid_curve.json',curve);print('GRID',ep,'loss',round(np.mean(losses),3),'VAL',[(v['threshold'],v['hits']) for v in vals],flush=True)
    net.load_state_dict(torch.load(RUN/'grid_best.pt',weights_only=True));net.eval()
    with torch.no_grad():
        hs=[];fs=[]
        for s in range(0,len(gt),32):
            h,f=net(feat[s:s+32]);hs.append(h.sigmoid());fs.append(f)
        heat=torch.cat(hs);latent=torch.cat(fs)
    initial=boxes_from_heat(heat.cpu().numpy(),read('grid_choice.json')['threshold'])
    torch.save({'latent':latent.half().cpu(),'heat':heat.cpu(),'initial':initial.cpu(),'mu':mu.cpu(),'sd':sd.cpu()},RUN/'grid_state.pt')
    save('grid_runtime.json',{'seconds':time.time()-start});print('GRID COMPLETE',read('grid_choice.json'),flush=True)

def apply(box,action):
    proposed=(box+DELTA[action]).clamp(0,W);ok=(proposed[...,2:]-proposed[...,:2]).amin(-1)>=12
    return torch.where(ok[...,None],proposed,box)
def valid(box,last):
    cand=apply(box[:,None].expand(-1,NA,-1),torch.arange(NA,device=DEV)[None].expand(len(box),-1))
    ok=(cand-box[:,None]).abs().sum(-1)>0;ok[:,STOP]=True
    for offset in (0,12):
        rows=torch.where((last>=0)&(last<STOP))[0]
        ok[rows,INV[last[rows]%12]+offset]=False
    return ok

class QNet(nn.Module):
    def __init__(self):
        super().__init__();self.fc=nn.Sequential(nn.Linear(65*4*4*2+4+1+NA,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU())
        self.v=nn.Linear(128,1);self.a=nn.Linear(128,NA)
    def forward(self,local,glob,scalar):
        x=self.fc(torch.cat([local.flatten(1),glob.flatten(1),scalar],1));a=self.a(x)
        return self.v(x)+a-a.mean(1,keepdim=True)

class Data:
    def __init__(self):
        self.manifest,self.tr,self.va,self.te=split();items=self.manifest['items']
        self.gt=torch.tensor([x['box'] for x in items],device=DEV,dtype=torch.float32)
        data=torch.load(RUN/'grid_state.pt',weights_only=True)
        self.fm=torch.cat([data['latent'].float(),data['heat'][:,None]],1).to(DEV)
        self.glob=F.adaptive_avg_pool2d(self.fm,4);self.initial=data['initial'].to(DEV)
    def state(self,idx,box,t,last):
        wh=(box[:,2:]-box[:,:2]).clamp_min(24);center=(box[:,2:]+box[:,:2])/2
        ex=torch.cat([center-.8*wh,center+.8*wh],1)
        rois=torch.cat([torch.arange(len(idx),device=DEV)[:,None].float(),ex],1)
        loc=roi_align(self.fm[idx],rois,(4,4),spatial_scale=G/W,aligned=True)
        oh=F.one_hot(last.clamp_min(0),NA).float()*(last>=0)[:,None]
        return loc,self.glob[idx],torch.cat([box/W,t[:,None].float()/HORIZON,oh],1)
    def reset(self,n):
        idx=torch.tensor(np.random.choice(self.tr,n),device=DEV);box=self.initial[idx].clone()
        jit=torch.rand(n,device=DEV)<.3;g=self.gt[idx]
        wh=torch.cat([g[:,2:]-g[:,:2]]*2,1)
        j=(g+(torch.rand_like(g)*2-1)*.35*wh).clamp(0,W)
        ok=((j[:,2:]-j[:,:2]).amin(-1)>=12)&jit;box[ok]=j[ok]
        return idx,box,iou(box,self.gt[idx])

@torch.no_grad()
def rollout(d,net,ids,margin):
    idx=torch.as_tensor(ids,device=DEV);box=d.initial[idx].clone();n=len(idx)
    t=torch.zeros(n,device=DEV,dtype=torch.long);last=torch.full_like(t,-1);alive=torch.ones(n,device=DEV,dtype=torch.bool)
    trace=[box.clone()];acts=[]
    for step in range(HORIZON):
        q=net(*d.state(idx,box,t,last)).masked_fill(~valid(box,last),-1e9)
        a=torch.where(q[:,:STOP].max(1).values-q[:,STOP]>margin,q[:,:STOP].argmax(1),STOP)
        a=torch.where(alive,a,STOP);alive&=a!=STOP
        box=apply(box,a);t+=alive.long();last=torch.where(alive,a,last);trace.append(box.clone());acts.append(a.clone())
    return torch.stack(trace),torch.stack(acts)

@torch.no_grad()
def oracle(d,idx,box,last):
    candidates=apply(box[:,None].expand(-1,NA,-1),torch.arange(NA,device=DEV)[None].expand(len(box),-1))
    old=2*iou(box,d.gt[idx])+.5*giou(box,d.gt[idx])
    gain=2*iou(candidates,d.gt[idx,None])+.5*giou(candidates,d.gt[idx,None])-old[:,None]-.01
    gain[:,STOP]=0;return gain.masked_fill(~valid(box,last),-1e9).argmax(1)

def rl(args):
    seed();d=Data();tag=args.method;start=time.time();net=QNet().to(DEV);opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    curve=[];best=(-1,-1.);folder=RUN/tag;folder.mkdir(exist_ok=True)
    def evaluate(it):
        nonlocal best
        net.eval();vals=[]
        for margin in MARGINS:
            tr,ac=rollout(d,net,d.va,margin);m=metric(tr[-1],d.gt[d.va],d.initial[d.va]);vals.append({'margin':margin,**m})
            if (m['hits'],m['mean_iou'])>best:
                best=(m['hits'],m['mean_iou']);torch.save(net.state_dict(),folder/'best.pt')
                save(f'{tag}/choice.json',{'iteration':it,'margin':margin,'validation':m})
        tr,ac=rollout(d,net,d.va,0.);np.savez_compressed(folder/f'val_{it:04d}.npz',trajectory=tr.cpu().numpy(),actions=ac.cpu().numpy(),indices=d.va)
        torch.save(net.state_dict(),folder/f'iter_{it:04d}.pt')
        curve.append({'iteration':it,'validation':vals});save(f'{tag}/curve.json',curve)
        print(tag,it,'VAL',[(x['margin'],x['hits']) for x in vals],'seconds',round(time.time()-start),flush=True);net.train()
    evaluate(0)
    if tag=='warm_dqn':
        for step in range(400):
            idx,box,_=d.reset(128);t=torch.zeros(128,device=DEV,dtype=torch.long);last=torch.full_like(t,-1)
            # Random local perturbation broadens the demonstrated state distribution.
            for _ in range(np.random.randint(0,4)):box=apply(box,torch.randint(0,STOP,(128,),device=DEV))
            lab=oracle(d,idx,box,last);q=net(*d.state(idx,box,t,last)).masked_fill(~valid(box,last),-1e9)
            loss=F.cross_entropy(q,lab);opt.zero_grad();loss.backward();opt.step()
        evaluate(400)  # iteration code 400 = imitation-only, not DQN environment steps.
    tgt=copy.deepcopy(net);cap=100000;n=0;ptr=0
    specs={'idx':((),torch.long),'box':((4,),torch.float32),'t':((),torch.long),'last':((),torch.long),
           'a':((),torch.long),'r':((),torch.float32),'next':((4,),torch.float32),'done':((),torch.float32)}
    buf={k:torch.zeros(cap,*shape,device=DEV,dtype=dt) for k,(shape,dt) in specs.items()}
    idx,box,initial_iou=d.reset(64);t=torch.zeros(64,device=DEV,dtype=torch.long);last=torch.full_like(t,-1)
    for it in range(1,args.iters+1):
        mask=valid(box,last)
        with torch.no_grad():
            a=net(*d.state(idx,box,t,last)).masked_fill(~mask,-1e9).argmax(1)
            rand=torch.rand(64,NA,device=DEV).masked_fill(~mask,-1).argmax(1)
            eps=max(.05,1-it/(.6*args.iters));a=torch.where(torch.rand(64,device=DEV)<eps,rand,a)
        nb=apply(box,a);oldiou=iou(box,d.gt[idx]);newiou=iou(nb,d.gt[idx]);done=(a==STOP)|(t+1>=HORIZON)
        reward=torch.where(a==STOP,0.,2*(newiou-oldiou)+.5*(giou(nb,d.gt[idx])-giou(box,d.gt[idx]))-.01)
        reward+=done.float()*2*(newiou>=.5).float()
        slots=(torch.arange(64,device=DEV)+ptr)%cap
        for k,value in [('idx',idx),('box',box),('t',t),('last',last),('a',a),('r',reward),('next',nb),('done',done.float())]:buf[k][slots]=value
        ptr=(ptr+64)%cap;n=min(n+64,cap)
        nt=t+1;nl=a.clone()
        if done.any():
            ni,nbox,ii=d.reset(int(done.sum()));idx=idx.clone();idx[done]=ni;nb[done]=nbox;nt[done]=0;nl[done]=-1;initial_iou[done]=ii
        box,t,last=nb,nt,nl
        if n>=2048:
            for _ in range(2):
                j=torch.randint(0,n,(128,),device=DEV);bi=buf['idx'][j]
                x=d.state(bi,buf['box'][j],buf['t'][j],buf['last'][j]);nx=d.state(bi,buf['next'][j],buf['t'][j]+1,buf['a'][j])
                with torch.no_grad():
                    na=net(*nx).masked_fill(~valid(buf['next'][j],buf['a'][j]),-1e9).argmax(1)
                    y=buf['r'][j]+.95*(1-buf['done'][j])*tgt(*nx).gather(1,na[:,None]).squeeze(1)
                loss=F.smooth_l1_loss(net(*x).gather(1,buf['a'][j,None]).squeeze(1),y)
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
        if it%250==0:tgt.load_state_dict(net.state_dict())
        if it%500==0:evaluate(it+400 if tag=='warm_dqn' else it)
    save(f'{tag}/runtime.json',{'seconds':time.time()-start,'dqn_iterations':args.iters,'imitation_updates':400 if tag=='warm_dqn' else 0})

def finalize(args):
    seed();d=Data();choices={tag:read(f'{tag}/choice.json') for tag in ('dqn','warm_dqn')}
    baseline_val=metric(d.initial[d.va],d.gt[d.va])
    for tag,c in choices.items():c['fallback']=(c['validation']['hits'],c['validation']['mean_iou'])<=(baseline_val['hits'],baseline_val['mean_iou'])
    save('locked_choices.json',{'grid':read('grid_choice.json'),'rl':choices})
    results={'grid':{'test':metric(d.initial[d.te],d.gt[d.te]),'validation':baseline_val,
                     'train':metric(d.initial[d.tr],d.gt[d.tr]),
                     'boxes':d.initial[d.te].cpu().tolist()},'indices':d.te.tolist()}
    for tag,c in choices.items():
        net=QNet().to(DEV);net.load_state_dict(torch.load(RUN/tag/'best.pt',weights_only=True));net.eval()
        trace,acts=rollout(d,net,d.te,c['margin']);raw=metric(trace[-1],d.gt[d.te],d.initial[d.te])
        final=d.initial[d.te] if c['fallback'] else trace[-1]
        results[tag]={'choice':c,'raw':raw,'test':metric(final,d.gt[d.te],d.initial[d.te]),'boxes':final.cpu().tolist(),
                      'trajectory':trace.cpu().tolist(),'actions':acts.cpu().tolist()}
        oldgt=d.gt.clone();d.gt.fill_(float('nan'));blind,_=rollout(d,net,d.te,c['margin']);d.gt=oldgt
        assert torch.equal(blind,trace),'GT-dependent inference';results[tag]['gt_free_verified']=True
        if c['fallback']:
            # Diagnose the trained agent separately; never replace the validation-locked choice.
            last_it=read(f'{tag}/runtime.json')['dqn_iterations']+(400 if tag=='warm_dqn' else 0)
            net.load_state_dict(torch.load(RUN/tag/f'iter_{last_it:04d}.pt',weights_only=True));net.eval()
            tr_last,ac_last=rollout(d,net,d.te,0.)
            results[tag]['last_trained_diagnostic']={'iteration':last_it,'margin':0.,
                'test':metric(tr_last[-1],d.gt[d.te],d.initial[d.te]),
                'trajectory':tr_last.cpu().tolist(),'actions':ac_last.cpu().tolist()}
    save('results.json',results);save('source.json',{'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('FINAL',json.dumps({k:v.get('test') for k,v in results.items() if isinstance(v,dict)},ensure_ascii=False),flush=True)

def tests(args):
    seed()
    gt=torch.tensor([[24,48,72,96],[0,0,336,336]],device=DEV,dtype=torch.float32)
    heat=coverage(gt);assert torch.equal(boxes_from_heat(heat.cpu().numpy(),.5),gt)
    assert torch.allclose(iou(gt,gt),torch.ones(2,device=DEV))
    assert torch.allclose(giou(gt,gt),torch.ones(2,device=DEV))
    moved=apply(gt[:1],torch.tensor([0],device=DEV));assert moved[0,0]==0 and moved[0,2]==48
    tiny=torch.tensor([[0,0,12,12]],device=DEV,dtype=torch.float32)
    assert torch.equal(apply(tiny,torch.tensor([20],device=DEV)),tiny)
    assert valid(gt,torch.tensor([-1,0],device=DEV))[:,STOP].all()
    assert not valid(gt,torch.tensor([-1,0],device=DEV))[1,13]
    split();print('TESTS PASSED: coverage, component boxing, IoU/GIoU, actions, size guard, inverse mask, disjoint videos')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['tests','grid','rl','finalize']);p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--iters',type=int,default=1500);p.add_argument('--method',choices=['dqn','warm_dqn'],default='dqn')
    args=p.parse_args();RUN.mkdir(parents=True,exist_ok=True);globals()[args.stage](args)
