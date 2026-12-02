"""Hierarchical overlapping-window RL. Independent of previous detector/grid heads.

Start at full image. Actions: 9 half-size overlapping children, BACK, STOP.
Four zoom levels; true image crops re-encoded at 112px by frozen ImageNet ResNet18.
Only the 143 RL-train images supply normalization, rewards and teacher targets.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18,ResNet18_Weights
from torchvision.ops import roi_align
from grid_square_rl_pilot import split,iou,giou,seed,ROOT
from package_paths import EXPERIMENTS, portable_manifest

RUN=EXPERIMENTS/'hierarchical_grid_search';DEV='cuda'
DEPTH=4;HORIZON=12;BACK=9;STOP=10;NA=11;GAMMA=.95;MARGINS=(0.,.1,.25,.5)

def save(name,obj):
    (RUN/name).parent.mkdir(parents=True,exist_ok=True)
    (RUN/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def read(name):return json.loads((RUN/name).read_text(encoding='utf-8'))

class Geometry:
    def __init__(self):
        boxes=[];levels=[];xy=[];offsets=[]
        for level in range(DEPTH+1):
            offsets.append(len(boxes));side=336/(2**level);g=2**(level+1)-1
            for y in range(g):
                for x in range(g):
                    left=x*side/2;top=y*side/2
                    boxes.append([left,top,left+side,top+side]);levels.append(level);xy.append((x,y))
        self.box=torch.tensor(boxes,device=DEV,dtype=torch.float32)
        self.level=torch.tensor(levels,device=DEV);self.n=len(boxes)
        child=np.full((self.n,9),-1,np.int64)
        for i,(level,(x,y)) in enumerate(zip(levels,xy)):
            if level==DEPTH:continue
            g=2**(level+2)-1
            for dy in range(3):
                for dx in range(3):child[i,dy*3+dx]=offsets[level+1]+(2*y+dy)*g+2*x+dx
        self.child=torch.tensor(child,device=DEV);self.offsets=offsets

def empty_state(n,geom):
    stack=torch.zeros(n,DEPTH+1,device=DEV,dtype=torch.long)
    depth=torch.zeros(n,device=DEV,dtype=torch.long);seen=torch.zeros(n,geom.n,device=DEV,dtype=torch.bool);seen[:,0]=True
    t=torch.zeros_like(depth);last=torch.full_like(depth,-1)
    return {'stack':stack,'depth':depth,'seen':seen,'t':t,'last':last}
def node(s):return s['stack'].gather(1,s['depth'][:,None]).squeeze(1)
def parent(s):return s['stack'].gather(1,(s['depth']-1).clamp_min(0)[:,None]).squeeze(1)
def legal(g,s):
    ch=g.child[node(s)];visited=s['seen'].gather(1,ch.clamp_min(0))
    return torch.cat([(ch>=0)&~visited,(s['depth']>0)[:,None],torch.ones(len(ch),1,device=DEV,dtype=torch.bool)],1)
def transition(g,s,a):
    out={k:v.clone() for k,v in s.items()};rows=torch.arange(len(a),device=DEV)
    zoom=a<9;back=a==BACK
    if zoom.any():
        target=g.child[node(s)[zoom],a[zoom]];assert (target>=0).all()
        out['depth'][zoom]+=1;out['stack'][rows[zoom],out['depth'][zoom]]=target
        out['seen'][rows[zoom],target]=True
    out['depth'][back]-=1
    assert (out['depth']>=0).all()
    # Clear obsolete deeper history after BACK so equivalent states are represented consistently.
    mask=torch.arange(DEPTH+1,device=DEV)[None]>out['depth'][:,None];out['stack'][mask]=0
    out['t']+=1;out['last']=a.clone()
    return out

def prepare(args):
    seed();m,tr,va,te=split();g=Geometry();save('manifest.json',portable_manifest(m))
    save('protocol.json',{'method':'hierarchical overlapping square-window search',
        'depth':DEPTH,'side_lengths':[336,168,84,42,21],'nodes':g.n,'actions':11,'horizon':HORIZON,
        'feature':'frozen ImageNet ResNet18, each original-image crop resized to 112; layer3 spatial + layer4 global',
        'seed':0,'train':len(tr),'validation':len(va),'test':len(te),'iterations':args.iters,
        'variants':['dqn','guided_dqn'],'margins':MARGINS,'selection':'validation hits, then mean IoU; earliest tie',
        'teacher':'train-only descendant value heuristic; 400 value-regression warm updates and 0.1 auxiliary loss during DQN',
        'reward':'terminal IoU + 0.5*[IoU>=0.5]; non-STOP cost 0.01; potential shaping gamma*Phi(next)-Phi(current), Phi=0.2*GIoU, terminal Phi=0',
        'normalization':'all crop features of RL-train images only','test_reuse':'exploratory test previously used; not a fresh final holdout'})
    target=RUN/'crop_features.pt'
    if target.exists():print('USING EXISTING CROP CACHE',flush=True);return
    model=resnet18(weights=ResNet18_Weights.DEFAULT).to(DEV).eval()
    result=torch.empty(len(m['items']),g.n,800,dtype=torch.float16)
    mean=torch.tensor([.485,.456,.406],device=DEV)[None,:,None,None];sd=torch.tensor([.229,.224,.225],device=DEV)[None,:,None,None]
    start=time.time()
    with torch.no_grad():
        for k,item in enumerate(m['items']):
            with Image.open(item['path']) as im:
                image=torch.from_numpy(np.asarray(im.convert('RGB').resize((336,336))).copy()).permute(2,0,1)[None].to(DEV).float()/255
            for j in range(0,g.n,128):
                b=g.box[j:j+128];rois=torch.cat([torch.zeros(len(b),1,device=DEV),b],1)
                crop=roi_align(image,rois,(112,112),sampling_ratio=2,aligned=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    z=(crop-mean)/sd;z=model.maxpool(model.relu(model.bn1(model.conv1(z))));z=model.layer1(z);z=model.layer2(z);z=model.layer3(z)
                    spatial=F.adaptive_avg_pool2d(z,(3,3)).reshape(len(z),32,8,3,3).mean(2).flatten(1)
                    global_f=model.layer4(z).mean((2,3));f=torch.cat([spatial,global_f],1)
                result[k,j:j+len(b)]=f.cpu().half()
            if (k+1)%10==0 or k+1==len(m['items']):print('CROPS',k+1,'/',len(m['items']),'elapsed',round(time.time()-start),'s',flush=True)
    torch.save(result,target);save('prepare_runtime.json',{'seconds':time.time()-start,'crops':len(result)*g.n})
    print('CROP CACHE COMPLETE',flush=True)

class Data:
    def __init__(self):
        self.m,self.tr,self.va,self.te=split();self.g=Geometry()
        self.gt=torch.tensor([x['box'] for x in self.m['items']],device=DEV,dtype=torch.float32)
        f=torch.load(RUN/'crop_features.pt',weights_only=True).to(DEV)
        total=torch.zeros(800,device=DEV);sq=total.clone();count=0
        for ids in np.array_split(self.tr,16):
            x=f[ids].float();total+=x.sum((0,1));sq+=(x*x).sum((0,1));count+=x.shape[0]*x.shape[1]
        mu=total/count;sd=(sq/count-mu.square()).clamp_min(.0001).sqrt()
        for i in range(len(f)):f[i]=((f[i].float()-mu)/sd).half()
        self.f=f;self.teacher_values=torch.zeros(len(f),self.g.n,device=DEV)
        # Labels for guidance are constructed ONLY for train indices.
        q=iou(self.g.box[None],self.gt[self.tr,None]);v=q+.5*(q>=.5).float()
        for level in range(DEPTH-1,-1,-1):
            ids=torch.where(self.g.level==level)[0];ch=self.g.child[ids]
            v[:,ids]=torch.maximum(v[:,ids],GAMMA*v[:,ch].amax(-1)-.01)
        self.teacher_values[self.tr]=v
    def state(self,idx,s):
        nd=node(s);pa=parent(s);n=len(idx)
        visual=torch.cat([self.f[idx,nd],self.f[idx,0],self.f[idx,pa]],1).float()
        geom=torch.cat([self.g.box[nd]/336,self.g.box[pa]/336,
                        s['depth'][:,None].float()/DEPTH,s['t'][:,None].float()/HORIZON,
                        F.one_hot(s['last'].clamp_min(0),NA).float()*(s['last']>=0)[:,None],legal(self.g,s).float()],1)
        return visual,geom,s['seen'].float()
    def teacher(self,idx,s):
        # Approximate discounted best descendant return; BACK can recover a wrong branch.
        nd=node(s);ch=self.g.child[nd].clamp_min(0)
        stop_iou=iou(self.g.box[nd],self.gt[idx]);stop=stop_iou+.5*(stop_iou>=.5).float()
        q=torch.cat([GAMMA*self.teacher_values[idx[:,None],ch]-.01,
                     (GAMMA*self.teacher_values[idx,parent(s)]-.01)[:,None],stop[:,None]],1)
        q-=.2*giou(self.g.box[nd],self.gt[idx])[:,None]
        return q

class Net(nn.Module):
    def __init__(self,g):
        super().__init__();self.history=nn.Sequential(nn.Linear(g.n,32),nn.ReLU())
        self.fc=nn.Sequential(nn.Linear(2400+32+32,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU())
        self.v=nn.Linear(128,1);self.a=nn.Linear(128,NA)
    def forward(self,visual,geom,seen):
        z=self.fc(torch.cat([visual,geom,self.history(seen)],1));a=self.a(z)
        return self.v(z)+a-a.mean(1,keepdim=True)

def metrics(box,gt):
    q=iou(box,gt);return {'n':len(q),'hits':int((q>=.5).sum()),'success':float((q>=.5).float().mean()),'mean_iou':float(q.mean())}

@torch.no_grad()
def rollout(d,net,ids,margin=0.,random_policy=False):
    idx=torch.as_tensor(ids,device=DEV);s=empty_state(len(idx),d.g);alive=torch.ones(len(idx),device=DEV,dtype=torch.bool)
    trace=[node(s).clone()];actions=[]
    for _ in range(HORIZON):
        ok=legal(d.g,s)
        if random_policy:a=torch.rand(len(idx),NA,device=DEV).masked_fill(~ok,-1).argmax(1)
        else:
            q=net(*d.state(idx,s)).masked_fill(~ok,-1e9)
            a=torch.where(q[:,:STOP].max(1).values-q[:,STOP]>margin,q[:,:STOP].argmax(1),STOP)
        a=torch.where(alive,a,STOP);alive&=a!=STOP;s=transition(d.g,s,a)
        trace.append(node(s).clone());actions.append(a)
    nd=torch.stack(trace);return d.g.box[nd],torch.stack(actions),nd

def reward(d,idx,s,a,ns):
    done=(a==STOP)|(ns['t']>=HORIZON);b=d.g.box[node(s)];nb=d.g.box[node(ns)]
    q=iou(nb,d.gt[idx]);terminal=q+.5*(q>=.5).float()
    phi=.2*giou(b,d.gt[idx]);nphi=torch.where(done,0.,.2*giou(nb,d.gt[idx]))
    r=done.float()*terminal-.01*(a!=STOP).float()+GAMMA*nphi-phi
    return r,done

def train(args):
    seed();d=Data();tag=args.method;folder=RUN/tag;folder.mkdir(exist_ok=True);net=Net(d.g).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.001);best=(-1,-1.);curve=[];start=time.time()
    def evaluate(it):
        nonlocal best
        net.eval();vals=[]
        for margin in MARGINS:
            boxes,acts,nd=rollout(d,net,d.va,margin);m=metrics(boxes[-1],d.gt[d.va]);vals.append({'margin':margin,**m})
            if (m['hits'],m['mean_iou'])>best:
                best=(m['hits'],m['mean_iou']);torch.save(net.state_dict(),folder/'best.pt')
                save(f'{tag}/choice.json',{'iteration':it,'margin':margin,'validation':m})
        boxes,acts,nd=rollout(d,net,d.va,0.)
        np.savez_compressed(folder/f'val_{it:04d}.npz',boxes=boxes.cpu().numpy(),actions=acts.cpu().numpy(),indices=d.va)
        torch.save(net.state_dict(),folder/f'iter_{it:04d}.pt')
        curve.append({'iteration':it,'validation':vals});save(f'{tag}/curve.json',curve)
        print(tag,it,'VAL',[(v['margin'],v['hits'],round(v['mean_iou'],3)) for v in vals],'elapsed',round(time.time()-start),flush=True);net.train()
    evaluate(0)
    if tag=='guided_dqn':
        for _ in range(400):
            idx=torch.tensor(np.random.choice(d.tr,128),device=DEV);s=empty_state(128,d.g)
            for __ in range(np.random.randint(0,7)):
                ok=legal(d.g,s);random_a=torch.rand(128,NA,device=DEV).masked_fill(~ok,-1).argmax(1)
                teacher_a=d.teacher(idx,s).masked_fill(~ok,-1e9).argmax(1)
                a=torch.where(torch.rand(128,device=DEV)<.5,teacher_a,random_a);s=transition(d.g,s,a)
            q=net(*d.state(idx,s));target=d.teacher(idx,s).detach();ok=legal(d.g,s)
            loss=F.smooth_l1_loss(q[ok],target[ok]);opt.zero_grad();loss.backward();opt.step()
        evaluate(400)
    tgt=copy.deepcopy(net);cap=50000;ptr=0;n=0
    buf={'idx':torch.zeros(cap,device=DEV,dtype=torch.long),'a':torch.zeros(cap,device=DEV,dtype=torch.long),
         'r':torch.zeros(cap,device=DEV),'done':torch.zeros(cap,device=DEV)}
    template=empty_state(1,d.g)
    for k,v in template.items():buf[k]=torch.zeros(cap,*v.shape[1:],device=DEV,dtype=v.dtype)
    idx=torch.tensor(np.random.choice(d.tr,64),device=DEV);s=empty_state(64,d.g)
    for it in range(1,args.iters+1):
        ok=legal(d.g,s)
        with torch.no_grad():
            greedy=net(*d.state(idx,s)).masked_fill(~ok,-1e9).argmax(1)
            rand=torch.rand(64,NA,device=DEV).masked_fill(~ok,-1).argmax(1)
            eps=max(.05,1-it/(.6*args.iters));a=torch.where(torch.rand(64,device=DEV)<eps,rand,greedy)
        ns=transition(d.g,s,a);r,done=reward(d,idx,s,a,ns);slots=(torch.arange(64,device=DEV)+ptr)%cap
        for k,v in {**s,'idx':idx,'a':a,'r':r,'done':done.float()}.items():buf[k][slots]=v
        ptr=(ptr+64)%cap;n=min(cap,n+64)
        if done.any():
            count=int(done.sum());idx=idx.clone();idx[done]=torch.tensor(np.random.choice(d.tr,count),device=DEV)
            fresh=empty_state(count,d.g)
            for k in ns:ns[k][done]=fresh[k]
        s=ns
        if n>=2048:
            for _ in range(2):
                ix=torch.randint(0,n,(128,),device=DEV);bi=buf['idx'][ix];bs={k:buf[k][ix] for k in template};ba=buf['a'][ix]
                bn=transition(d.g,bs,ba);x=d.state(bi,bs);nx=d.state(bi,bn)
                with torch.no_grad():
                    a2=net(*nx).masked_fill(~legal(d.g,bn),-1e9).argmax(1)
                    y=buf['r'][ix]+GAMMA*(1-buf['done'][ix])*tgt(*nx).gather(1,a2[:,None]).squeeze(1)
                q=net(*x);loss=F.smooth_l1_loss(q.gather(1,ba[:,None]).squeeze(1),y)
                if tag=='guided_dqn':
                    mask=legal(d.g,bs);teacher=d.teacher(bi,bs).detach();loss+=.1*F.smooth_l1_loss(q[mask],teacher[mask])
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
        if it%250==0:tgt.load_state_dict(net.state_dict())
        if it%500==0:evaluate(it+(400 if tag=='guided_dqn' else 0))
    save(f'{tag}/runtime.json',{'seconds':time.time()-start,'dqn_iterations':args.iters,'warm_updates':400 if tag=='guided_dqn' else 0})

def finalize(args):
    seed();d=Data();choices={tag:read(f'{tag}/choice.json') for tag in ('dqn','guided_dqn')}
    trained_choices={}
    # Additional diagnostic selection restricted to checkpoints AFTER DQN updates.
    # Lock these too before evaluating test; do not replace the original selection rule.
    for tag in choices:
        candidates=[{'iteration':row['iteration'],'margin':v['margin'],'validation':v}
                    for row in read(f'{tag}/curve.json') if row['iteration']>(400 if tag=='guided_dqn' else 0)
                    for v in row['validation']]
        trained_choices[tag]=max(candidates,key=lambda x:(x['validation']['hits'],x['validation']['mean_iou'],-x['iteration']))
    save('locked_choices.json',{'original':choices,'trained_only_diagnostic':trained_choices})
    result={'indices':d.te.tolist(),'root':metrics(d.g.box[0].expand(len(d.te),-1),d.gt[d.te])}
    for tag,c in choices.items():
        net=Net(d.g).to(DEV);net.load_state_dict(torch.load(RUN/tag/'best.pt',weights_only=True));net.eval()
        boxes,acts,nd=rollout(d,net,d.te,c['margin']);m=metrics(boxes[-1],d.gt[d.te])
        vb,_,_=rollout(d,net,d.tr,c['margin'])
        result[tag]={'choice':c,'test':m,'train':metrics(vb[-1],d.gt[d.tr]),'boxes':boxes.cpu().tolist(),
                     'actions':acts.cpu().tolist(),'nodes':nd.cpu().tolist()}
        old=d.gt.clone();d.gt.fill_(float('nan'));blind,_,_=rollout(d,net,d.te,c['margin']);d.gt=old
        assert torch.equal(blind,boxes);result[tag]['gt_free_verified']=True
        tc=trained_choices[tag]
        net.load_state_dict(torch.load(RUN/tag/f"iter_{tc['iteration']:04d}.pt",weights_only=True));net.eval()
        tb,ta,tn=rollout(d,net,d.te,tc['margin']);train_b,_,_=rollout(d,net,d.tr,tc['margin'])
        old=d.gt.clone();d.gt.fill_(float('nan'));blind,_,_=rollout(d,net,d.te,tc['margin']);d.gt=old
        assert torch.equal(blind,tb)
        result[tag]['trained_only']={'choice':tc,'test':metrics(tb[-1],d.gt[d.te]),'train':metrics(train_b[-1],d.gt[d.tr]),
             'boxes':tb.cpu().tolist(),'actions':ta.cpu().tolist(),'nodes':tn.cpu().tolist(),'gt_free_verified':True}
        last_it=read(f'{tag}/runtime.json')['dqn_iterations']+(400 if tag=='guided_dqn' else 0)
        net.load_state_dict(torch.load(RUN/tag/f'iter_{last_it:04d}.pt',weights_only=True));net.eval()
        lb,la,ln=rollout(d,net,d.te,0.)
        result[tag]['last_unrestricted']={'iteration':last_it,'margin':0.,'test':metrics(lb[-1],d.gt[d.te]),
             'boxes':lb.cpu().tolist(),'actions':la.cpu().tolist(),'nodes':ln.cpu().tolist()}
    # Diagnostic geometry ceilings, not deployable policies and not used for checkpoint selection.
    all_iou=iou(d.g.box[None],d.gt[d.te,None]);value,which=all_iou.max(1)
    result['geometry_oracle']={'hits':int((value>=.5).sum()),'mean_iou':float(value.mean()),'boxes':d.g.box[which].cpu().tolist()}
    torch.manual_seed(0);rb,ra,_=rollout(d,None,d.te,random_policy=True)
    result['random']={'test':metrics(rb[-1],d.gt[d.te]),'seed':0,'boxes':rb.cpu().tolist()}
    save('results.json',result);save('source.json',{'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('FINAL',json.dumps({k:v.get('test',v) for k,v in result.items() if k in ['root','dqn','guided_dqn']},ensure_ascii=False),flush=True)
    print('GEOMETRY CEILING',result['geometry_oracle']['hits'],'/',len(d.te),flush=True)

def tests(args):
    seed();g=Geometry();assert g.n==1245
    assert (g.box>=0).all() and (g.box<=336).all();assert torch.equal(g.box[:,2]-g.box[:,0],g.box[:,3]-g.box[:,1])
    s=empty_state(2,g);assert not legal(g,s)[:,BACK].any()
    ns=transition(g,s,torch.tensor([0,8],device=DEV));assert torch.equal(g.box[node(ns)],torch.tensor([[0,0,168,168],[168,168,336,336]],device=DEV))
    back=transition(g,ns,torch.full((2,),BACK,device=DEV));assert (node(back)==0).all()
    assert not legal(g,back)[0,0] and not legal(g,back)[1,8]
    s=empty_state(2,g)
    for _ in range(DEPTH):s=transition(g,s,torch.full((2,),4,device=DEV))
    assert not legal(g,s)[:,:9].any();assert legal(g,s)[:,STOP].all()
    assert (g.box[node(s),2]-g.box[node(s),0]==21).all()
    net=Net(g).to(DEV);q=net(torch.zeros(2,2400,device=DEV),torch.zeros(2,32,device=DEV),torch.zeros(2,g.n,device=DEV));assert q.shape==(2,11)
    from types import SimpleNamespace
    fake=SimpleNamespace(g=g,gt=torch.tensor([[0.,0.,84.,84.]],device=DEV))
    s=empty_state(1,g);idx=torch.tensor([0],device=DEV);shaped=0.;plain=0.
    phi0=.2*giou(g.box[node(s)],fake.gt)
    for t,act in enumerate([0,0,STOP]):
        a=torch.tensor([act],device=DEV);ns=transition(g,s,a);rw,done=reward(fake,idx,s,a,ns)
        shaped+=GAMMA**t*rw
        q=iou(g.box[node(ns)],fake.gt)
        plain+=GAMMA**t*(done.float()*(q+.5*(q>=.5).float())-.01*(a!=STOP).float());s=ns
    assert torch.allclose(shaped,plain-phi0,atol=1e-6), 'Potential shaping must telescope'
    split();print('TESTS PASSED: geometry, overlaps, BACK, visited mask, depth guard, network shape, video split',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['tests','prepare','train','finalize']);p.add_argument('--iters',type=int,default=2000)
    p.add_argument('--method',choices=['dqn','guided_dqn'],default='dqn');a=p.parse_args();RUN.mkdir(parents=True,exist_ok=True);globals()[a.stage](a)
