"""Causal features and three physical action heads. No reference phase or judge inputs."""
from .runtime10 import *
import numpy as np, torch, mujoco as mj
from torch import nn
from scipy.spatial.transform import Rotation
from scripts.mm09 import student as st, common as c
from scripts.mm08.control import encode_local,local
from scripts.multimodal.obs_actor import legal,language
from learning.b0.physics import ARM
from p4_fixed_door import IK
torch.set_num_threads(1)
ABI='mm10-station-handle-fk-angle-v2'
def rz(yaw):return Rotation.from_euler('z',yaw).as_matrix()
class FK:
    """Body-frame kinematics only. Pose computed from joint encoders, never an object qpos."""
    def __init__(self,side):
        self.m=mj.MjModel.from_binary_path(str(OLD9/f'B/native-models/{side}.mjb'))
        self.ik=IK(self.m);self.d=self.ik.d
        self.d.qpos[:]=self.m.key('home').qpos
        self.base=self.m.body('m1_base_link').id;self.tcp=self.ik.site
        mj.mj_kinematics(self.m,self.d)
        self.B=self.d.xmat[self.base].reshape(3,3).copy();self.origin=self.d.xpos[self.base].copy()
    def pose(self,angles):
        self.d.qpos[self.ik.q]=angles;mj.mj_kinematics(self.m,self.d)
        return self.B.T@(self.d.site_xpos[self.tcp]-self.origin),self.B.T@self.d.site_xmat[self.tcp].reshape(3,3)
    def encode(self,q,handle,yaw):
        p,t=self.pose(q);a=rz(yaw)
        return np.r_[a.T@(p-handle)/1.5,Rotation.from_matrix(a.T@t).as_rotvec()/np.pi]
    def solve(self,z,e,cur):
        a=rz(np.arctan2(e[2],e[3])+e[7])
        p=e[4:7]+a@(1.5*z[:3]);t=a@Rotation.from_rotvec(np.pi*z[3:]).as_matrix()
        val,pos,ang=self.ik.solve(self.origin+self.B@p,self.B@t,cur,iterations=18)
        return val,float(pos),float(ang)
@lru_cache(2)
def fk(side):return FK(side)
def encode(head,y,x,off,sc,side):
    y=y.copy()
    prev=x[68:74] if np.any(x[52:75]) else (x[16:22]-off)/sc
    if head=='Bcmd':y[2:8]=encode_local(prev,y[2:8],sc)[0]
    if head=='K':y[2:8]=fk(side).encode(off+sc*y[2:8],x[91:94],np.arctan2(x[87],x[88])+x[94])
    return y
def decode(head,y,x,e,mp,side):
    sc=mp.scale[16:22];off=mp.offset[16:22];q=x[16:22]
    prev=x[68:74] if np.any(x[52:75]) else (q-off)/sc
    cmd=y.copy();info=[0.,0.,0.]
    if head=='Bcmd':cmd[2:8]=local(prev,y[2:8],sc)
    if head=='K':
        v,p,a=fk(side).solve(y[2:8],e,q)
        delta=v-(off+sc*prev)
        if p>.002 or a>.02:delta=np.zeros(6)
        cmd[2:8]=np.clip(prev+np.clip(delta,-.028,.028)/sc,-1,1)
        info=[p,a,float(np.max(abs(delta))>.028)]
    return cmd,info
def raw_e(x):return np.r_[x[85:89],x[91:95]]
def causal(base,e,tcpdist,valid,seq,goal,coefs):
    speed=float(base[35:39]@coefs)
    sig=np.r_[e[:4],tcpdist,np.rad2deg(e[7])]
    mark=seq.step(base[:52],sig if valid else sig*np.nan,goal,speed)
    return np.r_[base[:85],e,tcpdist,float(valid),mark].astype('f')
class Phase(st.Phase):
    def step(self,p,est,goal,vel):
        # Same semantics for reconstructed histories, training and deployment.
        if self.stage==2 and .005<float(est[4])<=.006:
            est=est.copy();est[4]=.0061
        return super().step(p,est,goal,vel)
@lru_cache(1)
def coefs():return np.asarray(torch.load(c.E0,map_location='cpu',weights_only=False)['odometry'])
def sequence(xs,goal,seq):
    return np.asarray([causal(x,raw_e(x),np.linalg.norm(x[96:99]),True,seq,goal,coefs()) for x in xs],dtype='f')
def view(w,o,seq,e=None,valid=True):
    if e is None:
        from scripts.mm08.control import feature
        x=feature(w,o);e=raw_e(x);dist=np.linalg.norm(x[96:99])
    else:
        x=legal(o['p'],o['prev'],o['executor'],language(w.job['side'],w.job['goal']),np.array(o['time']-o['image_t']),np.array(.02))
        dist=np.linalg.norm(fk(w.job['side']).pose(x[16:22])[0]-e[4:7])
    return causal(x,e,dist,valid,seq,w.job['goal'],coefs()),e
class Net(nn.Module):
    def __init__(self,split=False):
        super().__init__();self.split=split
        self.x=nn.Sequential(nn.Linear(105,128),nn.LayerNorm(128),nn.SiLU())
        self.gru=nn.GRU(128,128,batch_first=True)
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,72 if split else 9),nn.Tanh())
    def forward(self,x,h=None,phase=None):
        a=self.x(x);b,h=self.gru(a,h);out=self.head(torch.cat((a[:,-1],b[:,-1]),-1))
        if self.split:out=out.view(-1,8,9)[torch.arange(len(x),device=x.device),phase]
        return out,h
def reload(p):
    pkg=torch.load(p,map_location='cpu',weights_only=False)
    assert pkg['abi']==ABI and np.isfinite(pkg['mean']).all() and (pkg['std']>0).all()
    net=Net(pkg['split']);net.load_state_dict(pkg['net'])
    assert all(torch.isfinite(x).all() for x in net.parameters())
    return net.eval(),pkg
class Student:
    def __init__(self,k,world):
        self.net,self.pkg=reload(locked(k,'deploy.pt'));self.h=None;self.w=world;self.seq=Phase()
    def norm(self,x):return torch.from_numpy(np.clip((x-self.pkg['mean'])/self.pkg['std'],-10,10).astype('f'))
    @torch.no_grad()
    def warm(self,prefix):
        if not len(prefix):return
        xs=sequence(prefix,self.w.job['goal'],self.seq)
        self.h=self.net.gru(self.net.x(self.norm(xs)[None]))[1]
    @torch.no_grad()
    def act(self,o,e=None,ok=True):
        x,geo=view(self.w,o,self.seq,e,ok)
        pred,self.h=self.net(self.norm(x)[None,None],self.h,torch.tensor([self.seq.stage]))
        cmd,detail=decode(self.pkg['head'],pred[0].numpy()*st.SCALE,x,geo,self.w.writer.mapping,self.w.job['side'])
        if not ok:cmd=np.r_[0.,0.,o['prev'][16:]]
        return cmd,x,detail
def compile_set(j,d):
    # Freeze one sequence bank per cohort, not one copy per seed or representation.
    entries=[];tags=[];parts=[];seen=set();cur=0
    if j.get('old'):
        sources=[(a['job'],a['kind'],True) for a in bridge.members('mixed')]
    else:sources=[]
    sources.extend((k,2 if row(k)['kind']=='dagger' else int(row(k).get('condition',0)>0),False) for k in j.get('sources',[]))
    for k,tag,old in sources:
        r=bridge.old(k) if old else row(k)
        assert r['split'] in ('train','accept') and bool(r['split']=='accept')==bool(j.get('qa'))
        p=(c.locked if old else locked)(k,'data.npz')
        with np.load(p) as a:
            x=a['x'];y=a['A'];mask=a['valid'].copy();sc=a['scale'];off=a['offset'];phase=a['phase']
            if not mask.any():continue
            if tag==2 and not old:mask&=a['queried'].astype(bool)
            if not mask.any():continue
            side=r['task'][:-2];goal=int(r['task'][-2:]);seq=Phase()
            if r.get('inherited',0):
                src=f"clean-{r['i']:04}"
                from scripts.mm09.native import unpack
                snap=unpack(c.locked(src,'s%02d.zst'%r['inherited']).read_bytes())
                prefix=snap['mm09']['prefix']
                sequence(prefix,goal,seq)
            feat=sequence(x,goal,seq)
            b=y.copy();prior=x[:,68:74].copy()
            if not np.any(x[0,52:75]):prior[0]=(x[0,16:22]-off)/sc
            b[:,2:8]=encode_local(prior,y[:,2:8],sc)[0]
            z=y.copy()
            if not j.get('qa'):
                f=fk(side)
                for i in np.flatnonzero(mask):
                    z[i,2:8]=f.encode(off+sc*y[i,2:8],x[i,91:94],np.arctan2(x[i,87],x[i,88])+x[i,94])
            assert np.isfinite(feat).all() and np.isfinite(y[mask]).all()
            parts.append((feat,y,b,z,mask,phase,np.full(len(x),tag,'i'),np.full(len(x),cur,'i')))
            cur+=len(x);seen.add(r['draw']);entries.append([k,tag,sha(p),int(mask.sum())])
            if len(entries)%20==0:emit(d/'progress.json',sequences=len(entries),rows=cur)
    assert parts
    a={k:np.concatenate(v) for k,v in zip(('x','A','Bcmd','K','valid','phase','tag','start'),zip(*parts))}
    ns=[int(np.sum(a['valid']&(a['tag']==k))) for k in range(3)]
    with atomic(d/'bank.npz') as out:np.savez(out,**a)
    write(d/'members.json',entries)
    return dict(outcome='pass' if min(ns)>0 or j.get('qa') else 'fail',cohort=key(entries),draws=len(seen),labels=ns,rows=cur)
def matched(j,d,cost):
    from unittest.mock import patch
    old=j['legacy'];tr=matrix.Job(**row(old)['spec'])
    data=bridge.members(tr.model.split('-')[2]);signature=key(data)
    seal(d/'cohorts'/(signature+'.json'),data)
    base=row(old)
    assert signature==base['cohort']
    spec=dict(cohort=signature,seed=base['seed'],variant=base['variant'],head='A',rung=16384,weighted=True,attempt=j['attempt'])
    # The paired factor is inference-state reconstruction. Training, including indices, stays identical.
    with patch.object(st,'R',d):result=st.train(spec,d,cost)
    cost['updates']=cost['paid'];cost['paid']=0
    assert result['sampled']==base['sampled']
    a=st.check(locked(old,'deploy.pt'))[1];b=st.check(d/'deploy.pt')[1]
    assert np.array_equal(a['mean'],b['mean']) and np.array_equal(a['std'],b['std'])
    return result|dict(outcome='pass',interface='exact train-window replay + applied history',paired=old,matched_sampling=True)
def train(j,d,cost):
    if j['kind']=='dataset':return compile_set(j,d)
    if j['kind']=='matched':return matched(j,d,cost)
    bank=j['bank'];seed=j['seed'];head=j['head'];target=j['updates'];split=j.get('split_head',False)
    dev='cuda';torch.manual_seed(seed);rng=torch.Generator(device=dev).manual_seed(seed)
    net=Net(split).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=1e-4,fused=True)
    with np.load(locked(bank,'bank.npz')) as a:
        x=a['x'];good=a['valid'];tag=a['tag'];phase=a['phase'];y=a[head]
        start=torch.as_tensor(a['start'],device=dev,dtype=torch.long)
    mu=x.mean(0,dtype='d').astype('f');std=np.maximum(.005,x.std(0,dtype='d')).astype('f')
    u=0;cnt=[0]*3;p=d/'resume.pt';prior=j.get('prev')
    ck=p if p.exists() else (locked(prior,'resume.pt') if prior else None)
    if ck:
        b=torch.load(ck,map_location='cpu',weights_only=False)
        assert (b['seed'],b['head'],b['split'],b['abi'])==(seed,head,split,ABI)
        net.load_state_dict(b['net']);opt.load_state_dict(b['opt']);rng.set_state(b['rng'])
        u=b['updates'];cnt=b['cnt'];mu=b['mean'];std=b['std']
    assert 0<=u<=target
    stage=torch.as_tensor(x[:,95:103].argmax(1),device=dev)
    X=torch.as_tensor(np.clip((x-mu)/std,-10,10),device=dev);Y=torch.as_tensor(y/st.SCALE,device=dev)
    sizes=[256,0,0] if j.get('clean') else [128,64,64]
    groups=[]
    for k,n in enumerate(sizes):
        if not n:continue
        indices=np.flatnonzero(good&(tag==k));assert len(indices)
        if j.get('focus'):
            hard=indices[np.isin(phase[indices],[2,3,4])]
            indices=np.r_[indices,hard,hard]
        groups.append((torch.as_tensor(indices,device=dev),n))
    past=torch.arange(-63,1,device=dev);micro=256//(2**(j['attempt']-1))
    tic=time.monotonic();base=u
    if j['kind']=='benchmark':
        write(R/'queue'/('ready-'+j['name']+'.json'),dict(at=now(),owner=ident()))
        while not (R/'queue'/('go-'+str(j['concurrency']))).exists():
            if (R/'STOP').exists() or (R/'queue'/('cancel-'+str(j['concurrency']))).exists():raise RuntimeError('benchmark group unavailable')
            time.sleep(.2)
        torch.cuda.synchronize();tic=time.monotonic()
    while u<target:
        ix=torch.cat([z[torch.randint(len(z),(n,),device=dev,generator=rng)] for z,n in groups])
        opt.zero_grad(set_to_none=True)
        for part in ix.split(micro):
            t=torch.maximum(start[part,None],part[:,None]+past)
            with torch.no_grad():
                pre=torch.maximum(t[:,:1]+past-1,start[part,None])
                h=net.gru(net.x(X[pre]))[1].detach()
            pred,_=net(X[t],h,stage[part])
            loss=nn.functional.smooth_l1_loss(pred,Y[part],beta=.025)
            (loss*(len(part)/256)).backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();u+=1;cost['updates']+=1
        cnt=[x+y for x,y in zip(cnt,sizes)]
        if u%128==0 or u==target:emit(d/'progress.json',updates=u,targets=256*u,loss=float(loss.detach()),rate=(u-base)/max(1e-4,time.monotonic()-tic))
        if u%1024==0 or u==target:
            packet=dict(abi=ABI,seed=seed,head=head,split=split,net=net.state_dict(),mean=mu,std=std,updates=u,cnt=cnt,cohort=row(bank)['cohort'])
            with atomic(p) as out:torch.save(packet|dict(rng=rng.get_state(),opt=opt.state_dict()),out)
    torch.cuda.synchronize();elapsed=time.monotonic()-tic
    b=torch.load(p,map_location='cpu',weights_only=False);b.pop('rng');b.pop('opt')
    with atomic(d/'deploy.pt') as out:torch.save(b,out)
    reloaded,pkg=reload(d/'deploy.pt')
    assert sum(cnt)==256*u and all(torch.equal(a.cpu(),pkg['net'][k]) for k,a in net.state_dict().items())
    return dict(outcome='pass',actor_sha=sha(d/'deploy.pt'),reloaded=True,head=head,seed=seed,cumulative=u,targets=256*u,
                sampled=cnt,eligible=int(good.sum()),cohort=pkg['cohort'],rate=(u-base)/max(elapsed,.0001),elapsed=elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20,clean_only=bool(j.get('clean')))
