"""One causal sequencer for both data collection and deployment. No judge input."""
import numpy as np
import torch
from torch import nn
from scripts.mm09.common import *
from collections import Counter, deque
from scripts.mm08.control import local
torch.set_num_threads(1)
SCALE=np.array([.07,.08]+[1.]*7,dtype='f')
class Phase:
    def __init__(self):
        self.stage=self.dwell=self.good=self.lost=0
    def step(self,p,est,goal,vel):
        # est = relative station xy, heading sin/cos, tcp distance, panel angle estimate.
        x,y,s,c,dist,angle=est
        gyro=abs(float(p[-3:]@p[-6:-3]))
        small=np.hypot(x,y)<.010 and abs(np.arctan2(s,c))<np.deg2rad(1)
        calm=abs(vel)<.005 and gyro<np.deg2rad(.5)
        if not np.isfinite(est).all():
            self.good=0;return self.vec()
        if self.stage in (1,2,3) and (np.hypot(x,y)>.020 or abs(np.arctan2(s,c))>np.deg2rad(2)):
            self.lost+=1
            if self.lost>=3:self.stage=self.dwell=self.good=0
        else:self.lost=0
        criterion=[small and calm,dist<.115,dist<.006,p[22]<.052 and dist<.008,
                   abs(angle-goal)<1.,p[22]>.070,dist>.16,False]
        self.good=self.good+1 if criterion[self.stage] else 0
        self.dwell+=1
        if self.good>=[50,3,3,8,35,8,8,999999][self.stage]:
            self.stage+=1;self.good=self.dwell=0
        return self.vec()
    def vec(self):
        return np.r_[np.eye(8,dtype='f')[self.stage],min(1.,self.good/50),min(1.,self.dwell/500)].astype('f')
def privileged(x,seq,goal):
    est=np.r_[x[85:89],np.linalg.norm(x[96:99]),np.rad2deg(x[94])]
    return np.r_[x,seq.step(x[:52],est,goal,x[100])].astype('f')
class Actor(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.input=nn.Sequential(nn.Linear(121,128),nn.LayerNorm(128),nn.SiLU())
        self.gru=nn.GRU(128,128,batch_first=True)
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,9*(8 if variant in ('V3','Servo') else 1)),nn.Tanh())
    def forward(self,x,h=None,stages=None):
        z=self.input(x)
        y,h=self.gru(z,h)
        a=self.head(torch.cat([z[:,-1],y[:,-1]],-1))
        if a.size(-1)>9:
            a=a.view(-1,8,9).gather(1,stages.reshape(-1,1,1).expand(-1,1,9)).squeeze(1)
        return a,h
def check(path,expected=None):
    if expected:assert sha(path)==expected
    pkg=torch.load(path,map_location='cpu',weights_only=False)
    assert pkg['abi']=='mm09-stage-1' and pkg['registration']==REG
    m=Actor(pkg['variant']);m.load_state_dict(pkg['model'])
    assert all(torch.isfinite(v).all() for v in m.parameters())
    return m.eval(),pkg
class Policy:
    def __init__(self,job):
        p=locked(job['model'],'deploy.pt')
        self.m,self.pkg=check(p,job['actor_sha']);self.hidden=None
        self.buf=deque(maxlen=16);self.last_stage=None
        self.v=self.pkg['variant'];self.head=self.pkg['head']
    def norm(self,x):
        z=((x-self.pkg['mean'])/self.pkg['std']).clip(-10,10).astype('f')
        if self.v=='V0':z[...,111:]=0
        return z
    @torch.inference_mode()
    def warm(self,x,n=0):
        if not len(x):return
        if self.v=='V2':
            self.hidden=self.m.gru(self.m.input(torch.from_numpy(self.norm(x[-n:]))[None]))[1]
        else:self.buf.extend(self.norm(x[-15:]))
    @torch.inference_mode()
    def act(self,x,mp):
        stage=int(x[111:119].argmax())
        if self.v in ('V3','Servo') and self.last_stage!=stage:self.buf.clear()
        self.last_stage=stage;z=self.norm(x)
        if self.v=='V2':inp=z[None]
        else:
            self.buf.append(z)
            while len(self.buf)<16:self.buf.appendleft(self.buf[0])
            inp=np.stack(self.buf)
        y,h=self.m(torch.from_numpy(inp)[None],self.hidden,torch.tensor([stage]))
        if self.v=='V2':self.hidden=h
        y=y[0].numpy()*SCALE
        q=(x[16:22]-mp.offset[16:22])/mp.scale[16:22]
        if self.head in ('B','Bcmd'):
            if self.head=='Bcmd' and np.any(x[52:75]):q=x[68:74]
            y[2:8]=local(q,y[2:8],mp.scale[16:22])
        if self.v=='Servo':
            cap=.02*1.4/mp.scale[16:22]
            y[2:8]=q+np.clip(y[2:8]-q,-cap,cap)
        return y.copy()
def train(j,d,charge):
    seed=j['seed'];v=j['variant'];head=j['head'];steps=j['rung'];t0=time.monotonic()
    samples=read(R/'cohorts'/(j['cohort']+'.json'))
    assert key(samples)==j['cohort'] and len(samples)>0
    xx=[];yy=[];ids=[];left=[];phase=[];valid=[];changes=[];n=0;draws_seen=set()
    for item in samples:
        k=item['job'];p=locked(k,'data.npz');row=result(k)
        assert sha(p)==item['sha'] and row['split'] in ('train','accept','stressTrain')
        assert (row['split']=='accept')==bool(j.get('accept'))
        draws_seen.add(row['draw'])
        with np.load(p) as a:
            x=a['x'];y=a['A' if head=='Bcmd' else head];ph=a['phase'];good=a['valid'].copy()
            if head=='Bcmd':
                from scripts.mm08.control import encode_local
                prior=x[:,68:74].copy()
                if not np.any(x[0,52:75]):prior[0]=(x[0,16:22]-a['offset'])/a['scale']
                y[:,2:8]=encode_local(prior,y[:,2:8],a['scale'])[0]
            if not j.get('accept') and row['split']=='accept':raise ValueError('acceptance leak')
            if v=='Servo':
                end=np.minimum(np.arange(len(y))+9,len(y)-1)
                good&=a['valid'][end]&(ph==ph[end])
                y=y.copy();y[:,2:8]=a['A'][end,2:8]
                if head in ('B','Bcmd'):
                    from scripts.mm08.control import encode_local
                    scale=a['scale'];q=(x[:,16:22]-a['offset'])/scale
                    y[:,2:8]=encode_local(prior if head=='Bcmd' else q,y[:,2:8],scale)[0]
            cut=np.zeros(len(x),'i')+n
            if v in ('Servo','V3'):
                st=x[:,111:119].argmax(1);cut=np.maximum.accumulate(np.where(np.r_[True,st[1:]!=st[:-1]],n+np.arange(len(x)),n))
            xx.append(x);yy.append(y);left.append(cut);phase.append(ph)
            changes.append(np.r_[False,np.max(abs(np.diff(y,axis=0)),axis=1)>.002])
            valid.append(good);ids.append(np.full(len(x),item['kind'],'i'));n+=len(x)
    x=np.concatenate(xx);y=np.concatenate(yy);tags=np.concatenate(ids);ph=np.concatenate(phase)
    good=np.concatenate(valid);chg=np.concatenate(changes)
    assert len(x) and good.sum()>255 and np.isfinite(x).all() and np.isfinite(y[good]).all()
    rng=torch.Generator(device='cuda').manual_seed(seed);torch.manual_seed(seed)
    net=Actor(v).cuda();opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=1e-4,fused=True)
    mean=x.mean(0,dtype=np.float64).astype('f');std=x.std(0,dtype=np.float64).clip(.005).astype('f')
    u=0;resume=d/'resume.pt';count=torch.zeros(5,device='cuda',dtype=torch.long)
    path=resume if resume.exists() else (locked(j['prev'],'resume.pt') if j.get('prev') else None)
    if path:
        a=torch.load(path,map_location='cpu',weights_only=False)
        assert a['cohort']==j['cohort'] and a['seed']==seed and a['variant']==v and a['head']==head
        net.load_state_dict(a['model']);opt.load_state_dict(a['optimizer']);u=a['updates']
        rng.set_state(a['rng']);count.copy_(a['count']);mean=a['mean'];std=a['std']
    base=u;assert u<=steps
    X=torch.as_tensor(((x-mean)/std).clip(-10,10),device='cuda')
    if v=='V0':X[:,111:]=0
    Y=torch.as_tensor(y/SCALE,device='cuda')
    stage=torch.as_tensor(x[:,111:119].argmax(1),device='cuda')
    start=torch.as_tensor(np.concatenate(left),device='cuda')
    label=torch.as_tensor(np.eye(4,dtype='int32')[tags],device='cuda')
    change=torch.as_tensor(chg,device='cuda')
    bins=[]
    for kind in sorted(set(tags)):
        for a in range(12):
            ix=np.flatnonzero(good&(ph==a)&(tags==kind))
            if len(ix):
                bins.append(ix)
                if j.get('weighted') and chg[ix].any():bins.append(ix[chg[ix]])
    index=torch.as_tensor(np.concatenate(bins),device='cuda')
    size=torch.tensor([len(b) for b in bins],device='cuda');offset=size.cumsum(0)-size
    span=64 if v=='V2' else 16
    past=torch.arange(1-span,1,device='cuda')
    weights=torch.tensor([1.3,1.3,1.,1.,1.,1.,1.,1.,1.4],device='cuda')
    tic=time.monotonic();load=tic-t0
    def save(final):
        packet=dict(abi='mm09-stage-1',registration=REG,variant=v,head=head,seed=seed,cohort=j['cohort'],updates=u,
                    mean=mean,std=std,model=net.state_dict(),window=span,weighted=j.get('weighted',False))
        with atomic(resume) as f:torch.save(packet|dict(optimizer=opt.state_dict(),rng=rng.get_state(),count=count),f)
        if final:
            with atomic(d/'deploy.pt') as f:torch.save(packet,f)
            m,copy=check(d/'deploy.pt')
            assert all(torch.equal(t.cpu(),copy['model'][k]) for k,t in net.state_dict().items())
    micro=256//(2**(j['attempt']-1))
    while u<steps:
        b=torch.randint(len(bins),(256,),generator=rng,device='cuda')
        ix=index[offset[b]+(torch.rand(256,generator=rng,device='cuda')*size[b]).long()]
        opt.zero_grad(set_to_none=True)
        for part in ix.split(micro):
            t=torch.maximum(part[:,None]+past,start[part,None])
            hidden=None
            if v=='V2':
                with torch.no_grad():
                    pre=torch.maximum(t[:,:1]+past-1,start[part,None])
                    hidden=net.gru(net.input(X[pre]))[1].detach()
            pred,_=net(X[t],hidden,stage[part])
            loss=(nn.functional.smooth_l1_loss(pred,Y[part],beta=.025,reduction='none')*weights).mean()
            (loss*(micro/256)).backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();u+=1;charge['paid']+=1
        count[:4]+=label[ix].sum(0);count[4]+=change[ix].sum()
        if u%128==0 or u==steps:
            emit(d/'progress.json',updates=u,targets=u*256,loss=loss.item(),rate=(u-base)/max(.001,time.monotonic()-tic),
                 peak_MiB=torch.cuda.max_memory_allocated()/2**20,load_s=load)
        if u%1024==0 and u<steps:save(False)
    save(True)
    stat=read(d/'progress.json')
    assert sum(count[:4]).item()==u*256
    return dict(**{k:a for k,a in stat.items() if k!='at'},actor_sha=sha(d/'deploy.pt'),reloaded=True,
                cohort=j['cohort'],variant=v,head=head,seed=seed,distinct_draws=len(draws_seen),
                sampled=dict(zip(['clean','DART','DAgger','specialist','change'],count.tolist())),
                eligible=int(good.sum()),seen=len(x),clip_fraction=np.mean(abs((x-mean)/std)>10,axis=0).tolist())
