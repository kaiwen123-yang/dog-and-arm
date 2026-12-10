"""Simulated cameras and odometry. The observer is independent of selection and scoring."""
import numpy as np,torch
from scripts.mm09.common import *
from scripts.mm09.student import Phase
from scripts.mm07 import sensors
from scripts.multimodal.obs_actor import legal,language
from scripts.mm08.vision_online import rollout,forward
from scripts.mm07.sensors import load_vision
sensors.ROOT=R

def velocity(p,coefs):return float(p[35:39]@coefs)
def signal(p,est,prev,goal,coef):
    # Encoder width and velocity are proxies. No force or door state fallback.
    speed=velocity(p,coef)
    rel=np.linalg.norm(est[4:7]-prev) if prev is not None else np.nan
    return np.r_[est[:4],rel,0.],speed
def clean_input(o):
    return {k:o[k] for k in ('p','prev','executor','time','image','image_t')}
class Observer:
    def __init__(self,w,j):
        self.j=j;self.w=w;self.log=[];self.last=None;self.ticks=0;self.reject=0
        self.route=Phase();self.reference=Phase();self.armed=False;self.turning=False
        self.prev=None;self.stamp=None;self.filtered=None;self.compute=0;self.cursor=0
        path=j.get('vision',str(E0))
        assert sha(path)==j.get('vision_sha',read(R/'lock.json')['e0'])
        self.nav=sensors.Navigation(w,dict(controller='visual',vision=path))
        self.goal=w.job['goal'];self.tag=language(w.job['side'],self.goal)
        self.other=None
        if j.get('fusion') in ('front','lidar'):
            variant='E2' if j['fusion']=='front' else 'E3'
            p=read(M7/f'L3/{variant}/rung-{131072 if variant=="E3" else 262144}.json')
            assert sha(p['path'])==p['sha256']
            self.other=sensors.Navigation(w,dict(controller='visual',vision=p['path']))
        if j['mode'] in ('vision','engine','capture'):
            # Original four offline task templates. No simulated reference progress at inference.
            ep=sensors.OLD/f"B/full/{int(np.argmax(self.tag)):04}/episode"
            self.ref=np.load(ep/'high9_applied.npy')
            self.switch=int(np.flatnonzero(np.load(ep/'judge_phase.npy')>=2)[0])
            self.plan=np.load(ep/'proprio.npy') if (ep/'proprio.npy').exists() else None
        self.previous=None;self.station_handle=None
    def measure(self,o):
        t=time.monotonic()
        public=clean_input(o)
        est=self.nav.estimate(public)
        if self.other:
            extra=self.other.estimate(public)
            frac=.75 if np.linalg.norm(est[:2])>.08 else .25
            est[:4]=(1-frac)*est[:4]+frac*extra[:4]
            if self.j['fusion']=='lidar' and self.other.ranges:
                r=self.other.ranges[-1];theta=np.linspace(-75,75,32)*np.pi/180
                use=(r<4.99)&(abs(theta)<.55)
                if use.sum()>=6:
                    xy=np.stack([r*np.cos(theta),r*np.sin(theta)],-1)[use]
                    axis=np.linalg.svd(xy-xy.mean(0),full_matrices=False)[2][-1]
                    if axis[0]<0:axis=-axis
                    angle=np.arctan2(axis[1],axis[0]);resid=np.std(xy@axis)
                    if resid<.012 and abs(angle)<.5:est[2:4]=.7*est[2:4]+.3*np.array([np.sin(angle),np.cos(angle)])
        if self.j.get('fusion') in ('filter','front','lidar','recover'):
            if self.filtered is None:self.filtered=est.copy()
            else:
                p=o['p'];gyro=float(p[-3:]@-p[-6:-3]);a=.02*gyro
                self.filtered[0]-=.02*velocity(p,self.nav.coefs)
                self.filtered[:2]=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@self.filtered[:2]
                yaw=np.arctan2(self.filtered[2],self.filtered[3])-a
                self.filtered[2:4]=[np.sin(yaw),np.cos(yaw)]
                if o['image'] is not None:self.filtered=.55*est+.45*self.filtered
            est=self.filtered.copy()
        ok=bool(np.isfinite(est).all() and np.linalg.norm(est[2:4])>.45 and o['time']-o['image_t']<.15)
        self.compute+=time.monotonic()-t
        if not ok:self.reject+=1
        self.last=est.copy();self.ticks+=1
        return est,ok
    def input(self,o,seq):
        a=clean_input(o);est=self.last
        base=legal(a['p'],a['prev'],a['executor'],self.tag,np.array(a['time']-a['image_t']),np.array(.02))
        sig,v=signal(a['p'],est,self.previous,self.goal,self.nav.coefs)
        self.previous=est[4:7].copy()
        return np.r_[base,est[:10],self.nav.hidden[0,0,:15].numpy(),0.,seq.step(a['p'],sig,self.goal,v)].astype('f')
    def action(self,o,est,visible):
        replace=self.j.get('replace','none')
        e=est.copy()
        if replace in ('xy','both'):e[:2]=o['oracle'][:2]
        if replace in ('yaw','both'):e[2:4]=o['oracle'][2:4]
        if replace=='handle':e[4:7]=o['oracle'][6:9]
        public=clean_input(o)
        return self.control(public,e,visible)
    def control(self,a,e,visible):
        p=a['p'];speed=velocity(p,self.nav.coefs)
        if not visible:
            self.log.append([self.ticks,0.,0.,self.cursor,0])
            return np.r_[0.,0.,a['prev'][16:]]
        yaw=float(np.arctan2(e[2],e[3]));gyro=float(p[-3:]@-p[-6:-3])
        self.route.step(p,np.r_[e[:4],1.,0.],self.goal,speed)
        if not self.armed and self.route.stage>0:
            self.armed=True;self.cursor=self.switch;self.station_handle=e[4:7].copy()
        if not self.armed:self.cursor=min(self.cursor+1,self.switch-1)
        else:
            # Template progression can be vetoed by a measured tracking error.
            lag=self.plan is not None and self.cursor<len(self.plan) and np.max(abs(self.plan[self.cursor,16:22]-p[16:22]))>.15
            if not lag:self.cursor=min(len(self.ref)-1,self.cursor+1)
        cmd=self.ref[self.cursor].copy()
        if not self.armed:
            state=dict(xy=np.zeros(2),yaw=0.,yaw_rate=gyro)
            drive=self.nav.drive
            drive.wheel_commands(None,e[:2],yaw,'approach',state=state,emit=False)
            cmd[:2]=[drive.last_speed,drive.effective_yaw_request]
            if self.j.get('fusion')=='recover':
                self.turning=abs(yaw)>np.deg2rad(3 if self.turning else 8)
                if self.turning:cmd[:2]=[0.,np.clip(yaw,-.08,.08)]
            if self.ticks<101:cmd[:2]=0.
        self.log.append([self.ticks,*cmd[:2],self.cursor,int(self.armed)])
        return cmd
    def summary(self):
        return dict(assumed_sensors=sensors.SENSOR_ABI,replace=self.j.get('replace','none'),fusion=self.j.get('fusion','wrist'),
            refused=self.reject,mean_inference_ms=self.compute*1000/max(1,self.ticks),armed=self.armed,weights=self.nav.sha,
            extra=self.other.sha if self.other else None,scope='onboard estimates and fixed template, analytic low' if self.j['mode']=='engine' else 'diagnostic')
    def close(self):
        for n in (self.nav,self.other):
            if n and n.extra:n.extra.renderer.close()

def fit(j,d,cost):
    torch.set_num_threads(1);torch.manual_seed(1901)
    prev=j.get('prev');parent=locked(prev,'deploy.pt') if prev else E0
    net,pkg=load_vision(parent,'cuda');net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=7e-5,weight_decay=1e-4,fused=True)
    if prev:opt.load_state_dict(torch.load(locked(prev,'resume.pt'),map_location='cpu',weights_only=False)['optimizer'])
    k=j['block'];paths=np.random.default_rng(1901).permutation(5000)[k*250:(k+1)*250]+512
    seed=1901+k;gen=torch.Generator(device='cuda').manual_seed(seed)
    begin=time.monotonic();arrays={};ids=[];N=0;starts=[];ends=[];hashes=[]
    for i in paths:
        name=f'view-{i:04}';a=rollout(name,'train')
        n=len(a['legal']);ids.append(name);hashes.append(sha(OLD/'audit/views'/(name+'.json')))
        starts.append(N);N+=n;ends.append(N)
        for key0,v in a.items():arrays.setdefault(key0,[]).append(torch.as_tensor(v,device='cuda'))
        if len(ids)%25==0:emit(d/'progress.json',loaded=len(ids),frames=N)
    for k0,vs in arrays.items():arrays[k0]=torch.cat(vs)
    signature=key(hashes);first=torch.tensor(starts,device='cuda');end=torch.tensor(ends,device='cuda')
    toe=torch.arange(8,device='cuda')
    batch=16//2**(j['attempt']-1);tic=time.monotonic();steps=j['bound']
    for u in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(16//batch):
            case=torch.randint(len(paths),(batch,),device='cuda',generator=gen)
            pos=first[case]+(torch.rand(batch,device='cuda',generator=gen)*(end[case]-first[case])).long()
            ix=pos[:,None]+toe
            mask=ix<end[case,None];idx=torch.minimum(ix,end[case,None]-1).flatten()
            y,_,_=forward(net,arrays,idx,torch.zeros(1,batch,96,device='cuda'))
            err=((y[:,:,:7]-arrays['truth'][idx].view(batch,8,7))/net.scale[:7]).square()
            loss=(err.mean(2)*mask).sum()/mask.sum();(loss*batch/16).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();cost['paid']+=1
        if u%128==0 or u==steps:
            emit(d/'progress.json',updates=u,rate=u/(time.monotonic()-tic),loss=loss.item(),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    pkg.update(model=net.state_dict(),updates=(k+1)*steps,signature=signature,parent=sha(parent),block=k)
    with atomic(d/'deploy.pt') as f:torch.save(pkg,f)
    with atomic(d/'resume.pt') as f:torch.save(dict(optimizer=opt.state_dict(),rng=gen.get_state()),f)
    load_vision(d/'deploy.pt')
    return dict(actor_sha=sha(d/'deploy.pt'),block=k,updates=(k+1)*steps,rate=steps/(time.monotonic()-tic),
            load_s=tic-begin,data=signature,frames=N,paths=ids,reloaded=True,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
