"""E0 + time-aligned features. Only offline targets/diagnostics see oracle data."""
from .runtime10 import *
from .plant10 import save_np,scene
from .learning10 import fk,rz
from scripts.mm09 import vision as v,native as n,common as c
from scripts.mm07 import sensors
from scripts.mm08.vision_online import rollout
from scripts.multimodal.obs_look import coverage
from scripts.multimodal.obs_actor import language
from scipy.spatial.transform import Rotation
import numpy as np,torch,mujoco as mj
from torch import nn
from collections import deque,defaultdict
torch.set_num_threads(1)
YAW=[0,5,10,20,30];DIST=[0,.04,.15,.30,1.5]
SCALE=np.array([.20,.045,.11,.04,.50,.24,.19,.40],dtype='f')
def exposure(j,d):
    """Re-render four real, contiguous 10 Hz poses from one training parent, varying view yaw about TCP."""
    i=j['i'];name=f'clean-{i:04}';draw=c.draws('train')[i];w=n.World(OLD9,draw)
    rng=np.random.default_rng([1917,i,j.get('round',0)]);yb=j['yaw'];db=j['dist']
    angle=np.deg2rad(rng.uniform(YAW[yb]+.1,YAW[yb+1]-.1)*(-1 if (i//64)%2 else 1))
    try:
        with np.load(c.locked(name,'motion.npz')) as m,np.load(c.locked(name,'data.npz')) as bank:
            x=bank['x'];q=m['qpos'];vel=m['qvel']
            dist=np.linalg.norm(x[:,96:99],axis=1);sel=np.flatnonzero((dist>=DIST[db])&(dist<DIST[db+1])&(bank['phase']<=3))
            if not len(sel):return dict(outcome='fail',reason='distance cell unavailable',i=i,frames=0)
            center=int(sel[len(sel)//2]);ix=np.arange(4)*5+min(max(center-5,0),len(x)-16)
            a=w.writer.sensors;frames=[];target=[];quality=[];public=[]
            for t in ix:
                p=q[t].copy();vv=vel[t].copy();a.object_state(p,vv);s=a.scratch
                tcp=s.site_xpos[w.j.tcp].copy();b=w.m.body('m1_base_link').id
                yaw=np.arctan2(s.xmat[b,3],s.xmat[b,0]);rot=rz(w.j.yaw-angle-yaw)
                p[:3]=tcp+rot@(p[:3]-tcp)
                p[3:7]=np.roll(Rotation.from_matrix(rot@s.xmat[b].reshape(3,3)).as_quat(),1);vv[:3]=rot@vv[:3]
                rgb,depth,mask=a.image(p,vv);frames.append((rgb,depth,mask))
                B=s.xmat[b].reshape(3,3);h=B.T@(s.site_xpos[w.j.handle]-s.xpos[b])
                xy=(B.T@np.r_[w.j.station-p[:2],0])[:2]
                vis=coverage(w.m,s,draw['side'],w.j.handle,depth,mask)
                target.append(np.r_[xy,np.sin(angle),np.cos(angle),h,p[w.j.hinge.qposadr.item()]])
                quality.append([dist[t],abs(np.rad2deg(angle)),vis['verified_sample_count']/5,mask.mean()])
                base=x[t,:83].copy();base[:52]=a.proprio(p,vv);public.append(base)
            rgb,z,m=map(np.stack,zip(*frames))
            save_np(d/'views.npz',rgb=rgb,depth=z,valid=m,legal=public,truth=target,quality=quality,ticks=ix)
        return dict(outcome='pass',frames=4,draw=draw['id'],i=i,task=draw['side']+str(draw['goal']),yaw=yb,dist=db,center_m=dist[center],
                    yaw_deg=float(np.rad2deg(angle)),source='synthetic_aligned_rgbd, real training motion re-rendered about TCP, no new dynamics',attachment='omitted')
    finally:w.close()
def inputs(z,public,est,vis,quality):
    return np.concatenate([vis,public,est[:,:7],quality[:,None]],1).astype('f')
@torch.no_grad()
def features(j,d):
    model,p=sensors.load_vision(c.E0,'cuda');records=[];offset=[];parents=[];cursor=0
    for i in j['indices']:
        if j['data']=='new':
            k=j['sources'][i]
            if not row(k)['frames']:continue
            with np.load(locked(k,'views.npz')) as f:a={n:f[n] for n in f.files}
            y=a['truth'];quality=a['quality'];parents.append(row(k)['draw'])
        else:
            dev=j['data']=='dev';k=f'wideval-{i:03}' if dev else f'view-{512+i:04}'
            a=rollout(k,'perception_dev' if dev else 'train')
            with np.load(OLD8/'cases'/k/'wrist.npz') as raw:
                o=raw['oracle'][::5][:len(a['truth'])]
            assert len(o)==len(a['truth']) and np.allclose(o[:,:4],a['truth'][:,:4])
            y=np.c_[a['truth'],o[:,9]];quality=np.c_[np.linalg.norm(o[:,11:14],axis=1),np.abs(np.rad2deg(np.arctan2(o[:,2],o[:,3]))),np.full(len(o),-1),a['valid'].mean((1,2))]
            parents.append(k)
        values=[];h=None;z=[]
        for lo in range(0,len(y),64):
            batch=slice(lo,lo+64)
            v0=model.features(*[torch.as_tensor(a[k][batch],device='cuda').float() if k=='depth' else torch.as_tensor(a[k][batch],device='cuda') for k in ('rgb','depth','valid')])
            out,_,h=model.sequence(v0[None],torch.as_tensor(a['legal'][batch],device='cuda')[None],h)
            values.append(out[0].cpu().numpy());z.append(v0.cpu().numpy())
        xx=inputs(None,a['legal'],np.vstack(values),np.vstack(z),a['valid'].mean((1,2)))
        records.append((xx,y,quality,np.full(len(y),cursor,'i'),np.full(len(y),i%4,'i')))
        cursor+=len(y)
        if len(parents)%20==0:emit(d/'progress.json',loaded=len(parents),frames=cursor)
    assert records
    save_np(d/'features.npz',**{k:np.concatenate(v).astype('f' if k in ('x','y','quality') else 'i') for k,v in zip(('x','y','quality','first','task'),zip(*records))})
    write(d/'parents.json',parents)
    return dict(outcome='pass',trajectories=len(parents),frames=cursor,data=j['data'],E0=sha(c.E0))
class Refiner(nn.Module):
    def __init__(self,method):
        super().__init__();self.method=method
        self.gru=nn.GRU(155,96,batch_first=True)
        self.out=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,8))
        self.register_buffer('scale',torch.from_numpy(SCALE))
    def forward(self,x):
        y=self.out(self.gru(x)[0][:,-1])*self.scale
        if self.method=='geometric':y[:,:7]=y[:,:7]+x[:,-1,147:154]
        return y
def load_model(path,device='cpu'):
    b=torch.load(path,map_location='cpu',weights_only=False)
    assert b['abi']=='rgbd-4frames-v1' and b['e0']==sha(c.E0)
    net=Refiner(b['method']);net.load_state_dict(b['model'])
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.to(device).eval(),b
def learn(j,d,cost):
    if j['kind']=='features':return features(j,d)
    if j['kind']=='residual_fit':return residual(j,d,cost)
    if j['kind']=='visual_test':
        model,info=load_model(locked(j['model'],'deploy.pt'),'cuda')
        error=[];groups=defaultdict(list)
        for k in j['sources']:
            with np.load(locked(k,'features.npz')) as a:
                x,y,first,qual,tags=[a[v] for v in ('x','y','first','quality','task')]
                ix=np.maximum(first[:,None],np.arange(len(y))[:,None]+np.arange(-3,1))
                with torch.no_grad():pred=np.concatenate([model(torch.from_numpy(x[t]).cuda()).cpu().numpy() for t in np.array_split(ix,max(1,len(ix)//512))])
                err=np.c_[np.linalg.norm(pred[:,:2]-y[:,:2],axis=1)*1000,np.linalg.norm(pred[:,4:7]-y[:,4:7],axis=1)*1000,
                         abs(np.rad2deg(np.angle((pred[:,3]+1j*pred[:,2])/(y[:,3]+1j*y[:,2])))),abs(np.rad2deg(pred[:,7]-y[:,7]))]
                error.extend(err)
                for t,(ds,yaw,occ,valid),e in zip(tags,qual,err):groups[(int(t),int(np.searchsorted(DIST,ds)),int(np.searchsorted(YAW,yaw)),int(np.floor(occ*3)),int(valid*4))].append(e)
        write(d/'slices.json',{str(k):dict(n=len(v),mean=np.mean(v,0),p95=np.quantile(v,.95,axis=0)) for k,v in groups.items()})
        return dict(outcome='pass' if np.mean(error,0)[0]<10 else 'plateau',n=len(error),trajectories=sum(row(k)['trajectories'] for k in j['sources']),mean=np.mean(error,0),p95=np.quantile(error,.95,axis=0),abi=info['abi'])
    seed=j['seed'];torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Refiner(j['method']).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0005,fused=True)
    steps=j['updates'];prev=j.get('prev');u=0;resume=d/'resume.pt'
    if resume.exists() or prev:
        b=torch.load(resume if resume.exists() else locked(prev,'resume.pt'),map_location='cpu',weights_only=False)
        assert b['seed']==seed and b['method']==j['method']
        net.load_state_dict(b['model']);opt.load_state_dict(b['opt']);rng.bit_generator.state=b['rng'];u=b['updates']
    # Bound training memory by a single old shard plus a new-view shard.
    def unpack(k):
        with np.load(locked(k,'features.npz')) as a:return tuple(torch.from_numpy(a[f]).cuda() for f in ('x','y','first'))
    new=unpack(j['new']);old=None;old_id=None
    while u<steps:
        k=j['sources'][(u//128)%len(j['sources'])]
        if k!=old_id:old=unpack(k);old_id=k
        xx=[];yy=[]
        for (x,y,first),num in [(old,192),(new,64)]:
            idx=torch.as_tensor(rng.integers(0,len(x),num),device='cuda')
            take=torch.maximum(first[idx,None],idx[:,None]+torch.arange(-3,1,device='cuda'))
            xx.append(x[take]);yy.append(y[idx])
        opt.zero_grad(set_to_none=True)
        for xb,yb in zip(torch.cat(xx).chunk(2**(j['attempt']-1)),torch.cat(yy).chunk(2**(j['attempt']-1))):
            loss=(((net(xb)-yb)/net.scale)**2).mean()
            (loss*len(xb)/256).backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();cost['updates']+=1;u+=1
        if u%128==0:emit(d/'progress.json',updates=u,loss=loss.item())
        if u%1024==0 or u==steps:
            b=dict(abi='rgbd-4frames-v1',e0=sha(c.E0),seed=seed,method=j['method'],updates=u,model=net.state_dict())
            with atomic(resume) as f:torch.save(b|dict(opt=opt.state_dict(),rng=rng.bit_generator.state),f)
    with atomic(d/'deploy.pt') as f:torch.save(b,f)
    load_model(d/'deploy.pt')
    return dict(outcome='pass',reloaded=True,cumulative=u,actor_sha=sha(d/'deploy.pt'),method=j['method'],seed=seed,targets=u*256)
def residual(j,d,cost):
    # Fit a bounded action residual to real state-dependent P6 labels in training only.
    xs=[];ys=[]
    for i in range(64):
        with np.load(c.locked(f'clean-{i:04}','data.npz')) as a:
            sel=(a['phase']>=2)&(a['phase']<=6)&a['valid'];x=a['x'][sel]
            xs.append(np.c_[x[:,16:23],x[:,68:75],x[:,91:94]])
            ys.append(np.clip(a['A'][sel,2:]-x[:,68:75],-.008,.008))
    x=np.vstack(xs);y=np.vstack(ys);w=np.linalg.solve(x.T@x+.1*np.eye(x.shape[1]),x.T@y)
    save_np(d/'residual.npz',w=w);assert np.isfinite(np.load(d/'residual.npz')['w']).all()
    return dict(outcome='pass',labels=len(y),method='regularized local action increment')
class Feedback:
    def __init__(self,w,j):
        self.w=w;self.j=j;self.group=j.get('group','servo')
        self.obs=v.Observer(w,dict(mode='engine',fusion='filter'))
        self.history=deque(maxlen=4);self.frame=None;self.ok=False;self.stamp=None
        self.net=load_model(locked(j['estimator'],'deploy.pt'))[0] if j.get('estimator') else None
        self.route=bridge.Gate();self.log=[];self.revoked=0;self.remeasures=0;self.arm_before=0;self.near=0
        self.uncertainty=0.;self.tag=language(w.job['side'],w.job['goal'])
        self.wrist=fk(w.job['side']);self.ref=self.obs.ref;self.phases=np.load(sensors.OLD/f"B/full/{np.argmax(self.tag):04}/episode/judge_phase.npy")
        self.res=np.load(locked(j['residual'],'residual.npz'))['w'] if j.get('residual') else None
    @torch.no_grad()
    def estimate(self,o):
        public=v.clean_input(o);a=self.obs;new=o['image'] is not None and o['image_t']!=self.stamp
        raw=a.nav.estimate(public);p=o['p'];age=o['time']-o['image_t'];self.fresh=new
        if self.frame is not None:
            angle=-.02*float(p[-3:]@-p[-6:-3]);delta=.02*v.velocity(p,a.nav.coefs);bb=rz(angle)[:2,:2]
            for ix in [0,4]:
                self.frame[ix]-=delta
                self.frame[ix:ix+2]=bb@self.frame[ix:ix+2]
            yaw=np.arctan2(self.frame[2],self.frame[3])+angle;self.frame[2:4]=[np.sin(yaw),np.cos(yaw)]
        if new:
            rgb,z,mask=o['image'];self.stamp=o['image_t'];depth=float(mask.mean())
            curr=np.r_[raw[:7],0.].astype('f')
            if self.net:
                frame=a.nav.model.features(*[torch.as_tensor(np.ascontiguousarray(k))[None] for k in (rgb,z,mask)])[0].numpy()
                feat=np.r_[frame,p,o['prev'],o['executor'],self.tag,raw[:7],depth].astype('f')
                self.history.append(feat)
                while len(self.history)<4:self.history.appendleft(feat)
                curr=self.net(torch.from_numpy(np.stack(self.history))[None])[0].numpy()
            elif self.frame is not None:
                # Geometric door yaw from displacement in the odometry-compensated station frame.
                if not hasattr(self,'anchor') and np.linalg.norm(curr[:2])<.04:self.anchor=rz(-np.arctan2(curr[2],curr[3]))[:2,:2]@(curr[4:6]-curr[:2])
                if hasattr(self,'anchor'):
                    rel=rz(-np.arctan2(curr[2],curr[3]))[:2,:2]@(curr[4:6]-curr[:2])-self.anchor
                    curr[7]=np.clip(np.linalg.norm(rel)/.83,0,.7)
            self.uncertainty=0. if self.frame is None else float(np.linalg.norm(curr[4:7]-self.frame[4:7]))
            self.ok=bool(depth>.02 and np.isfinite(curr).all() and np.linalg.norm(curr[2:4])>.45 and self.uncertainty<.25)
            self.frame=curr if self.frame is None else (.55*curr+.45*self.frame if self.ok else self.frame)
        ok=bool(self.ok and 0<=age<.15 and self.frame is not None)
        if not ok:self.remeasures+=1
        return (self.frame.copy() if self.frame is not None else np.zeros(8,'f')),ok
    def reconstruct(self,s,actor):
        a=s['arrays'];n=s['world']['tick'];prev=np.zeros(23,'f')
        for i in range(n):
            t=a['t'][i];stamp=a['image_t'][a['image_index'][i]]
            image=self.w.writer.sensors.image(a['qpos'][i],a['qvel'][i]) if abs(stamp-t)<1e-8 else None
            o=dict(p=a['proprio'][i],prev=prev,executor=a['executor'][i],time=t,image_t=stamp,image=image)
            e,ok=self.estimate(o);actor.act(o,e,ok);prev=a['action_clipped'][i]
        o=self.w.obs
        if abs(o['time']-o['image_t'])<1e-8:o['image']=self.w.writer.sensors.image(self.w.d.qpos,self.w.d.qvel)
    def control(self,o):
        a=self.obs
        if self.group=='template' and not self.j.get('oracle'):
            e,ok=a.measure(o);cmd=a.action(o,e,ok);return cmd,e,ok
        e,ok=self.estimate(o)
        if self.j.get('oracle'):e=np.r_[o['oracle'][:4],o['oracle'][6:10]];ok=True
        p=o['p'];prev=o['prev'];speed=v.velocity(p,a.nav.coefs);yaw=np.arctan2(e[2],e[3])
        if self.group=='template':return a.control(v.clean_input(o),e,ok),e,ok
        ph=self.phases[min(a.cursor,len(self.phases)-1)]
        if a.armed and ph<=3 and (not ok or np.linalg.norm(e[:2])>(.009 if self.j.get('tighter') else .014) or abs(yaw)>np.deg2rad(1.5)):
            self.revoked+=1;self.route=bridge.Gate();a.armed=False;a.cursor=max(0,a.switch-60)
        self.route.read(self.fresh,ok)
        if not ok:return np.r_[0.,0.,prev[16:]],e,False
        self.route.step(p,e,a.goal,speed)
        if not a.armed and self.route.stage:
            a.armed=True;a.cursor=a.switch
        if not a.armed:
            a.cursor=min(a.cursor+1,a.switch-1)
            drive=a.nav.drive;drive.wheel_commands(None,e[:2],yaw,'approach',state=dict(xy=np.zeros(2),yaw=0.,yaw_rate=float(p[-3:]@-p[-6:-3])),emit=False)
            cmd=self.ref[a.cursor].copy();cmd[:2]=[drive.last_speed,drive.effective_yaw_request]
            if o['time']<2.:cmd[:2]=0.
            return cmd,e,ok
        cmd=self.ref[a.cursor].copy();ph=self.phases[a.cursor];mp=self.w.writer.mapping
        off=mp.offset[16:22];sc=mp.scale[16:22]
        tcp,t=self.wrist.pose(p[16:22]);err=e[4:7]-tcp;dist=np.linalg.norm(err)
        self.near=self.near+1 if dist<.005 else 0
        advance=True
        if self.group!='strict':
            if 2<=ph<=7:
                next_ph=self.phases[min(a.cursor+1,len(self.phases)-1)]
                if (ph==2 and next_ph==3 or ph==3) and self.near<3:
                    cmd[8]=prev[22];advance=False
                if dist<.16 or ph>=3:
                    a0=self.w.teacher.arm
                    target=rz(yaw+np.deg2rad(self.w.cfg['tool_yaw_start_deg'])-self.w.cfg['base_yaw_rad']+self.w.cfg['tool_yaw_door_ratio']*e[7])@a0.tool
                    if ph==7:err=err-target[:,2]*.10
                    step=np.clip(err,-.003,.003);ik=self.wrist.ik;B=self.wrist.B
                    q0,pe,ae=ik.solve(self.wrist.origin+B@(tcp+step),B@target,p[16:22],iterations=10)
                    if pe<=.002 and ae<.03:cmd[2:8]=np.clip(cmd[2:8]+.65*np.clip((q0-off)/sc-cmd[2:8],-.012,.012),-1,1)
                if self.res is not None:cmd[2:]+=.3*np.clip(np.r_[p[16:23],prev[16:23],e[4:7]]@self.res,-.008,.008)
            if ph>=10:
                park=e[:2]-self.w.cfg['travel_m']*np.array([np.cos(yaw),np.sin(yaw)])
                cmd[:2]=np.clip([.9*park[0],yaw+.5*park[1]],[-.07,-.08],[.07,.08])
        if advance:a.cursor=min(a.cursor+1,len(self.ref)-1)
        return cmd,e,ok
    def close(self):self.obs.close()
def run(j,d,cost):
    if j['kind']=='capture':return exposure(j,d)
    draw=scene(j);w=n.World(OLD9,draw);n.enable(w,.003);nav=Feedback(w,j)
    try:
        o=w.observe();log=[];early=False;last=False;waves=[];actual=w.j.observe
        def meter(*a,**kw):
            v=actual(*a,**kw);z=w.j.last;waves.append([z['net_door_n'],z['tcp_handle_m'],z['station_error_m'],z['hinge_deg']]);return v
        w.j.observe=meter
        while not o['done']:
            assert cost['paid']<j['bound']
            cmd,e,ok=nav.control(o);armed=nav.obs.armed
            early|=bool(armed and not last and w.j.i<2);last=armed
            log.append(np.r_[w.tick,w.j.i,armed,ok,o['time']-o['image_t'],nav.uncertainty,e[:7],o['oracle'][:4],o['oracle'][6:9],cmd])
            o=n.record_step(w,o,np.clip(cmd,-n.SCALE,n.SCALE),'student',cost)
            if cost['paid']%128==0:emit(d/'progress.json',paid=cost['paid'],steps=cost['steps'],phase=w.j.i)
        a=w.writer.arrays
        save_np(d/'motion.npz',qpos=a['qpos'],qvel=a['qvel'],trace=log,wave=waves)
        arr=np.asarray(log);near=np.linalg.norm(arr[:,13:15],axis=1)<.05
        return dict(outcome='pass' if w.j.passed else 'fail',events=w.j.i,full_from_start=w.j.passed,draw=draw['id'],task=draw['side']+str(draw['goal']),
            i=j['i'],failure=(w.j.failure or {}).get('reason'),inherited=0,new_grip=w.j.i>=4,group=j['group'],revoked=nav.revoked,
            oracle=j.get('oracle',False),early=early,remeasures=nav.remeasures,armed=nav.obs.armed,near_steps=int(near.sum()),
            station_bias_m=np.mean(arr[near,6:8]-arr[near,13:15],0) if near.any() else None,
            estimator=row(j['estimator'])['actor_sha'] if j.get('estimator') else sha(c.E0),sensor='synthetic_aligned_rgbd',attachment='omitted')
    finally:nav.close();w.close()
