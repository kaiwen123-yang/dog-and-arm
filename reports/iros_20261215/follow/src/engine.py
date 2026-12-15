"""D54-only experimental adapter for the pinned P6 task, keeping its original judge."""
import hashlib,json,sys,time,os
from pathlib import Path
from unittest.mock import patch
from collections import deque
from types import SimpleNamespace
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'parent'))
import pilot
from experiment import roots,domain,external
from sense import MomentumWindow,tokens
from feedback import Feedback

def job(i,profile,law,dr='both',task='push25',group='probe'):
    return dict(env=domain(roots()[i],dr),profile=profile,law=law,dr=dr,task=task,group=group)

def key(c):
    return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])

def sha(b):return hashlib.sha256(b).hexdigest()

class Adapter(Feedback):
    def __init__(self,law,cal):
        super().__init__(law)
        self.law=law
        self.cal=cal
        self.net=None
        self.new=law not in ('p6','arm','both','body')
        self.log=[]
        self.times=[]
        self.history=deque(maxlen=12)
        self.source=deque(maxlen=5)
        self.aux=[]
        self.stereo=hashlib.sha256()
        self.previous=None
        self.rng=np.random.default_rng(cal["blind_sensor_seed"])
        if self.new:
            from control import Coordinator
            self.net=Coordinator(law,ROOT)

    def advance(self,measurement,enabled,lever,rotation):
        # The policy gets only the common delayed measurement and robot signals.
        obs=self.obs
        noise=self.rng.normal(0,self.cal['sigma_N'],3)+np.array([self.cal['bias_N'],0.,0.])
        self.source.append(obs.dyn+noise)
        dyn=self.source[max(0,len(self.source)-1-self.cal["delay"])]
        x=tokens(obs.q,obs.v,obs.velocity,measurement,dyn)
        self.history.append(x)
        out=measurement
        aux=np.zeros(14)
        if not self.new:
            super().advance(measurement,enabled,lever,rotation)
        elif enabled or self.previous:
            tick=time.perf_counter_ns()
            out,self.shift,self.pose,aux=self.net.command(
                obs,measurement,dyn,np.array(self.history),lever,rotation,enabled)
            self.times.append((time.perf_counter_ns()-tick)*1e-6)
            self.force=out.copy()
            self.peak_shift=max(self.peak_shift,float(np.linalg.norm(self.shift)))
            self.peak_pose=np.maximum(self.peak_pose,np.abs(self.pose))
        self.previous=enabled or bool(np.any(self.pose) or np.any(self.shift))
        if enabled:
            y=np.r_[obs.step,x.ravel(),out,self.shift,self.pose,aux]
            assert np.isfinite(y).all()
            self.stereo.update(y.astype('<f8').tobytes())
            # Append supervisor labels only after the action. They are never policy inputs.
            self.log.append(np.r_[y,self.label])
            self.aux.append([np.linalg.norm(v-self.label) for v in (measurement,dyn,out)])

class Driver(pilot.Driver):
    def __init__(self,c):
        super().__init__(c)
        self.c=c
        self.ctrl=Adapter(c["law"],self.e)
        self.branch=None
        self.door=[]
        self.jr=np.empty((3,31))
        self.crossed=False
        self.elapsed=time.perf_counter()

    def bind(self,m):
        super().bind(m)
        if self.c['task']=='pull60': self.hand=m.site("door_single_front_handle").id
        self.sense=MomentumWindow(m)
        self.limits=m.jnt_range[m.actuator_trnid[16:22,0]].copy()
        assert self.dof==m.nv-1 and self.qid==m.nq-1
        assert np.array_equal(m.jnt_qposadr[m.actuator_trnid[16:22,0]],np.arange(23,29))

    def step(self,m,d):
        if self.k and self.k%10==0:
            # Same current qpos as the arm. Rebuild kinematics in scratch space.
            u=self.scratch
            u.qpos[:]=d.qpos
            mj.mj_kinematics(m,u)
            mj.mj_comPos(m,u)
            mj.mj_jacSite(m,u,self.jac,self.jr,self.tcp)
            self.ctrl.obs=SimpleNamespace(step=self.k,q=d.qpos[:-1].copy(),v=d.qvel[:-1].copy(),
                pos=u.site_xpos[self.tcp].copy(),velocity=self.jac[:,:-1]@d.qvel[:-1],
                base=u.xpos[self.body].copy(),j=np.vstack((self.jac[:,22:28],self.jr[:,22:28])),
                limits=self.limits,dyn=self.sense.value(),holding=self.phase=="hold",
                target=self.c['task'])
            self.ctrl.label=np.mean(self.truth,axis=0)
        if self.start is not None and self.k-self.start==self.off:
            mask=mj.mjtState.mjSTATE_INTEGRATION
            state=np.empty(mj.mj_stateSize(m,mask))
            mj.mj_getState(m,d,state,mask)
            self.branch=dict(integration=sha(state.tobytes()),control=self.ctrl.stereo.hexdigest(),
                prefix=self.stream.hexdigest(),angle=float(d.qpos[self.qid]),speed=float(d.qvel[self.dof]))
        super().step(m,d)

    def observe(self,m,d,t,q,v,target,phase,contacts):
        self.sense.integrate(m,d,v)
        super().observe(m,d,t,q,v,target,phase,contacts)
        if self.start is not None:
            k=self.k-1-self.start
            if phase in ('open','hold') or self.off<=k<self.off+250:
                self.door.append([k,q[self.qid],v[self.dof],np.linalg.norm(contacts.door_force),
                       1000*np.linalg.norm(d.site_xpos[self.tcp]-d.site_xpos[self.hand])])

    def finalize(self,row,save_trace):
        x=np.asarray(self.ctrl.log,dtype='<f4').reshape(-1,75)
        d=np.asarray(self.door,dtype='<f8').reshape(-1,5)
        assert np.isfinite(x).all() and np.isfinite(d).all()
        row.update(id=key(self.c),group=self.c['group'],domain=self.c['dr'],task=self.c['task'],
            branch=self.branch,obs_count=len(x),trace_sha=sha(x.tobytes()+d.tobytes()),
            feedback_p95_ms=float(np.percentile(self.ctrl.times,95)) if self.ctrl.times else None,
            force_mae_vector_N=np.mean(self.ctrl.aux,axis=0).tolist() if self.ctrl.aux else None,
            runtime_s=round(time.perf_counter()-self.elapsed,2))
        row['pass_strict']=bool(row['pass_p6'] and row['arm_min_rad']>=0)
        for ms in (100,300):
            win=d[(d[:,0]>=self.off)&(d[:,0]<self.off+ms//2)]
            row['window'+str(ms)]=None
            if len(win)==ms//2 and self.branch:
                row['window'+str(ms)]=dict(
                   peak_speed_deg_s=float(np.rad2deg(abs(win[:,2]).max())),
                   gain_deg=float(np.rad2deg(win[:,1].max()-self.branch['angle'])),
                   net_peak_N=float(win[:,3].max()),distance_mm=float(win[:,4].max()))
        if save_trace:
            path=ROOT/'snapshots'/(row['id']+'.npz')
            with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,x=x,door=d)
            path.with_suffix('.part').replace(path)
        return row

def run(c,save_trace=True):
    p6=pilot.configure(ROOT/'shadow')
    old=p6.settings
    def settings(_,case):
        cfg=old('mobile' if c['task']=='pull60' else 'push',case)
        if c['task']=='push15':cfg['target_angle_deg']=15.
        return cfg
    driver=Driver(c)
    with patch.object(pilot,'Driver',lambda _:driver),patch.object(pilot,'torque',external),patch.object(p6,'settings',settings):
        result=pilot.evaluate(ROOT/'shadow',c)
    return driver.finalize(result,save_trace)

