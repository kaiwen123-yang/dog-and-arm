"""Receding-horizon finite-action redundancy resolution for rolling, stance and arm.
No label/force truth access in the selector. P6 retains known geometry and phase.
"""
import math,itertools,time
from pathlib import Path
import numpy as np
from contact import Contact
from reseat import ramp
from engine import ROOT,sha
# SI linear and angular velocities (longitudinal, yaw, heave, pitch).
SCALE=np.array([.009,.004,.0015,.0020])
U=np.array(list(itertools.product([-1.,-.5,0.,.5,1.],[-1.,0.,1.],[-1.,0.,1.],[-1.,0.,1.])))
ZERO=int(np.flatnonzero((U==0).all(1))[0])
STOP=np.array([.035,.017,.005,.006])
BOUND=np.array([.082,.017,.004,.005])
Z=np.array([0.,0.,1.])
def positive(x):return np.maximum(0.,x)

def choose(q,j,limits,arm,axis,tangent,tool_axis,travel,velocity,remaining,mode,load,stall,brake,drift,pull):
    # J is world Jacobian of actual tool. Each column maps one feasible body twist to that tool.
    yaw_axis=Z
    pitch_axis=np.cross(Z,axis)
    W=np.stack([np.zeros(3),yaw_axis,np.zeros(3),pitch_axis],1)
    B=np.vstack([np.stack([axis,np.cross(yaw_axis,arm),Z,np.cross(pitch_axis,arm)],1),W])
    # Damped inverse. Penalize translation error and use a physical length scale on rotation.
    scale=np.array([1.,1.,1.,.135,.135,.135])
    A=scale[:,None]*j
    inv=np.linalg.solve(A.T@A+(.004**2)*np.eye(6),A.T)*scale
    # Hinge radius approximation from the measured wrist position.
    rate=.030
    desired=np.r_[.7302*rate*tangent,0.,0.,(-1./6 if pull else .5)*rate]
    v=U*SCALE
    if mode=='geometry':load=stall=brake=drift=0.
    if mode=='unloaded':load=brake=0.
    if mode=='wheels':v[:,1:]=0.
    if mode=='stance':v[:,:2]=0.
    # A short window predicts constrained tracking. Longer horizon anticipates joint limits.
    short=.42
    H=max(.15,min(2.4,remaining/max(.01,rate)))
    h=np.minimum(1.,np.maximum(0.,remaining/.060))
    fade=float(h*h*(3-2*h))
    v*=fade
    displacement=np.clip(travel+H*v,-BOUND,BOUND)-travel
    # Constrain the starting velocity in each channel, include motion already in flight.
    delta=np.clip(v-velocity,-STOP*short,STOP*short)
    short_v=velocity+.7*delta
    vbar=.80*displacement/H+.20*short_v
    task=desired*min(1.,remaining/(rate*H))
    dq=(task-vbar@B.T)@inv.T
    pred=q+H*dq
    eps=task-vbar@B.T-dq@j.T
    room=np.minimum(pred-limits[:,0],limits[:,1]-pred)
    reserve=np.minimum(limits[:,1]-q,q-limits[:,0])
    # Correcting the grip in either direction must be feasible in the new arm configuration.
    corr=inv[:,:3]@np.stack((tangent,tool_axis),axis=1)
    buffer=np.maximum(np.abs(corr[:,0])*.004,np.abs(corr[:,1])*.003)
    hit=positive(buffer+.035-room)
    soft=positive(.24+buffer-room)
    urgency=float(np.clip(.68*load+.54*stall,0.,1.))
    cost=1950.*(hit**2).sum(1)+14.*(soft**2).sum(1)
    weighted=(dq/(.25+np.clip(reserve,.01,.8)))**2
    cost+=.8*weighted.sum(1)+1.5e4*((eps*scale)**2).sum(1)
    # Slow actuators must be able to brake on unload. Preserve projected grip depth.
    endpoint=short_v@B[:3].T
    tan_v=endpoint@tangent; depth_v=endpoint@tool_axis
    target=.004*urgency*(1.-brake)*(1.-.68*drift)
    cost+=.10*((tan_v-target)/.009)**2
    cost+=.16*drift*(positive(-depth_v)/.006)**2
    cost+=brake*.24*np.sum((short_v/SCALE)**2,1)
    cost+=.005*((v/SCALE)**2).sum(1)+.0035*(((v-velocity)/SCALE)**2).sum(1)
    cost+=.023*((np.clip(travel+v*H,-BOUND,BOUND)/BOUND)**2).sum(1)
    cost+=2.*np.sum((positive(np.abs(travel+v*short)-BOUND)/BOUND)**2,1)
    # Keep the simpler motion if the extra authority buys almost nothing.
    ix=int(np.argmin(cost))
    if cost[ZERO]-cost[ix]<.0015:ix=ZERO
    assert np.isfinite(cost).all()
    return v[ix].copy(),[ix,float(cost[ZERO]),float(cost[ix]),float(room[ZERO].min()),float(room[ix].min()),
        float(tan_v[ix]),float(depth_v[ix]),float(tangent@tool_axis),float(axis@tangent)]
class Allocation(Contact):
    def __init__(self,c):
        super().__init__(c)
        self.alloc=c['body']
        self.optim=self.alloc not in ('park','fixed')
        assert self.alloc in ('park','fixed','whole','geometry','unloaded','wheels','stance')
        assert not c['path'] and c['wheels']==(self.alloc not in ('park','stance')) and c['posture']==(self.alloc not in ('park','wheels'))
        self.u=np.zeros(4);self.v_cmd=np.zeros(4);self.x_cmd=np.zeros(4)
        self.logB=[];self.timing=[];self.axes=None;self.sched=None;self.yawg=np.zeros(12)
        self.next_tick=0;self.dir=None;self.previous=None;self.buffer=0.
        self.max_act=np.zeros(4);self.actual0=None;self.open_last=None
        self.target_angle=math.radians({'pull60':60.,'push15':15.,'push25':25.}[c['task']])
    def goal(self,phase,xy,yaw,theta,goal):
        dst=super().goal(phase,xy,yaw,theta,goal)
        if phase=='open' and self.dir is None:self.dir=np.array([math.cos(yaw),math.sin(yaw)])
        if not self.optim or self.dir is None or phase not in ('open','hold','release','retreat_arm','post_release_hold','stow'):
            return dst
        # Smooth bounded velocity references. No reset at the first hold or release sample.
        if phase!='open':
            self.u[:]=0.
            self.u[1:]=np.clip(-1.7*self.x_cmd[1:],-SCALE[1:],SCALE[1:])
        self.v_cmd+=np.clip(self.u-self.v_cmd,-.002*STOP,.002*STOP)
        xnew=np.clip(self.x_cmd+.002*self.v_cmd,-BOUND,BOUND)
        self.v_cmd[:]=(xnew-self.x_cmd)/.002
        self.x_cmd[:]=xnew
        self.max_act=np.maximum(self.max_act,abs(xnew))
        self.refpoint=xnew[0];self.vff=self.v_cmd[0]
        self.bump=float(np.linalg.norm(self.x_cmd[2:]/BOUND[2:]))
        return xy+xnew[0]*self.dir if self.rolling else xy
    def wheels(self,drive,d,state,target,yaw):
        if not self.optim:return super().wheels(drive,d,state,target,yaw)
        from p6_base import wheel_rates,wheel_geometry,signed_angle
        angle=yaw+self.x_cmd[1]
        axis=np.array([math.cos(angle),math.sin(angle)])
        self.yawg=drive.leg_yaw_gain
        yv=float(np.clip(self.v_cmd[1]+1.8*signed_angle(angle-state['yaw'])-.25*state['yaw_rate'],-.03,.03))
        speed=float(np.clip(self.v_cmd[0]+2.*(axis@(target-state['xy'])),-.012,.012))
        self.last_v+=float(np.clip(speed-self.last_v,-.00008,.00008))
        sign,y=wheel_geometry(d,drive.body,drive.wheel_joints)
        return wheel_rates(sign,y,drive.radius,self.last_v,yv)
    def legs_extra(self):
        if not self.optim:return super().legs_extra()
        return self.gain@np.array([self.x_cmd[2],self.x_cmd[3],0.])+self.yawg*self.x_cmd[1]
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open':return
        k=self.k-1
        if self.actual0 is None:self.actual0=q.copy()
        if k%10 or k<self.next_tick:return
        self.next_tick=k+50
        ob=self.ctrl.obs
        assert int(ob.step)==k
        b=d.xmat[self.body].reshape(3,3)
        axis=b[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
        tcp=d.site_xpos[self.tcp];lever=tcp-d.xpos[self.body]
        r=tcp[:2]-[1.5,-.425];tan=np.array([-r[1],r[0],0.])/np.linalg.norm(r)
        tool_z=d.site_xmat[self.tcp].reshape(3,3)[:,2]
        # Accumulated arc progress from FK only, controller never reads true disturbance.
        if self.previous is not None:self.buffer+=float((tcp-self.previous)@tan)/.7302
        self.previous=tcp.copy()
        load=float(self.load_gate);brake=float(self.brake_gate);stall=float(self.stall_gate)
        drift=float(np.clip((self.z_forecast-1.7)/2.2,0.,1.))
        feat=[-1.,0.,0.,0.,0.,0.,0.,float(tan@tool_z),float(axis@tan)]
        if self.optim:
            toc=time.perf_counter_ns()
            self.u[:],feat=choose(q[23:29],ob.j,self.limits,lever,axis,tan,tool_z,
                self.x_cmd,self.v_cmd,max(0.,self.target_angle-self.buffer),self.alloc,
                load,stall,brake,drift,self.c['task']=='pull60')
            self.timing.append((time.perf_counter_ns()-toc)*1e-6)
        dx=(q[:2]-self.actual0[:2])@self.dir
        self.open_last=float(dx)
        self.logB.append([k-self.start,self.buffer,load,brake,stall,drift,*feat,*self.u,*self.v_cmd,*self.x_cmd,
            float(dx),float(q[2]-self.actual0[2]),float(self.refpoint),float(np.max(abs(d.ctrl[[3,7,11,15]])))])
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        log=np.asarray(self.logB,dtype='<f4').reshape(-1,31)
        assert np.isfinite(log).all()
        dest=ROOT/'decisions'/(r['id']+'.npz')
        with dest.with_suffix('.part').open('wb')as stream:np.savez_compressed(stream,sample=log)
        dest.with_suffix('.part').replace(dest)
        r['decision_sha']=sha(dest.read_bytes())
        r['allocation']=dict(body=self.alloc,ticks=len(log),nonzero=int((abs(log[:,15:19]).max(1)>1e-7).sum()),
            end_body_m=self.open_last,max_request=self.max_act.tolist(),
            peak_body_m=float(np.max(abs(log[:,27]))) if len(log) else 0.,
            solve_ms_p50_p95=np.percentile(self.timing,[50,95]).tolist() if self.timing else [])
        return r
