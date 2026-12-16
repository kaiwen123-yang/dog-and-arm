"""Measured 0.5 s net motion drives selection of an admissible tangential speed and a base action.
Approximate kinematic predictor only. No access to the plant load schedule or the trial number."""
import math
from collections import deque
import numpy as np
from allocation import Allocation,U,SCALE,BOUND,STOP,Z
from reseat import ramp
def solve(q,J,limits,lever,heading,tangent,tool,x,v,angle,arc,pace,slip,depth,drift,force,brake,authority,active,pull):
    dims={'roll':1,'yaw':2,'height':3,'full':4}[authority]
    take=np.all(U[:,dims:]==0.,axis=1)
    raw=U[take];ids=np.flatnonzero(take)
    base=raw*SCALE
    remaining=max(0.,arc-angle)
    base*=ramp(remaining/.062)
    # Project acceleration and workspace constraints over a finite lookahead.
    short=.42; h=min(1.85,max(.25,remaining/.036))
    near=v+.7*np.clip(base-v,-STOP*short,STOP*short)
    travel=np.clip(x+base*h,-BOUND,BOUND)
    blend=.76*(travel-x)/h+.24*near
    z=int(np.flatnonzero(np.all(raw==0,axis=1))[0])
    W=np.stack([np.zeros(3),Z,np.zeros(3),np.cross(Z,heading)],1)
    B=np.vstack((np.stack([heading,np.cross(Z,lever),Z,np.cross(W[:,3],lever)],1),W))
    unit=np.r_[.7302*tangent,0.,0.,(-1./6. if pull else .5)]
    scale=np.array([1.,1.,1.,.135,.135,.135])
    A=scale[:,None]*J
    K=np.linalg.solve(A.T@A+.004**2*np.eye(6),A.T)*scale
    delta=np.clip((.034-pace)/.034,0.,1.) if active else 0.
    pulling=ramp((remaining-.03)/.13)
    danger=max(ramp((slip-3.2)/1.45),ramp((abs(depth)-2.55)/1.6),ramp((force-4.1)/1.40))
    need=delta*pulling*(1.-brake)
    # Progress and recovery requests share one tool velocity. The radial correction has a separate direction.
    radius=np.array([tangent[1],-tangent[0],0.])
    tangent_recover=need*(1.-danger)
    speed=.030+(.020*tangent_recover if active else 0.)
    speed*=min(1.,remaining/(h*.030))
    recover=np.clip((depth*.001+.00013*drift)*.97,-.003,.004)*danger
    if active:
        speed*=1.-.64*danger
        corr=tool*recover+.0009*danger*radius*float(radius@tool)
    else:corr=np.zeros(3)
    motion=blend@B.T
    nominal_q=K@unit
    qa=np.r_[corr,0.,0.,0.]@K.T-motion@K.T
    # Estimate the fastest positive progress feasible with reserve using the *same* motion.
    lo,hi=limits.T
    margin=np.minimum(hi-q,q-lo)
    offset=np.abs(K[:,:3]@np.stack((.003*tool,.004*tangent,.002*radius),axis=1)).sum(1)+.035
    start=q+h*qa
    avail=np.where(nominal_q>0,hi-offset-start,start-(lo+offset))
    cap=np.clip((avail/(h*np.maximum(abs(nominal_q),1.e-6))).min(axis=1),0.,.090)
    rate=np.minimum(speed,cap) if active else np.full(len(base),speed)
    dq=qa+rate[:,None]*nominal_q
    pred=q+h*dq
    residual=dq@J.T+motion-rate[:,None]*unit-np.r_[corr,0.,0.,0.]
    room=np.minimum(hi-pred,pred-lo)
    cost=2200.*(np.maximum(0.,offset-room)**2).sum(1)+8.*(np.maximum(0.,offset+.19-room)**2).sum(1)
    cost+=1.8e4*((residual*scale)**2).sum(1)+.40*((dq/(.24+np.clip(margin,.02,.8)))**2).sum(1)
    tan=motion[:,:3]@tangent
    shaft=motion[:,:3]@tool
    # Explicitly price the unachievable arc rate and the required share of body assistance.
    req=.0065*tangent_recover
    if active:
        cost+=2.4*((speed-rate)/.035)**2
        cost+=.64*((tan-req)/.010)**2
        cost+=.39*danger*((shaft-recover)/.006)**2
        cost+=.24*brake*((near/SCALE)**2).sum(1)
        # Reserve correction capability for the hand rather than simply increasing longitudinal travel.
        cost+=.011*(np.maximum(0.,.058-cap)/.035)**2
    cost+=.004*((base/SCALE)**2).sum(1)+.003*(((base-v)/SCALE)**2).sum(1)
    cost+=.027*((travel/BOUND)**2).sum(1)+2.*((np.maximum(0.,abs(x+near*short)-BOUND)/BOUND)**2).sum(1)
    ix=int(np.argmin(cost))
    if cost[z]-cost[ix]<.0007:ix=z
    assert np.isfinite(cost).all()
    terms=[int(ids[ix]),cost[z],cost[ix],room[z].min(),room[ix].min(),tan[ix],shaft[ix],tangent@tool,heading@tangent]
    audit=[pace,delta,need,danger,force,req,cap[z],cap[ix],speed,rate[ix],tan[ix],shaft[ix],recover]
    return base[ix],list(map(float,terms)),list(map(float,audit))
class Progress(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.history=deque(maxlen=26);self.measured=0.;self.estimated=0.;self.allocation_trace=[]
        self.authority=c['authority'];self.use_progress=c['progress']
    def observe(self,m,d,t,q,v,target,phase,c):
        old=len(self.logB)
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open':return
        if (self.k-1)%10==0:
            a=math.radians(self.angle)
            self.history.append(a)
            self.measured=(a-self.history[0])/max(.02,.02*(len(self.history)-1))
            self.estimated+=.4*(float(np.linalg.norm(self.ctrl.log[-1][40:43]))-self.estimated)
        if len(self.logB)==old:return
        row=self.logB[-1]
        b=d.xmat[self.body].reshape(3,3)
        axis=b[:,0].copy();axis[2]=0.;axis/=np.linalg.norm(axis)
        tcp=d.site_xpos[self.tcp]
        tan=np.r_[self._robot_t,0.]
        wrist=d.site_xmat[self.tcp].reshape(3,3)[:,2]
        new,meta,diag=solve(q[23:29],self.ctrl.obs.j,self.limits,tcp-d.xpos[self.body],axis,tan,wrist,
             self.x_cmd,self.v_cmd,math.radians(self.angle),self.target_angle,self.measured,self.err,
             self.contact_z,self.dz,self.estimated,self.brake_gate,self.authority,self.use_progress,self._pull)
        self.u[:]=new
        row[6:15]=meta;row[15:19]=new.tolist()
        self.allocation_trace.append([row[0],*diag])
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['progress_control']=dict(authority=self.authority,active=self.use_progress,
          fields='step achieved_rad_s deficit demand danger sensed_norm_N body_target_mps cap_hold cap_chosen desired_rate selected_rate tangent_mps shaft_mps recover_mps',
          trace=np.round(np.asarray(self.allocation_trace),6).tolist())
        return r
