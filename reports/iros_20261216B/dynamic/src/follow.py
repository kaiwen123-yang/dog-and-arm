"""Finite D54 P6 development comparison. No learning or optimizer."""
from pathlib import Path
import json,math,hashlib,sys,os,inspect
import numpy as np
import engine
from pool54 import ROOT,now,runset,restrict,save,load,job,sha
from functools import lru_cache

SOURCE='92c510d02d0885f79c4da041161897510d65eb8e14abc4ef4f5259c1bff9b982'
# Only replace the two indicated expressions in a private in-memory copy of P6 run.
def install():
    p6=engine.pilot.configure(ROOT/'shadow')
    assert sha(Path(p6.__file__).read_bytes())==SOURCE
    src=inspect.getsource(p6.run)
    a='heading = yaw if at_parking else ref_yaw'
    b='command[drive.wheels] = drive.wheel_commands(d, destination, heading, base_mode)'
    assert src.count(a)==src.count(b)==1
    src=src.replace(a,a+"""
            if integrator is not None:
                destination=integrator.goal(phase,destination,heading,effective,goal)""")
    src=src.replace(b,"""if integrator is not None and integrator.rolling:
                command[drive.wheels] = integrator.wheels(drive,d,state,destination,heading)
            else:
                command[drive.wheels] = drive.wheel_commands(d, destination, heading, base_mode)
            if integrator is not None and integrator.lift:
                command[drive.legs] += integrator.legs_extra()""")
    assert "base_mode == 'grip' and slip" in src and "gripping and door_load" in src
    local={}
    exec(compile(src,'<instrumented-p6-run>','exec'),p6.__dict__,local)
    p6.run=local['run']
    engine.Driver=Tracking

class Tracking(engine.Driver):
    def __init__(self,c):
        super().__init__(c)
        self.track=[];self.last_u=0.;self.last_v=0.;self.vff=0.
        self.rolling=self.lift=False
        self.refpoint=0.;self.bump=0.
        self.prefix=None;self.opening_state=None
        self.peaks=np.zeros(4)
        self.fmin=np.full(2,np.inf)
        self.four=np.full(4,np.inf)
        self.sum_steps=0;self.both=0
        self.wheel_nonzero=0
    def goal(self,phase,xy,yaw,theta,goal):
        on=phase in ('open','hold','release','retreat_arm','post_release_hold','stow')
        self.rolling=on and self.c['wheels']
        self.lift=on and self.c['posture']
        if on:
            if self.prefix is None:
                self.prefix=self.stream.hexdigest()
                self.a0=float(theta)
            ratio=max(0.,min(1.,(theta-self.a0)/max(.01,goal-self.a0)))
            u=max(self.last_u,ratio**3*(10-15*ratio+6*ratio**2))
            self.vff+=.04*(self.c['length']*(u-self.last_u)/.002-self.vff)
            self.last_u=u
            self.refpoint=self.c['length']*u if self.rolling else 0.
            self.bump=4*u*(1-u) if self.lift else 0.
            if self.rolling:return xy+self.refpoint*np.array([math.cos(yaw),math.sin(yaw)])
        return xy
    def wheels(self,drive,d,state,target,yaw):
        from p6_base import wheel_rates,wheel_geometry,signed_angle
        axis=np.array([math.cos(yaw),math.sin(yaw)])
        error=float(axis@(target-state['xy']))
        v=np.clip(self.vff+2.0*error,-.012,.012)
        self.last_v+=float(np.clip(v-self.last_v,-.00008,.00008))
        # Keep the direction fixed. Avoid the original station deadband and integral.
        turn=float(np.clip(1.8*signed_angle(yaw-state['yaw'])-.25*state['yaw_rate'],-.035,.035))
        sign,y=wheel_geometry(d,drive.body,drive.wheel_joints)
        return wheel_rates(sign,y,drive.radius,self.last_v,turn)
    def legs_extra(self):
        return self.gain@np.array([.002*self.bump,math.radians(.15)*self.bump,0.])
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        op=phase=='open'
        if op:
            if self.opening_state is None:self.opening_state=q.copy()
            self.sum_steps+=1;self.both+=int(c.both)
            self.fmin=np.minimum(self.fmin,c.finger_normal);self.four=np.minimum(self.four,c.normal)
            wheels=d.ctrl[[3,7,11,15]]
            self.wheel_nonzero+=int(np.any(np.abs(wheels)>1e-6))
            slip=np.hypot(np.nan_to_num(c.slip_long),np.nan_to_num(c.slip_lat))
            self.peaks=np.maximum(self.peaks,[np.max(slip),np.max(abs(wheels)),np.linalg.norm(q[:2]-self.opening_state[:2]),abs(q[2]-self.opening_state[2])])
        if (self.k-1)%10==0:
            self.track.append(np.concatenate(([self.k-1],q,d.ctrl,c.normal,c.finger_normal,c.door_force,
                 [float(op),self.refpoint,self.bump,float(c.both)])))
    def finalize(self,row,save_trace):
        row=super().finalize(row,save_trace)
        y=np.asarray(self.track,dtype='<f4')
        assert y.shape[1]==69 and np.isfinite(y).all()
        path=ROOT/'films'/(row['id']+'.npz')
        with path.with_suffix('.part').open('wb')as f:np.savez_compressed(f,sample=y)
        path.with_suffix('.part').replace(path)
        row.update(physical_sha=sha(y.tobytes()),prefix=self.prefix,open_steps=self.sum_steps,
             both_steps=self.both,wheel_steps=self.wheel_nonzero,
             slip_wheel_xy_z_peak=self.peaks.tolist(),finger_min=self.fmin.tolist() if self.sum_steps else None,
             support_min=self.four.tolist() if self.sum_steps else None,progress=self.last_u)
        return row

def design():
    # Group label separates the four controllers. No network inference.
    specs=[(40,'nominal','push25'),(40,'nominal','pull60'),(91,'both','pull60'),(90,'both','pull60')]
    return {label:[dict(job(i,'quiet','p6',d,t,label),wheels=w,posture=z,
         length=.035 if t=='push25' else -.060) for i,d,t in specs]
         for label,w,z in [('park',False,False),('move',True,True),
                           ('wheel',True,False),('pose',False,True)]}
def main():
    assert ROOT==Path('/root/autodl-tmp/iros-follow-20261215')
    assert (ROOT.parent/'iros-fit-20261215/HOLD').exists()
    with restrict():
        for line in Path('sources.sha256').read_text().splitlines():
            h,p=line.split(None,1)
            assert sha((Path('shadow')/p).read_bytes())==h
        install()
        manifest=design()
        targets=ROOT/'delivery'/'design.json'
        if targets.exists():assert load(targets)==manifest
        else:save(targets,manifest)
        base=[];summary={}
        for label,jobs in manifest.items():
            rows=runset(label,jobs,['src/follow.py','src/follow.sh','shadow/scripts/p6_single_door.py'])
            if label=='park':
                for r in rows:
                    ref=load(ROOT.parent/'iros-mobile-20261215'/'receipts'/(r['id'].replace('park-','reference-')+'.json'))
                    assert all(ref[k]==r[k] for k in ('initial','steps','digest','trace_sha','failure','pass_strict')),r['id']
                base=rows
            for r,b in zip(rows,base):
                assert r['prefix'] and r['prefix']==b['prefix'] and r['initial']==b['initial'] and r['opening']==b['opening'],r['id']
            summary[label]=dict(prefix_verified=True,passed=sum(r['pass_strict'] for r in rows),count=len(rows))
            print(now(),summary,flush=True)
            save('delivery/checked.json',dict(stats=summary,at=now()))
        save('delivery/done.json',dict(stats=summary,at=now()))
if __name__=='__main__':main()
