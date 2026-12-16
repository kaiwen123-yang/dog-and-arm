"""Secondary development ablation on fixed rolling trajectories. No training."""
from midarc import MidArc
from reseat import ramp,slew
from load_dev import panel
from midrun import f,P,patch,fcntl,base_save,FILES,sets,ProcessPoolExecutor
import numpy as np
import collections,random
class Reaction(MidArc):
    def __init__(self,c):
        super().__init__(c)
        self.mode=c['probe']
        self.ax=0.; self.load_x=0.;self.prev=-1;self.first_guard=None
        self.guard_ticks=0;self.max_ax=0.
    def goal(self,phase,xy,yaw,theta,goal):
        ref=super().goal(phase,xy,yaw,theta,goal)
        if self.mode=='static':return ref
        req=0.
        if phase=='open' and self.old_z is not None and self.tm>.5:
            if self.ctrl.log and int(self.ctrl.log[-1][0])>self.prev:
                self.prev=int(self.ctrl.log[-1][0])
                self.load_x+=.30*(float(self.ctrl.log[-1][40])-self.load_x)
            # Local front pulls. The protected window fades after the first third of the arc.
            window=ramp((self.tm-.50)/.4)*(1.-ramp((self.angle-18.)/10.))
            z_pred=self.contact_z+.13*np.clip(self.dz,0.,6.)
            depth=ramp((z_pred-1.80)/1.55)
            if self.mode=='coupled':
                depth=max(depth,.78*ramp((self.load_x-.90)/1.20)*ramp((z_pred-.9)/1.3))
            # Avoid adding a second strong motion during the frozen regrip pulses.
            req=window*depth*2.7*(1.-.85*ramp(self.depth/3.5))
            if req>.1:
                self.guard_ticks+=1
                if self.first_guard is None:self.first_guard=dict(**self._stamp(),est_x=self.load_x)
        self.ax=slew(self.ax,req,4.0)
        self.max_ax=max(self.max_ax,self.ax)
        return ref
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase=='open' and self.ax>0:p=p+.001*self.ax*R[:,2]
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['reaction']=dict(mode=self.mode,onset=self.first_guard,peak_extra_mm=self.max_ax,steps=self.guard_ticks)
        return r

def build():
    delivery=f.read('delivery/transfer-registry.json')
    winner=delivery['source_winner']
    jobs=[]
    for stage,d in panel().items():
        for base in d:
            if base['group']!='devFixed' or base['task']!='pull60':continue
            p,y,z,t=sets[winner]
            for mode in ['static','depth','coupled']:
                jobs.append(dict(base,group='react'+mode,probe=mode,intervention='combined',
                              middle=dict(cycles=p,side=y,press=z,tangent=t)))
    assert len(jobs)==len(set(map(f.key,jobs)))==96
    # Development order, earlier examined parents first. No per-root tuning.
    return sorted(jobs,key=lambda c:(c['env']['slot'],['sustain','release','reverse','quiet'].index(c['profile']),c['group']))
def audit(r):
    assert r['reaction']['mode']==r['case']['probe']
    assert r['case']['wheels'] and r['case']['posture']
def status(path,obj):
    base_save('react-status.json' if str(path)=='status.json' else path,obj)
init_limit=f.limit
def limit(prev,w):
    cur,res=init_limit(prev,w)
    res['cap']=min(res['cap'],4)
    return cur,res
def stats(rows):
    by=collections.defaultdict(dict)
    for r in rows:
        by[(r['env'],r['profile'])][r['case']['probe']]=r
    tallies=[]
    for (idx,profile),g in sorted(by.items()):
        ref=P('receipts')/f'devFixed-pull60-{idx}-both-{profile}-p6.json'
        if not ref.is_file():continue
        old=f.read(ref);g['previous']=old
        for r in g.values():
            f.same(r,old,['initial','prefix','opening','profile'])
            assert r['case']['env']==old['case']['env']
        tallies.append(dict(root=idx,profile=profile,
            values={k:dict(passed=r['pass_strict'],both=r['pass_strict'] and r['off_fingers']==0,
                 failed=r['failure'],angle=r['door_deg'],sec=r['open_steps']*.002,peak=r['peak_N'],
                 gap=r['tcp_mm'],arm_status=r.get('reaction',{}).get('peak_extra_mm'),digest=r['digest']) for k,r in g.items()}))
    return tallies
def collect():
    data=stats([f.read(P('receipts')/(f.key(c)+'.json'))for c in build()])
    assert len(data)==32
    summary={}
    for name in ['previous','static','depth','coupled']:
        full=[r for r in data if r['values'][name]['passed']]
        summary[name]=dict(full=len(full),both=sum(r['values'][name]['both']for r in data),
           gain=[(r['root'],r['profile']) for r in full if not r['values']['previous']['passed']],
           loss=[(r['root'],r['profile']) for r in data if r['values']['previous']['passed'] and not r['values'][name]['passed']],
           sustain=sum(r['profile']=='sustain' for r in full))
    f.save('delivery/react.done.json',dict(at=f.now(),training=0,n=96,summary=summary,pairs=data))
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--collect']:collect();sys.exit(0)
    with P('react.lock').open('a') as lock,patch.object(f,'limit',limit),patch.object(f,'save',status),patch.object(f,'ProcessPoolExecutor',lambda *a,**k:ProcessPoolExecutor(**dict(k,max_workers=4))):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(Reaction)
        jobs=build()
        files=FILES+['src/react.py','src/load_dev.py','src/adaptive.py','delivery/transfer-registry.json']
        for j in range(4):
            name='react%02d'%(j+1)
            r=f.wave(name,jobs[24*j:24*j+24],files,audit)
            f.save('delivery/'+name+'.summary.json',dict(at=f.now(),partial=stats(list(r.values()))))
        f.save('delivery/react.issued.json',dict(at=f.now(),n=96))
