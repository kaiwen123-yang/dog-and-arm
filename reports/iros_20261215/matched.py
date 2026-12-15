"""D54 paired P6 diagnostics. Imports frozen coordinator, does not alter the original files."""
from pathlib import Path
import os,json,hashlib,sys
import numpy as np
import engine,control,guarded
from feedback import Feedback,crossmat
from contact_ik import arc
from pool54 import ROOT,load,save,now,restrict,runset,job,key
from preflight import verify_pairs
OLD=Path('/root/autodl-tmp/iros-coord-20261214-2026')
def limit_sent(old,wanted,f,energy):
    step=np.clip(wanted-old,-.00010,.00010)
    work=-float(f@step)
    if work>energy:
        step*=energy/work
        work=energy
    return old+step,min(.012,energy-max(work,0.)+.6*max(-work,0.))

class Matched(guarded.Gated):
    def __init__(self,law,root):
        super().__init__('G'+law[1:],root)
        self.variant=law[0]
        self.energy=.012
        if self.variant=='C':
            # Limit once on the reference sent to the arm, not on the hidden proposal.
            self.plan.adm.budget=lambda old,wanted,f:wanted
    def command(self,obs,proxy,dyn,h,lever,R,enabled):
        if self.variant=='H':
            return super().command(obs,proxy,dyn,h,lever,R,enabled)
        self.base.advance(proxy,enabled,lever,R)
        if self.variant=='Z':
            self.shift=self.base.shift.copy()
            return self.base.force.copy(), self.shift.copy(), self.pose.copy(),np.zeros(14)
        alloc=self.plan.alloc
        prev=alloc.pending
        old_pose=self.pose.copy()
        f,desired,pose,aux=self.plan.command(obs,proxy,dyn,h,lever,R,enabled)
        t,_=arc(obs.pos)
        w=self.demand.next(self.plan.speed,float(t@f),np.linalg.norm(f)) if enabled else 0.
        target=(1-w)*self.base.shift+w*desired
        if enabled:self.shift,self.energy=limit_sent(self.shift,target,f,self.energy)
        else:self.shift+=np.clip(target-self.shift,-.00010,.00010)
        self.pose+=np.clip(w*pose-self.pose,-.00011,.00011)
        # Feed the issued reference back into rate limits and delay state.
        self.plan.shift=self.shift.copy()
        alloc.pose=self.pose.copy()
        if enabled and alloc.mode!='A':
            H=R@np.column_stack(([0.,0.,1.],-crossmat(lever)[:,1],-crossmat(lever)[:,0]))
            alloc.pending=.74*prev+float(t@(H@(self.pose-old_pose)))-.26*alloc.projected
        aux[7],aux[9],aux[11],aux[12]=self.energy,alloc.pending,self.shift@t,w
        return f,self.shift.copy(),self.pose.copy(),aux

advance0=engine.Adapter.advance
def warm(self,measurement,enabled,lever,rotation):
    if not enabled and not self.previous and isinstance(self.net,Matched):
        self.net.base.advance(measurement,False,lever,rotation)
    return advance0(self,measurement,enabled,lever,rotation)

observe0=engine.Driver.observe
def capture(self,m,d,t,q,v,target,phase,contacts):
    observe0(self,m,d,t,q,v,target,phase,contacts)
    if not hasattr(self,'track'):self.track=[]
    if self.k%10==1:
        self.track.append(np.r_[self.k-1,q,d.ctrl,contacts.normal,contacts.finger_normal,contacts.door_force])
final0=engine.Driver.finalize
def finalize(self,row,save_trace):
    row=final0(self,row,save_trace)
    path=ROOT/'films'/(row['id']+'.npz')
    q=np.asarray(self.track,dtype='<f4')
    row['physical_sha']=hashlib.sha256(q.tobytes()).hexdigest()
    with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,sample=q)
    path.with_suffix('.part').replace(path)
    return row
def bind():
    control.Coordinator=lambda law,root:Matched(law,root) if law[0] in 'CHZ' else guarded.factory(law,root)
    engine.Adapter.advance=warm
    engine.Driver.observe=capture
    engine.Driver.finalize=finalize

def plans():
    # No new model fit. Observed development roots only. Each cell is a full simulation.
    def make(name,items,laws):
        return [job(i,p,l,d,t,name) for i,p,d,t in items for l in laws]
    def push(i,p='sustain',d='both'):return i,p,d,'push25'
    def pull(i,p):return i,p,'both','pull60'
    sanity=[push(60,'sustain','nominal'),push(44),pull(90,'sustain'),pull(91,'quiet')]
    return {
      'identity':make('identity',sanity,['ZE']),
      'replay':make('replay',[push(45),push(46),push(47,'reverse'),pull(90,'sustain'),pull(91,'quiet'),push(40,'constant')],['GE']),
      'pull':make('pull',[pull(i,p) for i in range(90,94) for p in ('sustain','release','quiet')],['HE','CA','CE']),
      'resistance':make('resistance',[push(i,p) for i in (45,46,47) for p in ('sustain','release','quiet')]+[push(47,'reverse'),push(42,'reverse')],['HA','HE','CA','CE']),
      'domain':make('domain',[push(i,p,d) for i in (60,63) for d in ('nominal','sensor','physics','both') for p in ('sustain','release')],['HE','CA','CE']),
      'constant':make('constant',[push(i,'constant') for i in range(40,48)],['CA','CE'])
    }

def test():
    rng=np.random.default_rng(15)
    old=np.zeros(3);e=.012
    for i in range(10000):
        f=rng.normal(size=3)*4
        wanted=rng.normal(size=3)*.002
        new,b=limit_sent(old,wanted,f,e)
        w=-f@(new-old)
        assert np.max(abs(new-old))<=.000100000001 and 0<=b<=.012 and w<=e+1e-12
        assert abs(b-min(.012,e-max(w,0)+.6*max(-w,0)))<1e-12
        old,e=new,b
    print('pass 10000 steps',flush=True)

def main():
    test()
    assert ROOT==Path('/root/autodl-tmp/iros-causal-20261215')
    bind()
    with restrict():
        files=load(OLD/'delivery/matrix.json')['files']
        for k,h in files.items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
        for line in Path('sources.sha256').read_text().splitlines():
            h,p=line.split(None,1)
            assert hashlib.sha256((Path('shadow')/p).read_bytes()).hexdigest()==h,p
        orig={}
        for f in (OLD/'receipts').glob('*.json'):
            r=load(f)
            if r['group'] in ('probe_new','additional','transfer','dr','long_load','ablation'):
                orig[(r['task'],r['domain'],r['env'],r['profile'],r['law'])]=r
        spec=plans()
        assert sum(map(len,spec.values()))==154
        extra=list(files)+['src/matched.py']
        stats={}
        for stage,jobs in spec.items():
            rows=runset(stage,jobs,extra)
            verify_pairs(rows)
            for r in rows:
                if stage not in ('identity','replay'):continue
                a=orig[r['task'],r['domain'],r['env'],r['profile'],'arm' if stage=='identity' else 'GE']
                assert all(r[k]==a[k] for k in ['digest','initial','steps','pass_strict','failure']),r['id']
                if stage=='replay':assert r['trace_sha']==a['trace_sha']
            stats[stage]=[sum(r['pass_strict'] for r in rows),len(rows)]
            save('delivery/verified.json',dict(stats=stats,at=now()))
            print(now(),stage,stats[stage],flush=True)
        save('delivery/complete.json',dict(stats=stats,at=now()))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:test();print({k:len(v) for k,v in plans().items()})
    else:main()
