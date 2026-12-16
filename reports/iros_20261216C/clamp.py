"""Counterfactual only. Hold the realized controller's velocity references fixed across axes.
No stored commands feed the autonomous online methods. Branches keep the entire 500 Hz judgement.
"""
from lanes import *
from progress import Progress
from allocation import Allocation
from collections import Counter
def load_source(c):return read(P('receipts')/(c['reference']+'.json'))
class Recorded(Progress):
    def __init__(self,c):
        super().__init__(c)
        self.sequence=[]
    def observe(self,m,d,t,q,v,target,phase,c):
        n=len(self.logB)
        super().observe(m,d,t,q,v,target,phase,c)
        if len(self.logB)!=n:self.sequence.append([int(self.logB[-1][0]),*self.u.tolist()])
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r['full_sequence']=self.sequence
        return r
class Clamped(Allocation):
    def __init__(self,c):
        super().__init__(c)
        source=load_source(c)
        assert source['digest']==c['parent_digest']
        self.seq=source['full_sequence']
        self.permit=np.array(c['permit'],float)
        self.changed_at=None;self.exhausted=None
    def observe(self,m,d,t,q,v,target,phase,c):
        n=len(self.logB)
        super().observe(m,d,t,q,v,target,phase,c)
        if len(self.logB)==n:return
        row=self.logB[-1]
        if n<len(self.seq):
            r=self.seq[n];assert int(row[0])==r[0]
            ref=np.array(r[1:])
            self.u[:]=ref*self.permit
            assert np.array_equal(ref[:2],self.u[:2])
            if self.changed_at is None and not np.array_equal(ref,self.u):self.changed_at=int(row[0])
        else:
            if self.exhausted is None:self.exhausted=int(row[0])
            self.u[:]=0.
        row[15:19]=self.u.tolist()
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r.update(masked_at=self.changed_at,exhausted=self.exhausted)
        return r
class Factory:
    def __new__(cls,c):return Recorded(c) if c['group']=='track' else Clamped(c)
def check(r):
    commoncheck(r);c=r['case'];s=load_source(c)
    assert r['prefix']==s['prefix'] and r['initial']==s['initial'] and r['opening']==s['opening']
    if r['group'] in ['track','copycontrol']:
        for k in ('digest','steps','physical_sha','trace_sha','contact_trace_sha','decision_sha','failure','pass_strict'):
            # Clamped controls override the online proposal; its proposed costs need not match.
            if r['group']=='copycontrol'and k=='decision_sha':continue
            assert r[k]==s[k],(r['id'],k)
    else:
        assert r['masked_at']is not None
        with np.load('decisions/'+r['id']+'.npz',allow_pickle=False)as f,np.load('decisions/'+s['id']+'.npz',allow_pickle=False)as g:
            a,b=f['sample'],g['sample'];n=min(len(a),len(b))
            assert np.array_equal(a[:n,15:17],b[:n,15:17])
            assert np.array_equal(a[:n,23:25],b[:n,23:25])
def wait_for(path):
    while not P(path).exists():time.sleep(12)
def method():
    integrity()
    files=FULL+['src/lanes.py','src/progress.py','src/body.py','src/clamp.py']
    with P('clamp.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot(Factory)
        f.limit_raw=f.limit
        def allocate(prev,active):return cap(prev,active,3)
        def record(path,data):save('clamp.status.json'if str(path)=='status.json'else path,data)
        def factory(*args,**kwargs):return ProcessPoolExecutor(max_workers=3)
        skipped=[];stages=[];results=[]
        names=['bodyA','bodyB','bodyC']+['body%02d'%i for i in range(8)]
        writeplan(P('delivery/clamp.design.json'),dict(sources=names,selection='all old and new sustain and release; exclude no heave and no pitch; controls for 906 and 908',build=pool.stamp(files)[0]))
        with patch.object(f,'limit',allocate),patch.object(f,'save',record),patch.object(f,'ProcessPoolExecutor',factory):
            for i,name in enumerate(names):
                wait_for('delivery/'+name+'.score.json')
                sources=read('delivery/'+name+'.plan.json')
                initial=[]
                for c in sources['jobs']:
                    if c['group']!='bodyall' or c['profile']not in ('sustain','release'):continue
                    r=read('receipts/'+key(c)+'.json')
                    assert r['build']==sources['build']and r['case']==c
                    if not any(r['allocation']['max_request'][2:]):
                        skipped.append(r['id']);continue
                    initial.append(dict(c,group='track',reference=r['id'],parent_digest=r['digest']))
                if not initial:continue
                step='clamp%02d'%i
                obs=wave(step+'record',initial,files,check)
                stages.append(step+'record');results+=list(obs.values())
                tests=[]
                for r in obs.values():
                    seq=np.array(r['full_sequence'])
                    lift,pitch=(np.max(abs(seq[:,3:]),axis=0)>0)
                    axes={'flat':[1,1,0,0]}
                    if lift and pitch:axes.update(noheight=[1,1,0,1],nopitch=[1,1,1,0])
                    if i==0:axes['copycontrol']=[1,1,1,1]
                    assert lift or pitch
                    for group,permit in axes.items():
                        tests.append(dict(r['case'],reference=r['id'],group=group,permit=permit))
                trial=wave(step+'mask',tests,files,check)
                stages.append(step+'mask');results+=list(trial.values())
                save('delivery/'+step+'.score.json',dict(checked=len(tests),rows=[dict(id=v['id'],ref=v['case']['reference'],
                    strict=v['pass_strict']and not v['off_fingers'],first=v['masked_at'],exhausted=v['exhausted'])for v in trial.values()]))
        save('delivery/clamp.done.json',dict(received=len(results),steps=sum(r['steps']for r in results),no_motion=skipped,phases=stages,at=now()))
if __name__=='__main__':method()
