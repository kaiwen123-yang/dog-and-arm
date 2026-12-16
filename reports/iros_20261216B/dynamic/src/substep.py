"""Post-hoc attempt to reduce force ripple at the 10 ms IK update. One treatment, no tuning."""
import xy_panel as xy
from xy_panel import ROOT,Path,read,save,key,sha,fcntl,s,YieldXY,ProcessPoolExecutor,Random,shutil,time
import numpy as np,json
from statistics import median
origin=ROOT/'extra/xy_panel'
dest=ROOT/'extra/substep'
class Smooth(YieldXY):
    def __init__(self,c):
        super().__init__(c)
        self.segment=None
        self.last_q=None
        self.filtered=False
        self.affected=0
        self.first_action=None
        self.control_gap=0.
    def step(self,m,d):
        # P6 command includes an instantaneous bias term. Leave the bias untouched.
        # Use causal interpolation into the current six-axis target, never read a future target.
        if self.phase=='open':
            bias=d.qfrc_bias[22:28]/m.actuator_gainprm[16:22,0]
            goal=d.ctrl[16:22]-bias
            if self.k%5==0 and self.last_q is not None:
                if np.linalg.norm(self.adm_xy)>.01:self.filtered=True
                if self.filtered:self.segment=(self.k,self.last_q.copy(),goal.copy())
            if self.segment is not None:
                tick,q0,q1=self.segment
                n=self.k-tick
                assert 0<=n<=4
                if n<4:
                    target=q0+((n+1)/5.)*(q1-q0)
                    self.control_gap=max(self.control_gap,float(np.max(abs(target-goal))))
                    if self.first_action is None:self.first_action=self.k-self.start
                    self.affected+=1
                    d.ctrl[16:22]=target+bias
                else:
                    assert np.allclose(goal,q1,atol=1e-9,rtol=0.)
            self.last_q=goal
        super().step(m,d)
    def finalize(self,r,flag):
        v=super().finalize(r,flag)
        v['substep']=dict(first=self.first_action,n=self.affected,max_joint_delta_rad=self.control_gap)
        return v
def extract(p):
    r=read(p)
    xy.verified(p.parent.parent,r)
    with np.load(p.parent.parent/'snapshots'/(p.stem+'.npz'),allow_pickle=False)as f:
        d=f['door'][:r['open_steps']]
    k=r['off_tick']
    seg=d[k:k+46,3]
    if len(seg)==46:
        a=np.abs(np.diff(seg));j=int(np.argmax(a))
        common=dict(tv90=float(a.sum()),largest=float(a[j]),ik_phase=(k+j+1+r['opening'])%5)
    else:common=None
    return r,dict(strict=r['pass_strict'],continuous=r['pass_strict']and not r['off_fingers'],peak_N=r['peak_N'],
          failed=r['failure'],steps=r['steps'],window=common,offset=r['max_follow_xy_mm'])
def compare(batch):
    rows=[]
    for c in batch:
        paths=[origin/'receipts'/(key(dict(c,group=group))+'.json') for group in ['fixedgain0','fixedgain4']]
        paths.append(dest/'receipts'/(key(c)+'.json'))
        a,b,r=[extract(p)for p in paths]
        assert r[0]['case']==dict(b[0]['case'],group=c['group'])
        assert r[0]['build']==xy.build and all(a[0][k]==b[0][k]==r[0][k]for k in ('opening','initial','prefix'))
        if not r[0]['substep']['n']:assert r[0]['digest']==b[0]['digest']
        if c['profile']=='quiet':assert r[0]['digest']==a[0]['digest']
        rows.append(dict(slot=r[0]['env'],profile=c['profile'],filter=r[0]['substep'],same_branch=b[0]['branch']==r[0]['branch'],
           values=[a[1],b[1],r[1]]))
    for i in range(1001,1009):
        v=[read(dest/'receipts'/(key(c)+'.json')) for c in batch if c['env']['slot']==i and c['profile']!='quiet']
        assert len(v)==3 and all(r['branch']==v[0]['branch']for r in v)
    summary={}
    for p in ['all','quiet','sustain','release','reverse']:
        u=[r for r in rows if p=='all' or p==r['profile']]
        summary[p]=dict(n=len(u),full=[sum(q['values'][i]['strict'] for q in u)for i in range(3)],
            continuous=[sum(q['values'][i]['continuous'] for q in u)for i in range(3)])
    z=[q for q in rows if q['profile']=='reverse'and all(v['window']for v in q['values'])]
    w={k:[median(q['values'][j]['window'][k]for q in z)for j in range(3)]for k in ['tv90','largest']}if z else {}
    return dict(n=len(rows),reuse=64,steps=sum(q['values'][2]['steps']for q in rows),summary=summary,
        window_n=len(z),window=w,rows=rows,methods=['fixedgain0','fixedgain4','smooth'])
def run():
    xy.folder=s.OUT=dest
    s.boot(Smooth)
    for n in ('contacts','decisions','receipts','films','snapshots'):(dest/n).mkdir(parents=True,exist_ok=True)
    prior=read(origin/'registry.json')
    sources=dict(prior['sources'])
    assert all(sha(Path(k).read_bytes())==v for k,v in sources.items())
    sources['src/substep.py']=sha(Path('src/substep.py').read_bytes())
    xy.build=sha(s.json.dumps(sources,sort_keys=True).encode())
    cases=[dict(c,group='smooth')for block in prior['jobs']for c in block if c['group']=='fixedgain4']
    assert len(cases)==32
    cases.sort(key=lambda c:(['reverse','quiet','sustain','release'].index(c['profile']),c['env']['slot']))
    chunks=[cases[i:i+4]for i in range(0,32,4)]
    spec=dict(jobs=chunks,sources=sources,build=xy.build)
    plan=dest/'registry.json'
    if plan.exists():assert read(plan)==spec
    else:save(plan,spec)
    print('locked',sha(plan.read_bytes()),flush=True)
    with ProcessPoolExecutor(max_workers=4)as pool:
        for batch in chunks:
            while (ROOT/'HOLD').exists() or shutil.disk_usage(ROOT).free<60*2**30 or float(Path('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(12)
            list(pool.map(xy.do,batch))
    z=compare(cases)
    save(dest/'done.json',z)
    save(ROOT/'delivery/substep.checked.json',z)
    print(z['summary'],z['window'],flush=True)
if __name__=='__main__':
    with Path('substep.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
