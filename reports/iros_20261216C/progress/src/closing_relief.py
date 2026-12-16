"""Reactive position retreat on the registered disturbance waveforms. An explicitly post-hoc arm."""
import random_close as rc
from random_close import P,PRIOR,HERE,sim,st,put,read,store,sha,np,now,verify,OUT,Plant,ProcessPoolExecutor,shutil,time,fcntl,ramp
import copy
DEST=HERE/'extra/relief'
class Actor(rc.Monitor):
    def __init__(self,cal):
        super().__init__('soft',cal)
        self.offset=0.;self.goal=0.;self.shifts=[]
    def scale(self,angle,ref):
        result=super().scale(angle,ref)
        if self.count and self.count%10==0:
            k,load,lag,rate,fx,fy,fz=self.records[-1]
            # Gate on residual load and tracking lag, not on the simulated contact force.
            norm=(fx*fx+fy*fy+fz*fz)**.5
            over=max(ramp((norm-3.15)/1.58),ramp((load-2.65)/1.65))
            self.goal=min(.23,.75*max(0.,lag-.05))*over*ramp((angle-1.2)/2.)
        self.offset+=max(-.00028,min(.00175,self.goal-self.offset))
        self.shifts.append(self.offset)
        return result
    def command(self,theta,phase):
        # Actual low-level IK target only. Keep the measured closure and exit criteria intact.
        return theta+self.offset if phase=='close' else theta
def execute(j):
    name=f"fresh60_{j['root']}";typ=j['wave']['kind']
    path=DEST/(name+'_'+typ+'_relief.json')
    if path.exists():
        r=read(path);assert r['job']==j and r['plan']==token and sha((DEST/r['array']).read_bytes())==r['array_sha']
        return r
    a=read(OUT/(name+'_open.json'))
    assert verify()==a['source_build']
    ref=read(rc.DEST/(name+'_'+typ+'_soft.json'))
    assert ref['job']['wave']==j['wave']and ref['job']['cal']==j['cal']and ref['integration_sha']==a['integration_sha']
    opt,signal=sim.choice(name)
    actor=Actor(j['cal']);plant=Plant(j['wave'])
    def alter(src,scope):
        src,scope=st.follow(src,scope,actor)
        old='arm.update(d,phase_arm,fraction,raw,theta)'
        assert src.count(old)==1
        scope.update(elastic=actor.command)
        return src.replace(old,'arm.update(d,phase_arm,fraction,raw,elastic(theta,phase))'),scope
    r,x,y=sim.make(a,'return',opt,plant,alter)
    z=np.asarray(plant.trace);o=np.asarray(actor.records);w=np.asarray(actor.shifts)
    assert len(z)==len(x)==actor.count and np.isfinite(o).all() and np.max(w)<=.23000001
    nz=np.flatnonzero(w>0.)
    first=int(nz[0])if len(nz)else None
    refpath=rc.DEST/ref['array']
    assert sha(refpath.read_bytes())==ref['array_sha']
    with np.load(refpath,allow_pickle=False) as q:
        n=min(len(q['dense']),len(x))
        assert np.array_equal(q['external_Nm'][:n],z[:n])
        if first is not None:
            assert first<=n and np.array_equal(q['dense'][:first],x[:first])
        else:
            assert r['suffix_sha']==ref['suffix_sha']and np.array_equal(q['dense'],x)
    shared=r['suffix_sha']==ref['suffix_sha']
    file=path.with_suffix('.npz')
    if shared:h=store(file,retreat_deg=w)
    else:h=store(file,dense=x,film=y,external_Nm=z,observer=o,retreat_deg=w)
    r.update(job=j,plan=token,array=file.name,array_sha=h,at=now(),reference=refpath.name,reference_sha=ref['array_sha'],
        first_offset=first,max_offset_deg=float(np.max(w)),identical=shared,marks=plant.marks,
        exposed=int(np.count_nonzero(z)),impulse=float(z.sum()*.002))
    put(path,r)
    print(now(),name,typ,r['strict'],r['reason'],round(r['peak_N'],4),r['steps'],flush=True)
    return read(path)
def main():
    global token
    prior=read(rc.DEST/'registry.json');assert read(HERE/'delivery/closing.done.json')['n']==164
    DEST.mkdir(exist_ok=True)
    jobs=[dict(j,law='relief')for block in prior['blocks']for j in block if j['law']=='soft']
    assert len(jobs)==54 and len({(x['root'],x['wave']['kind'])for x in jobs})==54
    jobs.sort(key=lambda j:(['reverse','sustained','sharp','late','double','assist','rise','ripple','none'].index(j['wave']['kind']),j['root']))
    plan=dict(jobs=jobs,parent=sha((rc.DEST/'registry.json').read_bytes()),source=sha(P(__file__).read_bytes()))
    p=DEST/'registry.json'
    if p.exists():assert plan==read(p)
    else:put(p,plan)
    token=sha(p.read_bytes())
    allrows=[]
    with ProcessPoolExecutor(max_workers=3)as pool:
        for i in range(0,len(jobs),3):
            while (HERE/'HOLD').exists() or shutil.disk_usage(HERE).free<60*2**30 or float(P('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(10)
            allrows.extend(pool.map(execute,jobs[i:i+3]))
            result=dict(n=len(allrows),steps=sum(r['steps']for r in allrows),strict=sum(r['strict']for r in allrows),
                 active=sum(r['first_offset']is not None for r in allrows),at=now(),plan=token)
            put(DEST/'progress.json',result)
    put(HERE/'delivery/relief.done.json',result)
if __name__=='__main__':
    with (HERE/'relief.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
