"""Post-hoc factorial decomposition. Reuse both frozen groups and integrate only the missing two."""
import xy_panel as base
from xy_panel import ROOT,Path,read,save,key,sha,fcntl,s,YieldXY,ProcessPoolExecutor,Random,shutil,time
from statistics import median
from collections import Counter
from itertools import combinations
source=ROOT/'extra/xy_panel'
dest=ROOT/'extra/components'
laws=['fixedgain0','radial','velocity','fixedgain4']
def design():
    prior=read(source/'registry.json')
    assert prior['jobs']==base.design()
    runs=[]
    for i,block in enumerate(prior['jobs']):
        batch=[]
        for c in block:
            if c['group']!='fixedgain4':continue
            assert c['response']==[0.,.62,.85,.025]
            for label,kr,kv in [('radial',.62,0.),('velocity',0.,.85)]:
                batch.append(dict(c,group=label,response=[0.,kr,kv,.025]))
        Random(12161881+i).shuffle(batch)
        assert len(batch)==8
        runs.append(batch)
    return runs
def audit():
    if not (source/'done.json').exists():return False
    rows={}
    for root in [source,dest]:
        spec=read(root/'registry.json')
        assert all(sha(Path(k).read_bytes())==v for k,v in spec['sources'].items())
        for batch in spec['jobs']:
            for c in batch:
                r=read(root/'receipts'/(key(c)+'.json'))
                base.verified(root,r)
                assert r['id']==key(c) and r['case']==c and r['build']==spec['build']
                assert sha((root/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
                rows[r['env'],r['profile'],r['group']]=r
    assert len(rows)==128
    cases=[]
    for i in range(1001,1009):
        for k in laws:
            v=[rows[i,p,k]for p in ['sustain','release','reverse']]
            assert all(r['branch']==v[0]['branch'] for r in v)
            if v[0]['branch'] is None:assert all(r['digest']==v[0]['digest']for r in v)
        for p in ['quiet','sustain','release','reverse']:
            batch=[rows[i,p,k]for k in laws]
            c=batch[0]
            assert all(all(r[k]==c[k] for k in ['prefix','opening','initial']) and
                dict(r['case'],response=c['case']['response'],group=c['group'])==c['case'] for r in batch)
            cases.append(dict(slot=i,profile=p,identical=len({r['digest']for r in batch})==1,
                full=[r['pass_strict']for r in batch],both=[r['pass_strict'] and not r['off_fingers']for r in batch],
                failure=[r['failure']for r in batch],peak=[r['peak_N']for r in batch],offset=[r['max_follow_xy_mm']for r in batch]))
    table={}
    for p in ['all','quiet','sustain','release','reverse']:
        v=[c for c in cases if p=='all'or p==c['profile']]
        table[p]=dict(n=len(v),same=sum(c['identical']for c in v),
            full=[sum(c['full'][j]for c in v)for j in range(4)],
            both=[sum(c['both'][j]for c in v)for j in range(4)],
            median_peak=[median(c['peak'][j] for c in v)for j in range(4)])
    data=dict(n=64,ref=64,steps=sum(v['steps'] for k,v in rows.items() if k[2] in laws[1:3]),laws=laws,table=table,cases=cases)
    save(dest/'done.json',data)
    save(ROOT/'delivery/components.checked.json',data)
    print(table,flush=True)
    return True
def run():
    s.OUT=dest
    base.folder=dest
    s.boot(YieldXY)
    for n in ('contacts','decisions','receipts','films','snapshots'):(dest/n).mkdir(parents=True,exist_ok=True)
    sources=dict(read(source/'registry.json')['sources'])
    assert all(sha(Path(k).read_bytes())==v for k,v in sources.items())
    sources['src/components.py']=sha(Path('src/components.py').read_bytes())
    base.build=sha(s.json.dumps(sources,sort_keys=True).encode())
    chunks=design()
    spec=dict(jobs=chunks,sources=sources,build=base.build)
    plan=dest/'registry.json'
    if plan.exists():assert read(plan)==spec
    else:save(plan,spec)
    print('locked',sha(plan.read_bytes()),flush=True)
    with ProcessPoolExecutor(max_workers=4)as pool:
        for batch in chunks:
            while (ROOT/'HOLD').exists() or shutil.disk_usage(ROOT).free<60*2**30 or float(Path('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(12)
            list(pool.map(base.do,batch))
    while not audit():time.sleep(30)
if __name__=='__main__':
    with Path('components.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
