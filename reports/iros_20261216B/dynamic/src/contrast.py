"""Opportunity work alongside primary queue. Disjoint cases, independent lock, same physics."""
import factor as f
from compliant import Compliant
from program import FULL,parent,alter,confirm
from extend import prior_row
from unittest.mock import patch
from pathlib import Path as P
import fcntl
from concurrent.futures import ProcessPoolExecutor
sources=FULL+['src/compliant.py','src/contrast.py']
original_limit=f.limit
save=f.save
def budget(prev,active):
    cur,r=original_limit(prev,active)
    cpu,mem,io=r['pressure']
    if P('HOLD').exists() or r['anon']>=84 or mem>.5 or io>3 or r['free_GiB']<60:r['cap']=0
    else:r['cap']=min(5,max(1 if cpu>6 else 2,r['cap']))
    return cur,r
def status(name,v):
    save('contrast-status.json'if str(name)=='status.json'else name,v)
def experiments():
    blocks={}
    for j in range(4):
        rows=[]
        for p in ['sustain','release','reverse','quiet']:
            for i in range(617+2*j,619+2*j):
                c=parent('pull60',i,p)['case']
                for tag,gen,body in [('cont','continuous','fixed'),('prep','pressure','fixed'),('bound','guarded','whole')]:
                    rows.append(alter(c,'second'+tag,body,'depth',generation=gen))
        blocks['second%02d'%(j+1)]=rows
    assert len(set(f.key(c)for x in blocks.values() for c in x))==96
    return blocks
def inspect(r):
    confirm(r)
    if r['group']=='secondcont' and r['contact']['extension_s'] is None:
        b=prior_row('reactdepth-'+r['id'].split('-',1)[1])
        if b['mode_time']==r['mode_time']:
            for k in ('digest','physical_sha','contact_trace_sha','trace_sha'):assert r[k]==b[k],(r['id'],k)
def table(records):
    a={}
    for r in records:
        a.setdefault((r['env'],r['profile']),{})[r['group']]=r
    scores={}
    for j in ['reactdepth','secondcont','secondprep','secondbound']:
        s=[]
        for (i,p),g in sorted(a.items()):
            r=g[j] if j in g else prior_row(f'reactdepth-pull60-{i}-both-{p}-p6')
            s.append(dict(slot=i,profile=p,full=r['pass_strict'],continuous=r['pass_strict']and r['off_fingers']==0,
                steps=r['open_steps'],peak_N=r['peak_N'],failure=r['failure'],deg=r['door_deg'],digest=r['digest']))
        scores[j]=dict(full=sum(x['full']for x in s),continuous=sum(x['continuous']for x in s),
                    sustain=sum(x['full'] and x['profile']=='sustain'for x in s),cases=s)
    return scores
if __name__=='__main__':
    with P('contrast.lock').open('a') as lock,patch.object(f,'limit',budget),patch.object(f,'save',status),patch.object(f,'ProcessPoolExecutor',lambda *a,**k:ProcessPoolExecutor(**dict(k,max_workers=5))):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(Compliant)
        panels=experiments()
        p=P('delivery/second-inputs.json')
        if p.exists():assert f.read(p)==panels
        else:save(p,panels)
        complete=[]
        for name,jobs in panels.items():
            z=f.wave(name,jobs,sources,inspect)
            complete.extend(z.values())
            save('delivery/'+name+'.partial.json',table(complete))
        save('delivery/second.done.json',dict(at=f.now(),count=len(complete),summary=table(complete)))
