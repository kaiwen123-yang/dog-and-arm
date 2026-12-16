"""Reproduce the same loaded prefix, force histories, and commands before interventions."""
from program import *
import factor as f
OLD=f.ROOT.parent/'iros-dynamic-20261216'
def audit(r):
    b=read(OLD/'receipts'/(r['case']['refid']+'.json'))
    for k in ('digest','steps','failure','pass_strict','contact_trace_sha','physical_sha','trace_sha','decision_sha','opening','prefix','initial','branch'):
        assert r[k]==b[k],(k,r['id'])
if __name__=='__main__':
    integrity()
    assert read(OLD/'acknowledged.json')['tip']=='68708d4695efb8a2a7ba8cb0509e3ff780b02fbe'
    jobs=[]
    for i,p in [(906,'sustain'),(908,'release'),(908,'sustain')]:
        for j in [1,3]:
            name=f'joint{j}-pull60-{i}-both-{p}-p6'
            jobs.append(dict(read(OLD/'receipts'/(name+'.json'))['case'],group='pin'+str(j),refid=name))
    with pool.restrict():
        boot(Allocation)
        base=f.limit
        def cap(prev,active):
            cur,r=base(prev,active)
            if r['anon']<86 and r['free_GiB']>60 and r['pressure'][1]<.5 and r['pressure'][2]<3 and not P('HOLD').exists():
                r['cap']=min(6,max(r['cap'],2))
            else:r['cap']=0
            return cur,r
        f.limit=cap
        wave('pin',jobs,FULL+['src/repeat.py'],audit)
