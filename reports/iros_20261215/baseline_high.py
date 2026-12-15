"""Supported high-resistance baseline entry. Keep the historical combine92 job immutable."""
from combine92 import *
def baseline(i,task_name,group='corrected'):
    if task_name not in ('pull60','push25'):raise ValueError(task_name)
    j=entry(i,group=group)
    # Bind reference length and task together. No pull parameters for a push.
    if task_name=='push25':j.update(task=task_name,length=.035,adjust={},release={},opts={})
    assert (j['length'],j['task']) in ((.035,'push25'),(-.060,'pull60'))
    return j
if __name__=='__main__':
    with restrict():
        boot(Release)
        jobs=[baseline(40,'push25')]+[baseline(i,'pull60') for i in [90,92,93]]
        jobs.extend([dict(baseline(i,'pull60','station'),wheels=False,posture=False) for i in (92,93)])
        trials=compare('fixedside',jobs,['src/baseline_high.py'])
        for r in trials:
            old=ROOT/'receipts'/(r['id'].replace('corrected-','unified-').replace('station-','unified-')+'.json')
            if r['task']=='push25':old=REF/'receipts'/'repeat-push25-40-nominal-quiet-p6.json'
            before=load(old)
            assert all(r[k]==before[k] for k in ('prefix','initial','opening'))
            if r['group']=='corrected':
                assert all(r[k]==before[k] for k in ('digest','physical_sha','trace_sha','steps','failure'))
        save('delivery/fixedside.validated.json',dict(replays=4,paired_parked=2,at=now()))
