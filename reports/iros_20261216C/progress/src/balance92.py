"""Preregistered last comparison. New draws disjoint from all development runs.
Replays of 401-412 are post hoc and will not count as new tests.
"""
from guard92 import *
from copy import deepcopy
LAST=FRESH+['src/guard92.py','src/balance92.py']
def last_panel():
    out=[]
    for i in range(501,513):
        parent=92 if i<507 else 93
        g=Random(16220000+i)
        j=entry(parent,style='smooth',group='simultaneous')
        e=dict(j['env'])
        for k,b in [('dx',.003),('dy',.003),('yaw_deg',.55),('mass_scale',.065),
                    ('damping_Nms',.035),('finger_mu',.04),('wheel_mu',.05),('friction_Nm',.03)]:
            e[k]=round(e[k]+g.uniform(-b,b),7)
        e.update(slot=i,blind_sensor_seed=8485000+i,delay=g.choice([0,1,2,3]),sigma_N=round(g.uniform(.03,.12),7),
                 bias_N=round(g.uniform(-.12,.12),7),split='final'+str(parent))
        out.extend([dict(j,env=e,balance=0.),dict(j,env=e,group='coordinated',balance=.40)])
    return out
if __name__=='__main__':
    with restrict():
        boot(Balance)
        for k,h in load('delivery/relief.plan.json')['sources'].items():assert sha(Path(k).read_bytes())==h
        exact=[dict(j,group='check40',balance=.40) for j in load('delivery/earlyfixed.plan.json')['jobs']]
        fresh=last_panel()
        older=[dict(j,group='revise40',balance=.40) for j in load('delivery/fresh-frozen.json')['new'][1::2]]
        old90=[dict(j,group='revise90',balance=.40) for j in load('delivery/regress.plan.json')['jobs']]
        sets=[('check40',exact),('held40',fresh),('revise40',older),('revise90',old90)]
        reg=Path('delivery/balance_plan.json')
        if reg.exists():assert load(reg)==dict(sets)
        else:save(reg,dict(sets))
        for name,jobs in sets:
            rows=test(name,jobs,LAST[len(SOURCES):])
            if name=='held40':validate_pairs(rows)
            else:phasecheck(rows,{'check40':'earlyfixed','revise40':'frozenhigh','revise90':'regress'}[name])
            print(now(),name,'rows',len(rows),'pass',sum(r['pass_strict']for r in rows),
                 'uninterrupted',sum(fair(r) for r in rows),flush=True)
        save('delivery/balance.verified.json',dict(at=now(),state='drained',training=0))
