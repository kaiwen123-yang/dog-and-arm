"""Independent local test of a frozen early-interpolation control, plus regression and parked comparator."""
from phase92 import *
FRESH=PHASE+['src/fresh92.py']
def panel():
    jobs=[]
    for i in range(401,413):
        parent=92 if i<407 else 93
        g=Random(13180000+i)
        j=task('frozen90',parent);e=dict(j['env'])
        for key,b in [('dx',.003),('dy',.003),('yaw_deg',.55),('mass_scale',.065),
                     ('damping_Nms',.035),('finger_mu',.04),('wheel_mu',.05),('friction_Nm',.03)]:
            e[key]=round(e[key]+g.uniform(-b,b),7)
        e.update(slot=i,blind_sensor_seed=5913000+i,delay=g.choice([0,1,2,3]),
                 sigma_N=round(g.uniform(.03,.12),7),bias_N=round(g.uniform(-.12,.12),7),split='high_holdout'+str(parent))
        jobs.extend([dict(j,env=e),dict(entry(parent,style='smooth',group='frozenhigh'),env=e)])
    return jobs
if __name__=='__main__':
    with restrict():
        boot(Release)
        for k,h in load('delivery/advance.plan.json')['sources'].items():
            assert sha(Path(k).read_bytes())==h
        p=panel()
        arm=[dict(r,group='armhigh',wheels=False,posture=False) for r in p[1::2]]
        regress=[alt(j,'regress') for j in prior90()]
        for sample in p[1::2]+regress:
            for key in ('opts','adjust','release','length','posture','wheels'):
                assert sample[key]==load('delivery/advance.plan.json')['jobs'][0][key]
        reg=Path('delivery/fresh-frozen.json')
        planned=dict(new=p,arm=arm,old=regress)
        if reg.exists():assert load(reg)==planned
        else:save(reg,planned)
        paired_runs=test('fresh',p,FRESH[len(SOURCES):])
        validate_pairs(paired_runs)
        comp=test('regress',regress,FRESH[len(SOURCES):])
        for r in comp:
            b=load(REF/'receipts'/(r['id'].replace('regress-','final-')+'.json'))
            assert all(r[k]==b[k] for k in ('initial','opening','prefix'))
        cases=test('armhigh',arm,FRESH[len(SOURCES):])
        phasecheck(cases,'frozenhigh')
        save('delivery/fresh.verified.json',dict(at=now(),stage='complete',matched=12,regressed=12,same_arm=12))

