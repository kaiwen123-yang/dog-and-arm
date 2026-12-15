"""Locked 0.35 mm late correction. No tuning on the 201-212 confirmation rows."""
from reserve90 import *
FINAL=dict(RULE,extra=.35)
INPUTS=RECORD+['src/confirm90.py']
def independent():
    # Fresh independent draws from the SAME local development box, including noise seeds.
    # Disjoint from the prior draws and from the prior angular/friction studies.
    result=[]
    for i in range(201,213):
        g=Random(8300000+i)
        u=lambda a,b:round(g.uniform(a,b),7)
        v=make('control',{})
        e=v['env']
        e.update(slot=i,blind_sensor_seed=6109000+i,split='near90_confirm',
            dx=round(e['dx']+u(-.004,.004),7),dy=round(e['dy']+u(-.004,.004),7),
            yaw_deg=round(e['yaw_deg']+u(-.65,.65),7),mass_scale=u(1.,1.2),
            damping_Nms=u(.44,.55),wheel_mu=u(.80,.94),finger_mu=u(.88,1.03),
            friction_Nm=u(.6728,.7928),delay=g.choice([0,1,2]),sigma_N=u(.04,.09),bias_N=u(-.12,.12))
        result.extend([v,dict(v,group='final',opts=FINAL.copy())])
    return result
if __name__=='__main__':
    with restrict():
        setup(Reserve)
        for k,h in load('delivery/small.plan.json')['sources'].items():assert sha(Path(k).read_bytes())==h
        assert load('delivery/small.plan.json')['jobs'][0]['opts']==FINAL
        spec=independent()
        assert len({j['env']['slot'] for j in spec})==12
        tasks=matrix('repeat',FINAL)
        cases=[case('retake',i,FINAL) for i in (101,107,108,109,110,111,112)]
        batches=[('repeat',tasks),('confirm',spec),('retake',cases)]
        p=Path('delivery/confirmation_design.json')
        reg=dict(choices=FINAL,batches=dict(batches))
        if p.exists():assert load(p)==reg
        else:save(p,reg)
        for stage,jobs in batches:
            rows=runset(stage,jobs,INPUTS)
            if stage=='confirm':verify(stage,rows)
            else:
                check(stage,rows)
                if stage=='repeat':
                    old=load('receipts/small-pull60-90-both-quiet-p6.json')
                    assert all(rows[0][k]==old[k] for k in ('digest','trace_sha','physical_sha'))
                else:paircheck(stage,rows)
        save('delivery/confirm.done.json',dict(at=now(),status='end of finite comparisons'))
