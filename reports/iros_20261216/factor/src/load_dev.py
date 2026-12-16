"""Blocked D54 development. P6 rule controls, independent of the next confirmation panel."""
from factor import wave, sources, pool, boot, plan, key, P, read, save, old, same, now, integrity
from adaptive import Adaptive
from collections import Counter
import random,sys,json,hashlib,os
FILES=sources+['src/adaptive.py','src/load_dev.py']
POLICIES={'devStation':'station_feedback','devFixed':'fixed_path_feedback','devGeo':'geometric_trigger',
           'devMotion':'motion_only_trigger','devContact':'contact_trigger'}
TASKS=['push15','push25','pull60']
PROFILES=['quiet','sustain','release','reverse']
TEMPLATES=read(old/'delivery/balance_plan.json')['check40']
def template(task):
    push=task.startswith('push')
    c=next(x for x in TEMPLATES if x['task']==('push25' if push else 'pull60'))
    assert c['length']==(.035 if push else -.06) and not c['path']
    return dict(c,task=task,dr='both')
def channel(task,i):
    # Structured spread of mass, friction, opposing load, timing and chip latency.
    # All four profiles under one root share the same nuisance parameters.
    idx=601+TASKS.index(task)*8+i
    r=random.Random(202612160000+idx)
    u=lambda a,b:round(r.uniform(a,b),7)
    friction=[.22,.67,1.03,.44,.83,1.20,.58,.98][i]
    tau=[.88,1.26,1.55,1.83,.98,1.37,2.24,1.82][i]
    return dict(slot=idx,split='development16',mass_scale=u(.80,1.65),friction_Nm=round(friction+u(-.055,.055),7),
        damping_Nms=u(.22,.54),wheel_mu=u(.77,1.13),finger_mu=u(.83,1.13),dx=u(-.012,.012),dy=u(-.012,.012),
        yaw_deg=u(-1.7,1.7),torque_Nm=round(tau+u(-.07,.07),7),onset=10*r.randint(72,230),
        ramp=10*r.randint(7,18),duration=10*r.randint(44,95),slow_fall=10*r.randint(48,86),delay=(idx+1)%4,
        blind_sensor_seed=9500000+idx,sigma_N=u(.03,.105),bias_N=u(-.11,.11))
def panel():
    blocks={}
    for i in range(8):
        jobs=[]
        for task in TASKS:
            env=channel(task,i)
            for p in PROFILES:
                for group,policy in POLICIES.items():
                    rolling=policy!='station_feedback'
                    c=dict(template(task),env=env,group=group,policy=policy,wheels=rolling,posture=rolling,profile=p)
                    jobs.append(c)
        random.Random(390721+i).shuffle(jobs)
        blocks['load%02d'%(i+1)]=jobs
    assert len(set(key(c) for a in blocks.values() for c in a))==480
    assert len(set(c['env']['blind_sensor_seed'] for a in blocks.values() for c in a))==24
    return blocks
def controls():
    output={}
    for base in ['check40-push25-40-nominal-quiet-p6','check40-pull60-93-both-quiet-p6']:
        for group in ('devFixed','devStation'):
            roll=group=='devFixed'
            a=old/'receipts'/(base+'.json') if roll else P('receipts')/('cmp40w0p0-'+base.split('-',1)[1]+'.json')
            r=read(a)
            c=dict(r['case'],policy=POLICIES[group],group='equiv'+group[3:])
            output[key(c)]=(c,r)
    return output
def check(r):
    assert r['adaptive']['policy']==r['case']['policy']
    assert r['profile']!='quiet' or r['applied_peak_Nm']==0
    assert r['case']['length']==(-.060 if r['task']=='pull60' else .035)
    if r['open_steps']:assert r['prefix'] and r['opening']>0 and r['obs_count']>0
def compare(name,rows):
    count=Counter(); available=0; ind=0
    for task in TASKS:
        sub=[r for r in rows.values() if r['task']==task]
        assert len(sub)==20
        for r in sub:same(r,sub[0],('prefix','opening','initial'))
        for policy in POLICIES.values():
            g={r['profile']:r for r in sub if r['case']['policy']==policy}
            assert len(g)==4
            cases=[g[k]for k in ['release','sustain','reverse']]
            b=cases[0]
            for r in cases[1:]:
                assert r['case']['env']==b['case']['env']
                same(r,b,('branch','off_tick'))
            if b['branch'] is None:
                for r in cases[1:]:same(r,b,('digest','failure','steps'))
            else:available+=1
            if len({r['digest'] for r in cases})>1:ind+=1
        for r in sub:
            count[r['group']]+=int(r['pass_strict'])
    save('delivery/'+name+'.pairs.json',dict(stage=name,prefixes_verified=3,branches_reached=available,
        branch_sets=15,branch_sets_distinct=ind,success=count,at=now()))
def registry():
    x=panel()
    info=dict(rng='202612160000+slot',slots=list(range(601,625)),state='development',confirmed=False,training=False,
        input_sha256=hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest(),
        blocks={n:dict(count=len(jobs),roots=sorted(set(c['env']['slot']for c in jobs))) for n,jobs in x.items()})
    p=P('delivery/load_registry.json')
    if p.exists():assert read(p)==info
    else:save(p,info)
    return x
def main():
    integrity()
    assert read('delivery/factor.done.json')['state']=='verified'
    with pool.restrict():
        boot(Adaptive)
        all_jobs=registry()
        eq=controls()
        def equal(r):
            check(r)
            same(r,eq[r['id']][1],['initial','opening','prefix','digest','physical_sha','trace_sha','contact_trace_sha','failure','pass_strict','steps'])
        wave('equiv',[v[0]for v in eq.values()],FILES,equal)
        for name,jobs in all_jobs.items():
            results=wave(name,jobs,FILES,check)
            compare(name,results)
        save('delivery/load.done.json',dict(at=now(),state='verified',cases=480,replays=4,training=0))
if __name__=='__main__':
    if sys.argv[1:]==['--freeze']:
        integrity()
        print('frozen',sum(map(len,registry().values())),flush=True)
    else:main()
