"""One frozen sequence. Active development only, no access to blind or learning data."""
from extend import prior_root,prior_row,same
from factor import P,pool,integrity,boot,save,read,sha,key,now,wave,sources
from allocation import Allocation
from collections import Counter
from random import Random
import json,sys,math,numpy as np
FULL=sources+['src/extend.py','src/reseat.py','src/midarc.py','src/contact.py','src/allocation.py','src/program.py']
PROFILES=['quiet','sustain','release','reverse']
TASKS=['pull60','push25','push15']
POLICIES=[('park','proposed'),('fixed','proposed'),('geometry','proposed'),
          ('whole','proposed'),('whole','noforce'),('wheels','proposed')]
def parent(task,i,profile):
    prefix='reactstatic' if task=='pull60' else 'devFixed'
    return prior_row(f'{prefix}-{task}-{i}-both-{profile}-p6')
def alter(c,tag,body,hand,**kw):
    return dict(c,group=tag,body=body,hand=hand,wheels=body not in ('park','stance'),posture=body not in ('park','wheels'),**kw)
def trialset():
    waves={}
    check=[]
    for task,i,p in [('push25',615,'reverse'),('push15',603,'quiet'),('pull60',617,'sustain'),
               ('pull60',619,'release'),('pull60',621,'reverse'),('pull60',622,'quiet')]:
        r=parent(task,i,p)
        check.append(alter(r['case'],'baseEq','fixed','baseline',reference=r['id']))
        if task=='pull60':
            d=prior_row(r['id'].replace('reactstatic','reactdepth'))
            check.append(alter(d['case'],'depthEq','fixed','depth',reference=d['id']))
        check.append(alter(r['case'],'pilotA','whole','proposed'))
    waves['equivalence']=check
    # Old 8*4 static & depth controls already exist at the pinned parent.
    for j in range(2):
        batch=[]
        for i in range(617+j*4,621+j*4):
            for p in PROFILES:
                c=parent('pull60',i,p)['case']
                for tag,h in [('Grip','proposed'),('Blind','noforce')]:
                    batch.append(alter(c,'hand'+tag,'fixed',h))
                batch.append(alter(c,'handBody','whole','proposed'))
        # Do not duplicate the four pilot arms. Record the alias in the pairing map.
        exists={key(dict(c,group='handBody')) for c in check if c['group']=='pilotA' and c['task']=='pull60'}
        batch=[c for c in batch if key(c) not in exists]
        Random(261217+j).shuffle(batch)
        waves['legacy'+str(j)]=batch
    for i in range(8):
        arr=[]
        for a,task in enumerate(TASKS):
            k=901+8*a+i
            base=parent(task,{'pull60':617,'push15':601,'push25':609}[task],'quiet')['case']
            rng=Random(621616000+k)
            u=lambda x,y:round(rng.uniform(x,y),7)
            # Cover both short and late plateaus. The same plant realization is used for every method.
            fc=[.26,.74,1.04,.44,.82,1.18,.53,1.11][i]
            mag=[1.05,1.45,1.75,2.05,1.33,1.52,2.45,2.02][i]
            onset=[1.70,4.5,2.7,5.9,3.1,6.,2.8,4.2][i]
            e=dict(slot=k,split='development16B',mass_scale=u(.8,1.64),friction_Nm=round(fc+u(-.07,.07),7),
                damping_Nms=u(.23,.57),wheel_mu=u(.74,1.12),finger_mu=u(.78,1.13),dx=u(-.014,.014),dy=u(-.014,.014),
                yaw_deg=u(-1.85,1.85),torque_Nm=round(mag+u(-.085,.085),7),
                onset=10*round(50*(onset+u(-.14,.14))),ramp=10*rng.randint(6,16),duration=10*rng.randint(47,86),
                slow_fall=10*rng.randint(53,91),delay=(k+2)%4,blind_sensor_seed=16291600+k,sigma_N=u(.035,.113),bias_N=u(-.115,.115))
            for p in PROFILES:
                for n,(body,hand) in enumerate(POLICIES):
                    arr.append(alter(base,'joint'+str(n),body,hand,env=e,profile=p))
        Random(27316+i).shuffle(arr)
        waves['joint%02d'%(i+1)]=arr
    return waves
def confirm(r):
    c=r['case']
    assert r['contact']['hand']==c['hand'] and r['allocation']['body']==c['body']
    assert r['profile']!='quiet' or r['applied_peak_Nm']==0
    assert r['task']=='pull60' and c['length']==-.06 or r['task']!='pull60' and c['length']==.035
    if r['open_steps']:assert r['prefix'] and r['opening'] and r['allocation']['ticks']>0
    z=P('decisions')/(r['id']+'.npz')
    assert sha(z.read_bytes())==r['decision_sha']
    if r['env']<900:same(r,parent(r['task'],r['env'],r['profile']))
    if c.get('reference'):
        same(r,prior_row(c['reference']),['digest','steps','failure','contact_trace_sha','physical_sha','trace_sha'])
def pairs(rows):
    by={}
    for r in rows:by.setdefault(r['env'],{}).setdefault(r['group'],{})[r['profile']]=r
    reached=0;early=0
    for i,laws in by.items():
        assert len(laws)==len(POLICIES)
        a=next(iter(laws.values()))['quiet']
        for law,profiles in laws.items():
            assert set(profiles)==set(PROFILES)
            for r in profiles.values():same(r,a,['initial','prefix','opening','task'])
            b=profiles['release']
            for k in ('sustain','reverse'):
                r=profiles[k];assert r['branch']==b['branch']
                if b['branch'] is None:assert all(r[x]==b[x] for x in ('digest','steps','failure'))
            if b['branch'] is None:early+=1
            else:reached+=1
    return dict(roots=len(by),branches=reached,early=early)
def main(freeze=False):
    integrity()
    assert read(prior_root/'delivery/closed.json')['verified_new_receipts']==1069
    waves=trialset()
    ids=[key(c) for a in waves.values()for c in a]
    assert len(set(ids))==len(ids)==684
    reg=dict(version=pool.stamp(FULL)[0],hashes={k:sha(json.dumps(v,sort_keys=True).encode()) for k,v in waves.items()},
        sizes={k:len(v) for k,v in waves.items()},controllers=POLICIES,old=92,replays=10,development=True,training=False)
    dest=P('delivery/registry.json')
    if dest.exists():assert read(dest)==json.loads(json.dumps(reg))
    else:save(dest,reg)
    print(now(),reg['sizes'],flush=True)
    if freeze:return
    with pool.restrict():
        boot(Allocation)
        for name,jobs in waves.items():
            assert pool.stamp(FULL)[0]==reg['version']
            records=wave(name,jobs,FULL,confirm)
            if name.startswith('joint'):
                result=pairs(records.values())
                result['passed']=dict(Counter(r['group'] for r in records.values() if r['pass_strict']))
                result['total']=len(records);result['at']=now()
                save('delivery/'+name+'.pairs.json',result)
                print(result,flush=True)
        save('delivery/program.done.json',dict(at=now(),verified=len(ids),training=0))
if __name__=='__main__':main(sys.argv[1:]==['--freeze'])
