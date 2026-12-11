"""Review a consistent ledger snapshot and actual checkpoints without changing the queue."""
from scripts.mm10.runtime10 import *
from scripts.mm10.daily import storage
from scripts.mm10.graph10 import OLD,FORCE
from scripts.mm10 import rl10
from scripts.mm09 import student as old
import numpy as np,torch
from statistics import median
def verified():
    q=db();q.db.execute('begin')
    attempts=q.db.execute('select rowid,body,digest,confirmed from receipts order by rowid').fetchall()
    leased=q.active();caps={k:q.balance(k) for k in CAPS}
    jobs={k:(state,json.loads(spec)) for k,state,spec in q.db.execute('select job,state,spec from jobs')}
    q.db.commit();ts=now();used=Counter();units=Counter();errors=[];verified=set();flights=[];running=Counter();details={}
    for ix,b,h,sent in attempts:
        assert hashlib.sha256(b).hexdigest()==h
        a=json.loads(b);k=a['job'];state,j=jobs[k];used[a['pool']]+=a['paid']
        if a['verdict']=='done':
            f=path(k)/'result.json';r=row(k)
            assert k not in verified and a['token']==r['token'] and r['id']==j['identity'] and r['paid']==a['paid']
            assert r['steps']<=10*r['paid'] and not r.get('physical_commands')
            verified.add(k)
        else:
            f=path(k)/(a['token']+'.fault.json');r=read(f)
            errors.append(dict(job=k,paid=a['paid'],reason=r['reason'],verdict=a['verdict']))
        assert sha(f)==a['evidence_sha']
        for col in ('steps','updates','imagined','warp_steps'):units[col]+=r.get(col,0)
    assert all(used[p]==v[1] and v[1]+v[2]<=v[0] for p,v in caps.items())
    assert len(verified)==sum(s=='done' for s,j in jobs.values())
    assert len(leased)==len({k for k,t,w in leased})
    assert sum(jobs[k][1]['bound'] for k,t,w in leased)==sum(x[2] for x in caps.values())
    for k,tok,owner in leased:
        j=jobs[k][1];p=path(k)/'progress.json'
        if not p.exists():continue
        a=read(p)
        if (path(k)/'result.json').exists() and read(path(k)/'result.json')['token']!=tok:continue
        v=min(a.get('paid',0),j['bound']);running['native']+=v
        if j['kind']=='rl_train' and (path(k)/'resume.pt').exists():
            b=torch.load(path(k)/'resume.pt',map_location='cpu',weights_only=False)
            model=rl10.actor();model.load_state_dict(b['actor']);world=rl10.wm();world.load_state_dict(b['world'])
            assert b['seed']==j['seed'] and b['paid_to']>=a['cumulative'] and b['opt']['state']
            opt=torch.optim.Adam(model.parameters());opt.load_state_dict(b['opt'])
            rng=np.random.default_rng();rng.bit_generator.state=b['rng']
            torch.Generator().set_state(b['torch'])
            assert torch.isfinite(model(torch.zeros(1,rl10.N))).all()
            last=b['history'][-1];f=path(k)/('transitions-%d.npz'%last['end'])
            assert sha(f)==last['sha256']
            with np.load(f) as z:
                assert np.all(z['dt']>0) and np.all(z['dt']<=.02000001)
                assert np.isfinite(z['next_obs']).all()
                assert not np.any(np.all(z['next_obs']==z['obs'],axis=1))
                good=~(z['terminated'][:-1]|z['truncated'][:-1])
                assert np.allclose(z['next_obs'][:-1][good],z['obs'][1:][good])
                assert np.max(np.abs(z['requested'][:,:2]-z['applied'][:,:2]))<=.20
            flights.append(dict(job=k,owner_live=alive(json.loads(owner)),paid_checkpoint=b['paid_to'],updates=a['updates'],imagined=a['imagined'],
                blocks=len(b['history']),latest_gate=last['gates'][:1],latest_digest=last['sha256']))
    legacy=[k for k in verified if k in OLD]
    assert len(OLD)==776
    for k,t in OLD.items():assert jobs[k][1]['spec']==matrix.asdict(t)
    cohorts={}
    for k in verified:
        if k.startswith(('fit_factor_','match-m10-')):
            r=row(k);m,b=old.check(locked(k,'deploy.pt'),r['actor_sha']);assert b['updates']==16384
            p=torch.load(locked(k,'resume.pt'),weights_only=False,map_location='cpu')
            assert p['optimizer']['state'] and p['rng'] is not None
            cohorts[k]=dict(actor=r['actor_sha'],samples=r['sampled'],updates=r['updates'],cohort=r['cohort'])
    sections={}
    for label,mask in [
        ('B1-template',lambda k:k.startswith('b1-template-')),('B1-strict',lambda k:k.startswith('b1-strict-')),
        ('B1-servo',lambda k:k.startswith('b1-servo-')),('B1-residual',lambda k:k.startswith('b1-residual-')),
        ('legacy-reload-raw',lambda k:k.startswith('eval_reloaded_') and '_raw_' in k),
        ('legacy-reload-hold',lambda k:k.startswith('eval_reloaded_') and '_hold_' in k),
        ('matched',lambda k:k.startswith('matched-')),('confirmed',lambda k:k.startswith('confirm-'))]:
        rows=[row(k) for k in verified if mask(k)]
        sections[label]=dict(n=len(rows),full=sum(bool(a['full_from_start']) for a in rows),grips=sum(bool(a['new_grip']) for a in rows),
           settled=sum(a['events']>=2 and a['inherited']<2 for a in rows),early=sum(a.get('early',False) for a in rows),
           parents=len({a['draw'] for a in rows}),failures=Counter(a['failure'] for a in rows if a['failure']))
    paired=[]
    for i in FORCE:
        vals=[row(f'force-{z}-{i:03}') for z in range(3)]
        assert len({a['draw'] for a in vals})==1 and all(a['inherited']==3 for a in vals)
        paired.append(dict(i=i,task=vals[0]['task'],results=[{k:a.get(k) for k in ('outcome','angle_deg','at_angle','peak_phase','force_peak','failure','steps','paid')} for a in vals]))
    groups=[[a['results'][z] for a in paired] for z in range(3)]
    force=[dict(n=16,advance=sum(a['outcome']=='pass' for a in z),median_angle=median(a['angle_deg'] for a in z),median_peak=median(a['force_peak'] for a in z)) for z in groups]
    history={v:[sum(row(f'history-{v}-{m}-{i:02}')['outcome']=='pass' for i in range(32)) for m in range(4)] for v in ['V2','V3']}
    views=[row(k) for k in verified if k.startswith('view-')]
    scores=Counter((v['task'],v['yaw'],v['dist']) for v in views if v.get('frames'))
    splits=[row(k) for k in verified if k.startswith('features-') and k[9:].isdigit()]
    counts=Counter(jobs[k][1]['kind'] for k in verified)
    report=dict(at=ts,run='MM10-replan-D54',policy='native 3.3.0',attempts=len(attempts),confirmed=sum(a[-1] for a in attempts),
        complete=len(verified),registered=len(jobs),state=Counter(s for s,j in jobs.values()),errors=errors,active=len(leased),
        legacy776=len(legacy),legacy_types=Counter(OLD[k].lane for k in legacy),legacy_identity=key([matrix.asdict(t) for t in OLD.values()]),
        charged=sum(used.values()),held=sum(a[2] for a in caps.values()),known_inflight_min=running['native'],caps=caps,
        settled_units=units,completed_kinds=counts,live_RL_reloaded=flights,models=cohorts,
        engineering=sections,force=force,paired=paired,history=history,codec=read(R/'events/history-gate.json'),repaired=read(R/'events/codec-v2.json'),
        views=dict(processed=len(views),parents=len({v['draw'] for v in views if v.get('frames')}),active_cells=len(scores),min_count=min(scores.values()) if scores else 0,
          old_trajectories=sum(a['trajectories'] for a in splits)),warp=read(R/'events/warp-verdict.json'),storage=storage(),hardware=0)
    write(R/'audit/current.json',report)
    print(json.dumps({k:report[k] for k in ('at','attempts','confirmed','complete','registered','state','errors','active','legacy776','legacy_types','charged','held','known_inflight_min','settled_units','completed_kinds','force','history','views')},ensure_ascii=False))
    print('live RL',[(a['job'],a['paid_checkpoint'],a['updates'],a['imagined']) for a in flights])
    print('paired reload',len(cohorts),'storage',report['storage'])
if __name__=='__main__':verified()
