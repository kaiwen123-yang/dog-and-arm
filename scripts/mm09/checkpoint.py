"""Read one consistent SQLite snapshot, then verify immutable node, cost and media evidence."""
from scripts.mm09.common import *
from scripts.mm09.worker import verify
from collections import Counter,defaultdict
import math
def checkpoint():
    q=db()
    q.db.execute('begin')
    clock=now();hist=list(q.db.execute('select rowid,body,digest,confirmed from receipts order by rowid'))
    balances=budgets(q);jobs=dict(q.db.execute('select job,state from jobs'))
    openings=list(q.db.execute('select name from openings'));leases=q.active()
    counts=Counter(jobs.values());q.db.commit();q.close()
    rows={};cost=Counter();uncertain=Counter();substeps=0;failed=Counter();charged=Counter();known=Counter()
    for seq,raw,h,uploaded in hist:
        assert hashlib.sha256(raw).hexdigest()==h
        receipt=json.loads(raw);k=receipt['job'];token=receipt['token'];p=receipt['pool']
        charged[p]+=receipt['paid'];charged['rl']+=receipt.get('secondary',0)
        if receipt['verdict']!='done':
            f=dst(k)/(token+'.fault.json');assert sha(f)==receipt['evidence_sha']
            a=read(f);failed[a['sig']]+=1
            if a.get('uncertain'):uncertain[p]+=a['paid']
            continue
        assert k not in rows and sha(dst(k)/'result.json')==receipt['evidence_sha']
        r=result(k);verify(r)
        assert r['token']==token and r['paid']==receipt['paid']
        rows[k]=r;known[p]+=r['paid'];known['rl']+=r['secondary']
        if p in P['lanes'] or p in C['native_conditional'] or p=='confirm':substeps+=r['steps']
    assert all(charged[k]==v['paid'] and charged[k]+v['held']<=v['cap'] for k,v in balances.items())
    assert len(rows)==counts['done'] and len(set(k for k,t,o in leases))==len(leases)
    native_pools=[*P['lanes'],*C['native_conditional'],'confirm']
    def stats(prefix):
        a=[x for k,x in rows.items() if k.startswith(prefix+'-') and x['kind']=='native']
        return dict(n=len(a),events2=sum(r['events']>=2 and r['inherited']==0 for r in a),full=sum(r['full_from_start'] for r in a),
                    grip=sum(r['new_grip'] for r in a),failures=dict(Counter(r['failure'] for r in a if r['failure'])),
                    parents=len({r['draw'] for r in a}),pulses=sum(r['pulses']>0 for r in a),valid=sum(r['valid'] or 0 for r in a))
    def isheavy(k):return read(dst(k)/'job.json').get('heavy',False) if (dst(k)/'job.json').is_file() else False
    samples=[json.loads(l) for l in (R/'queue/resources.jsonl').read_text().splitlines()]
    s=samples[-1]
    sampled=set(k for x in samples for k in x['running'])
    heavy={k for k in sampled if isheavy(k)}
    v=[x for x in samples if x['cpu'] is not None and x['gpu']]
    models={k:dict(sha=x['actor_sha'],updates=x.get('updates'),sampled=x.get('sampled'),rate=x.get('rate'),wins=x.get('wins')) for k,x in rows.items() if x['kind'] in ('fit','visionfit','ppo')}
    eligible=[x for x in rows.values() if x['kind']=='video']
    assert all(r['decoded']==r['frames']>0 and not r['audio'] for r in eligible)
    return dict(as_of=clock,verified=now(),run=ID,boot=BOOT,host=HOST,tmux=P['background']['session'],
        head=git('rev-parse','HEAD'),latest_push=read(R/'outbox/last.json'),protocol=REG,cases_verified=len(rows),
        attempts_verified=len(hist),pending=sum(not a[3] for a in hist),state=dict(counts),failures_by_signature=failed,
        limits=balances,reserved_unknown=uncertain,native_completed_decisions=sum(known[k] for k in native_pools),
        native_completed_substeps=substeps,optimizer_and_warp={k:known[k] for k in ['student','vision','warp','rl']},
        active_at_snapshot=[k for k,t,o in leases],resources=dict(sample_at=s['at'],cpu=s['cpu'],gpu=s['gpu'],current=s['memory']['current'],
        anon=s['memory']['stat']['anon'],events=s['memory']['events'],disk_free_GiB=s['disk_GiB'],ramp=sorted(set(r['gpu_slots'] for r in samples)),
        simultaneous_heavy=max(sum(k in heavy for k in x['running']) for x in samples),peak_memory_MiB=max(x['gpu']['used_MiB'] for x in v)),
        native_groups={prefix:stats(prefix) for prefix in ('clean','dagger','dart','codec-A','codec-B','codec-Bcmd','codec-T','hybrid','visible','estimated','E0-none','E0-xy','E0-yaw','E0-both','fusion-filter','fusion-front','fusion-lidar','reacquire','contact')},
        conditional_cases=len([k for k in rows if k.startswith('fork-')]),models=models,
        panels={p.stem:read(p) for p in (R/'decisions').glob('*.json') if not p.stem.startswith('film-')},
        comparison=row_subset(rows['pair-compare']),videos_verified=len(eligible),independent_openings=openings,actual_motion=0,
        final_cases=sum(r.get('split')=='final' for r in rows.values()),held_out_not_used_for_selection=True)
def row_subset(r):return {k:r[k] for k in ('windows','passed','max_tcp_mm')}
if __name__=='__main__':
    s=checkpoint()
    p=R/'audit'/('snapshot-'+s['as_of'][11:19].replace(':','')+'.json')
    write(p,s)
    print(p)
    print({k:s[k] for k in ['as_of','cases_verified','attempts_verified','native_completed_decisions','native_completed_substeps','optimizer_and_warp','videos_verified','state']})
