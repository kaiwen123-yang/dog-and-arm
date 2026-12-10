"""Recompute MM07 metrics from published evidence, without simulator imports."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import json, hashlib, argparse, re, statistics as st

BASE = Path(__file__).resolve().parents[2]
P = BASE/'results/multimodal/mm07_20261203'
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--prior',type=Path,help='optional 7121c90d cases.jsonl')
ap.add_argument('--out',type=Path,default=BASE/'results/planning/mm08_20261210/audit.json')
args=ap.parse_args()
def read(s):return json.loads((P/s).read_text())
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)
def groups(items,key):
    d=defaultdict(list)
    for r in items:d[str(key(r))].append(r)
    return dict(sorted(d.items()))
def why(r):return (r.get('first_failure') or {}).get('reason','none')
def new(r,i):return r['inherited_events']<=i<r['ordered_event_count']
def stats(items):
    return dict(n=len(items),new_events=[sum(new(r,i) for r in items) for i in range(12)],
                success=sum(r['success'] for r in items),frame0_full=sum(r['frame0_full'] for r in items),
                first_failures=dict(Counter(map(why,items))))
def by(items,fn):return {k:stats(v) for k,v in groups(items,fn).items()}
def band(items):
    a=[r for r in items if why(r)=='timeout:reach_handle']
    res={'n':len(a),'within_15mm':0}
    for k,v in groups(a,lambda r:r['side']).items():
        ref=80 if k=='pull' else 105
        d=[r['first_failure']['tcp_handle_m']*1000 for r in v]
        res[k]=dict(n=len(v),tcp_mm_median=st.median(d),within_15mm=sum(abs(z-ref)<=15 for z in d))
        res['within_15mm']+=res[k]['within_15mm']
    for k in ('base_speed_m_s','jaw_m','station_error_m'):
        res['median_'+k]=st.median(r['first_failure'][k] for r in a)
    return res
a=list(rows(P/'cases.jsonl'));n={r['id']:r for r in a}
assert len(n)==len(a)==len({r['source'] for r in a})
assert all(len(r['events'])==r['ordered_event_count']==r['inherited_events']+r['suffix_events'] for r in a)
m=read('manifest.json');b=read('budget.json')['roles'];pan=read('panels.json')
out=dict(source='77a5b9d3ff68c0b93a5355285a4df1eeca489d07',case_count=len(a),
    formal_judge=hashlib.sha256((BASE/'learning/multimodal/judge.py').read_bytes()).hexdigest(),
    event_order=['approach_base','settle','reach_handle','grasp','open','hold','release','retreat_arm','post_release_hold','stow','retreat_base','final'],
    semantics='new_events excludes events inherited at reset. Cases may repeat across packages, rungs and panels.',
    by_controller=by(a,lambda r:r['controller']),by_role=by(a,lambda r:r['role']))
assert out['formal_judge']==m['identity']['formal']['judge_sha256']
if args.prior:
    old={r['id']:r for r in rows(args.prior)}
    out['prior']=dict(commit='7121c90d8cad22263d87f91bac4913be855c5289',n=len(old),removed=len(old.keys()-n.keys()),
        changed=sum(old[k]!=n[k] for k in old.keys()&n.keys()),added=by([n[k] for k in sorted(n.keys()-old.keys())],lambda r:r['id'].rsplit('/',1)[0]))
panel=[r for r in a if r['id'].startswith('panels/')];final=[r for r in panel if r['split']=='final_test']
out['final_split']=m['draw_panels']['panels']['final_test']; out['final_by_family']=by(final,lambda r:r['id'].split('/')[1])
out['final_by_package']={}
for k,v in groups(final,lambda r:r['id'].rsplit('/',1)[0]).items():
    _,f,s,u,_=k.split('/');g=read('gates/final-'+f+'-'+s+'.json')['candidate']
    assert g['updates']==int(u[1:]) and {r['actor_sha'] for r in v}=={g['sha256']}
    assert len(v)==pan[k]['unique_draws']==pan[k]['n']==100
    out['final_by_package'][k]=dict(**stats(v),sha256=g['sha256'],by_task=by(v,lambda r:r['side']+str(r['goal'])))
def signature(r):
    fields=[r['side'],r['goal'],r['events'],r['first_failure'],r['paid_substeps']]
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()
out['dart_repetition']={}
for k,v in groups([r for r in a if r['controller']=='dart' and r['inherited_events']],lambda r:r['inherited_events']).items():
    out['dart_repetition'][k]=dict(n=len(v),distinct_receipt_patterns=len(set(map(signature,v))),
        progressed_patterns=len({signature(r) for r in v if r['suffix_events']}))
out['dart_grip_exits']=[dict(id=r['id'],task=r['side']+str(r['goal']),fingerprint=signature(r),
    delay_after_grip_ms=2*(r['first_failure']['step']-r['events'][3]['end_step']),
    terminal=r['first_failure']) for r in a if r['controller']=='dart' and new(r,3)]
out['final_reach_exits']=[dict(id=r['id'],task=r['side']+str(r['goal']),terminal=r['first_failure']) for r in final if new(r,2)]
out['settle_quality']={}
for family in ['A','C']:
    q=[r['events'][1] for r in final if r['id'].startswith('panels/'+family+'/') and new(r,1)]
    out['settle_quality'][family]={k:dict(median=st.median(z[k] for z in q),p95=st.quantiles([z[k] for z in q],n=20,method='inclusive')[-1]) for k in ['station_error_m','time_s','heading_error_deg','base_speed_m_s']}
pairs=[(r,n[r['id'].replace('/fast/','/dev128/')]) for r in panel if '/fast/' in r['id'] and r['id'].replace('/fast/','/dev128/') in n]
out['repeated_fast_dev']=dict(n=len(pairs),same_actor=sum(x['actor_sha']==y['actor_sha'] for x,y in pairs),
    same_revision=sum(x['source_revision']==y['source_revision'] for x,y in pairs),
    mismatched_event_counts=[x['id'] for x,y in pairs if x['ordered_event_count']!=y['ordered_event_count']],
    same_revision_mismatches=sum(x['source_revision']==y['source_revision'] and x['ordered_event_count']!=y['ordered_event_count'] for x,y in pairs),
    paid_fast=sum(x['paid_decisions'] for x,y in pairs),basis='paired by package, split and draw index, not proof that hidden/inference batching is identical')
out['panels']=by(panel,lambda r:r['id'].rsplit('/',1)[0])
for k,v in out['panels'].items():
    assert v['n']==pan[k]['n'] and v['new_events'][:2]==[pan[k]['reached'],pan[k]['settled']]
out['late_AC_panels']=band([r for r in panel if r['id'].split('/')[1] in 'AC' and int(r['id'].split('/')[3][1:])>=131072])
out['final_AC']=band([r for r in final if r['id'].split('/')[1] in 'AC'])
out['dart_by_inherited']=by([r for r in a if r['controller']=='dart'],lambda r:r['inherited_events'])
out['L1_clean']=stats([r for r in a if r['id'].startswith('L1/') and r['controller']=='teacher'])
out['L3_shifted']=stats([r for r in a if r['id'].startswith('L3/views')])
out['diagnostics']=by([r for r in a if r['role']=='diagnostics'],lambda r:r['id'].split('/')[1]+'/'+r['id'].rsplit('-',1)[1])
out['engineering']=by([r for r in a if r['controller']=='engineering-sensors'],lambda r:r['id'].rsplit('/',1)[0])
out['contact']={}
for k,v in groups([r for r in a if r['controller']=='contact'],lambda r:r['id'].split('/',2)[2].split('-',1)[1]).items():
    d=[r['physical_quality']['open_hold_peak_N'] for r in v]
    out['contact'][k]=dict(**stats(v),open_hold_median_N=st.median(d),open_hold_max_N=max(d),over_5N=sum(z>5 for z in d))
c=read('gates/development-criterion-interpretation.json')
out['functional']=dict(validated_cells=[read('development_criterion/%d/domain.json'%i)['validated_cells'] for i in range(4)],
    paired=c['paired'],known=c['known_denominator'],exact=sum(x['exact_formal_events_and_terminal'] for x in c['cases']),zero_physics=sum(not x['physics_steps'] for x in c['cases']))
out['warp']={k:dict(n=len(v),passed=sum(r['passed'] for r in v),max_root_p95_m=max(r['root_p95_m'] for r in v),max_force_gap_N=max(r['peak_force_delta_N'] for r in v)) for k,v in groups(read('L6/windows.json')['comparisons'],lambda r:r['pair']).items()}
out['budget']={k:dict(decisions=sum(r['exact'] for r in b.values() if r['kind']==k),substeps=sum(r['substeps'] for r in b.values() if r['kind']==k)) for k in ['native','warp']}
out['budget']['case_vs_native']={k:dict(receipted=sum(r['paid_decisions'] for r in a if r['role']==k),budget=v['exact']) for k,v in b.items() if v['kind']=='native'}
out['learners']={}
for k,v in m['learner_results'].items():
    t=sorted(v['rungs'],key=lambda r:r['updates'])
    if k.startswith('L3'):out['learners'][k]={r['updates']:r['offline'] for r in t};continue
    # Counters are rung-local when the sampler is rebuilt. Reject overlapping counters.
    target=sum(sum(r['sample_counts'].values()) for r in t)
    rec=dict(updates=t[-1]['updates'],counted_samples=target,cumulative_targets=t[-1]['targets'],rungs=len(t),
             seconds={j:sum(r['timing'][j] for r in t) for j in t[0]['timing']})
    if target==t[-1]['targets']:rec.update(prefix_per_target=sum(r['prefix_burn_rows'] for r in t)/target)
    out['learners'][k]=rec
assets=read('F/assets.json')['files']
out['asset_manifest']={k:dict(n=len(v),bytes=sum(r['bytes'] for r in v)) for k,v in groups(assets,lambda r:('perception' if '/L3/' in r['path'] else 'oracle')+'_deploy' if '/deploy-u' in r['path'] else 'other').items()}
out['asset_manifest']['scope']='Published index entries only, no proof of availability or dispensability.'
s=[r for r in rows(P/'resources/timeseries.jsonl') if 'cpu_stat' in r]
def usage(x):return int(re.search(r'usage_usec (\d+)',x['cpu_stat'])[1])/1e6
def stamp(x):return datetime.fromisoformat(x['at'])
periods=[];idle=[];off=[]
for prev,r in zip(s,s[1:]):
    start,end=stamp(prev),stamp(r);dt=(end-start).total_seconds()
    if dt<=0:continue
    cpu=(usage(r)-usage(prev))/dt
    periods.append((start,dt,cpu,prev))
    for target,flag in [(idle,cpu<.6 and prev['gpu_pct']<5),(off,prev['native_reserved']==prev['heavy_reserved']==0 and prev['gpu_pct']<5)]:
        if not flag:continue
        if target and target[-1][1]==start:target[-1][1]=end
        else:target.append([start,end])
def summarize(intervals):
    seconds=sum(x[1] for x in intervals)
    return dict(hours=seconds/3600,cgroup_busy_cores=sum(dt*c for _,dt,c,_ in intervals)/seconds,
        fraction_ge_12_cores=sum(dt for _,dt,c,_ in intervals if c>=12)/seconds,
        peak_gpu_GiB=max(r['gpu_MiB'] for *_,r in intervals)/1024,
        gpu_busy_mean_pct=sum(dt*r['gpu_pct'] for _,dt,c,r in intervals)/seconds,
        zero_reservation_h=sum(dt for _,dt,c,r in intervals if r['native_reserved']==r['heavy_reserved']==0)/3600,
        would_block_panel_h=sum(dt for _,dt,c,r in intervals if r['memory_current']+3.8*2**30>=.85*r['memory_limit'])/3600)
def long(z):return [[l.isoformat(),r.isoformat(),(r-l).total_seconds()/3600] for l,r in z if (r-l).total_seconds()>=3600]
out['resources']=dict(n=len(s),start=s[0]['at'],end=s[-1]['at'],max_gap_s=max(dt for _,dt,_,_ in periods),
    convention='cgroup usage diff, previous sample held for GPU and memory to next positive interval, day by start; host is shared',
    all=summarize(periods),by_day={k:summarize(v) for k,v in groups(periods,lambda x:x[0].date()).items()},
    idle_ge1h=long(idle),zero_reservation_low_gpu_ge1h=long(off),gpu_high_samples=sum(r['gpu_pct']>=90 for r in s),
    sole_pid37826_high=sum(r['gpu_pct']>=90 and list(r['gpu_pids'])==['37826'] for r in s))
def psi(r):return int(re.search(r'some .*?total=(\d+)',r['memory_pressure'])[1])
p0=[(i,j) for i,j in zip(s,s[1:]) if stamp(j)>stamp(i)]
z=[(i,j) for i,j in p0 if i['native_reserved']==i['heavy_reserved']==0]
out['resources']['cross_check']=dict(zero_reserved_would_block_3_8_GiB_h=sum((stamp(j)-stamp(i)).total_seconds()/3600 for i,j in z if i['memory_current']+3.8*2**30>=.85*i['memory_limit']),
  psi_some_negative_deltas=sum(psi(j)<psi(i) for i,j in p0),
  psi_some_positive_delta_sec=sum(max(0,psi(j)-psi(i)) for i,j in p0)/1e6,
  psi_some_positive_delta_zero_reserved_sec=sum(max(0,psi(j)-psi(i)) for i,j in z)/1e6)
out['oracle_grasp_end']=dict(timeout_jaw_over_60mm=sum(r['controller']=='oracle' and why(r)=='timeout:grasp' and r['first_failure']['jaw_m']>.060 for r in a))
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Reviewed',len(a),'rows and',len(final),'final runs. Output',args.out)
