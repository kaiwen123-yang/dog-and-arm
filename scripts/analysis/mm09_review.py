"""Recompute the MM08 receipts. Python 3.10+, NumPy, no simulator or pickle."""
import json, hashlib, collections, re
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]/'results/multimodal/mm08_20261210'
D=P.parents[1]/'planning/mm09_20261210'
D.mkdir(parents=True,exist_ok=True)
def read(f):return json.loads((P/f).read_text())
def rows(f):return [json.loads(x) for x in (P/f).read_text().splitlines()]
def group(a,fn):
    d=collections.defaultdict(list)
    for x in a:d[str(fn(x))].append(x)
    return dict(sorted(d.items()))
def by(a,fn,agg):return {k:agg(v) for k,v in group(a,fn).items()}
def why(x):return (x['first_failure']or{}).get('reason','none')
def basic(a):
    return dict(n=len(a),draws=len({x['draw']for x in a}),new_reach=sum(x['inherited']<=2<x['events']for x in a),
        new_grip=sum(x['new_grip']for x in a),completed=sum(x['success']for x in a),
        frame0=sum(x['full_from_start']for x in a),failures=dict(collections.Counter(map(why,a))))
def subset(name):return [x for x in a if x['id'].startswith(name+'-')]
def g3(a):
    near=np.array([x['nearest_tcp_m']for x in a])*1000
    end=np.array([x['first_failure']['tcp_handle_m']for x in a])*1000
    duration=np.array([x['substeps'] for x in a])*.002
    return basic(a)|dict(survival_median_s=float(np.median(duration)),under_3s=int((duration<3).sum()),under_5s=int((duration<5).sum()),
        sampled_nearest_mm_p0_5_50_95_100=np.percentile(near,[0,5,50,95,100]).tolist(),
        end_over_min_50mm=int((end>near+50).sum()),median_terminal_jaw_mm=1000*float(np.median([x['first_failure']['jaw_m']for x in a])),
        sampled_below_mm={str(k):int(sum(near<k)) for k in [20,50,100,150,200,300]},
        ik_failures=sum(x['ik_failures'] for x in a))
a=rows('cases.jsonl')
stat=read('status.json')
assert len({x['id']for x in a})==len(a)==stat['case_count']
assert all(x['events']-x['inherited']==x['added'] and x['new_grip']==(x['inherited']<=3<x['events']) and not x['official_score'] for x in a)
assert all(not x['physical_commands']for x in a)
for m,n in [('native_decisions','paid'),('native_substeps','substeps')]:
    assert stat[m]==sum(x[n] for x in a)+stat['paid']['L6']['steps' if n=='substeps' else n]
b=subset('G3')
assert all(x['split']=='dev' and x['inherited']==2 and x['events']==2 and not x['assisted'] and x['actor_sha'] for x in b)
models={}
for f in sorted(P.glob('advance/models/*/*/u*.json')):
    j=json.loads(f.read_text())
    sha=hashlib.sha256(f.with_suffix('.pt').read_bytes()).hexdigest()
    assert j['sha256']==sha
    r=[x for x in b if x['actor_sha']==sha]
    assert len(r)==len({x['draw']for x in r})==(32 if j['updates']==4096 else 128)
    assert all((x['family'],x['seed'],x['rung'])==(j['family'],j['seed'],j['updates']) for x in r)
    models[str(f.relative_to(P))]=dict(sha=sha,labels=j['data'],n_train=j['train_trajectories'],**g3(r))
assert len(models)==36 and sum(x['n'] for x in models.values())==len(b)
late=[x for x in b if x['rung']==131072]
lock=read("advance/data/lock-256.json")
assert {x['id']for x in lock['samples']}=={x['draw']for x in subset('newlabels')}
out=dict(commit='b2c59b71073c274cbbc82dec1ff675fa654aea7d',n=len(a),sha256=hashlib.sha256((P/'cases.jsonl').read_bytes()).hexdigest(),
    budget={k:stat[k]for k in ('native_decisions','native_substeps','paid','open_reservations')},
    roles=by(a,lambda x:x['id'].split('-')[0],basic),models=models,G3_by_rung=by(b,lambda x:x['rung'],g3),
    G3_families=by(b,lambda x:(x['family'],x['rung']),g3),
    G3_last_by_side=by(late,lambda x:x['family']+'_'+x['task'][:-2],g3),
    recovery_overlap=len({x['first_boundary']for x in subset('recovery')}&{x['first_boundary']for x in subset('fork') if x['id'].endswith('-teacher')}),
    fork=by(subset('fork'),lambda x:x['id'].split('-')[-1],basic),
    claw=by(subset('claw'),lambda x:x['id'].split('-')[-1],basic),
    nav=by(subset('nav')+subset('replace'),lambda x:x['id'].rsplit('-',1)[0],lambda z:basic(z)|dict(settle=sum(x['events']>=2 for x in z))),
    teacher_peaks=by(subset('qual'),lambda x:x['task'],lambda z:dict(n=len(z),p95_max_N=np.percentile([x['peak_force_N']for x in z],[95,100]).tolist(),over_5N=sum(x['peak_force_N']>5 for x in z))),
    hybrid=[dict(id=x['id'],task=x['task'],duration=x['substeps']*.002,whole_peak_N=x['peak_force_N'],passed=x['full_from_start']) for x in subset('hybrid')],
    supervised_valid=sum(x['valid']for x in lock['samples']),views=read('audit/views-live.json'),vision={},backends={},warp_speed=read('L6/speed-1024.json'))
out['stage_cells']=by(subset('suffix'),lambda x:(x['task'],x['inherited']),basic)
out['under_100mm_last']=[dict(id=x['id'],task=x['task'],draw=x['draw'],minimum_mm=x['nearest_tcp_m']*1000,last_mm=x['first_failure']['tcp_handle_m']*1000,reason=why(x)) for x in sorted(late,key=lambda x:x['nearest_tcp_m']) if x['nearest_tcp_m']<.100]
out['yaw_nominal_bucket']=by(subset('view'),lambda x:[-20,-10,-4,4,10,20][((int(x['id'][5:])-512)//4)%6],basic)
out['stored_vs_action_images']=[out['views']['frames'],sum(x['images'] for x in subset('view'))]
for f in P.glob('L5/*/dev-u*.json'):
    j=json.loads(f.read_text());v=np.array([x['near_p95'] for x in j['coverage']])
    u=int(f.stem[5:]); assert j['sha']==hashlib.sha256((f.parent/f'u{u}.pt').read_bytes()).hexdigest()
    out['vision'][u]=dict(near_frames=j['near_frames'],episodes=len(v),pooled=j['near_p95_xy_mm_yaw_deg_handle_mm'],
        case_xy5_yaw05=int(sum((v[:,0]<=5)&(v[:,1]<=.5))),case_xy10_yaw1=int(sum((v[:,0]<10)&(v[:,1]<1))),maxima=v.max(0).tolist())
out['backends']=by(read('L6/attribution.json'),lambda x:tuple(x['pair']),lambda v:dict(n=len(v),max_tcp_p95_mm=max(q['tcp_p95_mm']for q in v),max_force_gap=max(q['force_delta']for q in v)))
out['windows']=by(read('L6/windows.json')['comparisons'],lambda x:x['pair'],lambda v:[sum(q['passed']for q in v),len(v)])
s=rows('resources.jsonl')
def resource(arr):
    dt=np.diff([x['epoch'] for x in arr]);assert (dt>0).all()
    cpu=np.diff([x['cpu_usec'] for x in arr])/1e6/dt
    gpu=np.array([x['gpu']['utilization'] for x in arr[:-1]])
    def avg(v):return float(np.average(v,weights=dt))
    return dict(samples=len(arr),start=arr[0]['at'],end=arr[-1]['at'],duration_s=float(dt.sum()),cores=avg(cpu),
        fraction_ge18=avg(cpu>=18),gpu=avg(gpu),fraction_gpu_lt5=avg(gpu<5),peak_MiB=max(q['gpu']['used_MiB']for q in arr))
out['resource_whole']=resource(s)
out['resource_after']=resource([x for x in s if x['at'][11:19]>='18:21:28'])
out['storage']={k:v for k,v in read('storage/release-receipts.json').items() if k!='receipts'}
(D/'review.json').write_text(json.dumps(out,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
for k in ('G3_families','resource_whole','resource_after','teacher_peaks','recovery_overlap','yaw_nominal_bucket','backends'):
    print(k,out[k]if k!='G3_families'else {q:[v['survival_median_s'],v['under_5s'],v['sampled_below_mm']['200'],v['sampled_below_mm']['100']] for q,v in out[k].items()})
