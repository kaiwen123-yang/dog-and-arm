"""Measure whether proposed actions were nonzero and whether progress predictions were attained."""
from pathlib import Path as P
import json,hashlib,numpy as np,statistics
from collections import Counter
read=lambda p:json.loads(P(p).read_bytes())
assert read('delivery/body.done.json')['received']==320
methods=['bodygeom','bodyroll','bodyyaw','bodylift','bodyall']
rows=[]
for k in [*range(901,909),*range(1201,1209)]:
    for p in ('quiet','sustain','release','reverse'):
        current=[]
        for m in methods:
            uid=f'{m}-pull60-{k}-both-{p}-p6'
            r=read('receipts/'+uid+'.json')
            d=P('decisions')/(uid+'.npz')
            with np.load(d,allow_pickle=False)as f:q=f['sample'].astype(float)
            assert hashlib.sha256(d.read_bytes()).hexdigest()==r['decision_sha']
            with np.load(P('contacts')/(uid+'.npz'),allow_pickle=False)as f:x=f['sample']
            assert hashlib.sha256(x.tobytes()).hexdigest()==r['contact_trace_sha']
            v=np.asarray(r['progress_control']['trace'])
            assert len(q)==len(v)and np.array_equal(q[:,0],v[:,0])
            nz=np.max(abs(q[:,15:19]),axis=0)>1e-7
            valid=(v[:,0]+250)<len(x)
            t=v[valid,0].astype(int)
            # 0.5 s net arc speed over subsequent closed-loop corrections is a tracking diagnostic.
            real=np.deg2rad((x[t+250,8].astype(float)-x[t,8])/.5)
            plan=v[valid,10];nominal=v[valid,9]
            assert np.all(np.isfinite(real))
            candidate=(plan>=.020)&(x[t,8]<52.)
            low=np.abs(real)<.0035
            measure=lambda cond:int(np.count_nonzero(cond))
            current.append(dict(method=m,passed=r['pass_strict']and not r['off_fingers'],digest=r['digest'],
                initial=r['initial'],prefix=r['prefix'],fail=r['failure'],body_mm=r['allocation']['peak_body_m']*1000.,
                ticks=len(q),act=nz.tolist(),request_peak=[float(n)for n in r['allocation']['max_request']],
                nonzero=(abs(q[:,15:19])>1.e-7).sum(0).tolist(),cap_limits=measure(plan<nominal-1.e-6),
                useful=measure(candidate),near_stall=measure(candidate&low),
                rollback=measure(candidate&(real<-.0035)),future_samples=measure(valid),
                median_error_rad_s=float(np.median(np.abs(real-plan)))if len(real)else None))
        assert len({q['prefix']for q in current})==1
        rows.append(dict(slot=k,profile=p,controls=current))
summary={}
for name,subset in [('old',rows[:32]),('new',rows[32:]),('all',rows)]:
    tab=[]
    for j,g in enumerate(methods):
        v=[x['controls'][j]for x in subset]
        a={k:sum(t[k]for t in v)for k in ('passed','ticks','cap_limits','useful','near_stall','rollback','future_samples')}
        a.update(method=g,cases=len(v),nonzero=np.sum([t['nonzero']for t in v],0).tolist(),
                 active=np.sum([t['act']for t in v],0).tolist(),
                 max_req=np.max([t['request_peak']for t in v],0).tolist(),
                 median_error=statistics.median(t['median_error_rad_s']for t in v if t['median_error_rad_s']is not None),
                 median_body=statistics.median(t['body_mm']for t in v),
                 sustain=sum(x['controls'][j]['passed']and x['profile']=='sustain'for x in subset))
        tab.append(a)
    summary[name]=tab
print(json.dumps(dict(methods=methods,summary=summary,cases=rows),allow_nan=False,separators=(',',':')))
