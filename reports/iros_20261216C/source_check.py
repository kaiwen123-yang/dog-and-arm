"""Inspect whether leg-only interventions change the result when other allocation references are held fixed."""
import json,hashlib,numpy as np,statistics
from pathlib import Path as P
read=lambda p:json.loads(P(p).read_bytes())
rec=read('delivery/clamp.done.json')
masks=[]
for g in ['flat','noheight','nopitch']:
    for path in sorted(P('receipts').glob(g+'-*.json')):
        r=read(path);q=read('receipts/'+r['case']['reference']+'.json')
        initial=read('receipts/'+q['case']['reference']+'.json')
        assert r['initial']==q['initial'] and q['digest']==initial['digest']
        def data(record):
            p=P('decisions')/(record['id']+'.npz')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==record['decision_sha']
            with np.load(p,allow_pickle=False)as f:return f['sample']
        x,y=data(q),data(r);n=min(len(x),len(y))
        assert np.array_equal(x[:n,15:17],y[:n,15:17])and np.array_equal(x[:n,23:25],y[:n,23:25])
        assert np.array_equal(x[:n,17:19]*np.array(r['case']['permit'][2:]),y[:n,17:19])
        ok=lambda a:a['pass_strict']and not a['off_fingers']
        masks.append(dict(slot=r['env'],profile=r['profile'],mask=g,on=ok(q),off=ok(r),exhausted=r['exhausted'] is not None,
            reason=[q['failure'],r['failure']],peak_N=[q['peak_N'],r['peak_N']],gap_mm=[q['tcp_mm'],r['tcp_mm']],
            deg=[q['door_deg'],r['door_deg']],time_s=[q['open_steps']*.002,r['open_steps']*.002],requests=q['allocation']['max_request'],
            first_s=r['masked_at']*.002,common_samples=n,paired_fore_aft_targets=True,paired_yaw_targets=True))
stats={}
for g in ['flat','noheight','nopitch']:
    z=[r for r in masks if r['mask']==g];u=[r for r in z if not r['exhausted']]
    stats[g]=dict(n=len(z),on=sum(v['on']for v in z),off=sum(v['off']for v in z),changed=sum(v['on']!=v['off']for v in z),
       no_exhaustion=len(u),strict_switch_consistent=sum(v['on']!=v['off']for v in u),slots=len(set(a['slot']for a in z)),
       paired_deltas={k:statistics.median(v[k][0]-v[k][1] for v in u)if u else None for k in ('peak_N','gap_mm','time_s','deg')})
assert stats['flat']['n']+len(rec['no_motion'])==32
print(json.dumps(dict(executions=rec['received'],skipped=rec['no_motion'],stats=stats,entries=masks),indent=1,allow_nan=False))
