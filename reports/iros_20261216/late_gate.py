"""Post hoc inspection of all 48 newer moving rows, including all timeouts."""
from pathlib import Path as P
from hashlib import sha256
import json,numpy as np
rows=[]
for i in range(701,749):
    k='newMoving-pull60-%d-both-quiet-p6'%i
    r=json.loads(P('receipts',k+'.json').read_bytes())
    c=np.load(P('contacts',k+'.npz'),allow_pickle=False)['sample']
    assert sha256(c.tobytes()).hexdigest()==r['contact_trace_sha']
    ix=np.flatnonzero((c[:,0]>.9/.002)&(c[:,1]>=1.65))
    rows.append(dict(i=i,pass_full=r['pass_strict'],end=r['door_deg'],score=r['observed_X_N'],
        first_depth_s=float(ix[0])*.002 if len(ix) else None,trigger=r['mode_time'],
        x_count=r['refresh_count'],miss=r['off_fingers'],failure=r['failure']))
bad=[v for v in rows if not v['pass_full']]
late=lambda v: v['trigger'] is None and v['first_depth_s'] is not None and v['first_depth_s']>4.5
print(json.dumps(dict(late_miss=[v['i'] for v in bad if late(v)],
    success_despite_late=[v['i'] for v in rows if v['pass_full'] and late(v)],failures=bad,rows=rows),indent=1))
