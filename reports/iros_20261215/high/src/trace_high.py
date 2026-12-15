"""Extract time-aligned traces at 100 ms; use per-bin peaks from the original 2 ms outputs."""
import numpy as np,json,hashlib
from pathlib import Path as P
from scipy.spatial.transform import Rotation
def trace(i,group):
    key=f'{group}-pull60-{i}-both-quiet-p6'
    r=json.loads((P('receipts')/(key+'.json')).read_bytes())
    with np.load(P('snapshots')/(key+'.npz'),allow_pickle=False) as z:
        d=z['door'];assert hashlib.sha256(z['x'].tobytes()+d.tobytes()).hexdigest()==r['trace_sha']
    d=d[:r['open_steps']]
    with np.load(P('films')/(key+'.npz'),allow_pickle=False) as z:
        y=z['sample'];assert hashlib.sha256(y.tobytes()).hexdigest()==r['physical_sha']
    y=y[y[:,65]>0].astype(float)
    fwd=Rotation.from_quat(y[0,[5,6,7,4]]).apply([1.,0.,0.])[:2]
    pos=1000*(y[:,1:3]-y[0,1:3])@(fwd/np.linalg.norm(fwd))
    rows=[]
    for t in range(0,len(d),50):
        block=d[t:t+50];j=int(np.clip(round((r['opening']+block[-1,0]-y[0,0])/10),0,len(y)-1))
        rows.append([float(q)for q in np.round([block[-1,0]*.002,np.rad2deg(block[-1,1]),block[:,4].max(),block[:,3].max(),pos[j],1000*(y[j,30]-y[j,31])],5)])
    return dict(key=key,passed=r['pass_strict'],end=r['door_deg'],steps=r['open_steps'],drop=r['open_steps']-r['both_steps'],turns=r.get('refresh_count',0),data=rows)
cases={i:[trace(i,g) for g in ('orig','unified','earlyfixed')]for i in [92,93]}
P('high_curves.json').write_text(json.dumps(cases,separators=(',',':')))
print([(i,[len(q['data']) for q in v])for i,v in cases.items()])
