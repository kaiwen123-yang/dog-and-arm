"""Inspect wheel delivery at matched door angles. Read-only. Uses measured poses."""
from baseline_geometry import *
def extract(slot):
    name=f'move-pull60-{slot}-'+('nominal' if slot==40 else 'both')+'-quiet-p6'
    r=json.loads(Path('receipts/'+name+'.json').read_bytes())
    with np.load('films/'+name+'.npz',allow_pickle=False) as z:
        y=z['sample']
    assert hashlib.sha256(y.tobytes()).hexdigest()==r['physical_sha']
    y=y[y[:,65]>0].astype(float)
    Q=y[:,1:33];R=Rotation.from_quat(Q[:,[4,5,6,3]])
    F=R[0].apply([1.,0.,0.])[:2];F/=np.linalg.norm(F)
    W=[10,14,18,22];V=[36,40,44,48]
    records=[]
    for a in [3,6,8,9,9.6]:
        hit=np.flatnonzero(np.rad2deg(Q[:,-1])>=a)
        if not len(hit):continue
        j=int(hit[0]);q=Q[j]
        h=target(settings('pull'),q[-1])[0]
        d=q[:3]+R[j].apply(arm(q[23:29])[0])-h
        radial=h-[1.5,-.425,.85];radial[2]=0;radial/=np.linalg.norm(radial)
        records.append(dict(angle=a,time=(y[j,0]-r['opening'])*.002,
            actual_deg=np.rad2deg(q[-1]),target_mm=1000*y[j,66],
            base_mm=1000*float(F@(q[:2]-Q[0,:2])),
            wheel_mm=96*float(np.mean(q[W]-Q[0,W])),
            cmd_mm_est=96*.02*float(np.mean(y[:j,V],axis=1).sum()),
            tangential_mm=1000*float(d@np.cross([0,0,1],radial)),
            gap_mm=1000*float(np.linalg.norm(d)),
            fingertip_loads_N=y[j,60:62].tolist(),hinge_friction_Nm=r['case']['env']['friction_Nm']))
    return records
print(json.dumps({k:extract(k) for k in (40,90,91)}))
