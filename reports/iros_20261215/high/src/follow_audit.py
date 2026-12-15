"""Same-grasp attribution audit. No integration or model training.
Run from the D54 follow root with baseline_geometry.py on PYTHONPATH.
"""
from baseline_geometry import *
from collections import defaultdict
def read(name):return json.loads(Path(name).read_bytes())
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def row(f):
    r=read(f);k=r['id'];side=r['task'][:4];c=settings(side)
    with np.load('films/'+k+'.npz',allow_pickle=False) as z:
        y=z['sample']
    with np.load('snapshots/'+k+'.npz',allow_pickle=False) as z:
        d=z['door'];assert hashlib.sha256(z['x'].tobytes()+d.tobytes()).hexdigest()==r['trace_sha']
    assert digest(y)==r['physical_sha'] and np.array_equal(y[:,0],np.arange(len(y))*10)
    x=y[y[:,65]>0].astype(float)
    ids=x[:,0].astype(int)-r['opening']
    assert np.array_equal(d[ids,0],ids)
    q=x[:,1:33]
    R=Rotation.from_quat(q[:,[4,5,6,3]])
    rel=np.array([arm(v[23:29])[0] for v in q]);P=q[:,:3]+R.apply(rel)
    H=np.array([target(c,a)[0] for a in q[:,-1]])
    V=H-[1.5,-.425,.85];V[:,2]=0;V/=np.linalg.norm(V,axis=1)[:,None]
    T=np.cross([0,0,1],V)
    def dot(a,b):return np.sum(a*b,axis=1)
    E=1000*(P-H);gap=np.linalg.norm(E,axis=1)
    err=np.max(abs(gap-d[ids,4]))
    assert err<.0003
    tangential=dot(E,T);radial=dot(E,V)
    B=R.as_matrix()
    dx=np.diff(q[:,:3],axis=0)
    midT=T[1:]+T[:-1];midT/=np.linalg.norm(midT,axis=1)[:,None]
    A=np.einsum('nij,nj->ni',.5*(B[:-1]+B[1:]),np.diff(rel,axis=0))
    O=np.einsum('nij,nj->ni',np.diff(B,axis=0),.5*(rel[1:]+rel[:-1]))
    assert np.max(abs(dx+A+O-np.diff(P,axis=0)))<1e-11
    def along(v):return 1000*dot(v,midT).sum()
    leg=[j for j in range(7,23) if (j-7)%4<3]
    w=q[:,[10,14,18,22]]
    fwd=R[0].apply([1.,0,0])[:2]
    fwd/=np.linalg.norm(fwd)
    xy=(q[:,:2]-q[0,:2])*1000;long=xy@fwd
    sl=slice(0,len(q)-10,10)
    i=np.arange(len(q))[sl];j=i+10
    # 200 ms disjoint windows; both contacts throughout the open phase checked separately.
    base=np.linalg.norm(xy[j]-xy[i],axis=1)
    da=np.linalg.norm(rel[j]-rel[i],axis=1)*1000
    deg=np.rad2deg(q[j,-1]-q[i,-1])
    count=lambda thresh:int(((base>=thresh)&(da>=.5)&(deg>0)).sum())
    crossings={}
    for threshold in (3.,4.,4.5,4.9,5.):
        rows=np.flatnonzero(d[:r['open_steps'],4]>=threshold)
        if len(rows):
            pos=rows[0]
            crossings[str(threshold)]=[d[pos,0]*.002,np.rad2deg(d[pos,1]),d[pos,3]]
    limit=np.minimum(q[:,23:29]-limits[0],limits[1]-q[:,23:29])
    jmin=np.unravel_index(np.argmin(limit),limit.shape)
    return dict(id=k,law=r['group'],task=r['task'],root=r['env'],passed=r['pass_strict'],failure=r['failure'],steps=r['steps'],
        stages=len(r['events']),open_steps=r['open_steps'],both=r['both_steps'],wheel_cmd_steps=r['wheel_steps'],open_s=r['open_steps']*.002,
        end_deg=r['door_deg'],peak_force_N=r['peak_N'],peak_gap_mm=r['tcp_mm'],max_gap_reconstruction_error_mm=err,
        max_slip_mm_s=1000*r['slip_wheel_xy_z_peak'][0],min_finger_N=min(r['finger_min']),min_support_N=min(r['support_min']),
        arm_all_min_deg=np.rad2deg(r['arm_min_rad']),arm_open_min_deg=np.rad2deg(limit[jmin]),limiting_joint=int(jmin[1]+1),
        max_arm_change_deg=np.rad2deg(abs(q[:,23:29]-q[0,23:29]).max()),max_leg_change_deg=np.rad2deg(abs(q[:,leg]-q[0,leg]).max()),
        signed_mm=long[-1],xy_final_mm=np.linalg.norm(xy[-1]),xy_peak_mm=np.max(np.linalg.norm(xy,axis=1)),
        ref_final_mm=1000*x[-1,66],min_max_wheel_rotation_rad=[(w[-1]-w[0]).min(),(w[-1]-w[0]).max()],
        along_body_mm=along(dx+O),along_arm_mm=along(A),along_total_mm=along(np.diff(P,axis=0)),windows=len(i),
        overlap_low=count(.1),overlap_mid=count(.2),overlap_high=count(.4),
        gap_cross_s_deg_N=crossings,last20_ms_sample=[.002*ids[-1],tangential[-1],radial[-1],E[-1,2],1000*x[-1,66],long[-1]],
        prefix=r['prefix'],initial=r['initial'],opening=r['opening'])
def audit():
    rows=[row(f) for f in sorted(Path('receipts').glob('*.json'))]
    gr=defaultdict(list)
    for a in rows:gr[(a['root'],a['task'])].append(a)
    assert len(rows)==22 and len(gr)==4
    for group in gr.values():
        assert len({(r['initial'],r['prefix'],r['opening']) for r in group})==1
    print(json.dumps(rows,default=lambda x:x.item(),ensure_ascii=False))
if __name__=='__main__':audit()
