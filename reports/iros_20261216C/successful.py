"""SSH stdin in the new root. No simulation. Align main counterfactuals at 2 ms."""
from pathlib import Path as P
from hashlib import sha256
import numpy as np,json
def read(p):return json.loads(P(p).read_bytes())
def load(p,k,f):
    path=p.parent.parent/k/(p.stem+'.npz')
    r=read(p)
    fields={'snapshots':['x','door'],'contacts':['sample'],'films':['sample'],'decisions':['sample']}[k]
    with np.load(path,allow_pickle=False)as z:
        v=[z[y]for y in fields]
    h=sha256(path.read_bytes()if k=='decisions'else b''.join(y.tobytes()for y in v)).hexdigest()
    assert r[f]==h
    return v[-1]
def select(slot,profile,g):
    prefix=P('../iros-dynamic-20261216')if g.startswith('joint')else P('.')
    p=prefix/'receipts'/f'{g}-pull60-{slot}-both-{profile}-p6.json'
    r=read(p)
    assert r['case']['env']['slot']==slot
    d=load(p,'snapshots','trace_sha');n=r['open_steps']
    c=load(p,'contacts','contact_trace_sha')
    q=load(p,'decisions','decision_sha');y=load(p,'films','physical_sha')
    assert np.array_equal(c[:,0],d[:n,0])and len(c)==n
    assert np.array_equal(q[:,0],y[y[:,65]==1][::5,0]-r['opening'])
    step=np.unique(np.r_[np.arange(0,n,50),n-1,np.argmax(d[:n,3]),np.argmax(d[:n,4])])
    intent=np.searchsorted(q[:,0],step,side='right')-1
    env=r['case']['env']
    end=env['onset']+env['duration']+env['ramp']
    compare=dict(slot=slot,profile=profile,variant=g,strict=r['pass_strict']and r['off_fingers']==0,reason=r['failure'],end=r['door_deg'],open_s=n*.002,
        grip_mm=r['tcp_mm'],force_N=r['peak_N'],lost=r['off_fingers'],prefix=r['prefix'],digest=r['digest'],
        start_s=env['onset']*.002,cut_s=end*.002,clear_s=(end+(1499+env['slow_fall'] if profile=='sustain'else 0))*.002,
        motion=r['physical_sha'],corrections=r['refresh_count'],switch=r.get('handoff_to_allocator'),allowed=r.get('fast_admitted'),
        reach30_s=float(np.argmax(c[:,8]>=30)*.002)if np.max(c[:,8])>=30 else None,
        arc_request=(r.get('drive_feedback',{}).get('first')or 0)*.002,
        columns="t_s angle_deg net_N gap_mm withdrawal_mm longitudinal_mm heave_mm pitch_deg",
        samples=np.round(np.column_stack((step*.002,c[step,8],d[step,3],d[step,4],c[step,1],np.where(intent>=0,q[intent,27]*1000,0.),np.where(intent>=0,q[intent,25]*1000,0.),np.where(intent>=0,np.rad2deg(q[intent,26]),0.))),5).tolist())
    return compare
out=[]
for slot in range(901,909):
    for g in ['joint3','reopen0','shear4']:
        d=select(slot,'sustain',g)
        if g=='shear4':
            t=read('receipts/shear4-pull60-'+str(slot)+'-both-sustain-p6.json')['recovery_trigger']
            d['intervention']=t
            assert out[-1]['prefix']==d['prefix']
            if t is None:assert d['digest']==out[-1]['digest']
        if slot not in [906,908]:del d['samples']
        out.append(d)
for j in [0,1,2,3,5,6,7]:
    r=select(908,'sustain','shear'+str(j))
    del r['samples']
    out.append(r)
print(json.dumps(out,separators=(',',':'),allow_nan=False))
