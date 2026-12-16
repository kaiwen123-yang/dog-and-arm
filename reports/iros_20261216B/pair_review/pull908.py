"""Read the six matched 908 releases. Run in the D54 dynamic evidence directory."""
from pathlib import Path as P
import json,hashlib,numpy as np
def load(r,folder,field,keys=('sample',)):
    p=P(folder)/(r['id']+'.npz')
    with np.load(p,allow_pickle=False)as a:v=[a[k] for k in keys]
    blob=p.read_bytes() if folder=='decisions'else b''.join(x.tobytes()for x in v)
    assert hashlib.sha256(blob).hexdigest()==r[field]
    return [x.astype(float) for x in v]
out=[]
spec=json.loads(P('delivery/joint08.plan.json').read_bytes())
for i in range(6):
    name=f'joint{i}-pull60-908-both-release-p6'
    r=json.loads((P('receipts')/(name+'.json')).read_bytes())
    assert r['case']in spec['jobs'] and r['build']==spec['build']
    assert r['off_tick']==2960
    c,=load(r,'contacts','contact_trace_sha')
    f,=load(r,'films','physical_sha')
    z,=load(r,'decisions','decision_sha')
    x,d=load(r,'snapshots','trace_sha',('x','door'))
    assert np.array_equal(d[:len(c),0],c[:,0]) and np.array_equal(c[:,0],np.arange(r['open_steps']))
    assert np.array_equal(f[f[:,65]==1,0]-r['opening'],x[:np.count_nonzero(f[:,65]==1),0]-r['opening'])
    samples=[]
    for t in (4.22,5.92,6.22,8,10,12,15,20,25,30,35,40,45,50,55):
        k=int(round(500*t))
        if k>=len(c):continue
        j=int(np.searchsorted(z[:,0],k,'right')-1)
        a=c[k,8]
        samples.append(dict(t=t,angle=a,gain_last1=a-c[k-500,8],z=c[k,1],gap=d[k,4],force=d[k,3],
             left=c[k,5],right=c[k,6],decision_t=z[j,0]*.002,body_mm=z[j,27]*1000.,
             increment=z[j,2],stall=z[j,4],speed_request_mm=z[j,15]*1000.))
    out.append(dict(name=name,env=r['case']['env'],prefix=r['prefix'],margin=r['arm_min_rad'],off=r['off_fingers'],
             count=r['refresh_count'],peak=r['peak_N'],angle=r['door_deg'],samples=samples,pass_strict=r['pass_strict'],failure=r['failure'],duration=r['open_steps']*.002,
             extra=r['allocation']['peak_body_m']*1000.,end_body=r['allocation']['end_body_m']*1000.,
             first20=float(np.argmax(c[:,8]>=20)*.002) if (c[:,8]>=20).any() else None,
             first30=float(np.argmax(c[:,8]>=30)*.002) if (c[:,8]>=30).any() else None))
assert len(set(v['prefix'] for v in out))==1 and all(v['env']==out[0]['env']for v in out)
print(json.dumps(out,indent=1))
