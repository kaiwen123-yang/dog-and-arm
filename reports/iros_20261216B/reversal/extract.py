"""From D54 run root on stdin. Preserve every 2 ms force sample in a shared event window."""
from pathlib import Path as P
from hashlib import sha256
import numpy as np,json
from statistics import median
def load(p):
    r=json.loads(p.read_bytes())
    base=p.parent.parent
    with np.load(base/'snapshots'/(p.stem+'.npz'),allow_pickle=False) as z:
        d=z['door']
        assert sha256(z['x'].tobytes()+d.tobytes()).hexdigest()==r['trace_sha']
    with np.load(base/'films'/(p.stem+'.npz'),allow_pickle=False)as z:
        f=z['sample']
        assert sha256(f.tobytes()).hexdigest()==r['physical_sha']
    assert f.shape[1]==69
    assert np.array_equal(d[:r['open_steps'],0],np.arange(r['open_steps']))
    return r,d[:r['open_steps']],f
out=[]
for i in range(1001,1009):
    group=[]
    for g in ('fixedgain0','fixedgain4'):
        p=P('extra/xy_panel/receipts')/f'{g}-push25-{i}-both-reverse-p6.json'
        group.append(load(p))
    (a,d,f),(b,e,h)=group
    k=b['off_tick']
    assert all(a[j]==b[j]for j in ('initial','opening','prefix','off_tick'))
    n=min(len(f),len(h))
    assert np.array_equal(f[:n,0],h[:n,0])
    # 1 step, 32 qpos, then the actuator controls. Arm is control indices 16..21.
    changed=np.flatnonzero(np.max(np.abs(f[:n,49:55]-h[:n,49:55]),axis=1)>1.e-6)
    first=(int(f[changed[0],0])-b['opening']-k)*2 if len(changed) else None
    shared=min(k+150,len(d),len(e))
    def get(r,v):
        ix=v[k-50:k+151,3]
        return dict(trace_sha=r['trace_sha'],force_N=[round(float(x),6)for x in ix],
            peak_N=r['peak_N'],success=r['pass_strict'],continuous=r['off_fingers']==0,
            peak_common_N=float(v[k:shared,3].max()),last_ms=(len(v)-1-k)*2)
    diff=np.flatnonzero(abs(d[:shared,3]-e[:shared,3])>1.e-5)
    out.append(dict(slot=i,amplitude=b['case']['env']['torque_Nm'],sensor_delay=b['case']['env']['delay'],
        branch_equal=a['branch']==b['branch'],equal_pre=np.array_equal(d[:k],e[:k]),sensor_ms=round(b['surge']['first']*1000)-k*2,
        actuation_sample_ms=first,force_difference_ms=2*(int(diff[0])-k)if len(diff)else None,
        shared_last_ms=(shared-1-k)*2,old=get(a,d),new=get(b,e)))
print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1))
