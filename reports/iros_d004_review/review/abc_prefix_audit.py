"""Read-only D004 prefix checks from serialized evidence. No simulator or actor.

Use 'python -B -' on the host holding D002/D004, redirect stdout locally.
Only the 3 pilot probes are read by default. Append --all for issued ABC with
sealed native files. JSON names a snapshot, not a training or dispatch state.
"""
from pathlib import Path
import sys
import json
import re
import hashlib
import numpy as np

top=Path('/root/autodl-tmp')
d4=top/'iros-d004-20261212'
d2=top/'iros-track-20261212-01a26974'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
keys=read(d4/'src/panel.json')['K']
assert sha(d4/'src/panel.json')=='394d14a2b57fc0ea881c436e9c3cba5f0a8e1c08561517922e3f45d58e963eea'

def load(d,r):
    assert sha(d/'trace.npz')==r['trace']
    with np.load(d/'trace.npz',allow_pickle=False)as z:
        return {k:z[k]for k in z.files}

def first(vector):
    nz=np.flatnonzero(vector)
    return int(nz[0]) if len(nz) else None

def expected(z,r,offset,scale):
    cmd=z['control'][:,-7:-1].clip(-1,1)
    q=offset+cmd*scale
    idx,sub=np.divmod(np.arange(len(z['signals'])),10)
    signal=q[idx].copy()
    if r['sw'] is not None:
        take=(idx>=r['sw'])&(idx>=1)&(sub<9)
        old=q[idx[take]-1]
        signal[take]=old+(signal[take]-old)*((sub[take,None]+1)/10.)
    return signal

def verify(name):
    trial=d4/'jobs'/name
    new=read(trial/'native.json')
    plan=read(trial/'abc_plan.json')
    assert sha(trial/'abc_plan.json')==new['plan']
    ref=keys[int(name.split('_')[1])]
    olddir=d2/ref['origin']/ref['key']
    old=read(olddir/'result.json')
    assert ref['trace']==old['trace']==plan['comparator']
    assert all(new[k]==old[k] for k in ('entry','root','task','sw'))
    assert all(new['job'][k]==old['job'][k] for k in ('pull','push','load','scene'))
    a,b=load(trial,new),load(olddir,old)
    assert all(np.array_equal(a[key],b[key]) for key in ('exposure','image_sha'))
    n=min(len(a['control']),len(b['control']))
    raw=[z['control'][:n,-9:] for z in (a,b)]
    cmd=[np.clip(z[:,2:8],-1,1)for z in raw]
    t=first(np.any(cmd[0]!=cmd[1],axis=1))
    t32=first(np.any(a['applied'][:n,2:8]!=b['applied'][:n,2:8],axis=1))
    drive=expected(a,new,a['offset'],a['scale'])
    old_drive=expected(b,old,a['offset'],a['scale'])
    residual=float(abs(a['drive_2ms'][:,6:]-drive).max())
    assert residual<1.e-10
    m=min(len(drive),len(old_drive))
    step=first(np.max(abs(drive[:m]-old_drive[:m]),axis=1)>1.e-12)
    bound=n if t is None else t
    for k,nk in [('qpos',bound+1),('qvel',bound+1),('signals',10*bound),('sensor',bound+1),('applied',bound)]:
        assert np.array_equal(a[k][:nk],b[k][:nk]),(name,k)
    assert np.array_equal(raw[0][:bound],raw[1][:bound])
    if t is None:
        assert new['full']==old['full'] and np.array_equal(a['signals'],b['signals'])
    start=first(a['control'][:,3]==4)
    aux=a['aux']
    assert start==old['sw'] and np.all(aux[:,0]==a['control'][:,2]-new['detail']['begin4'])
    first_B=first(abs(aux[:,2])>0)
    as_offset=lambda tick:None if tick is None else tick-start
    def metrics(z,r):
        y=z['signals']
        u=y[np.isin(y[:,0],[4,5])]
        return dict(events_s=[.002*event['end_step'] for event in r['event_log']],
                    end_ms=len(y)*2,terminal_N=float(y[-1,1]),terminal_deg=float(y[-1,3]),
                    load_peak_N=float(u[:,1].max()) if len(u) else None,
                    load_max_tcp_mm=float(u[:,2].max()*1000) if len(u)else None,
                    load_peak_abs_deg_s=float(np.max(abs(np.rad2deg(u[:,13])))) if len(u) else None)
    return dict(case=name,parent_trace_sha=old['trace'],trace_sha=new['trace'],
                judge_events=new['events'],final_pass=new['full'],K_pass=old['full'],
                template_open_tick=start,first_B_offset=as_offset(first_B),
                first_float64_arm_offset=as_offset(t),first_float32_arm_offset=as_offset(t32),
                first_drive_diff_from_template_open_ms=None if step is None else (step-start*10)*2,
                max_reconstruction_error_rad=residual,
                verified_equal_prefix_decisions=bound,equal_images=len(a['image_sha']),
                first_failure=new['failure'],new_metrics=metrics(a,new),parent_metrics=metrics(b,old),
                native_sha=sha(trial/'native.json'),audit_sealed=(trial/'result.json').is_file())

pilot=['abc_00_B','abc_01_C','abc_00_C']
if '--all' in sys.argv:
    pilot=sorted(k.name for k in (d4/'jobs').iterdir() if re.fullmatch(r'abc_[0-9]{2}_[ABC]+',k.name))
result=[verify(k) for k in pilot if (d4/'jobs'/k/'native.json').is_file()]
print(json.dumps(result,indent=2,allow_nan=False))
