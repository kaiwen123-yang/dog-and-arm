"""Offline FK, no simulator step. Run at D54 iros-high-20261215, PYTHONPATH=src.
Use the recorded follow_audit/baseline_geometry revision, shadow/ and the 68 dense cases.
"""
import json
from pathlib import Path as P
from hashlib import sha256
from statistics import median
import collections
from follow_audit import row, np, Rotation
results={}
miss=[]
seen=collections.Counter()
for f in sorted(P('contacts').glob('*.npz')):
    key=f.stem
    receipt=P('receipts')/(key+'.json')
    r=json.loads(receipt.read_bytes())
    with np.load(f,allow_pickle=False) as z:a=z['sample']
    assert sha256(a.tobytes()).hexdigest()==r['contact_trace_sha']
    assert np.array_equal(a[:,0],np.arange(r['open_steps']))
    with np.load(P('snapshots')/f.name,allow_pickle=False) as z:
        x,d=z['x'],z['door']
    assert sha256(x.tobytes()+d.tobytes()).hexdigest()==r['trace_sha']
    with np.load(P('films')/f.name,allow_pickle=False) as z:y=z['sample']
    assert sha256(y.tobytes()).hexdigest()==r['physical_sha']
    op=y[y[:,65]>0].astype(float)
    ids=op[:,0].astype(int)-r['opening']
    assert np.array_equal(a[ids,7],op[:,68])
    loss=np.flatnonzero(a[:,7]==0)
    assert len(loss)==r['open_steps']-r['both_steps']
    seen.update([int(v) for v in ((loss+r['opening'])%10)])
    if len(loss):
        miss.append(dict(id=key,n=len(loss),caught=len(set(ids)&set(loss)),steps=loss.tolist(),
            global_mod10=((loss+r['opening'])%10).tolist(),
            angle_deg=[round(float(k),4) for k in a[loss,8]],
            min_first_N=float(a[:,5].min()), peak_N=float(d[loss,3].max())))
    if r['group'] not in ('coordinated','check40','revise40','revise90'):continue
    assert r['case']['balance']==.4
    m=row(receipt)
    assert m['max_gap_reconstruction_error_mm']<.0003
    off=np.r_[0,np.cumsum(a[:,7]==0)]
    i=np.arange(0,len(op)-10,10); j=i+10
    valid=(off[ids[j]+1]-off[ids[i]])==0
    align=op[:,1:3]
    base=np.linalg.norm(align[j]-align[i],axis=1)*1000
    from baseline_geometry import arm
    rel=np.array([arm(q)[0] for q in op[:,24:30]])
    arm_mov=np.linalg.norm(rel[j]-rel[i],axis=1)*1000
    forward=op[j,32]>op[i,32]
    def simultaneous(b):return int(np.sum(valid & forward & (base>=b) & (arm_mov>=.5)))
    assert int(np.sum(forward & (base>=.2) & (arm_mov>=.5)))==m['overlap_mid']
    assert len(i)==m['windows']
    if r['observed_X_N'] is not None:assert abs(np.mean(x[6:20,40])-r['observed_X_N'])<.00001
    groups=['passed','signed_mm','along_body_mm','along_arm_mm','along_total_mm','open_s',
            'arm_open_min_deg','max_arm_change_deg','max_leg_change_deg','wheel_cmd_steps','open_steps',
            'max_gap_reconstruction_error_mm','windows','overlap_mid','end_deg']
    results[key]={k:m[k] for k in groups}
    results[key].update(both_throughout=int(valid.sum()),sim_01=simultaneous(.1),
        sim_02=simultaneous(.2),sim_04=simultaneous(.4),
        arm_contributes_mm=m['along_arm_mm'],body_fraction=m['along_body_mm']/m['along_total_mm'],
        strict_overlap_fraction=simultaneous(.2)/len(i),miss_steps=len(loss),
        all_contact_20ms=bool(op[:,68].all()),loaded_fingers_500Hz=not len(loss))
assert len(results)==44 and len(list(P('contacts').glob('*.npz')))==68
panel=[r for k,r in results.items() if k.startswith('coordinated-')]
assert len(panel)==12
ranges={}
for field in ['sim_01','sim_02','sim_04','strict_overlap_fraction','body_fraction','open_s',
              'max_leg_change_deg','max_arm_change_deg','signed_mm','along_body_mm','along_arm_mm']:
    vals=[r[field] for r in panel]
    ranges[field]=[min(vals),median(vals),max(vals)]
print(json.dumps(dict(summary_501_512_min_median_max=ranges,
    sampled_failure_runs=sum(r['caught']>0 for r in miss),sampled_failures=sum(r['caught'] for r in miss),
    residues=dict(seen),failures=miss,results=results),indent=1,default=lambda v:v.item()))
