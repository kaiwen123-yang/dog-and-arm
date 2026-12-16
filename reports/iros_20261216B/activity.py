"""Only on registered/verified waves, with same-prefix longitudinal-only contrast."""
from pathlib import Path as P
import json,numpy as np,hashlib,math
from statistics import median
def load(path):return json.loads(P(path).read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def get(name):
    r=load('receipts/'+name+'.json')
    f=P('films')/(name+'.npz')
    with np.load(f,allow_pickle=False)as z:
        y=z['sample']
    assert sha(y.tobytes())==r['physical_sha'] and y.shape[1]==69
    d=P('decisions')/(name+'.npz')
    assert sha(d.read_bytes())==r['decision_sha']
    with np.load(d,allow_pickle=False)as a:q=a['sample'].astype(float)
    arr=y[y[:,65]==1].astype(float)
    assert np.array_equal(arr[::5,0]-r['opening'],q[:,0])
    return r,arr,q
def angle(y):
    w,x,z,t=y[:,4:8].T
    yaw=np.unwrap(np.arctan2(2*(w*t+x*z),1-2*(z*z+t*t)))
    pitch=np.arcsin(np.clip(2*(w*z-t*x),-1,1))
    return np.column_stack((np.degrees(yaw),1000.*y[:,3],np.degrees(pitch)))
def trace(y):
    a=angle(y)
    return a-a[0]
def absmax(v):return np.max(np.abs(v),axis=0)
def compare(name):
    r,y,q=get(name)
    w,b,u=get(name.replace('joint3-','joint5-'))
    assert r['prefix']==w['prefix'] and r['case']['env']==w['case']['env'] and r['opening']==w['opening']
    assert r['case']['hand']==w['case']['hand']=='proposed'
    assert np.max(abs(u[:,16:19]))<1e-9
    n=min(len(b),len(y))
    assert np.array_equal(y[:n,0],b[:n,0])
    ix=np.array([i for i in range(16) if i%4!=3])
    # [step,qpos(32),ctrl(23),loads...], compare explicit leg, wheel and arm commands including bias.
    d=np.abs(y[:n,33:56]-b[:n,33:56])
    offsets=absmax(q[:,24:27])*np.array([180/math.pi,1000,180/math.pi])
    actual=trace(y[:n])-trace(b[:n])
    frame=q[:,16:19]
    first=np.flatnonzero(np.max(abs(frame),axis=1)>1e-7)
    return dict(id=r['id'],slot=r['env'],task=r['task'],profile=r['profile'],passed=[r['pass_strict'],w['pass_strict']],
       both=[r['off_fingers'],w['off_fingers']],same=r['digest']==w['digest'],request_peak=offsets.tolist(),
       issued_ticks=(abs(frame)>1e-7).sum(0).tolist(),ticks=len(q),
       first_posture_s=float(q[first[0],0]*.002) if len(first) else None,
       tracking_difference_peak=absmax(actual).tolist(),common_frames=n,
       command_difference_peak=[float(d[:,z].max())for z in [ix,[3,7,11,15],list(range(16,22))]],
       body_mm=float(absmax(q[:,27])*1000.),xy_delta=float(absmax(y[:n,1:3]-b[:n,1:3]).max()*1000.))
def summarize(rows):
    ob=lambda k:np.asarray([r[k] for r in rows])
    v=ob('issued_ticks')
    return dict(n=len(rows),roots=len({r['slot']for r in rows}),pass_count=ob('passed').sum(0).tolist(),
       same=sum(r['same'] for r in rows),changed_commands=(ob('command_difference_peak')>1.e-6).sum(0).tolist(),
       active=(v>0).sum(0).tolist(),active_roots=[len({r['slot']for r in rows if r['issued_ticks'][k]>0}) for k in range(3)],
       n_any=int((v.max(1)>0).sum()),n_leg=int((v[:,1:].max(1)>0).sum()),
       ticks=sum(r['ticks'] for r in rows),active_ticks=v.sum(0).tolist(),
       medians=[float(median(r['request_peak'][k] for r in rows if r['issued_ticks'][k])) if v[:,k].any()else None for k in range(3)],
       actual_medians=[float(median(r['tracking_difference_peak'][k] for r in rows if r['issued_ticks'][k])) if v[:,k].any()else None for k in range(3)],
       actual_max=ob('tracking_difference_peak').max(0).tolist(),
       moved=sum(r['body_mm']>5 for r in rows))
reg=load('delivery/registry.json')
rows=[];phases=[]
for j in range(1,9):
    nm='joint%02d'%j
    f=P('delivery')/(nm+'.verified.json')
    if not f.is_file():break
    s=load('delivery/'+nm+'.plan.json')
    assert load(f)['count']==72 and sha(json.dumps(s['jobs'],sort_keys=True).encode())==reg['hashes'][nm]
    phases.append(nm)
    seq=[compare('-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])) for c in s['jobs']if c['group']=='joint3']
    assert len(seq)==12
    rows+=seq
print(json.dumps(dict(phases=phases,summary={task:summarize([r for r in rows if task=='all'or r['task']==task]) for task in ('all','pull60','push25','push15')},cases=rows),allow_nan=False,indent=1))
