"""Read D006 only. Python + NumPy. No training or stepping. From a directory with jobs/ or specify it as argv[1].
Output is UTF-8 JSON. Use separate records for variants with shared starts and for repeated conditions.
"""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np

base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/root/autodl-tmp/iros-d006-20261212')
assert __debug__
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    return json.loads(f.read_bytes())
def longest(ms):
    return int(2*max([0]+[sum(1 for _ in g) for b,g in itertools.groupby(ms) if b]))
def snap(s,t):
    if t<0 or t>=len(s):return None
    a=s[t]
    return [float(x) for x in [t*0.002+.002,a[3],a[2]*1e3,*list(a[8:11]*1e3),a[1],a[4]*1e3,a[5],a[13]]]
def audit(job,tag,record,ref):
    d=base/'jobs'/job/tag
    m=read(d.parent/'native_plan.json')
    r=read(d/'result.json')
    assert r['from_zero'] and not r['origin'] and not r['truncated'] and r['steps']==r['physics_steps']
    assert r['trace']==sha(d/'trace.npz') and r['id']==tag
    with np.load(d/'trace.npz',allow_pickle=False) as z:
        s=z['signals'];c=z['control'];lo=z['low'];a=z['aux']
        ids=np.r_[z['qpos'][0],z['qvel'][0]].tobytes()
        cmd=np.c_[np.clip(lo[:,30:46],-1.,1.),c[:,-7:]]
    assert len(s)==r['steps'] and np.isfinite(s[:,:11]).all()
    assert np.array_equal(s[::10,0],c[:,1])
    assert m['root']==r['root']
    early=r['entry']['tick']*10<r['event_log'][1]['end_step']
    assert r['early']==early and r['full']==(r['events']==12 and not r['failure'])
    assert r['clean_full']==(r['full'] and not early)
    ii=np.flatnonzero(np.isin(s[:,0],[4,5]))
    E4=r['event_log'][3]['end_step'] if r['events']>=4 else None
    E5=r['event_log'][4]['end_step'] if r['events']>=5 else None
    ix=s[:,0]==6
    x=dict(job=job,method=tag,task=r['task'],root=r['root'],load=r['load'],hash=r['trace'],
           start=hashlib.sha256(ids).hexdigest(),arm=m['arm'],friction=m['friction'],damping=m['damping'],
           E=r['events'],success=r['full'],clean=r['clean_full'],early=early,
           reason=r['failure'],violations=r['violations'],steps=len(s),switch=r['sw'],grasp_end=E4,open_end=E5,
           release_N=float(s[ix,1].max()) if ix.any() else None,release_over_ms=int(2*(s[ix,1]>6).sum()),
           release_run_ms=longest(s[ix,1]>6),peak_N=float(s[:,1].max()),
           time_to_permit_ms=(r['entry']['tick']*10-r['event_log'][1]['end_step'])*2,
           max_deg=float(s[:,3].max()),ik_reject=r['ikfail'],config=hashlib.sha256(json.dumps(r['cfg'],sort_keys=True).encode()).hexdigest())
    detail=r['detail']
    for k in ['pre_x','trim','light','response_tick','unload_start','high_detect','turn_applied']:
        x[k]=detail.get(k)
    if len(ii):
        g=s[ii]
        assert np.max(abs(np.linalg.norm(g[:,8:11],axis=1)-g[:,2]))<1e-8
        assert abs(g[:,1].max()-r['loaded_peak'])<1e-6 and abs(1e3*g[:,2].max()-r['max_tcp_mm'])<1e-5
        assert E4==ii[0]
        if r['full']:assert g[:,1].max()<=6 and g[:,2].max()<=.005 and g[:,4].max()<=.02
        x.update(tcp_max_mm=float(g[:,2].max()*1000),loaded_N=float(g[:,1].max()),zone_mm=float(g[:,4].max()*1000),
                 unsupported=int((g[:,17]==0).sum()),one_or_zero_fingers=int((g[:,6]==0).sum()),
                 load_ms=int(2*len(ii)),start4=snap(s,E4),end5=snap(s,E5-1) if E5 else None,
                 at_peak_gap=snap(s,int(ii[g[:,2].argmax()])),last=snap(s,int(ii[-1])),
                 last_100ms=snap(s,int(ii[-1]-50)) if len(ii)>50 else None,
                 near5_ms=int(2*(g[:,2]>=.00475).sum()),near6_ms=int(2*(g[:,1]>=5.5).sum()),
                 first_4p75_ms=next((2*i for i in np.flatnonzero(g[:,2]>=.00475).tolist()),None))
        for ticks in [5,10,15,40,90,150,180,190,200,205,210]:
            j=(r['sw']+ticks)*10-1 if r['sw'] is not None else -1
            if ii[0]<=j<=ii[-1]:x['tick'+str(ticks)]=snap(s,j)
        p=x.get('unload_start')
        if type(p)==int:
            j=(r['sw']+p)*10
            x.update(before_unload=snap(s,j-1),remaining_loaded_ms=int((ii[-1]+1-j)*2))
        if r['task']=='pull25' and tag in ('policy','prior','pitch') and a.shape[1]>=35:
            j=r['sw'];z=a[j:min(len(a),int(ii[-1]//10+1)),30]
            x.update(saturation=next(iter(np.flatnonzero(z>=1.-1e-7).tolist()),None),boost_fraction=float(np.mean(z>=1.-1e-7)))
    if tag=='refined':ref=(cmd,s,ids)
    if tag=='policy':
        refcmd,rs,old=ref
        assert ids==old
        n=min(len(cmd),len(refcmd))
        delta=np.flatnonzero((cmd[:n]!=refcmd[:n]).any(axis=1))
        first=int(delta[0]) if len(delta) else None
        j=first*10 if first is not None else len(s)
        assert np.array_equal(s[:j],rs[:j])
        if first is None:assert len(s)==len(rs)
        x.update(first_change=first,first_vs_E4_ms=int((j-E4)*2) if first is not None and E4 else None)
    record.append(x)
    return ref

def main():
    record=[]
    for job in sorted((base/'jobs').iterdir()):
        if not job.name.startswith(('panel','cut','dom','newshort','oldshort','relief','pitch')):continue
        ref=None
        for p in sorted(job.glob('*/result.json'),key=lambda p:(p.parent.name=='policy',p.parent.name)):
            if 'from_zero' not in read(p):continue
            ref=audit(job.name,p.parent.name,record,ref)
    print(json.dumps(record,allow_nan=False))
if __name__=='__main__':main()
