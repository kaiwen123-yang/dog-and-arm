"""Extract matched closing trials on D54; evaluate all 2 ms outputs, not just the 50 Hz render frames."""
from pathlib import Path as P
from hashlib import sha256
import json,numpy as np
C=P('extra/closing')
spec=json.loads((C/'registry.json').read_bytes())
token=sha256((C/'registry.json').read_bytes()).hexdigest()
rows=[]
for batch in spec['blocks']:
    for job in batch:
        i=job['root'];m=job['law'];t=job['wave'];event=t['kind']
        p=C/f'fresh60_{i}_{event}_{m}.json'
        r=json.loads(p.read_bytes());assert r['job']==job and r['plan']==token
        file=C/r['array']
        assert sha256(file.read_bytes()).hexdigest()==r['array_sha']
        with np.load(file,allow_pickle=False)as z:
            d=z['dense'];u=z['external_Nm'];obs=z['observer']
            assert len(u)==len(d)==r['steps']
            assert np.array_equal(obs[:,0],np.arange(1,1+len(obs))*10)
        k=t['start'];n=t['n']
        idx=np.arange(len(d))-k
        mag=t['mag']*np.clip((idx+1)/t['ramp'],0.,1.)
        mag[idx>=n]=0.
        if event=='reverse':mag[idx>=t['turn']]*=-.85
        if event=='double':mag[(idx>=n*.30)&(idx<n*.61)]=0.
        if event=='ripple':mag*=.68+.32*np.cos(idx*.002*t['omega'])
        assert np.allclose(mag,u,atol=1.e-12,rtol=0)
        assert abs(d[:,4].max()-r['peak_N'])<1.e-10
        assert np.count_nonzero((d[:r['loaded_n'],[5,6]]>.01).all(1))==r['both_n']
        e=k+t.get('turn',0) if event=='reverse' else k
        first=r['activation']
        example=(i,event) in [(727,'sustained'),(727,'reverse'),(721,'late'),(726,'sustained'),(721,'double')]
        detail=[]
        if example:
            sample=np.unique(np.r_[np.arange(max(0,k-150),min(k+n+450,len(d)),5),np.argmax(d[:,4]),len(d)-1])
            sample=sample[sample<=k+n+450]
            act=np.searchsorted(obs[:,0],sample,side='right')-1
            detail=np.round(np.column_stack(((sample-e)*.002,d[sample,1],d[sample,3],d[sample,4],u[sample],np.where(act<0,1.,obs[act,3]))),6).tolist()
        rows.append(dict(held=i,profile=event,policy=m,strict=r['strict'],full=r['full'],reason=r['reason'],
               end_deg=r['end_deg'],peak=r['peak_N'],gap=r['max_grip_mm'],step_count=len(d),when=k*.002,
               onset_relative_end=(len(d)-1-k)*.002,first_action=first*.002 if first is not None else None,
               pre_changed=first is not None and first<k,trigger_match=r['marks'].get(str(k)),
               closing_s=next((x['end']*.002 for x in r['events']if x['phase']=='close'),None),
               exposed_steps=r['exposed'],array_sha=r['array_sha'],work_J=r['contact_work_J'],delay=job['cal']['delay'],
               input=t,integration=r['integration_sha'],samples=detail))
assert len(rows)==164
for q in rows:
    if q['profile']=='pin':continue
    a=next(x for x in rows if x['held']==q['held']and x['profile']==q['profile']and x['policy']=='fixed')
    assert q['integration']==a['integration']
    q['same_at_onset']=q['trigger_match']==a['trigger_match'] and a['trigger_match']is not None
print(json.dumps(rows,separators=(',',':'),allow_nan=False))
