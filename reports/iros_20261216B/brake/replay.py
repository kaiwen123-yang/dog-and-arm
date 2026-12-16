"""Rebuild contact gates from saved inputs only. No MuJoCo, controller or policy imports.
Run at iros-dynamic-20261216 with one idle CPU. The sole output is JSON on stdout.
"""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import numpy as np

CONTACT_SHA='208d3afbd320c80572b731aba6d3a5c265f9f2475e6b926be1aa53155f2d6bfc'
NAMES=('noforce','proposed','whole')
PROFILES=('quiet','sustain','release','reverse')
H=150


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(Path(p).read_bytes())


def ramp(u):
    x=min(1.,max(0.,u))
    return x**3*(10.-15.*x+6.*x*x)


def step(x,goal,limit):
    return x+max(-limit,min(limit,goal-x))


def first(mask):
    hits=np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def obsarrays(r):
    def unpack(folder,names,h):
        file=Path(folder)/(r['id']+'.npz')
        with np.load(file,allow_pickle=False) as z:
            out=[z[key] for key in names]
        raw=file.read_bytes() if folder=='decisions' else b''.join(a.tobytes() for a in out)
        check(sha(raw)==r[h],r['id']+' checksum '+folder)
        return out
    x,d=unpack('snapshots',['x','door'],'trace_sha')
    c,=unpack('contacts',['sample'],'contact_trace_sha')
    z,=unpack('decisions',['sample'],'decision_sha')
    y,=unpack('films',['sample'],'physical_sha')
    n=r['open_steps']
    offset=(-r['opening'])%10
    check(d.dtype==np.float64 and np.array_equal(d[:n,0],np.arange(n)),r['id']+' door clock')
    check(np.array_equal(c[:,0],d[:n,0]) and np.allclose(np.rad2deg(d[:n,1]),c[:,8],atol=.00001),r['id']+' contacts')
    check(np.array_equal(z[:,0],np.arange(offset,n,50)) and np.array_equal(y[:,0],np.arange(0,r['steps'],10)),r['id']+' decisions and commands')
    check(np.array_equal(x[x[:,0]<r['opening']+n,0]-r['opening'],np.arange(offset,n,10)),r['id']+' packet')
    return x,d[:n],c,z,y[y[:,65]==1]


def gates(r,x,d,c):
    n=len(c)
    startup=int(x[19,0])-r['opening']+1
    med=collections.deque(maxlen=3)
    fast,rest=None,None
    noise_hold=release=supply=force_gate=0.
    wavg=b=lower=upper=stall=wslow=demand_bound=0.
    count=0
    packets={int(a[0])-r['opening']:a for a in x}
    result=np.empty((n,10),float)
    pull_offset=math.atan2(.095,.724)
    for j,(angle,rate,depth) in enumerate(zip(d[:,1].tolist(),d[:,2].tolist(),c[:,2].tolist())):
        t=j*.002
        w=math.degrees(rate)
        wavg+=.02*(w-wavg)
        wslow+=.004*(w-wslow)
        noise_hold=.22 if depth>.05 else max(0.,noise_hold-.002)
        if r['case']['hand']!='noforce' and j in packets:
            p=packets[j]
            phi=angle+pull_offset
            med.append(math.cos(phi)*float(p[40])+math.sin(phi)*float(p[41]))
            if len(med)==3:
                f=sorted(med)[1]
                fast=f if fast is None else fast+.48*(f-fast)
                if rest is None or t<1.25:
                    rest=fast if rest is None else rest+.11*(fast-rest)
                else:
                    delta=fast-rest
                    clear=depth<.05 and noise_hold<=0.
                    if clear and force_gate<.10 and abs(delta)<.67:
                        rest+=.035*max(-.25,min(.25,delta))
                    count=min(6,count+1) if clear and delta>.63 else max(0,count-1)
                    if count>=3:
                        force_gate=max(force_gate,ramp((delta-.45)/.90))
                        supply=max(supply,delta)
                    if force_gate>.18 and clear and supply-delta>1.:
                        release=max(release,ramp((supply-delta-.85)/1.25))
                    if count<2 and (delta<.40 or not clear):
                        force_gate*=.977 if not clear else .875
                    supply*=.984
                    if force_gate<.025:
                        force_gate=supply=0.
        release*=.991
        ref=3.6 if r['switch_on'] and j>=startup else 1.8
        burst=ramp((w-wavg-.24)/.82)
        overspeed=ramp((w-ref-.15)/.82)
        b=max(.982*b,burst*max(overspeed,release))
        lower=max(.982*lower,burst*overspeed)
        upper=max(.982*upper,burst)
        angle_deg=math.degrees(angle)
        need=min(3.4,max(.85,(60.-angle_deg)/max(.5,54.-t)))
        stall=step(stall,ramp((need+.12-wslow)/.9)*ramp((t-1.6)/.8),.002*1.8)
        # Upper bound for the extra tangential reference suppressed by this
        # sample on the NEXT step. Risk, alignment and slack factors are [0,1].
        demand_bound=step(demand_bound,stall,.002*1.5)
        bound=.58*demand_bound*b*ramp((t+.002-2.)/1.)*(1.-ramp((angle_deg-24.)/8.))
        result[j]=(b,lower,upper,force_gate,release,burst,overspeed,stall,bound,w)
    return result


def window(a,d,z,start,cut,r):
    block=a[start:start+H]
    ticks=z[(z[:,0]>=start)&(z[:,0]<start+H)]
    check(len(block)==H and len(ticks)==3,r['id']+' partial window')
    rel=lambda k:None if k is None else 2*(int(k)+start-cut)
    nz=ticks[ticks[:,3]>.25]
    ev=block[:,0]>.25
    rising=ev & (a[start-1:start+H-1,0]<=.25)
    changing=[]
    for row in nz:
        at=int(np.searchsorted(z[:,0],row[0]))
        changing.append(dict(ms=int(2*(row[0]-cut)),solver_index=int(row[6]),
                 request=row[15:19].tolist(),prior_request=z[at-1,15:19].tolist(),
                 new_request=bool(np.any(z[at-1,15:19]!=row[15:19])),
                 max_abs_wheel_command_rad_s=float(row[30])))
    return dict(above_steps=int(ev.sum()),first_ms=rel(first(ev)),rise_ms=rel(first(rising)),
          peak=float(block[:,0].max()),release_term_max=float(block[:,4].max()),
          simultaneous_steps=int(np.sum((block[:,5]>.25)&(np.maximum(block[:,4],block[:,6])>.25))),
          release_rise_ms=rel(first((block[:,4]>.25)&(a[start-1:start+H-1,4]<=.25))),
          release_evidence_ms=rel(first(block[:,4]>.25)),burst_ms=rel(first(block[:,5]>.25)),
          overspeed_ms=rel(first(block[:,6]>.25)),speed_only_steps=int((block[:,1]>.25).sum()),
          max_suppressed_pull_mm=float(block[:,8].max()),speed_abs_max=float(np.max(abs(block[:,9]))),
          net_max_N=float(d[start:start+H,3].max()),slow_samples_over_threshold=len(nz),decisions=changing)


def audit(g,r,old):
    key=r['id']
    x,d,c,z,y=obsarrays(r)
    a=gates(r,x,d,c)
    ctl=r['contact']
    expected=ctl['first'].get('brake_gate')
    first_step=None if expected is None else round(500*expected['t_s'])-1
    observed=int((a[:,0]>.25).sum())
    peak=float(a[:,0].max())
    integral=float(np.where(a[:,0]>=1.e-8,a[:,0],0.).sum()*.002)
    peak_err=abs(peak-ctl['peak'].get('brake_gate',0.))
    int_err=abs(integral-ctl['integrated'].get('brake_gate',0.))
    idx=z[:,0].astype(int)
    sample_err=np.max(abs(a[idx][:,[3,0,7]]-z[:,2:5]),axis=0)
    check(np.all(a[:,1]<=a[:,0]+1e-12) and np.all(a[:,0]<=a[:,2]+1e-12),key+' gate bounds')
    check(observed==ctl['brake_steps'] and first_step==first(a[:,0]>.25),key+' step count/first')
    check(peak_err<1e-8 and int_err<1e-8 and sample_err.max()<1.e-6,key+' peak/integral/samples '+str((peak_err,int_err,sample_err)))
    check(int((a[:,3]>.25).sum())==ctl['increased_steps'] and int((a[:,7]>.5).sum())==ctl['slow_steps'],key+' increased/slow')
    onset,cut=r['case']['env']['onset'],r['off_tick']
    before=window(a,d,z,cut-H,cut,r)
    after=window(a,d,z,cut,cut,r)
    check(bool(after['slow_samples_over_threshold'])==old['decision_brake_300'],key+' mismatch with old 100ms check')
    # Independent count/time constraints, using only the kinematic bounds and
    # all-episode count, with no access to inferred force-release magnitudes.
    mask=np.zeros(len(a),bool)
    mask[cut:cut+H]=True
    lo,hi=a[:,1]>.25,a[:,2]>.25
    low=max(int(lo[mask].sum()),observed-int(hi[~mask].sum()))
    high=min(int(hi[mask].sum()),observed-int(lo[~mask].sum()))
    check(low<=after['above_steps']<=high,key+' count interval')
    gate_id=first(a[:,3]>.25)
    check((None if gate_id is None else 2*gate_id)==old['first_delta_ms'],key+' load check')
    out=dict(id=key,digest=r['digest'],passes=r['pass_strict'],failure=r['failure'],
             final_deg=r['door_deg'],open_steps=len(a),onset_ms=2*onset,cut_ms=2*cut,
             load_detection_ms=None if gate_id is None else 2*(gate_id-onset),
             all_steps=observed,first_step=first_step,peak=peak,peak_error=peak_err,integral_error=int_err,
             max_error_100ms=sample_err.tolist(),bounds_300_steps=[low,high],
             pre300=before,post300=after,shifted_post300=window(a,d,z,cut+1,cut,r))
    if r['env']==620 and r['profile']=='reverse':
        out['brake_at_2ms']=[round(float(v),8) for v in a[cut:cut+H,0]]
    return out,(y,z,r['opening'],cut,r['branch'])


def compare(ref,target):
    y,z,opening,cut,s=ref
    u,v,op2,c2,ss=target
    check((opening,cut,s)==(op2,c2,ss) and s is not None,'no common branch')
    def delta(a,b,clock):
        n=min(len(a),len(b))
        mask=(clock[:n]>=cut)&(clock[:n]<cut+H)
        dif=np.abs(a[:n][mask]-b[:n][mask])
        k=first(np.max(dif,axis=1)>1.e-6)
        return None if k is None else int(2*(clock[:n][mask][k]-cut))
    return dict(arm_ms=delta(y[:,49:55],u[:,49:55],y[:,0]-opening),
                wheels_ms=delta(y[:,[36,40,44,48]],u[:,[36,40,44,48]],y[:,0]-opening),
                solver_request_ms=delta(z[:,15:19],v[:,15:19],z[:,0]))


def main():
    check(len(os.sched_getaffinity(0))==1 and os.sched_getscheduler(0)==os.SCHED_IDLE,'need 1 idle CPU')
    check(sha(Path('src/contact.py').read_bytes())==CONTACT_SHA,'unexpected contact.py')
    report=read('extra/hand_report.json')
    check(report['complete'],'missing hand records')
    results={}
    groups=[]
    for g in NAMES:
        for i in range(617,625):
            shared={}
            for profile in PROFILES:
                prior=report['rows'][f'{i}/{profile}'][g]
                r=read('receipts/'+prior['id']+'.json')
                check(r['digest']==prior['digest'] and r['env']==i and r['profile']==profile,prior['id'])
                results[g,i,profile],shared[profile]=audit(g,r,prior)
            for profile in ('release','reverse'):
                results[g,i,profile]['vs_sustain']=compare(shared['sustain'],shared[profile])
        for p in PROFILES:
            rows=[results[g,i,p] for i in range(617,625)]
            got=lambda col,key:sum(v[col][key]>0 for v in rows)
            dd=[v['post300']['first_ms'] for v in rows if v['post300']['first_ms'] is not None]
            groups.append(dict(method=g,profile=p,
                high_rate=got('post300','above_steps'),before=got('pre300','above_steps'),
                shifted=got('shifted_post300','above_steps'),sampled=got('post300','slow_samples_over_threshold'),
                high_rate_ms=dd,active_steps=sum(v['post300']['above_steps'] for v in rows),
                pre_release_evidence=sum(v['pre300']['release_term_max']>.25 for v in rows),
                release_rises=sum(v['post300']['release_rise_ms'] is not None for v in rows),
                speed_bursts=sum(v['post300']['burst_ms'] is not None for v in rows),
                concurrent=got('post300','simultaneous_steps'),
                velocity_only=got('post300','speed_only_steps'),
                bound_unambiguous=sum(v['bounds_300_steps'][0]==v['bounds_300_steps'][1] for v in rows),
                release_evidence=sum(v['post300']['release_term_max']>.25 for v in rows),
                changed_vs_sustain={k:sum(v['vs_sustain'][k] is not None for v in rows)
                     for k in ('arm_ms','wheels_ms','solver_request_ms')} if p in ('release','reverse') else None,
                median_speed=statistics.median(v['post300']['speed_abs_max'] for v in rows),
                median_net=statistics.median(v['post300']['net_max_N'] for v in rows)))
    pairs=[]
    for i in range(617,625):
        for p in PROFILES:
            left=results['noforce',i,p]
            right=results['proposed',i,p]
            if left['post300']['above_steps']!=right['post300']['above_steps']:
                pairs.append(dict(root=i,profile=p,same_digest=left['digest']==right['digest'],
                                  active_steps=[x['post300']['above_steps'] for x in (left,right)]))
    out=dict(controller_sha=CONTACT_SHA,checked=len(results),groups=groups,differing_gate_durations=pairs,
             rows={f'{g}/{i}/{p}':r for (g,i,p),r in results.items()})
    print(json.dumps(out,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    main()
