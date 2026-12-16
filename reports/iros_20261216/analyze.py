"""Offline matched-factor audit. Never imports a controller or runs MuJoCo.

From the D54 run directory: python -B src/analyze.py [--require-complete]
The default also emits explicitly incomplete reports for interrupted runs.
Missing receipts are pending. Contradictory evidence is a hard error.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


DESIGN = 'ecf343e8c1771ac5a9540d819f72927b9e3820907ee6fdb665ddba2e1773e36c'
DT = 0.002
BOOT = 5000
SEED = 12162026
S, P, W, J, U, V = ('cmp40w0p0','cmp40w0p1','cmp40w1p0','cmp40w1p1','cmp00w0p0','cmp00w1p1')
NAMES = {S:'驻车', P:'调姿', W:'轮动', J:'联动', U:'驻车无减载', V:'联动无减载'}
CORE = [S,P,W,J]
ALL = CORE+[U,V]
FIELDS = ['digest','physical_sha','trace_sha','contact_trace_sha','initial','prefix','opening',
          'steps','pass_strict','pass_p6','failure','open_steps','both_steps','events']
STUDIES = {'all':'全部已见起点','pull':'仅拉门','core':'开发组（含一条推门）','near90':'201–212',
           'high':'401–412 与 501–512','high4':'401–412','high5':'501–512'}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon(obj):
    return sha(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())


def read(path):
    return json.loads(path.read_bytes())


def uid(c):
    return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])


def identity(c):
    return ('推' if c['task']=='push25' else '拉')+str(c['env']['slot'])


def stratum(c):
    n=c['env']['slot']
    return 'near90' if 201<=n<=212 else 'high4' if 401<=n<=412 else 'high5' if 501<=n<=512 else 'core'


def read_design(root,prior):
    d=read(root/'design.json')
    check(canon(d)==DESIGN,'design.json changed')
    base=prior/'delivery/balance_plan.json'
    check(sha(base.read_bytes())==d['base_sha256'],'frozen source plan changed')
    original={uid(c):c for block in read(base).values() for c in block}
    jobs={}
    for k,cell in d['cells'].items():
        c=dict(original[cell['base']],**cell['changes'])
        check(uid(c)==k and canon(c)==cell['expected_input_sha256'],k+' input')
        if cell['original']:
            check(dict(original[cell['original']],group=c['group'])==c,k+' reuse')
        jobs[k]=c
    prev={k:v['original'] for k,v in d['cells'].items() if v['original']}
    first={k:c for k,c in jobs.items() if k not in prev and d['cells'][k]['base'] in d['replay_checks']}
    rest={k:c for k,c in jobs.items() if k not in prev and k not in first}
    replay={k:original[k] for k in d['replay_checks']}
    check((len(prev),len(replay),len(first),len(rest))==(56,6,23,145),'design count')
    return d,original,jobs,prev,dict(replay=replay,counterexamples=first,regression=rest)


def geometry(prior):
    scene=prior/'shadow/sim/scenes/assembly_preview.xml'
    check(sha(scene.read_bytes())=='8bad8d66283f9b450822a2ff5edf61fe4c4d167aea08d3f2970fdd10d04ec1af','scene')
    body=lambda n:tree.find(".//body[@name='"+n+"']")
    vec=lambda b,k:np.fromstring(b.get(k),sep=' ')
    tree=ET.parse(scene)
    links=[body('piper_link'+str(i)) for i in range(1,7)]
    offsets=[vec(b,'pos') for b in links]
    fixed=Rotation.from_quat([vec(b,'quat')[[1,2,3,0]] for b in links]).as_matrix()
    lo,hi=np.array([vec(b.find('joint'),'range') for b in links]).T
    tip=vec(body('piper_gripper_base'),'pos')+[0.,0.,.115]
    base=vec(body('piper_base_link'),'pos')
    def fk(q):
        pos=np.tile(base,(len(q),1))
        rot=np.tile(np.eye(3),(len(q),1,1))
        for i in range(6):
            pos+=rot@offsets[i]
            rot=rot@fixed[i]@Rotation.from_euler('z',q[:,i:i+1]).as_matrix()
        return pos+rot@tip
    return fk,lo,hi


def load_arrays(root,r):
    arrays=[]
    for folder,fields,digest in [('films',['sample'],'physical_sha'),('snapshots',['x','door'],'trace_sha'),
                                 ('contacts',['sample'],'contact_trace_sha')]:
        path=root/folder/(r['id']+'.npz')
        with np.load(path,allow_pickle=False) as f:
            values=[f[k] for k in fields]
        check(sha(b''.join(a.tobytes() for a in values))==r[digest] and
              all(np.isfinite(a).all() for a in values),str(path))
        arrays.extend(values)
    return arrays


def verify(root,k,c,build):
    r=read(root/'receipts'/(k+'.json'))
    check(r['id']==k==uid(c) and r['case']==c and r['build']==build,k+' provenance')
    check(r['task']==c['task'] and r['env']==c['env']['slot'] and r['group']==c['group'],k+' ID')
    check(r['profile']=='quiet' and r['applied_peak_Nm']==0 and r['applied_impulse_Nms']==0,k+' external load')
    check(r['prefix'] and r['initial'] and re.fullmatch('[a-f0-9]{64}',r['digest']),k+' digest')
    check(r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0),k+' score')
    if r['pass_strict']:
        check(len(r['events'])==13 and not r['failure'] and r['peak_loaded_N']<=6 and r['tcp_mm']<=5,k+' pass')
    else:
        check(r['failure'] or r['arm_min_rad']<0,k+' missing failure')
    return r


def measure(root,r,c,geo,source):
    fk,lo,hi=geo
    k=r['id']
    y,x,door,a=load_arrays(root,r)
    n=r['open_steps']
    check(n>0 and y.shape[1]==69 and a.shape==(n,9) and door.shape[1]==5 and x.shape[1]==75,k+' shapes')
    check(np.array_equal(y[:,0],np.arange(0,r['steps'],10)),k+' film clock')
    d=door[:n]
    check(np.array_equal(d[:,0],np.arange(n)) and np.array_equal(a[:,0],d[:,0]),k+' dense clock')
    deg=np.degrees(d[:,1])
    check(np.allclose(a[:,8],deg,atol=1e-5,rtol=0),k+' contact clock')
    if r['observed_X_N'] is not None:
        check(abs(float(np.mean(x[6:20,40]))-r['observed_X_N'])<1e-5,k+' gate')
    miss=np.flatnonzero(a[:,7]==0)
    check(np.array_equal(a[:,7],np.minimum(a[:,5],a[:,6])>.01) and
          len(miss)==n-r['both_steps']==r['off_fingers'],k+' two-finger count')
    op=y[y[:,65]>0].astype(float)
    idx=op[:,0].astype(int)-r['opening']
    check(np.array_equal(idx,np.arange((-r['opening'])%10,n,10)) and np.array_equal(op[:,68],a[idx,7]),k+' film OPEN')
    check(np.allclose(np.degrees(op[:,32]),deg[idx],atol=1e-5,rtol=0),k+' pose clock')
    q=op[:,24:30]
    margin=np.degrees(np.minimum(q-lo,hi-q))
    rot=Rotation.from_quat(op[:,[5,6,7,4]])
    rel=fk(q)
    xyz=rot.apply(rel)+op[:,1:4]
    ang=op[:,32]
    rx=.095 if c['task']=='push25' else -.095
    h=np.c_[1.5+rx*np.cos(ang)-.724*np.sin(ang),-.425+rx*np.sin(ang)+.724*np.cos(ang),np.full(len(ang),.85)]
    fkerr=float(np.max(np.abs(1000*np.linalg.norm(xyz-h,axis=1)-d[idx,4])))
    check(fkerr<.0003,k+' forward kinematics')
    axis=rot[0].apply([1.,0,0])[:2]
    xy=1000*(op[:,1:3]-op[0,1:3])
    longitudinal=xy@(axis/np.linalg.norm(axis))
    ref=1000*op[:,66]
    bump=op[:,67]
    wheel_rad=np.ptp(op[:,[11,15,19,23]],axis=0)
    wheel_cmd=float(np.max(np.abs(op[:,[36,40,44,48]])))
    check(bool(np.any(bump!=0))==c['posture'],k+' posture request mismatch')
    if c['wheels']:
        check(ref[-1]*c['length']>0 and np.max(np.abs(ref))<=1000*abs(c['length'])+.001 and
              r['wheel_steps']>0 and wheel_cmd>1e-6 and np.min(wheel_rad)>0,k+' rolling request mismatch')
    else:
        check(not np.any(ref!=0),k+' unexpected moving reference while parked')
    # Observed direction and range are diagnostics, never substitutes for the frozen judge.
    i=np.arange(0,len(op)-10,10)
    j=i+10
    off=np.r_[0,np.cumsum(a[:,7]==0)]
    valid=(off[idx[j]+1]-off[idx[i]])==0
    simultaneous=valid & (op[j,32]>op[i,32]) & (1000*np.linalg.norm(rel[j]-rel[i],axis=1)>=.5)
    shift=np.linalg.norm(xy[j]-xy[i],axis=1)
    def overlap(threshold):
        return int(np.sum(simultaneous & (shift>=threshold)))
    def cross(v):
        hit=np.flatnonzero(deg>=v)
        return round(int(hit[0])*DT,3) if len(hit) else None
    t35,t40,t58,t5955=map(cross,(35,40,58,59.55))
    middle=(deg[idx]>=35)&(deg[idx]<40)
    late=np.flatnonzero(deg[idx]>=58)
    peak=int(d[:,3].argmax())
    last_off=np.flatnonzero(np.diff((a[:,2]>0).astype(int))==-1)+1
    start=np.flatnonzero(np.diff((a[:,2]>0).astype(int))==1)
    last=last_off[-1] if len(last_off) else None
    at_overlap=int(sum((a[miss,2]>.05)&(a[miss,4]>.05)))
    check(at_overlap==r['during_return_and_press'],k+' overlap')
    loss_deltas=[]
    for m in miss:
        ix=np.searchsorted(start,m)-1
        if ix>=0 and a[m,2]>.05:
            loss_deltas.append(round(int(m-start[ix])*DT,3))
    return dict(uid=uid(c),source=source,source_id=k,group=c['group'],task=c['task'],slot=c['env']['slot'],
        root=identity(c),stratum=stratum(c),wheels=int(c['wheels']),posture=int(c['posture']),balance=c['balance'],
        full=int(r['pass_strict']),both=int(r['pass_strict'] and not len(miss)),failure=r['failure'] or
        ('' if r['pass_strict'] else 'arm_limit'),events=len(r['events']),steps=r['steps'],open_steps=n,
        open_s=round(n*DT,3),total_s=round(r['steps']*DT,3),final_deg=r['door_deg'],open_max_deg=float(deg.max()),
        peak_N=r['peak_N'],peak_loaded_N=r['peak_loaded_N'],peak_open_N=float(d[peak,3]),peak_open_s=round(peak*DT,3),
        gap_mm=r['tcp_mm'],slip_mm_s=1000*r['slip_wheel_xy_z_peak'][0],support_min_N=min(r['support_min']),
        grip_min_N=min(r['finger_min']),arm_margin_deg=float(margin.min()),
        middle_margin_deg=float(margin[middle].min()) if np.any(middle) else None,body_mm=float(longitudinal[-1]),
        body_span_mm=float(np.ptp(longitudinal)),ref_end_mm=float(ref[-1]),posture_peak=float(np.max(np.abs(bump))),
        wheel_min_span_rad=float(np.min(wheel_rad)),wheel_max_span_rad=float(np.max(wheel_rad)),
        wheel_cmd_peak_rad_s=wheel_cmd,wheel_reference_followed=bool(ref[-1]*longitudinal[-1]>0) if c['wheels'] else None,
        wheel_steps=r['wheel_steps'],windows=len(i),sim_01=overlap(.1),sim_02=overlap(.2),sim_04=overlap(.4),
        share_02=overlap(.2)/len(i) if len(i) else None,fk_error_mm=fkerr,t35=t35,t40=t40,t58=t58,t5955=t5955,
        mid_s=round(t40-t35,3) if t40 is not None else None,tail_s=round(t5955-t58,3) if t5955 is not None else None,
        tail_ref_mm=1000*abs(float(op[-1,66]-op[late[0],66])) if len(late) else None,
        tail_span_mm=float(np.ptp(longitudinal[late[0]:])) if len(late) else None,
        refresh=r['refresh_count'],last_return_end_s=round(int(last)*DT,3) if last is not None else None,
        z_at_last_return_end_mm=float(a[last,1]) if last is not None else None,
        end_z_mm=float(a[-1,1]),end_finger1_N=float(a[-1,5]),end_finger2_N=float(a[-1,6]),
        missing=len(miss),missing_50hz=int(sum(op[:,68]==0)),loss_at_peak=int(peak in miss),
        miss_f1=int(sum(a[miss,5]<=.01)),miss_f2=int(sum(a[miss,6]<=.01)),during_overlap=at_overlap,
        loss_min_deg=float(deg[miss].min()) if len(miss) else None,loss_max_deg=float(deg[miss].max()) if len(miss) else None,
        loss_delay_min_s=min(loss_deltas,default=None),loss_delay_max_s=max(loss_deltas,default=None),
        switch_X_N=r['observed_X_N'],branch=r['switch_on'],depth_mode=r['depth_mode'],
        prefix=r['prefix'],initial=r['initial'],opening=r['opening'],build=r['build'],digest=r['digest'],
        physical_sha=r['physical_sha'],trace_sha=r['trace_sha'],contact_trace_sha=r['contact_trace_sha'])


def collect(root,prior):
    d,original,jobs,prev,waves=read_design(root,prior)
    geo=geometry(prior)
    validated={}
    old={k:verify(prior,k,c,d['expected_build']) for k,c in original.items()}
    for wave,spec in waves.items():
        plan=root/'delivery'/(wave+'.plan.json')
        if plan.is_file():
            p=read(plan)
            check(len(p['jobs'])==len(spec) and {uid(c):c for c in p['jobs']}==spec,wave+' plan')
            check(sha(json.dumps(p['sources'],sort_keys=True).encode())==p['build'],wave+' source identity')
            for loc,h in p['sources'].items():
                check(sha((root/loc).read_bytes())==h,wave+' file '+loc)
            for k,c in spec.items():
                if (root/'receipts'/(k+'.json')).is_file():
                    validated[k]=verify(root,k,c,p['build'])
        else:
            check(not any((root/'receipts'/(k+'.json')).exists() for k in spec),wave+' receipts without plan')
    replay=[]
    for k in waves['replay']:
        if k in validated:
            r=validated[k]
            load_arrays(root,r)
            check(all(r[j]==old[k][j] for j in FIELDS),k+' replay mismatch')
            replay.append(k)
    rows=[]
    checked_prior=[]
    if len(replay)==6:
        for k,c in jobs.items():
            if k in prev:
                r,source,location=old[prev[k]],'reuse',prior
            elif k in validated:
                r,source,location=validated[k],'new',root
            else:
                continue
            base=old[d['cells'][k]['base']]
            check(all(r[f]==base[f] for f in ['initial','opening','prefix','profile','task']),k+' prefix')
            check(r['case']['env']==base['case']['env'],k+' environment')
            if c['group'] in (U,V) and stratum(c)=='high4':
                prev_id=k.replace(c['group'],'armhigh' if c['group']==U else 'frozenhigh',1)
                previous=read(prior/'receipts'/(prev_id+'.json'))
                check(all(r[f]==previous[f] for f in FIELDS if f!='contact_trace_sha'),k+' old control differed')
                checked_prior.append(k)
            rows.append(measure(location,r,c,geo,source))
    else:
        check(len(validated)==len(replay),'new cases before six replay gates')
    missing=sorted(set(jobs)-{r['uid'] for r in rows})
    meta=dict(status='complete' if not missing else 'incomplete',complete=not missing,
        verified_cells=len(rows),expected_cells=224,reused=sum(x['source']=='reuse' for x in rows),
        new=sum(x['source']=='new' for x in rows),replays=replay,prior_checks=checked_prior,
        pending_by_wave={w:sorted(set(s)-set(validated)) for w,s in waves.items()},
        missing_cells=missing,design_canonical_sha256=DESIGN,reference_tree=d['reference_tree'])
    if not missing:
        check(len(checked_prior)==24 and meta['new']==168 and meta['reused']==56,'totals')
    return rows,meta


def exact(gain,loss):
    n=gain+loss
    return min(1.,2*sum(math.comb(n,i) for i in range(min(gain,loss)+1))/2**n)


def wilson(k,n):
    if not n:
        return None
    z=1.95996398454
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-half),min(1.,center+half)]


def variation(vals,labels):
    # Resample whole matched starting conditions, preserving the observed mix.
    if len(vals)<2:
        return None
    a=np.asarray(vals,float)
    rng=np.random.default_rng(SEED)
    means=np.zeros(BOOT)
    for group in sorted(set(labels)):
        values=a[np.array(labels)==group]
        means+=rng.choice(values,size=(BOOT,len(values)),replace=True).sum(1)/len(a)
    return np.quantile(means,[.025,.975]).tolist()


def distribution(x):
    y=[float(v) for v in x if v is not None]
    if not y:
        return dict(n=0,median=None)
    return dict(n=len(y),median=float(np.median(y)),min=min(y),max=max(y),
                positive=sum(v>0 for v in y),negative=sum(v<0 for v in y))


def paired(blocks,a,b):
    items=[(r[a],r[b]) for r in blocks if a in r and b in r]
    out=dict(A=a,B=b,n=len(items))
    for key in ['full','both']:
        gains=[x['root'] for x,y in items if y[key]>x[key]]
        losses=[x['root'] for x,y in items if y[key]<x[key]]
        dif=[y[key]-x[key] for x,y in items]
        out[key]=dict(A=sum(x[key] for x,y in items),B=sum(y[key] for x,y in items),
            gain=gains,loss=losses,pass_pass=sum(x[key]*y[key] for x,y in items),
            fail_fail=[x['root'] for x,y in items if not (x[key] or y[key])],
            delta=sum(dif)/len(items) if items else None,ci95=variation(dif,[x['stratum'] for x,y in items]),
            p_exact=exact(len(gains),len(losses)) if items else None)
    ok=[(x,y) for x,y in items if x['full'] and y['full']]
    out['joint_success_delta']={k:distribution(y[k]-x[k] for x,y in ok) for k in
        ['open_s','total_s','peak_N','peak_loaded_N','gap_mm','slip_mm_s','arm_margin_deg','body_mm']}
    out['reached_delta']={k:distribution(y[k]-x[k] for x,y in items if x[k] is not None and y[k] is not None)
                            for k in ['mid_s','tail_s','t58','middle_margin_deg']}
    out['identical_physics']=[x['root'] for x,y in items if x['digest']==y['digest']]
    return out


def difference(blocks,groups):
    # Order is neither, factor A only, factor B only, both.
    selected=[[r[g] for g in groups] for r in blocks if all(g in r for g in groups)]
    out={'groups':groups,'n':len(selected)}
    for key in ['full','both']:
        by_id={a['root']:a[key]-b[key]-c[key]+d[key] for a,b,c,d in selected}
        vals=list(by_id.values())
        out[key]=dict(mean=sum(vals)/len(vals) if vals else None,
            ci95=variation(vals,[r[0]['stratum'] for r in selected]),nonzero={k:v for k,v in by_id.items() if v})
    out['all_four_pass_delta']={k:distribution(a[k]-b[k]-c[k]+d[k] for a,b,c,d in selected
        if all(v['full'] for v in (a,b,c,d))) for k in ['open_s','peak_loaded_N','gap_mm','arm_margin_deg']}
    return out


def oracle(blocks,groups):
    selected=[r for r in blocks if all(g in r for g in groups)]
    out=dict(n=len(selected),groups=groups)
    for f in ['full','both']:
        counts={g:sum(r[g][f] for r in selected) for g in groups}
        best=max(counts.values())
        any_ok=sum(max(r[g][f] for g in groups) for r in selected)
        out[f]=dict(fixed=counts,best=best,per_root=any_ok,extra=any_ok-best,
            winners=[g for g in groups if counts[g]==best] if selected else [],
            unique={g:[r[g]['root'] for r in selected if r[g][f] and sum(r[m][f] for m in groups)==1]
                    for g in groups})
    return out


def aggregate(rows):
    full=sum(r['full'] for r in rows)
    both=sum(r['both'] for r in rows)
    ok=[r for r in rows if r['full']]
    summaries={k:distribution(r[k] for r in rows) for k in
        ['body_mm','sim_02','share_02','mid_s','tail_s','tail_ref_mm','tail_span_mm','refresh']}
    return dict(n=len(rows),full=full,both=both,full_wilson95=wilson(full,len(rows)),
        both_wilson95=wilson(both,len(rows)),failures={r['root']:r['failure'] for r in rows if not r['full']},
        missing_ids=[r['root'] for r in rows if r['missing']],missing_steps=sum(r['missing'] for r in rows),
        cost_if_success={k:distribution(r[k] for r in ok) for k in
        ['open_s','peak_N','gap_mm','arm_margin_deg','slip_mm_s']},motion=summaries)


def summarize(rows,meta):
    by_id=collections.defaultdict(dict)
    for r in sorted(rows,key=lambda v:(v['slot'],v['task'])):
        block=by_id[r['root']]
        check(r['group'] not in block,r['root']+' duplicate cell')
        block[r['group']]=r
    for name,block in by_id.items():
        check(len({r['prefix'] for r in block.values()})==1,name+' unmatched prefix')
    check(len({r['prefix'] for r in rows})==len(by_id),'duplicate physical initial histories')
    panels={}
    for key in STUDIES:
        def accept(r):
            return key=='all' or r['stratum']==key or (key=='high' and r['stratum'] in ['high4','high5']) or (
                   key=='pull' and r['task']=='pull60')
        blocks=[v for v in by_id.values() if accept(next(iter(v.values())))]
        high=key in ('high','high4','high5')
        groups=ALL if high else CORE
        pairs=[(S,J),(S,P),(S,W),(P,J),(W,J),(P,W)]
        if high:
            pairs.extend([(U,V),(U,S),(V,J)])
        panel=dict(roots=len(blocks),cells={g:aggregate([r[g] for r in blocks if g in r]) for g in groups},
            pairs={a+'_'+b:paired(blocks,a,b) for a,b in pairs},wheel_posture=difference(blocks,[S,W,P,J]),
            oracle4=oracle(blocks,CORE),oracle2=oracle(blocks,[S,J]))
        if high:
            panel.update(balance_body=difference(blocks,[U,V,S,J]),oracle6=oracle(blocks,ALL))
        panels[key]=panel
    bad=[r for r in rows if r['missing']]
    contact=dict(with_missing=len(bad),at_open_peak=sum(r['loss_at_peak'] for r in bad),
       sample_totals={k:sum(r[k] for r in bad) for k in ['missing','missing_50hz','miss_f1','miss_f2','during_overlap']},
       angle_deg=[min((r['loss_min_deg'] for r in bad),default=None),max((r['loss_max_deg'] for r in bad),default=None)],
       missed_at_50hz=sum(r['missing_50hz']==0 for r in bad))
    meta.update(roots=len(by_id),distinct_digests=len({r['digest'] for r in rows}),
        total_steps=sum(r['steps'] for r in rows),new_steps=sum(r['steps'] for r in rows if r['source']=='new'),
        max_fk_error_mm=max((r['fk_error_mm'] for r in rows),default=None),bootstrap_reps=BOOT,bootstrap_seed=SEED)
    rolling=[r for r in rows if r['wheels']]
    parked=[r for r in rows if not r['wheels']]
    movement=dict(rolling=len(rolling),parked=len(parked),parked_with_stabilizer_command=sum(r['wheel_steps']>0 for r in parked),
        parked_max_abs_body_mm=max((abs(r['body_mm']) for r in parked),default=None),
        parked_max_body_span_mm=max((r['body_span_mm'] for r in parked),default=None),
        rolling_min_abs_body_mm=min((abs(r['body_mm']) for r in rolling),default=None),
        rolling_min_wheel_span_rad=min((r['wheel_min_span_rad'] for r in rolling),default=None),
        rolling_direction_mismatch=[r['uid'] for r in rolling if not r['wheel_reference_followed']])
    return dict(**meta,panels=panels,contact=contact,movement=movement)


def fmt(v,n=3):
    return '—' if v is None else f'{v:.{n}f}'


def pct(v):
    return '—' if v is None else f'{v*100:.1f}'


def interval(v):
    return '—' if v is None else f'[{pct(v[0])}, {pct(v[1])}]'


def ids(values):
    return '、'.join(values) or '无'


def report(rows,a):
    blocks=collections.defaultdict(dict)
    for row in rows:
        blocks[row['root']][row['group']]=row
    panel=a['panels']
    matched=panel['all']['pairs'][S+'_'+J]
    m=matched['full']
    b=matched['both']
    oracle4=panel['all']['oracle4']
    lines=['# M1 与 Piper H 同起点控制归因','']
    put=lines.append
    if not a['complete']:
        put('**未结算 · incomplete**　未到的回执不记作失败。下文只描述已验子集，先完成的样本可能偏向提前失败或短程运行。暂不选模型或更换基线。')
    else:
        put(f"**已完成 224 格。** 采用同一手端的驻车与联动在 {matched['n']} 个已见起点上分别完成 {m['A']}、{m['B']} 次，"
            f"联动新增成功 {len(m['gain'])} 次，新增失败 {len(m['loss'])} 次。另要求开启期双指始终承载时分别通过 {b['A']}、{b['B']} 次。"
            f"在减载系数 0.40 的四种方法中，逐个起点事后选优比最佳固定方案最多多完成 {oracle4['full']['extra']} 个。")
    put(f"\n原始清单 44 个条件、224 格。6 项复演已验 {len(a['replays'])}/6，不增加科学分母。"
        f"已计 {a['verified_cells']}/224 格，其中旧版复用 {a['reused']}/56、新运行 {a['new']}/168。"
        f"401–412 的旧无减载物理摘要复核 {len(a['prior_checks'])}/24。计分格覆盖 {a['roots']} 个抓稳历史、"
        f"{a['distinct_digests']} 个不同物理摘要、{a['total_steps']:,} 个物理步。")
    put('\n[逐格数据](cells.csv) · [分组、精确配对与缺项](analysis.json) · [冻结输入](design.json)')
    put('\n全部使用 P6 已知门几何、真实把手位姿与阶段，保留原门模型及裁判。'
        '按同起点切换新增滚动与额外腿姿。驻车仍有支撑稳定环。'
        '默认手端减载系数为 0.40，仅在回正重叠时减小侧向牵引参考。实际受力和分支是否触发各由自身闭环决定。')
    if not rows:
        put('\n六项复演全部通过之前，旧 56 格不计入新研究。各阶段待验 ID 见 analysis.json。')
        return '\n'.join(lines)+'\n'
    put('\n## 1　同一条件上的整程与双指接触\n')
    put('整程按原 13 阶段判决与臂关节界限。连续列要求整程通过且每个开启子步两指法向力均超过 0.01 N。'
        '各组有重叠，不能相加。各列仅在分母与配对起点相同的情况下直接比较。\n')
    put('| 样本 | 控制 | 已验 | 整程 | 整程参考 95% 区间，% | 连续 | 有缺载的轨迹 | 整程失败起点 |')
    put('|---|---|---:|---:|---|---:|---:|---|')
    for key in ['all','pull','core','near90','high','high4','high5']:
        for g,v in panel[key]['cells'].items():
            if v['n']:
                put(f"| {STUDIES[key]} | {NAMES[g]} | {v['n']} | {v['full']} | {interval(v['full_wilson95'])} | "
                    f"{v['both']} | {len(v['missing_ids'])} | {ids(v['failures'])} |")
    put('\n## 2　逐对救回与退化\n')
    put('箭头由 A 指向 B，差值为 B 减 A。先按同初态、同抓稳历史配对，再分别计入两个终点。未到样本不填零。\n')
    put('| 范围 | A → B | 配对 | 指标 | A → B 通过 | 救回 ID | 退化 ID | 差值及 95% 区间，百分点 | 双侧精确 p |')
    put('|---|---|---:|---|---|---|---|---|---:|')
    for key in ('all','near90','high'):
        for v in panel[key]['pairs'].values():
            if not v['n'] or (key=='near90' and [v['A'],v['B']]!=[S,J]):
                continue
            for f,label in [('full','整程'),('both','连续')]:
                t=v[f]
                put(f"| {STUDIES[key]} | {NAMES[v['A']]} → {NAMES[v['B']]} | {v['n']} | {label} | "
                    f"{t['A']} → {t['B']} | {ids(t['gain'])} | {ids(t['loss'])} | {pct(t['delta'])} "
                    f"{interval(t['ci95'])} | {fmt(t['p_exact'],4)} |")
    put('\n### 交互与逐起点选择上界\n')
    put('轮动与腿姿的交互为联动 − 轮动 − 调姿 + 驻车。高阻的减载与联动交互为减载时的联动增益减去无减载时的联动增益。'
        '表中逐个起点计算后取均值，括号内为配对重采样区间。只有相应四格都到齐才计入。正值可由某个对照退化产生。')
    for key,f,label in [('all','wheel_posture','全部轮腿交互'),('high','wheel_posture','高阻轮腿交互'),
                        ('high','balance_body','高阻减载与联动交互')]:
        v=panel[key][f]
        if v['n']:
            put(f"\n- {label}，{v['n']} 个起点。整程 {pct(v['full']['mean'])} {interval(v['full']['ci95'])} 个百分点，"
                f"连续 {pct(v['both']['mean'])} {interval(v['both']['ci95'])} 个百分点。"
                f"整程非零项为 {ids([k+f' ({t:+d})' for k,t in v['full']['nonzero'].items()])}。")
    for key,f,label in [('all','oracle2','同手端驻车与联动'),('all','oracle4','同手端四种动作'),('high','oracle6','高阻六个固定版本')]:
        v=panel[key][f]
        if v['n']:
            t,u=v['full'],v['both']
            put(f"\n- {label}，{v['n']} 个起点。最佳固定整程 {t['best']}（{ids([NAMES[g] for g in t['winners']])}），"
                f"逐起点事后选优 {t['per_root']}，最多额外 {t['extra']} 个。连续列 {u['best']} → {u['per_root']}。")
    put('\n这个上界允许事后知道结果，约束的是起始时一次选择已测固定方法。'
        '它不预测一个在线控制器的真实收益，也不约束中途改变动作的策略。高阻只补了无减载下驻车和联动，不能分离三因素交互。')
    put('\n## 3　身体、手臂与接触的同一时间轴\n')
    put('在开启期按不重叠 200 ms 窗口统计。要求整窗双指承载、实测门角净增加、臂端相对机身位移至少 0.5 mm、'
        '机身平移至少 0.2 mm。姿态 50 Hz，接触 500 Hz。正运动学重建抓偏最大误差为 '
        f"{fmt(a['max_fk_error_mm'],6)} mm。自然漂移也可能满足位移阈值，应同时检查纵移与轮速命令。\n")
    put('| 控制 | 起点 | 开启纵移中位 mm | 同时运动窗口占比中位 % | 通过者最小臂余量中位 ° |')
    put('|---|---:|---:|---:|---:|')
    for g,v in panel['all']['cells'].items():
        if v['n']:
            put(f"| {NAMES[g]} | {v['n']} | {fmt(v['motion']['body_mm']['median'])} | "
                f"{pct(v['motion']['share_02']['median'])} | {fmt(v['cost_if_success']['arm_margin_deg']['median'])} |")
    motion=a['movement']
    put(f"\n已验的 {motion['parked']} 条无新增轮动配置，开启期纵移参考恒零，"
        f"其中 {motion['parked_with_stabilizer_command']} 条仍有底层稳定环轮速指令，末端纵移绝对值最大 "
        f"{fmt(motion['parked_max_abs_body_mm'])} mm，纵向全程极差最大 {fmt(motion['parked_max_body_span_mm'])} mm。"
        f"{motion['rolling']} 条有轮动配置逐条核对了参考方向、实发轮速和四轮转角，"
        f"最小单轮角度极差 {fmt(motion['rolling_min_wheel_span_rad'])} rad，最小纵移绝对值 "
        f"{fmt(motion['rolling_min_abs_body_mm'])} mm，实测末端纵移与参考方向不符 {len(motion['rolling_direction_mismatch'])} 条。"
        '额外腿姿开关与姿态参考是否非零逐条一致。')
    put('\n### 联动相对同手端驻车的逐对中位差\n')
    put('区段时间按首次到达两个门角的时刻相减，限两版均完成该区段。其余指标限两版都完成整程。括号中为有效对数。\n')
    put('| 范围 | 35°–40° s | 58°–59.55° s | 开启 s | 最小臂余量 ° | 受载净力峰 N | 夹偏峰 mm | 轮地滑移峰 mm/s |')
    put('|---|---|---|---|---|---|---|---|')
    for key in ('near90','high4','high5','high','all'):
        v=panel[key]['pairs'][S+'_'+J]
        if v['n']:
            fields={**v['reached_delta'],**v['joint_success_delta']}
            put('| '+STUDIES[key]+' | '+' | '.join(f"{fmt(fields[f]['median'])} ({fields[f]['n']})" for f in
                ['mid_s','tail_s','open_s','arm_margin_deg','peak_loaded_N','gap_mm','slip_mm_s'])+' |')
    t=panel['high']['cells'][J]['motion']['tail_ref_mm']
    if t['n']:
        put(f"\n高阻联动中 {t['n']} 条到达 58°，此后纵向位置参考到开启末样本的绝对变化中位数为 {fmt(t['median'],5)} mm。"
            '要区分前段已改变的站位、后段残余运动和手端牵引退出。仅靠两条整程曲线无法确定当前轮速指令的独立影响。')
    contact=a['contact']
    totals=contact['sample_totals']
    if contact['with_missing']:
        put(f"\n{contact['with_missing']} 条有单指或双指缺载，其中 {contact['at_open_peak']} 条的开启净力峰与缺载同一步。"
            f"500 Hz 下共 {totals['missing']} 步，第一指 {totals['miss_f1']} 步，第二指 {totals['miss_f2']} 步。"
            f"回正和侧向牵引同时超过 0.05 mm 时占 {totals['during_overlap']} 步。"
            f"50 Hz 位姿采样只能看到 {totals['missing_50hz']} 步，有 {contact['missed_at_50hz']} 条完全看漏。"
            '峰值与缺载相关，不能把它们或相邻采样点当独立试验。')
    put('\n## 4　关键起点与原解释的复查\n')
    put('| 起点 | 控制 | 原判 | 终角 ° | 35°–40° s | 首达 59.55° s | 缺载步 | 回正次数 | 末样本轴向退出 mm |')
    put('|---|---|---|---:|---:|---:|---:|---:|---:|')
    for name in ['拉208','拉210','拉403','拉411','拉93','拉510','推40']:
        for g in ALL:
            r=blocks[name].get(g)
            if r:
                put(f"| {name} | {NAMES[g]} | {r['failure'] or '通过'} | {fmt(r['final_deg'])} | {fmt(r['mid_s'])} | "
                    f"{fmt(r['t5955'])} | {r['missing']} | {r['refresh']} | {fmt(r['end_z_mm'])} |")
    for name in ['拉208','拉210']:
        r=blocks[name]
        if S in r and J in r and r[S]['full'] and r[J]['full']:
            put(f"\n- {name} 的同版驻车也能完成。早先 90 版手端的驻车超时不能继续算作当前联动独有的救回。"
                f"本次驻车与联动通过 35°–40° 分别用 {fmt(r[S]['mid_s'])} 和 {fmt(r[J]['mid_s'])} s。")
    r=blocks['拉403']
    if len(r)==6 and all(v['failure']=='grip_base_or_handle_error' and v['gap_mm']>5 and
                         v['refresh']==16 and not v['missing'] for v in r.values()):
        put('\n- 403 的六种方法均耗完 16 次回正后出现夹偏越界，全程开启未缺指。'
            '单独切换轮动、额外腿姿或减载没有消除该失效。需检验轴向纠偏随时间的净效果。')
    for g in ALL:
        r=blocks['拉411'].get(g)
        if r and r['failure']=='timeout:open' and r['t5955'] is not None and r['open_s']-r['t5955']<.15:
            put(f"\n- 411 {NAMES[g]}在 {fmt(r['t5955'])} s 才首次达到 59.55°，到终止时最多还剩 "
                f"{fmt(r['open_s']-r['t5955'])} s。有效角前视最多 0.40°，要达到 59.95° 并连续满足全部条件 0.15 s，剩余时间不足。")
    for name in ['拉93','拉510']:
        r=blocks[name]
        if S in r and J in r and r[S]['both'] and r[J]['full'] and r[J]['missing']:
            put(f"\n- {name} 的驻车通过且双指连续，联动完成但缺载 {r[J]['missing']} 步，最早缺载门角约 "
                f"{fmt(r[J]['loss_min_deg'],2)}°。保留整程与连续两列才能看出差异。")
    put('\n## 5　解释范围\n')
    put('单方法参考区间用 Wilson 95%。差值和交互按同一母起点整块抽取，按开发、201、401、501 四组中实际出现的组别分层，'
        f'组内有放回抽样 {BOOT} 次，种子 {SEED}，报告 2.5% 和 97.5% 分位数。'
        '同分或稀疏分层可能使区间退化到单点，仅描述本批重采样变异。'
        '精确 p 按不一致配对作双侧二项检验，未作多重比较校正。共同成功与共同到达区段都有选择偏差。')
    put('\n本轮全部起点均已见，名义推门只有一个，汇总按起点等权且以拉门为主。'
        '不存在独立泛化、推门总体优势、外载处理、主动关门、未知几何或实机结论。'
        '保持对照条件和失败分母，后续用未见起点与外载检验。未更新模型。')
    return '\n'.join(lines)+'\n'


def publish(out,rows,summary):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['uid','source','source_id','group','root','full','both'])
    w.writeheader()
    w.writerows(rows)
    files={'cells.csv':buf.getvalue(),'analysis.md':report(rows,summary)}
    summary['output_sha256']={k:sha(v.encode()) for k,v in files.items()}
    files['analysis.json']=json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    out.mkdir(parents=True,exist_ok=True)
    for name,content in files.items():
        with tempfile.NamedTemporaryFile(mode='wb',delete=False,dir=out,suffix='.part') as tmp:
            tmp.write(content.encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,out/name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    rows,meta=collect(root,args.prior or root.parent/'iros-high-20261215')
    a=summarize(rows,meta)
    publish(args.out or root,rows,a)
    print(json.dumps({k:a[k] for k in ('status','verified_cells','new','reused','roots','distinct_digests')}))
    return 2 if args.require_complete and not a['complete'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
