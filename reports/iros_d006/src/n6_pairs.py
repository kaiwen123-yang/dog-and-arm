"""Read-only native pair and panel checks, including sealed D005 traces.

Usage with the D006 environment:
  python -B "$G/src/n6_pairs.py" old03_conv:conv end03:u8 --exact
  python -B "$G/src/n6_pairs.py" old03_refined:refined D005:frozen03:forward --exact
  python -B "$G/src/n6_pairs.py" --12full --complete
  python -B "$G/src/n6_pairs.py" --pairs '[["job1:id","job2:id"], ...]'

Pairs use strict equality. The auxiliary diagnostic schema is separate from the
physical data. Never compare a suffix as an independent start or pool repeats.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import json
import re
import sys

import numpy as np
from n6_check import F,G,read,sha,same,load,compare
from fresh_check import longest,last_line


META=('scene','root','task','load','friction','damping','arm','scale','params','phase')
PHYSICAL=('applied','control','low','drive','roll','sensor','qpos','qvel',
          'signals','wheel','exposure','image_sha')
PANEL_SHA='a2e3f17b99e41e4695adf9dad324bd5566cd63210a76920ebf4f392d49e65a8f'


def locate(label):
    assert re.fullmatch(r'(?:(?:D005|D006):)?[a-zA-Z0-9_-]+:[a-zA-Z0-9_-]+',label)
    job,ident=label.split(':')[-2:]
    root=F if label.startswith('D005:') else G
    return root,job,ident


def exists(label):
    root,job,_=locate(label)
    return (root/'receipts'/(job+'.json')).is_file()


def maximum(x):
    return float(x.max()) if len(x) else None


def summary(label,r,a):
    sig=a['signals']
    stage,force=sig[:,0],sig[:,1]
    wheel=a['wheel']
    slip=np.hypot(np.nan_to_num(wheel[:,4:8]),np.nan_to_num(wheel[:,8:12])).max(axis=1)
    loaded=np.isin(stage,[4,5])
    support=wheel[:,12:16].all(1)
    engaged=np.flatnonzero(a['control'][:,7]>0)
    permit=int(engaged[0]) if len(engaged) else None
    e2=r['event_log'][1]['end_step'] if r['events']>=2 else None
    early=permit is not None and (e2 is None or 10*permit<e2)
    assert early==r['early'] and permit==(r['entry'] or {}).get('tick')
    lead=2*(e2-10*permit) if early and e2 is not None else 0
    if 'early_ms' in r: assert lead==r['early_ms']
    clean=bool(r['full'] and not early)
    assert r.get('clean_full',clean)==clean
    assert abs(float(sig[:,3].max())-r['max_angle'])<1e-9
    assert abs(float(sig[-1,3])-r['terminal_angle'])<1e-9
    opening=np.flatnonzero(a['control'][:,3]==4)
    start=int(opening[0]) if len(opening) else None
    assert start==r['sw']
    assert maximum(force[loaded])==r['loaded_peak']
    assert r['from_zero']==(r['origin']==0 and r['mode']=='full')
    contact=np.flatnonzero(support)
    grounded=int(contact[0]) if len(contact) else len(sig)
    detail=r['detail']
    by_stage={}
    for i in range(r['events']+1):
        keep=stage==i
        if not keep.any():continue
        by_stage['E'+str(i+1)]=dict(steps=int(keep.sum()),peak_N=maximum(force[keep]),
            peak_angle_deg=maximum(sig[keep,3]),max_tcp_mm=maximum(1000*sig[keep,2]))
    return dict(label=label,trace=r['trace'],origin_steps=r['origin'],mode=r['mode'],
        from_zero=r['from_zero'],steps=r['steps'],decisions=r['decisions'],frames=r['frames'],
        truncated=r['truncated'],events=r['events'],event_steps=[e['end_step'] for e in r['event_log']],
        full=r['full'],clean_full=clean,independent_clean_E12=bool(clean and r['from_zero']),
        first_failure=r['failure'],violations=r['violations'],permit_tick=permit,E2_step=e2,
        early=early,early_ms=lead,open_template_tick=start,
        peak_angle_deg=maximum(sig[:,3]),terminal_angle_deg=float(sig[-1,3]),
        peak_N=maximum(force),peak_step=int(np.argmax(force))+1,
        loaded_peak_N=maximum(force[loaded]),pre_E4_peak_N=maximum(force[stage<4]),
        noncontact_peak_N=maximum(force[sig[:,18]<=.01]),loaded_tcp_mm=maximum(1000*sig[loaded,2]),
        loaded_station_mm=maximum(1000*sig[loaded,4]),loaded_heading_deg=maximum(sig[loaded,5]),
        terminal_trz_mm=(1000*sig[loaded][-1,8:11]).tolist() if loaded.any() else None,
        initial_unsupported_steps=grounded,subsequent_unsupported_steps=int((~support[grounded:]).sum()),
        unsupported_steps=int((~support).sum()),loaded_unsupported_steps=int((~support[loaded]).sum()),
        longest_unsupported_steps=longest(~support),loaded_slip_m_s=maximum(slip[loaded]),
        slip_violation_streak=longest(np.isin(stage,[3,4,5,6]) & (slip>.025)),
        loaded_missing_bilateral=int((sig[loaded,6]==0).sum()),low_clip_ticks=r['low_clip_ticks'],
        leg_margin_rad=r['leg_margin'],arm_margin_rad=r['arm_margin'],ik_rejections=r['ikfail'],
        estimator=detail.get('model6',detail.get('sense')),axial_estimator=detail.get('axial_observer'),
        unload_tick_after_open=detail.get('unload_start'),unload_fraction=detail.get('unload_fraction'),
        by_event=by_stage)


@lru_cache(maxsize=4)
def checked(label):
    root,name,ident=locate(label)
    meta,r,a=load(label)
    d=root/'jobs'/name
    issued=read(d/'issued.json')
    plan=root/'plans'/issued['wave']
    assert sha(plan)==issued['wave_sha']
    wave=read(plan)
    spec=wave['tasks'][name]
    assert spec==read(d/'spec.json') and spec['source']==meta['source']
    assert wave['decision']==meta['decision']==issued['decision_sha']==sha(root/'src/decision.json')
    assert issued['sources']==wave['sources'] and dict(r['cfg'],id=ident) in spec['candidates']
    assert r['mode']==spec['mode'] and r['id']==ident
    assert r['physics_steps']==r['steps']-r['origin']
    if r['origin']:
        bundle=read(d/'result.json')
        location=prefix_path(bundle,d)
        prefix=read(location/'result.json')
        assert prefix==bundle['shared'] and prefix['state']==sha(location/'state.pkl.zst')
        assert prefix['steps']==r['origin'] and prefix['trace']==sha(location/'trace.npz')
    out=summary(label,r,a)
    out.update(wave=issued['wave'],wave_sha=issued['wave_sha'],row_sha=sha(d/ident/'result.json'))
    return meta,r,a,out


def prefix_path(bundle,d):
    p=(Path(bundle['prefix_origin']) if bundle.get('prefix_origin') else d/'prefix').resolve()
    assert p.parent.parent in (F/'jobs',G/'jobs') and p.name=='prefix'
    return p


def pair(left,right,exact=False):
    ma,ra,a,sa=checked(left)
    mb,rb,b,sb=checked(right)
    for key in META:
        assert ma[key]==mb[key],(key,left,right)
    delta=compare(a,b)
    k=delta['prefix_decisions']
    first=delta['first']
    t=ra['sw']
    command_ms={name:(None if first[name] is None else first[name]*20)
                for name in ('arm','jaw','leg','wheel','base')}
    relative={name:(None if ms is None or t is None else ms-20*t) for name,ms in command_ms.items()}
    equal={name:same(a[name],b[name]) for name in PHYSICAL}
    event_equal=ra['event_log']==rb['event_log'] and ra['first_failure']==rb['first_failure']
    physical_equal=all(equal.values()) and event_equal
    if exact:
        assert physical_equal,(left,right,[key for key,v in equal.items() if not v],event_equal)
    # Aux fields include a new elapsed counter and zero-padded D005 prefixes.
    # They remain separately observable even when every command matches.
    origin=max(ra['origin'],rb['origin'])//10
    common=min(a['aux'].shape[1],b['aux'].shape[1])
    aux=dict(widths=[a['aux'].shape[1],b['aux'].shape[1]],matched_columns=common,
             identical=same(a['aux'],b['aux']),suffix_identical_common_columns=same(
                a['aux'][origin:,:common],b['aux'][origin:,:common]))
    if a['aux'].shape==b['aux'].shape:
        rr,cc=np.where(a['aux']!=b['aux'])
        aux.update(first_tick=int(rr[0]) if len(rr) else None,last_tick=int(rr[-1]) if len(rr) else None,
                   differing_columns=np.unique(cc).tolist())
    if delta['changed']:
        assert k<min(ra['decisions'],rb['decisions'])
        assert first['state'] is None or first['state']>k
    return dict(left=sa,right=sb,root=ma['root'],task=ma['task'],load=ma['load'],
        source=ma['source'],friction_Nm=ma['friction'],damping_Nms_rad=ma['damping'],
        arm_profile=ma['arm'],scale=ma['scale'],same_cfg=ra['cfg']==rb['cfg'],
        paired_from_zero=bool(ra['from_zero'] and rb['from_zero']),
        comparable_E12=bool(ra['from_zero'] and rb['from_zero'] and not (ra['truncated'] or rb['truncated'])),
        delta_E12=int(sb['full'])-int(sa['full']),delta_clean_E12=int(sb['clean_full'])-int(sa['clean_full']),
        new_failure_types=sorted(set(rb['violations'])-set(ra['violations'])),
        new_early=bool(rb['early'] and not ra['early']),identical_physical_and_events=physical_equal,
        identical_fields=equal,identical_event_log=event_equal,auxiliary=aux,comparison=delta,
        command_first_ms=command_ms,command_ms_after_left_open=relative,physics_steps_added=0)


def full_panel():
    p=G/'plans/12full.json'
    assert sha(p)==PANEL_SHA
    wave=read(p)
    labels=[]
    matches=[]
    for name,s in wave['tasks'].items():
        assert s['mode']=='full' and not s.get('prefix_from')
        for cfg in s['candidates']:
            labels.append(name+':'+cfg['id'])
    for i in ('03','06'):
        conv='old'+i+'_conv:conv'
        ref='old'+i+'_refined:refined'
        matches.extend([(conv,'end'+i+':u8',True),(ref,'D005:frozen'+i+':forward',True),(ref,conv,False)])
        matches.extend((conv,v,False) for v in labels if v.startswith('old'+i+'_') and v not in (conv,ref))
    for i in ('04','05','07','08'):
        ref='D005:frozen'+i+':forward'
        conv='reg'+i+':conv'
        hybrid='reg'+i+':hybrid'
        matches.extend([(ref,conv,False),(ref,hybrid,False),(conv,hybrid,False)])
    assert len(labels)==34 and len(matches)==40
    return matches


def batch(pairs):
    reports=[]
    missing=[]
    invalid=[]
    cases={}
    for item in pairs:
        left,right=item[:2]
        strict=item[2] if len(item)>2 else False
        assert type(strict) is bool
        if not exists(left) or not exists(right):
            missing.append([left,right])
            continue
        try:
            result=pair(left,right,strict)
            result['required_exact']=strict
            for field in ('left','right'):
                record=result[field]
                cases[record['label']]=record
                result[field]=record['label']
            reports.append(result)
        except Exception as exc:
            invalid.append(dict(left=left,right=right,reason=repr(exc),line=last_line(exc)))
    return dict(verified_complete=len(reports)==len(pairs) and not invalid and not missing,
        expected_pairs=len(pairs),verified_pairs=len(reports),invalid=invalid,missing=missing,
        cases=cases,pairs=reports,physics_steps_added=0,training_updates=0,
        definitions=dict(direction='Right minus left. Only paired_from_zero and untruncated cases count as primary E12.',
          time='Milliseconds from frame zero. Relative times use the left template opening clock, not the judge.',
          equality='Exact sensor, command, 2 ms physical trace and judge events. Auxiliary diagnostics checked separately.',
          early='Permit before end of E2. Clean E12 excludes early permit. Independent clean E12 also requires full start.',
          precision='Actual local command after clipping is binary64. Stored drive and feedback are binary32.',
          caveat='Unrecorded substep yaw rate, stow and unexpected contact checks rely on the native receipt.'))


if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument('labels',nargs='*')
    ap.add_argument('--12full',dest='full',action='store_true')
    ap.add_argument('--pairs',help='JSON list of [left,right] or [left,right,require_exact]')
    ap.add_argument('--exact',action='store_true')
    ap.add_argument('--complete',action='store_true')
    opt=ap.parse_args()
    assert int(bool(opt.labels))+int(opt.full)+int(bool(opt.pairs))==1
    if opt.labels:
        assert len(opt.labels)==2
        result=pair(*opt.labels,exact=opt.exact)
    else:
        result=batch(full_panel() if opt.full else json.loads(opt.pairs))
    print(json.dumps(result,allow_nan=False))
    if result.get('invalid') or (opt.complete and not result.get('verified_complete',True)):sys.exit(1)
