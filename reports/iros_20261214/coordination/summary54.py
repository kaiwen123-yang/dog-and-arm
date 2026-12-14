"""D54 report consumer. It never participates in action selection or task scheduling."""
from pathlib import Path
import hashlib,json,os,time,sys,fcntl
from collections import defaultdict
import numpy as np
from pool54 import check,ROOT,now,load,save,sha
from engine import key

def read_one(case):
    t=key(case)
    r=load(ROOT/'receipts'/(t+'.json'))
    assert r['id']==t and r['case']==case
    with np.load(ROOT/'snapshots'/(t+'.npz'),allow_pickle=False) as f:
        x,d=f['x'],f['door']
        assert sha(x.tobytes()+d.tobytes())==r['trace_sha']
    assert x.shape==(r['obs_count'],75)
    is_gate=case['law'].startswith('G')
    fired=np.flatnonzero(x[:,70]>.0001) if is_gate else []
    h=np.flatnonzero(np.linalg.norm(x[:,55:58],axis=1)>1e-8)
    def lag(ix):
        return int((x[ix[0],0]-r['opening'])*2) if len(ix) else None
    return dict(id=t,law=r['law'],root=r['env'],domain=r['domain'],profile=r['profile'],task=r['task'],
        active_frames=len(fired) if is_gate else None,first_trigger_ms=lag(fired),body_frames=len(h),
        first_body_ms=lag(h),obs_count=len(x),strict=r['pass_strict'],digest=r['digest'],
        peak_N=r['peak_N'],gap_mm=r['tcp_mm'],steps=r['steps'],
        speed300=None if r['window300'] is None else r['window300']['peak_speed_deg_s'])

def contrast(rows):
    by=defaultdict(dict)
    for row in rows:
        k=tuple(row[q] for q in ('task','domain','root','profile'))
        by[k][row['law']]=row
    stats=defaultdict(list)
    for k,group in by.items():
        for ref in ('GA','GE'):
            if ref not in group:continue
            for name,row in group.items():
                if name==ref:continue
                stats[(k[0],k[1],ref,name)].append((group[ref],row))
    out=[]
    for (task,domain,ref,name),pairs in sorted(stats.items()):
        def change(field,selected):
            v=[y[field]-x[field] for x,y in selected if x[field] is not None and y[field] is not None]
            return dict(n=len(v),median=float(np.median(v)) if v else None)
        released=[(x,y) for x,y in pairs if x['profile']=='release']
        out.append(dict(task=task,domain=domain,reference=ref,other=name,n=len(pairs),
            other_wins=sum(not x['strict'] and y['strict'] for x,y in pairs),
            other_losses=sum(x['strict'] and not y['strict'] for x,y in pairs),
            same_trace=sum(x['digest']==y['digest'] for x,y in pairs),
            release_speed_delta=change('speed300',released),peak_delta=change('peak_N',pairs),
            gap_delta=change('gap_mm',pairs),steps_delta_both_success=change('steps',[(x,y) for x,y in pairs if x['strict'] and y['strict']])))
    return out

def report(group,rows):
    return dict(stage=group,asof=now(),rows=rows,pairs=contrast(rows),
        notes='Differences = other minus reference. Same trace = exact full P6 qpos/qvel/ctrl digest. Exposure counts extra posture requests, not actual motion. Speed requires full 300 ms window. Failed episodes remain in the denominator.')

def watch():
    check()
    plan=load(ROOT/'delivery/matrix.json')
    groups=plan['jobs']
    for stage in ('probe_new','ablation','dr','transfer','additional','long_load'):
        path=ROOT/'delivery'/('exposure_'+stage+'.json')
        if path.exists():
            prev=load(path)
            assert [x['id'] for x in prev['rows']]==list(map(key,groups[stage]))
            continue
        cache={}
        while len(cache)<len(groups[stage]):
            if (ROOT/'delivery/failure.json').exists():raise RuntimeError('simulation halted')
            for c in groups[stage]:
                t=key(c)
                if t not in cache and (ROOT/'receipts'/(t+'.json')).exists():cache[t]=read_one(c)
            if stage=='ablation' and not Path('delivery/exposure_first18.json').exists():
                names=list(map(key,groups[stage][:18]))
                if all(k in cache for k in names):
                    save('delivery/exposure_first18.json',report('first18',[cache[k] for k in names]))
            if len(cache)<len(groups[stage]):time.sleep(3)
        rows=[cache[key(c)] for c in groups[stage]]
        save(path,report(stage,rows))
        print(now(),stage,len(rows),'exposures verified',flush=True)
    # The last trace can arrive after the publisher has posted the final summary.
    # Use its same single-writer lock and exact parent, only if the last file was missed.
    import publish54 as pub
    last='exposure_long_load.json'
    while True:
        if pub.ST.exists() and load(pub.ST)['finished']:break
        time.sleep(15)
    with (ROOT/'publisher.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        st=load(pub.ST)
        if last in st['stages']:return
        data=(ROOT/'delivery'/last).read_bytes()
        st['stages'].append(last)
        pub.record(st,{pub.OUT+'/run/'+last:data},['- 补交长期恒载的实际介入与动作相同性统计，未修改成绩。'],now()[:10])

if __name__=='__main__':
    with (ROOT/'exposure.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()

