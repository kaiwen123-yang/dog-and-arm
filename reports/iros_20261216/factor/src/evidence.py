"""Pair-level motion and actuation audit. No controller imports. Run on recorded D54 data only."""
from pathlib import Path as P
from preflight import read,verified,key
from statistics import median
import json,numpy as np,math
ROOT=P.cwd()
OLD=ROOT.parent/'iros-high-20261215'
def take(k,root=ROOT):
    r=read(root/'receipts'/(k+'.json'))
    assert r['id']==k
    verified(root,r)
    return r
def match(a,b):
    assert a['case']['env']==b['case']['env']
    assert all(a[k]==b[k]for k in ('opening','prefix','initial','profile','task'))
def success(r):return r['pass_strict']
def strict(r):return success(r) and r['open_steps']>0 and r['open_steps']==r['both_steps']
def actual(r):
    y=np.load(ROOT/'films'/(r['id']+'.npz'),allow_pickle=False)['sample']
    return y[y[:,65]>0].astype(float)
def reaction_rows():
    pairs=[]
    for i in range(617,625):
        for load in ['quiet','sustain','release','reverse']:
            suffix=f'-pull60-{i}-both-{load}-p6'
            keys=[name+suffix for name in ('devFixed','reactstatic','reactdepth','reactcoupled')]
            if not all((ROOT/'receipts'/(x+'.json')).is_file() for x in keys):continue
            rows=[take(k)for k in keys]
            for r in rows:match(r,rows[0])
            a,b=rows[2:]
            acta,actb=actual(a),actual(b)
            n=min(len(acta),len(actb))
            assert np.array_equal(acta[:n,0],actb[:n,0])
            # q has 32 columns. Physical control starts at 33. Arm controls 16:22 of 23.
            err=np.abs(actb[:n,49:55]-acta[:n,49:55])
            at=np.flatnonzero(err.max(axis=1)>1.e-6) if n else []
            first=None if not len(at) else round((actb[at[0],0]-b['opening'])*.002,4)
            onset=b['case']['env']['onset']*.002
            def show(r):
                g=(r.get('reaction',{}).get('onset') or {}).get('t_s')
                return dict(passed=success(r),continuous=strict(r),failure=r['failure'],open_s=r['open_steps']*.002,
                    end_deg=r['door_deg'],max_gap=r['tcp_mm'],peak_force=r['peak_N'],guard_s=g)
            pairs.append(dict(slot=i,load=load,onset=onset if load!='quiet' else None,
                advance_before_load=bool(load!='quiet' and first!=None and first<onset),
                onset_cmd_s=first,max_sampled_dctrl_rad=float(err.max()) if n else None,
                same_digest=(a['digest']==b['digest']),data=[show(r)for r in rows]))
    return pairs
def exposure():
    seen=[];counts=[]
    for group in read(OLD/'delivery/balance_plan.json').values():
        for c in group:
            if c['task']!='pull60' or c['balance']!=.4:continue
            k=key(c)
            old=take(k,OLD); ref=take('handcombined-'+k.split('-',1)[1])
            new=take('mid04-'+k.split('-',1)[1])
            match(old,ref);match(old,new)
            on=new['midarc']['peak_mm'][0]>1e-6
            seen.append(dict(slot=old['env'],on=on,base_changes=old['digest']!=ref['digest'],
                mid_changes=ref['digest']!=new['digest'],rescued=success(new) and not success(ref),
                new_failure=not success(new) and success(ref),overlap=old['digest']==new['digest'],
                extra_mm=new['midarc']['peak_mm'][0],seconds_delta=(new['open_steps']-ref['open_steps'])*.002))
    assert len(seen)==43
    for k in ('base_changes','mid_changes','on','rescued','new_failure','overlap'):
        counts.append([k,sorted(v['slot']for v in seen if v[k])])
    return dict(summary=dict(counts),cases=seen)
def summary(pairs):
    if not pairs:return None
    a=[]
    for j in range(4):
        v=[r['data'][j]for r in pairs]
        a.append(dict(passed=sum(t['passed']for t in v),continuous=sum(t['continuous']for t in v),
            sustain=sum(r['data'][j]['passed']for r in pairs if r['load']=='sustain')))
    def cases(change):
        return [[r['slot'],r['load']] for r in pairs if int(r['data'][3]['passed'])-int(r['data'][2]['passed'])==change]
    return dict(n=len(pairs),methods=a,gain_over_depth=cases(1),loss_against_depth=cases(-1),
        identical=sum(r['same_digest']for r in pairs),arm_cmd_change=sum(r['onset_cmd_s']!=None for r in pairs),
        divergence_before_load=sum(r['advance_before_load'] for r in pairs),loaded=sum(r['load']!='quiet' for r in pairs))
if __name__=='__main__':
    import sys
    e=exposure()
    pr=reaction_rows()
    s=summary(pr)
    if '--complete' in sys.argv:assert len(pr)==32
    d=dict(methods=['prior fixed','mid04','early depth','early depth + X force'],seen=e,react=s,pairs=pr)
    tmp=P('delivery/evidence.tmp')
    tmp.write_text(json.dumps(d,indent=1,allow_nan=False))
    tmp.replace('delivery/evidence.json')
    print(e['summary'],s)
