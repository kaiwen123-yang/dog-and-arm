"""Reconcile 500 Hz contact counts, control variants, phase labels and all frozen arrays.
Run after the finite campaign from the D54 run root with src on PYTHONPATH.
"""
from audit_high import *
from collections import defaultdict
from itertools import groupby
def analyse():
    tasks=read('delivery/balance_plan.json')
    by_key={};results=[];pairs={};staged={}
    for group,reg in tasks.items():
        meta=read('delivery/'+group+'.plan.json')
        assert meta['jobs']==reg
        counts=Counter()
        for name,h in meta['sources'].items():assert sha256(Path(name).read_bytes()).hexdigest()==h
        for k in read('delivery/'+group+'.checked.json')['summary']:
            path=Path('receipts/'+k+'.json');r=read(path)
            assert k==r['id'] and r['case'] in reg and meta['build']==r['build']
            assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
            z=row(path)
            with np.load('contacts/'+k+'.npz',allow_pickle=False) as sample:
                x=sample['sample']
            assert sha256(x.tobytes()).hexdigest()==r['contact_trace_sha']
            assert len(x)==r['open_steps'] and np.array_equal(x[:,0],np.arange(len(x)))
            missing=x[:,7]==0
            assert np.sum(missing)==r['open_steps']-r['both_steps']==r['off_fingers']
            longest=max((sum(1 for _ in run) for flag,run in groupby(missing) if flag),default=0)
            within=bool(r['pass_strict'] and not np.any(missing))
            if r['pass_strict']:assert len(r['events'])==13 and r['tcp_mm']<=5 and r['peak_loaded_N']<=6
            v=dict(id=k,group=group,root=r['env'],policy=r['group'],passed=int(r['pass_strict']),uninterrupted=int(within),
              failure=r['failure'] or '',last=r['last'],steps=r['steps'],end_deg=r['door_deg'],open_steps=r['open_steps'],
              loss_steps=int(sum(missing)),longest_ms=2*longest,pulse_count=r['refresh_count'],
              return_and_load_missing=r['during_return_and_press'],min_finger_N=min(r['finger_min']),peak_N=r['peak_N'],
              gap_mm=r['tcp_mm'],open_s=z['open_s'],body_mm=z['signed_mm'],min_margin_deg=z['arm_open_min_deg'],
              peak_slip_mm_s=z['max_slip_mm_s'],prefix=r['prefix'],digest=r['digest'])
            if group!='held40':
                parent={'check40':'earlyfixed','revise40':'frozenhigh','revise90':'regress'}[group]
                old=read(Path('receipts')/(k.replace(r['group']+'-',parent+'-',1)+'.json'))
                assert r['case']['env']==old['case']['env'] and r['prefix']==old['prefix']
            counts.update(n=1,passed=v['passed'],uninterrupted=v['uninterrupted'],steps=v['steps'])
            results.append(v);by_key[(r['group'],r['env'],r['task'])]=r
        assert counts['n']==len(reg)
        staged[group]=dict(counts)
    linked={}
    for i in range(501,513):
        a,b=(by_key[(g,i,'pull60')] for g in ('simultaneous','coordinated'))
        assert all(a[k]==b[k] for k in ('prefix','initial','opening','mode_time','switch_time','observed_X_N'))
        assert dict(a['case'],group='coordinated',balance=.4)==b['case']
        linked[i]=[a['pass_strict'],b['pass_strict'],a['off_fingers'],b['off_fingers']]
    assert len({x['prefix'] for x in results if x['policy']=='coordinated'})==12
    for policy in ['simultaneous','coordinated']:
        a=[v for v in results if v['policy']==policy]
        sub={k:int(sum(v[k] for v in a)) for k in ['passed','uninterrupted','loss_steps']}
        sub['n']=len(a)
        sub['success_ci95']=interval(sub['passed'],len(a))
        sub['continuous_ci95']=interval(sub['uninterrupted'],len(a))
        sub['min_mid_max']={k:[float(f([v[k] for v in a]))for f in (min,np.median,max)] for k in ['peak_N','gap_mm','body_mm','pulse_count','open_s','longest_ms']}
        pairs[policy]=sub
    with open('balance_table.csv','w',newline='') as g:
        out=csv.DictWriter(g,fieldnames=list(results[0]));out.writeheader();out.writerows(results)
    data=dict(stages=staged,fresh=pairs,paired=linked,total_steps=sum(r['steps'] for r in results),total=len(results),
              missing_columns='Reference and synchronized relief, each scored on original judge, then opening samples missing a pair')
    Path('balance_summary.json').write_text(json.dumps(data,indent=1))
    print(json.dumps(data))
if __name__=='__main__':analyse()
