"""Offline verification on the D54 P6 pose histories. No training or integration.
Only compare paired cases with the same measured history through the grasp.
"""
from follow_audit import row,read,Path,np,json
from collections import Counter
from hashlib import sha256
import csv,math
stages='screen wrist freeze ablate switch range near friction small medium repeat confirm retake factor armcontrol'.split()
def main():
    allrows=[];data={};st={};motion={}
    for name in stages:
        plan=read('delivery/'+name+'.plan.json')
        check=read('delivery/'+name+'.checked.json')
        for k,h in plan['sources'].items():
            assert sha256(Path(k).read_bytes()).hexdigest()==h,k
        ok=0;steps=0
        for k in check['summary']:
            assert k not in data
            f=Path('receipts/'+k+'.json')
            r=read(f);data[k]=r
            assert r['case'] in plan['jobs'] and r['build']==plan['build']
            assert bool(r['pass_p6'] and r['arm_min_rad']>=0)==r['pass_strict']
            if r['pass_strict']:
                assert len(r['events'])==13 and r['failure'] is None and r['peak_loaded_N']<=6 and r['tcp_mm']<=5
            ok+=r['pass_strict'];steps+=r['steps']
            m=row(f)
            v=dict(stage=name,id=k,passed=int(m['passed']),failure=m['failure'] or '',steps=m['steps'],opening=m['opening'],
                   events=m['stages'],final_deg=m['end_deg'],peak_N=m['peak_force_N'],max_gap_mm=m['peak_gap_mm'],
                   arm_margin_deg=m['arm_open_min_deg'],body_mm=m['signed_mm'],body_arc_mm=m['along_body_mm'],
                   arm_arc_mm=m['along_arm_mm'],total_arc_mm=m['along_total_mm'],open_s=m['open_s'],
                   both_steps=m['both'],open_steps=m['open_steps'],slip_mm_s=m['max_slip_mm_s'],
                   sensor_X_N=r.get('observed_X_N'),gate=r.get('switch_on'),extra_mm=r.get('peak_extra_mm'),
                   hinge_Nm=r['case']['env']['friction_Nm'],prefix=r['prefix'],digest=r['digest'])
            allrows.append(v)
            if name in ('repeat','factor','confirm','retake','armcontrol') or r['group'] in ['old','early','wr11','switch','parked','small']:
                motion[k]=m
        assert len(plan['jobs'])==len(check['summary'])
        st[name]=[ok,len(check['summary']),steps]
    def cmp(i,g0,g1):
        a,b=[data[f'{g}-pull60-{i}-both-quiet-p6'] for g in (g0,g1)]
        assert a['case']['env']==b['case']['env']
        assert all(a[k]==b[k] for k in ('initial','prefix','opening','task','profile'))
        return int(a['pass_strict']),int(b['pass_strict'])
    first=[cmp(i,'base','sense') for i in range(101,109)]
    tuned=[cmp(i,'base','small' if i in [102,103,104,105,106] else 'retake') for i in range(101,109)]
    test=[cmp(i,'control','final') for i in range(201,213)]
    stationary=[cmp(i,'armcontrol','final') for i in range(201,213)]
    sample=[v for v in allrows if v['stage']=='confirm' and v['id'].startswith('final-')]
    arm=[v for v in allrows if v['stage']=='armcontrol']
    assert len(arm)==len(sample)==12
    arm=sorted(arm,key=lambda v:v['id'])
    sample=sorted(sample,key=lambda v:v['id'])
    common=[(a,b) for a,b in zip(arm,sample) if a['passed'] and b['passed']]
    paired={k:[float(fn([b[k]-a[k] for a,b in common])) for fn in (np.min,np.median,np.max)] for k in
        ['arm_margin_deg','peak_N','max_gap_mm','open_s','slip_mm_s','body_arc_mm']} if common else {}
    assert len(set(a['prefix'] for a in sample))==12
    assert len({str(data[v['id']]['case']['opts']) for v in sample})==1
    z=1.95996398454;n=len(test);p=sum(b for a,b in test)/n
    sc=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    limits={k:[float(fn([r[k] for r in sample])) for fn in (np.min,np.median,np.max)] for k in
        ['final_deg','peak_N','max_gap_mm','arm_margin_deg','body_mm','open_s','slip_mm_s','sensor_X_N','extra_mm']}
    summary=dict(by_stage=st,stationary_paired_successes=len(common),final_minus_parked=paired,comparisons=dict(first=first,seen_retest=tuned,confirmation=test,stationary=stationary),
                 cases=len(data),unique_digests=len(set(r['digest'] for r in data.values())),total_steps=sum(r['steps'] for r in data.values()),
                 confirm_min_median_max=limits,confirmation_wilson95=[sc-half,sc+half],training_updates=0)
    with open('p90_table.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(allrows[0]));w.writeheader();w.writerows(allrows)
    for file,d in [('p90_summary.json',summary),('p90_motion.json',motion)]:
        Path(file).write_text(json.dumps(d,default=lambda x:x.item(),indent=1,allow_nan=False))
    print(json.dumps(summary))
if __name__=='__main__':main()
