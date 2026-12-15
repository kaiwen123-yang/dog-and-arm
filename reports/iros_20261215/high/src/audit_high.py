"""Verify each episode and create a compact comparison. No controller calls or training."""
import json,math,csv,sys
from collections import Counter,defaultdict
from follow_audit import row,read,Path,np,Rotation
from hashlib import sha256

stages='geometry grip cadence angle renew normal contact cross gate overload steer unified local prior90 fixedside advance earlyfixed fresh regress armhigh arc record relief'.split()
def interval(k,n):
    z=1.95996398454;p=k/n
    a=(p+z*z/(2*n))/(1+z*z/n)
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [a-h,a+h]
def main():
    allrows=[];byid={};records={};st={};comparisons={};motion={}
    for n in stages:
        plan=read('delivery/'+n+'.plan.json')
        check=read('delivery/'+n+'.checked.json')
        for k,h in plan['sources'].items():
            assert sha256(Path(k).read_bytes()).hexdigest()==h,k
        assert len(check['summary'])==len(plan['jobs'])
        counter=Counter()
        for k in check['summary']:
            f=Path('receipts/'+k+'.json')
            r=read(f)
            assert k not in records and r['case'] in plan['jobs'] and r['build']==plan['build']
            records[k]=r
            assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
            if r['pass_strict']:
                assert len(r['events'])==13 and r['peak_loaded_N']<=6 and r['tcp_mm']<=5 and not r['failure']
            if n in ['record','relief']:
                with np.load('contacts/'+k+'.npz',allow_pickle=False) as z:
                    dense=z['sample']; assert sha256(dense.tobytes()).hexdigest()==r['contact_trace_sha']
                assert dense.shape==(r['open_steps'],9)
                assert np.count_nonzero(dense[:,7]==0)==r['open_steps']-r['both_steps']
            m=row(f)
            y=np.load('films/'+k+'.npz',allow_pickle=False)['sample']
            q=y[y[:,65]>0]
            yaw=Rotation.from_quat(q[:,[5,6,7,4]]).as_euler('xyz',degrees=True)[:,2]
            delta=yaw-yaw[0]
            shortfall=r['open_steps']-r['both_steps']
            good=r['pass_strict'] and shortfall==0
            counter.update(n=1,passed=int(r['pass_strict']),continuous=int(good),steps=r['steps'])
            v=dict(stage=n,id=k,scene=r['env'],control=r['group'],passed=int(r['pass_strict']),continuous=int(good),failure=r['failure'] or '',steps=r['steps'],
                events=len(r['events']),angle=r['door_deg'],peak_force_N=r['peak_N'],peak_gap_mm=r['tcp_mm'],elapsed_s=r['steps']*.002,open_s=r['open_steps']*.002,
                finger_min_N=min(r['finger_min']),open_steps=r['open_steps'],missing_steps=shortfall,slip_peak_mm_s=m['max_slip_mm_s'],
                body_mm=m['signed_mm'],peak_yaw_deg=float(delta[np.argmax(abs(delta))]),arm_min_deg=m['arm_open_min_deg'],body_arc_mm=m['along_body_mm'],
                rel_arm_arc_mm=m['along_arm_mm'],both_motion_windows=m['overlap_mid'],windows=m['windows'],
                refresh=r.get('refresh_count',0),refresh_secs=r.get('refresh_secs',0.),depth_t=r.get('mode_time'),compression_t=r.get('low_at'),hinge_friction_Nm=r['case']['env']['friction_Nm'],
                est_X_N=r['observed_X_N'],prefix=r['prefix'],digest=r['digest'])
            v['overlap_missing']=r.get('during_return_and_press')
            v['missing_first_last_deg']=r.get('missing_first_last_deg')
            allrows.append(v);byid[k]=v
            if n in ['unified','fixedside','earlyfixed','fresh','armhigh','arc','steer']:motion[k]=m
        st[n]=dict(counter)
    def paired(label,a,b,ids):
        rows=[];x=Counter()
        for i in ids:
            names=[g+'-pull60-'+str(i)+'-both-quiet-p6' for g in (a,b)]
            q,r=[records[k] for k in names]
            assert q['case']['env']==r['case']['env'] and all(q[k]==r[k] for k in ('initial','prefix','opening','task','profile'))
            u,v=[byid[k] for k in names]
            x.update(n=1,success_a=u['passed'],success_b=v['passed'],rescues=int(v['passed']>u['passed']),losses=int(v['passed']<u['passed']),
                continuous_a=u['continuous'],continuous_b=v['continuous'])
            rows.append([u,v])
        shared=[pair for pair in rows if all(v['passed'] for v in pair)]
        d=dict(x);d['paired_passes']=len(shared);d['CI95_second']=interval(x['success_b'],x['n'])
        d['all_second_ranges']={key:[float(fn([v[key] for u,v in rows])) for fn in (min,np.median,max)] for key in ['angle','peak_gap_mm','peak_force_N','arm_min_deg','open_s','body_mm','slip_peak_mm_s','refresh','missing_steps']}
        if shared:d['median_B_minus_A_success_pairs']={key:float(np.median([v[key]-u[key] for u,v in shared])) for key in ['arm_min_deg','open_s','peak_gap_mm','peak_force_N','slip_peak_mm_s']}
        comparisons[label]=d
    paired('first','previous','proposed',range(301,313))
    paired('retest','proposed','advance',range(301,313))
    paired('confirmation','frozen90','frozenhigh',range(401,413))
    paired('station','armhigh','frozenhigh',range(401,413))
    paired('recovery','record','relief',[301,306,307,308,309,310])
    paired('core','orig','earlyfixed',[92,93])
    paired('path','orig','unified',[92,93])
    assert len(set(v['prefix'] for v in allrows if v['control']=='frozenhigh'))==12
    for i in range(201,213):
        current=records[f'regress-pull60-{i}-both-quiet-p6']
        original=read(f'../iros-pull90-20261215/receipts/final-pull60-{i}-both-quiet-p6.json')
        assert all(current[k]==original[k] for k in ('initial','prefix','opening'))
    summary=dict(by_stage=st,compare=comparisons,cases=len(records),unique_digests=len({r['digest']for r in records.values()}),
        total_steps=sum(v['steps'] for v in allrows),training_updates=0)
    with open('high_table.csv','w',newline='')as f:
        w=csv.DictWriter(f,list(allrows[0]));w.writeheader();w.writerows(allrows)
    for name,d in [('high_summary.json',summary),('high_motion.json',motion)]:
        Path(name).write_text(json.dumps(d,default=lambda x:x.item(),indent=1,allow_nan=False))
    print(json.dumps(summary,default=lambda x:x.item()))
if __name__=='__main__':main()
