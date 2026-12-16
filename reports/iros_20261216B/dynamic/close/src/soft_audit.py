"""Verify the 12 supplementary suffixes and their observer-only records. No dynamics calls."""
from dynamic_audit import *
import math
def compare(k,name):
    tag='soften_'+name
    p=D/(k+'_'+tag+'.json')
    q=read(p)
    assert q['inputs_sha']==sha(D/'soften.plan.json')
    base=read(D/(k+'_'+q['baseline']+'.json'))
    assert q['level']==base['level'] and q['integration_sha']==base['integration_sha']
    assert q['opt']==base['opt'] and q['mean_dynamics_X_N']==base['mean_dynamics_X_N']
    assert q['marks']['0']==base['marks']['0']
    ref=read(E/base['reference'])
    old=D/base['array'] if base['array'] else E/ref['array']
    assert sha(old)==(base['array_sha'] or ref['array_sha'])
    file=D/q['array']
    assert sha(file)==q['array_sha']
    with np.load(file,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
        watch=f['observer']
        before=g['dense']
        if q['observer_only']:
            assert q['suffix_sha']==base['suffix_sha']
            x=before
            external=g['external_Nm'] if 'external_Nm' in g else np.zeros(len(before))
        else:
            x=f['dense'];external=f['external_Nm']
            assert np.allclose(np.degrees(f['film'][:,33].astype(float)),x[::10,1],rtol=0.,atol=1e-5)
        assert x.shape==(q['steps'],24) and np.isfinite(x).all() and np.isfinite(watch).all()
        assert np.array_equal(watch[:,0],np.arange(10,10*len(watch)+1,10))
        tick=watch[:,0].astype(int);a=np.radians(x[tick,1])
        assert np.all(x[tick,0]==0)
        rx=-.095*np.cos(a)-.724*np.sin(a);ry=-.095*np.sin(a)+.724*np.cos(a)
        assert np.allclose(watch[:,1],(-ry*watch[:,4]+rx*watch[:,5])/np.hypot(rx,ry),rtol=0,atol=1e-7)
        assert np.allclose(watch[:,2],x[tick,1]-x[tick-1,17],rtol=0,atol=1e-7)
        def ramp(v):
            u=np.clip(v,0.,1.)
            return u**3*(10-15*u+6*u*u)
        req=1.-.78*ramp((watch[:,1]-2.15)/1.15)*ramp((watch[:,2]-.080)/.080)*ramp((x[tick,1]-2.)/2.)
        prev=np.r_[1.,watch[:-1,3]]
        assert np.allclose(prev+np.clip(req-prev,-.37,.07),watch[:,3],rtol=0,atol=1e-8)
        first=q['first_active']
        if first is not None:
            assert first==int(watch[watch[:,3]<.999999,0][0])
            common=min(first,len(before))
            assert np.array_equal(x[:common],before[:common])
        else:assert q['same_as_baseline']
        pos=np.arange(len(x));expected=np.where((pos>=10500)&(pos<12500),
                q['level']*np.minimum(1.,(pos-10499)/125),0.)
        assert np.array_equal(external,expected)
        held=x[:,0]<2
        assert np.max(x[:,4])==q['peak_N'] and np.sum(held)==q['loaded_n']
        assert np.array_equal(np.flatnonzero(x[held,5:7].min(axis=1)<=.01),q['missing_steps'])
        if q['full']:
            assert len(q['events'])==8 and not q['reason']
            assert np.max(x[held,4])<=6 and np.max(x[held,3])<=5 and np.min(x[:,14])>=0
            assert np.max(x[x[:,0]>=3,7])<=.01 and np.max(abs(x[x[:,0]>=3,1]))<=2
            assert np.all(x[-1500:,0]==7) and np.max(x[-1500:,23])<.025 and np.max(abs(x[-1500:,2]))<np.degrees(.01)
            assert np.max(x[-1500:,21])<.005 and np.max(abs(x[-1500:,22]))<.5 and np.min(x[-1500:,13])>=1.
            assert q['strict']==(not q['missing_steps'] and q['peak_N']<=6 and q['contact_work_J']>0)
        assert q['cut300']==(len(x)>=12650 and x[12649,0]==0)
        ref_change=np.flatnonzero(abs(x[:min(len(before),len(x)),17]-before[:min(len(before),len(x)),17])>1e-9)
        cmdmin=min(len(g['film']),len(x[::10]))
        command_delta=None
        if not q['observer_only']:
            dif=np.max(abs(f['film'][:cmdmin,34:57]-g['film'][:cmdmin,34:57]),axis=1)
            diff=np.flatnonzero(dif>1e-6)
            command_delta=float(diff[0]*.02) if len(diff) else None
        return dict(case=k,tag=tag,baseline=base['tag'],prior_success=int(base['full']),
            success=int(q['full']),strict=int(q['strict']),reason=q['reason']or'',dynamic_fx=q['mean_dynamics_X_N'],
            first_active_s=None if first is None else first*.002,first_ref_delta_s=ref_change[0]*.002 if len(ref_change) else None,
            first_sampled_action_delta_s=command_delta,active_windows=q['active_n'],minimum_scale=q['min_scale'],
            max_estimated_tangent_N=q['max_proxy_N'],prior_peak_N=base['peak_N'],peak_N=q['peak_N'],
            gap_mm=q['max_grip_mm'],missing=len(q['missing_steps']),end_deg=q['end_deg'],
            close_s=float((x[:,0]==0).sum()*.002),prior_close_s=float((before[:,0]==0).sum()*.002),
            cut_reached=int(q['survived_cut']),post300=int(q['cut300']),duration_s=len(x)*.002,
            same_as_baseline=int(q['same_as_baseline']),onset_prefix_identical=int(q['marks']['10500']==base['marks']['10500']))
def main():
    rows=[]
    for t in ('heavy','zero'):
        for k in read(D/'plan.json')['keys']:
            if (D/(k+'_soften_'+t+'.json')).exists():rows.append(compare(k,t))
    assert not (D/'soften.done.json').exists() or len(rows)==12
    if not rows:return
    w=csv.DictWriter(sys.stdout,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
