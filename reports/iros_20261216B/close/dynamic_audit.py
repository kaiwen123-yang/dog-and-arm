"""Read-only independent audit. Output a CSV on stdout, grouped counts on stderr."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import io,json,csv,sys
import numpy as np

D=Path('dynamic_close')
E=Path('evidence')
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def group(a):
    return dict(n=len(a),passed=sum(r['full'] for r in a),strict=sum(r['strict'] for r in a),
                post300=sum(bool(r['post300']) for r in a),
                failure=Counter(r['failure'] for r in a if r['failure']))
def audit_one(k,tag,level,plan):
    pre=read(E/(k+'_open.json'))
    ref=read(E/(k+'_gate_return.json'))
    s=Path('signals',k+'.json')
    assert sha(s)==plan['signal_hashes'][k]
    window=np.array(read(s)['samples'])[6:20]
    assert len(window)==14 and np.all(np.diff(window[:,0])==10)
    xforce=float(window[:,16].mean())
    p=D/(k+'_'+tag+'.json')
    r=read(p)
    assert r['case']==k and r['tag']==tag and r['level']==level
    assert r['integration_sha']==pre['integration_sha']==ref['integration_sha']
    assert r['mean_dynamics_X_N']==xforce
    assert (xforce>=.95)==bool(r['opt']['side'])
    if tag in plan['levels']:assert r['inputs_sha']==sha(D/'plan.json')
    trace=D/r['array'] if r['array'] else E/ref['array']
    assert sha(trace)==(r['array_sha'] or ref['array_sha'])
    with np.load(trace,allow_pickle=False) as z:
        x=z['dense'];film=z['film']
        ext=z['external_Nm'] if 'external_Nm' in z else np.zeros(len(x))
    assert np.isfinite(x).all() and x.shape==(r['steps'],24)
    assert film.shape==(len(x[::10]),61) and np.array_equal(film[:,0],np.arange(0,len(x),10))
    assert np.allclose(np.degrees(film[:,33].astype('f8')),x[::10,1],rtol=0.,atol=1e-5)
    # The driver updates its stream with current q/v and issued ctrl before applying torque.
    assert len(r['marks']['0']['prefix'])==64
    b,e=plan['start'],plan['cut']
    samples=np.arange(len(x))
    expected=np.where((samples>=b)&(samples<e),
                      level*np.minimum(1.,(samples+1-b)/plan['ramp']),0.)
    assert np.allclose(ext,expected,rtol=0.,atol=1e-14)
    assert abs(ext.sum()*.002-r['impulse_Nms'])<1e-9
    assert np.max(ext)==r['max_external_Nm']
    if tag=='replay':
        assert not any(ext) and r['suffix_sha']==ref['suffix_sha'] and r['same_as_reference']
        assert r['strict']==ref['strict'] and r['array'] is None
    else:
        baseline=read(D/(k+'_replay.json'))
        if tag in plan['levels']:
            assert all(r['marks'][str(i)]==baseline['marks'][str(i)] for i in (0,b))
            with np.load(E/ref['array'],allow_pickle=False) as parent:
                assert np.array_equal(x[:b],parent['dense'][:b])
        assert not r['same_as_reference']
    held=x[:,0]<2
    missing=(x[held,5:7].min(axis=1)<=.01)
    assert np.flatnonzero(missing).tolist()==r['missing_steps']
    if r['full']:
        assert len(r['events'])==8 and r['reason'] is None
        assert np.max(x[held,4])<=6 and np.max(x[held,3])<=5 and np.min(x[:,14])>=0
        assert np.max(x[x[:,0]>=3,7])<=.01 and np.max(abs(x[x[:,0]>=3,1]))<=2
        assert np.all(x[-1500:,0]==7) and np.max(x[-1500:,23])<.025
        assert np.max(abs(x[-1500:,2]))<np.degrees(.01)
        assert np.max(x[-1500:,21])<.005 and np.max(abs(x[-1500:,22]))<.5 and np.min(x[-1500:,13])>=1.
        assert r['strict']==(np.max(x[:,4])<=6 and not missing.any() and pre['open_steps']==pre['both_steps'] and r['contact_work_J']>0)
    v=np.diff(np.radians(np.r_[x[:,1],r['end_deg']]))
    work=np.sum(x[x[:,0]==0,16]*v[x[:,0]==0])
    assert abs(work-r['contact_work_J'])<1e-7
    keep=len(x)>e
    after=len(x)>=e+150 and x[e+149,0]==0
    assert keep==r['survived_cut'] and after==r['cut300']
    section=x[e:e+150]
    return dict(case=k,variant=tag,level_Nm=level,dynamics_X_N=xforce,
        full=int(r['full']),strict=int(r['strict']),failure=r['reason'] or '',last_phase=r['last'],
        end_deg=r['end_deg'],steps=len(x),close_s=np.sum(x[:,0]==0)*.002,missing_steps=int(sum(missing)),
        peak_N=x[:,4].max(),loaded_gap_mm=x[held,3].max(),max_before_cut_N=x[:e,4].max(),
        external_impulse_Nms=.002*ext.sum(),external_work_J=np.sum(ext*v),
        closing_contact_work_J=work,at_onset_deg=x[b,1],at_cut_deg=x[e,1] if keep else None,
        progress_under_load_deg=x[b,1]-x[min(e,len(x)-1),1],
        post300=int(after),post300_peak_N=section[:,4].max() if after else None,
        post300_gap_mm=section[:,3].max() if after else None,
        post300_abs_rate_deg_s=abs(section[:,2]).max() if after else None,
        post300_progress_deg=section[0,1]-section[-1,1] if after else None,
        body_mm=r['body_mm'],suffix_sha=r['suffix_sha'])
def run():
    plan=read(D/'plan.json')
    out=[]
    for tag,level in plan['levels'].items():
        for k in plan['keys']:
            if (D/(k+'_'+tag+'.json')).exists():out.append(audit_one(k,tag,level,plan))
    if (D/'done.json').is_file():assert len(out)==read(D/'done.json')['n']
    buf=io.StringIO()
    if out:
        w=csv.DictWriter(buf,list(out[0]))
        w.writeheader();w.writerows(out)
    print(json.dumps({g:group([v for v in out if v['variant']==g])for g in plan['levels']}),file=sys.stderr)
    sys.stdout.write(buf.getvalue())
if __name__=='__main__':
    assert __debug__
    run()
