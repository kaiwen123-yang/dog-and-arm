"""Appendix verification. Keep waves separate, also report exceedances outside the native cap."""
from n6_check import G,read,load,sha
import numpy as np,json,sys
def score(label):
    m,r,a=load(label)
    assert r['from_zero'] and not r['truncated'] and r['origin']==0
    f=a['signals'];phase=f[:,0];n=f[:,1]
    assert abs(n.max()-r['peak'])<1e-7
    early=bool(r['entry']['tick']*20<2*r['event_log'][1]['end_step'])
    assert early==r['early'] and r['full']==(r['events']==12 and not r['failure'])
    release=phase==6
    cnt=release&(n>6)
    steps=np.flatnonzero(n>6)
    timing=r['detail'].get('lead_trigger')
    row=dict(label=label,sha=r['trace'],events=r['events'],E12=r['full'],early=early,clean=r['full']and not early,
        peak_N=float(n.max()),loaded_N=r['loaded_peak'],margin_mm=5-r['max_tcp_mm'],max_angle=r['max_angle'],
        peak_release_N=float(n[release].max())if release.any()else None,above_6N_release_ms=2*int(cnt.sum()),
        above_6N_total_ms=2*len(steps),max_overforce_N=max(0.,float(n.max())-6.),cause=r['violations'],
        first_exceed_s=.002*(int(steps[0])+1)if len(steps)else None,trim=r['detail'].get('trim'),
        trigger=timing,onset=r['detail'].get('unload_start',r['detail'].get('onset')))
    return (m,r,a['qpos'][0],a['qvel'][0]),row
def group(name):
    p=G/'plans'/(name+'.json')
    plan=read(p)
    cases=[];totals={}
    for key,spec in sorted(plan['tasks'].items()):
        assert spec['mode']=='full'
        labels=[(key+':'+s['id'],s['id'])for s in spec['candidates']]
        if name=='26shortold':
            old=int(key[len('oldshort'):])
            label={8:'stage08_hi:team',12:'catch_hi_0:s15',16:'phase16_hi:refined',20:'phase20_hi:refined'}.get(old,f'team{old:02}:team')
            labels.insert(0,('D005:'+label,'baseline'))
        elif name=='28timing':
            old=int(key[len('timing'):]);labels.insert(0,(f'pitch{old:02}:pitch','prior'))
        out={};first=None
        for label,tag in labels:
            (m,r,q,v),out[tag]=score(label)
            if first is None:first=m,q,v
            n,q0,v0=first
            for f in ('root','task','arm','friction','damping','scale','params','scene'):
                assert m[f]==n[f],(key,f)
            assert np.array_equal(q,q0) and np.array_equal(v,v0)
            acc=totals.setdefault(tag,dict(n=0,E12=0,clean=0,all_within_success=0,early=0,release_excursions=0,exposure_ms=0,peak_N=0.))
            s=out[tag]
            acc['n']+=1;acc['E12']+=s['E12'];acc['clean']+=s['clean']
            acc['all_within_success']+=s['clean']and s['peak_N']<=6.
            acc['release_excursions']+=s['above_6N_release_ms']>0
            acc['exposure_ms']+=s['above_6N_release_ms']
            acc['peak_N']=max(acc['peak_N'],s['peak_N']);acc['early']+=s['early']
        cases.append(dict(key=key,root=n['root'],load=n['load'],task=n['task'],rows=out))
    return dict(name=name,sha=sha(p),roots=len(set(t['root']for t in cases)),totals=totals,cases=cases)
if __name__=='__main__':print(json.dumps([group(k)for k in sys.argv[1:]],allow_nan=False))
