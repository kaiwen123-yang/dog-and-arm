"""Independent D006 panels. Authenticate each trajectory, pair initial state, detect duplicates.
Use python -B panel_check.py 20panel or 21ablate or 22domain under D006 src/env.sh.
"""
from n6_check import load,G,read,sha,F
import json,sys
import numpy as np
from collections import Counter,defaultdict
import hashlib
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def position(r,x):
    return [r['root'],r['load'],r['task']]
def sample(key,tag):
    m,r,t=load(key+':'+tag)
    assert r['from_zero'] and not r['origin'] and not r['truncated'] and r['decisions']==r['hidden_invariance']
    assert r['steps']==r['physics_steps']
    s=t['signals'];mask=np.isin(s[:,0],[4,5]);b=s[mask]
    delay=int((r['entry']['tick']*10-r['event_log'][1]['end_step'])*2) if r['entry'] and r['events']>=2 else None
    assert (delay is not None and delay<0)==r['early']
    out={k:r[k]for k in ('root','load','task','id','trace','events','steps','early','full','clean_full','peak','max_angle',
        'failure','violations','ikfail','station_peak_mm','arm_margin','leg_margin','low_clip_ticks','sw')}
    out.update(name=key,configuration=digest(r['cfg']),delay_ms=delay,arm=m['arm'],friction=m['friction'],damping=m['damping'],
        scale=m['scale'],cause=r['violations'],roll=float(abs(t['roll']).max()))
    if len(b):
        assert abs(np.max(b[:,1])-r['loaded_peak'])<1.e-7
        assert abs(np.max(b[:,2])*1000-r['max_tcp_mm'])<1.e-6
        out.update(gap=r['max_tcp_mm'],force=r['loaded_peak'],missing=int((b[:,17]==0).sum()),lost_grip=int((b[:,6]==0).sum()),
            station_mm=float(b[:,4].max())*1e3,slip_mm_s=r['loaded_slip']*1e3,margin_mm=5.-r['max_tcp_mm'],margin_N=6-r['loaded_peak'],
            final_error_mm=(b[-1,8:11]*1e3).tolist())
    if r['full']:
        assert len(b)>0 and np.all(b[:,6]==1) and np.all(b[:,17]==1)
        assert np.all(b[:,2]<=.005) and np.all(b[:,1]<=6) and np.all(b[:,4]<=.02)
        assert r['events']==12 and r['failure']is None
    if r['task']=='pull25' and tag=='policy':
        assert r['cfg']['routes']['pull25']==fixed
        out.update(trim=r['detail']['trim'],light=r['detail']['light'],turn=r['detail']['turn_applied'],end0=r['detail']['unload_start'])
    return m,out,t
def compare(t,u):
    n=min(len(t['control']),len(u['control']))
    m=min(len(t['signals']),len(u['signals']))
    def target(x):return np.c_[x['low'][:n,30:46].clip(-1.,1.),x['control'][:n,-7:]]
    active=np.flatnonzero((target(t)!=target(u)).any(1))
    k=int(active[0])if len(active)else n
    end=min(10*k,m)
    for name,z in [('qpos',k+1),('qvel',k+1),('signals',end),('sensor',min(n,k+1))]:
        assert np.array_equal(t[name][:z],u[name][:z]),(name,z)
    if not len(active):assert len(t['signals'])==len(u['signals'])
    return dict(common_substeps=end,identical=bool(not len(active)))
def summary(rows):
    return dict(n=len(rows),roots=len({r['root']for r in rows}),success=sum(r['full']for r in rows),
        clean=sum(r['clean_full']for r in rows),early=sum(r['early']for r in rows),
        failures=dict(Counter('/'.join(r['violations'])or str(r['failure'])for r in rows if not r['full'])),
        peak_N=max([r['peak']for r in rows],default=None),minimum_margin_success_mm=min([r['margin_mm']for r in rows if r['full']],default=None))
def diff(groups,left,right):
    panels={};gains=[];loss=[];new_failure=[];new_early=[]
    for k,v in groups.items():
        a=v[left];b=v[right]
        if a['full'] and not b['full']:loss.append(k)
        if not a['full'] and b['full']:gains.append(k)
        if b['early'] and not a['early']:new_early.append(k)
        if not b['full'] and set(b['violations'])-set(a['violations']):new_failure.append(k)
        panels.setdefault(a['root'],[]).append(int(b['full'])-int(a['full']))
    values=list(map(sum,panels.values()))
    return dict(n=len(groups),gained=gains,lost=loss,new_hazard=new_failure,new_early=new_early,root_changes=values)
def intersection(roots):
    old=set()
    for f in (F/'jobs').glob('*/native_plan.json'):
        v=read(f)
        if 'root' in v:old.add(v['root'])
    assert old and not old&roots
    return len(old)
if __name__=='__main__':
    stage=sys.argv[1];assert stage in ('20panel','21ablate','22domain')
    fixed=read(G/'jobs/pitch06/pitch/result.json')['cfg']
    plan=G/'plans'/(stage+'.json')
    tasks=read(plan)['tasks'];collection={};rows=defaultdict(list);rootset=set()
    assert len(tasks)=={'20panel':24,'21ablate':6,'22domain':24}[stage]
    comparison=defaultdict(list)
    for key,spec in sorted(tasks.items()):
        duties=[(key,c['id'])for c in spec['candidates']]
        if stage=='21ablate':duties=[('panel'+key[3:],'policy')]+duties
        record={};origin=None
        for name,tag in duties:
            m,r,x=sample(name,tag)
            if origin is None:
                origin=x;meta=m
            else:
                assert meta==m
                r.update(compare(origin,x))
            if tag=='refined':ref=x
            if tag=='policy' and stage!='21ablate':r['relative_to_refined']=compare(ref,x)
            rows[tag].append(r);record[tag]=r;rootset.add(r['root'])
        collection[key]=record
    assert len(rootset)==(8 if stage=='20panel'else 2)
    old=intersection(rootset)
    if stage=='22domain':
        assert not rootset&{read(p)['root']for p in (G/'jobs').glob('panel*/native_plan.json')}
        for key in tasks:
            parts=key.split('_')
            if parts[-1][1]!='1':continue
            u=key[:-1]+'0'
            for label in ('refined','policy'):
                a,p,t=load(key+':'+label);b,q,s=load(u+':'+label)
                assert a['root']==b['root'] and a['friction']==b['friction'] and a['damping']==b['damping']
                n=min(310,len(s['sensor']),len(t['sensor']))
                arm=np.max(abs(t['sensor'][:n,16:22]-s['sensor'][:n,16:22]))
                assert arm>.001
                collection[key][label]['measured_carry_change_rad']=float(arm)
    for k,v in rows.items():
        assert len({r['configuration']for r in v})==1
        for group in ('task','load'):
            for value in set(r[group]for r in v):
                comparison[group+'_'+value].append([k,summary([r for r in v if r[group]==value])])
    if stage=='22domain':
        for arm in ('00','01','10','11'):
            for k,v in rows.items():comparison[arm].append([k,summary([r for r in v if r['name'].endswith(arm)])])
    before='refined' if stage!='21ablate' else 'policy'
    result=dict(panel=stage,plan=sha(plan),roots=len(rootset),checked_D005_roots=old,methods={k:summary(v)for k,v in rows.items()},
        compare={k:diff(collection,before,k)for k in rows if k!=before},slices=dict(comparison),pairs=collection)
    print(json.dumps(result,allow_nan=False))
