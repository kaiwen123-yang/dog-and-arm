"""Read-only independent receipt, eligibility, exposure and pair checks for sup1."""
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose(s):
    return (s['side'],s['goal'],*map(s['perturbation'].get,('dx','dy','yaw')))


def check_roots(folder,plan):
    roots = {pose(s) for s in plan['scenes']}
    assert len(roots)==plan['count']
    others = {}
    for name in ('native1','native2','entry1','mech'):
        path = folder.parent/name/'plan.json'
        if path.exists():
            p = read(path)
            scenes = p.get('scenes',p.get('native',{}).get('draws',[]))
            if isinstance(scenes,dict):
                scenes = list(scenes.values())
            assert scenes and not roots.intersection(map(pose,scenes)), name
            others[name] = len(scenes)
    return others


def errors(a):
    """Signed body frame error and tails, stratified by five depth tests."""
    cov = a['score_only']
    e = a['sensor'][::5,3:10]
    truth = cov[:,4:11]
    yaw = np.arctan2(e[:,2],e[:,3])-np.arctan2(truth[:,2],truth[:,3])
    dyaw = np.rad2deg(np.arctan2(np.sin(yaw),np.cos(yaw)))
    err = np.c_[1000*(e[:,:2]-truth[:,:2]),dyaw,1000*(e[:,4:7]-truth[:,4:7])]
    tails = np.c_[np.linalg.norm(err[:,:2],axis=1),abs(err[:,2]),np.linalg.norm(err[:,3:],axis=1)]
    close = np.linalg.norm(truth[:,:2],axis=1)<.05
    counts = cov[:,2]
    out = {}
    for name,sel in [('all',counts>=0),('near',close),('near_zero',close&(counts==0)),
                     ('near_partial',close&(counts>0)&(counts<5)),('near_five',close&(counts==5))]:
        out[name] = dict(n=int(sel.sum()))
        if np.any(sel):
            out[name].update(signed_mean=err[sel].mean(0).tolist(),
                             p95=np.quantile(tails[sel],.95,axis=0).tolist())
    return out


def receipt(folder,r):
    p = folder/r['key']/'trace.npz'
    assert r['trace']==digest(p)
    with np.load(p,allow_pickle=False) as z:
        a = {k:z[k] for k in z.files}
    x,w,u,vis = (a[k] for k in ('sensor','wave','applied','score_only'))
    assert all(np.isfinite(t).all() for t in a.values())
    assert len(x)==len(u)==r['decisions']==len(a['qpos'])-1==len(a['qvel'])-1
    assert len(w)==r['steps'] and (len(x)-1)*10<len(w)<=len(x)*10
    assert len(vis)==r['frames']==(len(x)+4)//5
    assert np.array_equal(x[:,0],np.arange(len(x)))
    assert np.array_equal(vis[:,0],np.arange(0,len(x),5))
    assert np.array_equal(x[:,1],np.where(x[:,0]%5==0,x[:,0],-1))
    assert np.array_equal(np.bincount(vis[:,2].astype(int),minlength=6),r['visibility_bins'])
    assert len(r['event_log'])==r['events']<=12
    assert r['full']==(r['events']==12 and r['failure'] is None)
    assert r['full'] or r['first_failure']['step']==len(w)
    auth = r['first_armed']
    assert r['early']==bool(auth is not None and (r['events']<2 or r['event_log'][1]['end_step']>auth*10))
    zone_error = bool(auth is not None and (w[10*auth,2]>.02 or w[10*auth,3]>2))
    k = r['first_trigger']
    launch = None
    if k is not None:
        assert k==r['triggers'][0] and k>0
        if r['variant']!='raw':
            assert np.array_equal(u[k], np.r_[0.,0.,u[k-1,2:]])
        launch = dict(free_proxy=bool(x[k,16]),tracking_proxy=bool(x[k,17]),
                      estimated_tcp_mm=float(1000*x[k,12]), true_tcp_mm=float(1000*w[10*k,1]),
                      estimated_jaw_mm=float(1000*x[k,13]), zone=bool(w[10*k,2]<=.02 and w[10*k,3]<=2),
                      peak_N_500ms=float(w[10*k:10*k+250,0].max()),after_ms=2*(len(w)-10*k))
    return a, dict(early=r['early'],outside_at_first_permission=zone_error,trigger=launch,
                   events=r['events'],failure=r['failure'],near_visibility_and_error=errors(a))


def compare(raw,other,k):
    n = len(raw['sensor']) if k is None else k
    for key,bound in [('qpos',n+1),('qvel',n+1),('requested',n),('applied',n),('wave',10*n)]:
        assert np.array_equal(raw[key][:bound],other[key][:bound]),key
    assert np.array_equal(raw['sensor'][:n+1,:18],other['sensor'][:n+1,:18])
    assert np.array_equal(raw['score_only'][:n//5+1],other['score_only'][:n//5+1])
    u,v = raw['applied'],other['applied']
    m = min(len(u),len(v))
    diff = np.flatnonzero((u[:m]!=v[:m]).any(axis=1))
    return int(diff[0]) if len(diff) else None


def audit(folder,allow_partial):
    plan = read(folder/'plan.json')
    sha = digest(folder/'plan.json')
    roots = check_roots(folder,plan)
    pairs,rows,entries = [],[],{}
    for i,s in enumerate(plan['scenes']):
        group = {}
        for v in plan['variants']:
            key = f'{i:03}-{v}'
            path = folder/key/'result.json'
            if allow_partial and not path.exists():
                continue
            r = read(path)
            assert r['key']==key and r['plan']==sha==read(path.parent/'issued.json')['plan']
            assert r['variant']==v and r['scene']==s['id'] and not r['oracle'] and not r['hardware']
            data,entries[key] = receipt(folder,r)
            rows.append(r)
            group[v] = (data,r)
        if 'raw' not in group:
            continue
        base,b = group['raw']
        for v,(data,r) in group.items():
            if v=='raw':
                continue
            assert b['first_trigger']==r['first_trigger'] and b['prefix']==r['prefix']
            delta = compare(base,data,b['first_trigger'])
            pairs.append(dict(task=b['task'],i=i,variant=v,first_effective_divergence=delta,
                              trigger=b['first_trigger'],E12_gain=int(r['full'])-int(b['full']),
                              event_gain=r['events']-b['events']))
    summary = {}
    for v in plan['variants']:
        g = [r for r in rows if r['variant']==v]
        summary[v] = dict(n=len(g),planned=plan['count'],no_permission=sum(r['first_armed'] is None for r in g),
                          early=sum(r['early'] for r in g),
                          outside_at_permission=sum(entries[r['key']]['outside_at_first_permission'] for r in g),
                          no_trigger=sum(r['first_trigger'] is None for r in g),
                          E2=sum(r['events']>=2 for r in g),E3=sum(r['events']>=3 for r in g),
                          E4=sum(r['events']>=4 for r in g),
                          **{k:sum(r[k] for r in g) for k in
                             ['locked','retract','cleared','reselected','navigated','accepted','retry','full',
                              'steps','decisions','frames','free_proxy_on_contact_ticks']})
    return dict(plan=sha,disjoint_roots_checked=roots,completed_runs=len(rows),planned=plan['count']*4,
                unique_roots=len({r['root'] for r in rows}),arms=summary,pairs=pairs,details=entries)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--brief',action='store_true')
    args = p.parse_args()
    report = audit(args.folder,args.partial)
    if args.brief:
        report.pop('details')
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
