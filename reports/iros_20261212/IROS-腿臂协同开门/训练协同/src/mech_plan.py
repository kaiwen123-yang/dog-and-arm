"""IROS-D001, F1 development subset only. Local validation needs the three CSV/source inputs."""
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

SRC = Path(__file__).resolve().parent
OUT = SRC.parent / 'mech'
STREAM = 'iros-20261212-01a26974-development-F1-mech-v1'
TASKS = ('pull15', 'pull25', 'push15', 'push25')
LOAD = {'low': 0.1, 'mid': 1.6, 'high': 3.2}
BIAS = ((0,0,0), (0,0,0), (4,0,0), (-4,0,0), (0,4,0), (0,-4,0), (0,0,.4), (0,0,-.4))
SITES = ('original', 'best_clearance', 'robust_arc', 'opposite', 'adjacent')
OFFSETS = tuple(product((-5,0,5), (-5,0,5), (-1,0,1)))
ZERO = (0,0,0)
PIN = {'design.csv':'83c20ef04cd58707d52b7a30f7bbb282b69db981bb614851bc4bb4a80c501cd7',
       'stance_grid.csv':'229afd87081266693fc814fd5039eb14fc63c1b1c31bfd3894ca4f72c1dc3c64',
       'contact_probe.py':'e28dafaf2e6dba8b22045a7dbdbf64ec172c0ab707c5b96121a8916918eb1ec2'}
REF = dict(zip(TASKS, [
    ['5a9acb54013ae8314af38dc43f946e0181a658adb031e85aa5b56bc49afd713a','e5d783d3e8c43fae88ff0a960872461b9d803248758f976433b8ec13dd73e853'],
    ['9717a8700b07ee3cf0a850bdbca1da84dda732f35f98ffbaea3d682ef68f3e05','82348089166ddbdb6eb8a93fd6d5b6d4c97cd9f6ae7983eaa26b42ae8a6d58d0'],
    ['a2afb4a302af0960512859653480329c1e87d5d1a6f8053fe7cadc065d69d452','b5a22a1ca4a3a157225f97d953aec5341a0cf908771bf483d5be3c70e145954a'],
    ['5fd5b351cec92ddf8378d533e5217810fbf5965eba23e615dc5c1d9cd71c9877','256d6b464bcdd15887103654298868880c2f45e986ff2ec0e05ce94d678ffd91']]))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def csv_rows(name):
    check(sha(SRC/name) == PIN[name], name+' drift')
    with (SRC/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def candidates(rows, task):
    grid = {}
    for r in rows:
        if r['side']+r['goal_deg'] != task or r['in_zone'] != '1':
            continue
        p = tuple(float(r[k]) for k in ('x_mm','y_mm','yaw_deg'))
        check(p not in grid and math.hypot(*p[:2]) <= 20 and abs(p[2]) <= 2, 'pose grid')
        grid[p] = r
    check(len(grid) == 245, 'incomplete grid')
    scores = {}
    for p in grid:
        cells = [grid.get(tuple(a+b for a,b in zip(p,d))) for d in OFFSETS]
        if any(c is None or c['complete']!='1' for c in cells):
            continue
        s = (max(float(c['gain_deg_mm']) for c in cells),
             min(float(c['base_gap_mm']) for c in cells),
             min(float(c['margin_deg']) for c in cells))
        check(all(math.isfinite(x) and x>0 for x in s), 'invalid score')
        scores[p] = s
    check(ZERO in scores, 'original fails neighborhood')
    ref = scores[ZERO]
    eligible = [p for p,s in scores.items() if s[1]>=ref[1] and s[2]>=ref[2]]
    def tie(p):
        return p[0]**2+p[1]**2,abs(p[2]),p
    best = min(eligible, key=lambda p:(scores[p][0],tie(p)))
    clear = min(scores, key=lambda p:(-scores[p][1],tie(p)))
    nearby = [p for p in scores if p[2]==best[2] and math.dist(p[:2],best[:2])==5]
    adjacent = min(nearby,key=lambda p:(scores[p][0],tie(p))) if nearby else None
    poses = [ZERO,clear,best,tuple(-a for a in best),adjacent]
    return {site:dict(pose=list(p) if p else None, admitted=p in scores,
                      risk_geometry=list(scores[p]) if p in scores else None,
                      reject=None if p in scores else 'incomplete 27-point IK/collision grid')
            for site,p in zip(SITES,poses)}

def design():
    rows = csv_rows('design.csv')
    check(len(rows)==len({r['cell'] for r in rows})==2752, 'proposal count')
    check(all(r['hardware']=='False' and r['status']=='proposal_only' for r in rows), 'scope')
    grid = csv_rows('stance_grid.csv')
    check(len(grid)==2580, 'grid count')
    sites = {t:candidates(grid,t) for t in TASKS}
    check(sites=={t:candidates(reversed(grid),t) for t in TASKS}, 'sorting drift')
    jobs = {}
    rejected = []
    for r in rows:
        if r['block']!='1-load-opportunity':
            continue
        t,root,arm,load,site = (r[k] for k in ('task','scene_family','arm','load','site'))
        b = int(root[-2:])
        check(root==f'F1-{t}-{b:02}' and 0<=b<8 and arm in ('FX','RZ') and load in LOAD, 'cell')
        slot = dict(cell=r['cell'],site=site)
        cand = sites[t][site]
        if not cand['admitted']:
            rejected.append(dict(**r,batch=b,reason=cand['reject']))
            continue
        pose = cand['pose']
        key = (root,arm,load,tuple(pose))
        if key not in jobs:
            jobs[key] = dict(job=f'{root}-{load}-{arm}-{site}', batch=b, i=b*4+TASKS.index(t),
                             task=t,root=root,arm=arm,load=load,friction_Nm=LOAD[load],
                             pose=pose,alignment_bias=list(BIAS[b]),slots=[])
        jobs[key]['slots'].append(slot)
    check(sum(len(j['slots']) for j in jobs.values())+len(rejected)==960, 'F1 coverage')
    # Fill matched original/robust pairs across all tasks before releasing the wider contrasts.
    order = ('original','robust_arc','best_clearance','opposite','adjacent')
    def priority(j):
        return (j['batch'],order.index(j['slots'][0]['site'])//2,('RZ','FX').index(j['arm']),
                ('low','high','mid').index(j['load']),j['i'],order.index(j['slots'][0]['site']))
    return dict(decision='IROS-D001',stream=STREAM, jobs=sorted(jobs.values(),key=priority),
                rejected=rejected,sites=sites,hardware=False,training=False,onboard=False,
                source='engineering geometry and offline MM templates, all episodes from frame zero',
                protocol=dict(frictionloss_Nm=LOAD,damping_Nms_per_rad=.3,stiffness_Nm_per_rad=0,
                    origin='config/door.yaml and locked MJB low. Mid/high are independent simulation assumptions, no hardware measurement.',
                    sensor='No images. Static world-frame base bias only at arm registration. No noise/latency. Exact navigation.',
                    bias_xy_mm_yaw_deg_by_batch=BIAS,pose='world dx mm, dy mm, yaw deg from original',
                    geometry='max joint gain deg/mm, min base gap mm, min joint margin deg over 27 discrete neighbors. No dynamic guarantee.',
                    entry='First target at <=6mm toward request with original heading. After 15 good gate ticks target full request. Original unmodified.',
                    outcome='unchanged 12 events, 5 mm, 6 N active grip threshold, original station and parking. Full-force peaks separate.',
                    analysis='Compare E12 ranks within root, load and actuator. Any-site success is an oracle upper bound. Never infer load advantage from early failure.'))

if __name__=='__main__':
    plan=design()
    print(json.dumps(dict(physical=len(plan['jobs']),rejected=plan['rejected'],sites=plan['sites']),indent=2))
