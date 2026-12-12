"""Read-only, stdout JSON for a live or completed F1 run. No native dependencies."""
import argparse
import json
import hashlib
from collections import Counter,defaultdict
from itertools import combinations
from statistics import median
from mech_plan import SRC,OUT,LOAD,SITES,check,sha

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def group(rows):
    def med(xs):
        return median(xs) if xs else None
    loaded = [r for r in rows if r['opening'] is not None]
    passed = [r for r in loaded if r['full']]
    return dict(n=len(rows),full=sum(r['full'] for r in rows),
                full_all_under6=sum(r['full'] and r['above_6N_ms']==0 for r in rows),
                untriggered=sum(r['arm_tick'] is None for r in rows),
                roots=len({r['root'] for r in rows}),
                E4=sum(r['events']>=4 for r in rows),
                post_E4_failure=sum(r['post_E4_failure'] for r in rows),
                reached_opening=len(loaded),opening_peak_N_median_E12=med([r['opening']['peak_N'] for r in passed]),
                E4_xy_request_error_mm_median=med([r['at_E4']['request_error_mm'] for r in rows if r['at_E4']]),
                first_failure=dict(Counter(r['failure'] for r in rows if not r['full'])))

def compare(rows):
    """Only score complete five-site strata for the oracle. Reversals use joint support."""
    strata = defaultdict(dict)
    for r in rows:
        for slot in r['slots']:
            g = strata[r['root'],r['arm'],r['load']]
            check(slot['site'] not in g,'duplicate site receipt')
            g[slot['site']] = r
    contrasts = defaultdict(Counter)
    oracle = defaultdict(Counter)
    strict_reversals = []
    force_reversals = []
    comparisons = Counter()
    for (root,arm,load),sites in sorted(strata.items()):
        if 'original' not in sites:
            continue
        ref = sites['original']
        key = arm+'/'+load
        if len(sites)==len(SITES):
            v = oracle[key]
            v['complete_sets']+=1
            v['fixed_E12']+=int(ref['full'])
            v['any_site_E12']+=int(any(r['full'] for r in sites.values()))
            v['oracle_extra']+=int(not ref['full'] and any(r['full'] for r in sites.values()))
        for name,r in sites.items():
            if name=='original':
                continue
            c = contrasts[key+'/'+name]
            c['pairs']+=1
            c['rescued']+=int(r['full'] and not ref['full'])
            c['lost']+=int(ref['full'] and not r['full'])
            c['both_E4']+=int(min(r['events'],ref['events'])>=4)
            c['both_full']+=int(r['full'] and ref['full'])
    for root,arm in sorted({k[:2] for k in strata}):
        for low,high in combinations(LOAD,2):
            a,b = strata.get((root,arm,low),{}),strata.get((root,arm,high),{})
            for s,t in combinations(sorted(a.keys()&b.keys()),2):
                if a[s]['job']==a[t]['job'] or b[s]['job']==b[t]['job']:
                    continue
                four = [a[s],a[t],b[s],b[t]]
                comparisons['four_branches_observed']+=1
                after = all(r['events']>=4 for r in four)
                comparisons['all_E4']+=int(after)
                tag = dict(root=root,arm=arm,loads=[low,high],sites=[s,t],all_E4=after)
                if (a[s]['full']-a[t]['full'])*(b[s]['full']-b[t]['full'])<0:
                    strict_reversals.append(dict(**tag,E12=[r['full'] for r in four]))
                if all(r['full'] for r in four):
                    comparisons['all_E12']+=1
                    peaks=[r['opening']['peak_N'] for r in four]
                    x,y=peaks[0]-peaks[1],peaks[2]-peaks[3]
                    if x*y<0:
                        force_reversals.append(dict(**tag,opening_peaks_N=peaks,gaps_N=[x,y]))
    return dict(paired_vs_original=dict(contrasts),oracle_complete_sets_only=dict(oracle),
                contrasts_shared_roots_not_independent=dict(comparisons),strict_reversals=strict_reversals,
                peak_order_switches_E12_only=force_reversals)

def collect(folder,deep=False):
    digest = sha(folder/'plan.json')
    plan = read(folder/'plan.json')
    state = read(folder/'state.json')
    check(state['plan']==digest and plan['hardware'] is False and plan['onboard'] is False,'plan')
    for f,s in plan['hashes'].items():
        check(sha(SRC/f)==s,'frozen input changed '+f)
    results = []
    issues = []
    unissued = 0
    init,prefixes,seen = {},{},set()
    for job in plan['jobs']:
        if job['batch']>=state['authorized_batches']:
            continue
        key = job['job']
        d = folder/'results'/key
        if not (d/'issued.json').exists():
            unissued+=1
            continue
        check(read(d/'issued.json')['plan']==digest,'issuance')
        if not (d/'result.json').exists():
            issues.append(dict(key=key,error=(d/'error.json').exists()))
            continue
        r = read(d/'result.json')
        check(r['plan']==digest and all(r[k]==v for k,v in job.items()),key+' identity')
        check(r['privileged'] and not r['onboard'] and r['frames']==0, 'scope')
        check(0<r['steps']<=r['decisions']*10 and r['events']==len(r['events_log']),'accounting')
        check(r['full']==(r['events']==12 and r['first_failure'] is None),key+' E12')
        draw=plan['native']['draws'][r['i']]
        signed=json.dumps([draw['side'],draw['goal'],draw['perturbation']],sort_keys=True,separators=(',',':')).encode()
        check(r['scene']==draw['id'] and r['fingerprint']==hashlib.sha256(signed).hexdigest(),'draw')
        check(r['init_sha']==init.setdefault(r['root'],r['init_sha']),'root matching')
        pair = (r['root'],r['load'],tuple(r['pose']))
        check(r['prefix']==prefixes.setdefault(pair,r['prefix']),'pre-arm divergence')
        for slot in r['slots']:
            check(slot['cell'] not in seen, 'duplicate cell')
            seen.add(slot['cell'])
        if deep:
            import numpy as np
            check(sha(d/'trace.npz')==r['trace'], 'trace hash')
            with np.load(d/'trace.npz',allow_pickle=False) as trace:
                f=trace['wave']
                check(f.shape==(r['steps'],14) and np.isfinite(f).all(),'wave')
                check(trace['request'].shape==trace['applied'].shape==(r['decisions'],9),'actions')
                check(np.isclose(f[:,0].max(),r['overall']['peak_N'],rtol=1e-6),'full force')
                opened=f[(f[:,4]==4)|(f[:,4]==5)]
                check((len(opened)==0)==(r['opening'] is None),'opening support')
                if len(opened):
                    check(np.isclose(opened[:,0].max(),r['opening']['peak_N'],rtol=1e-6),'opening force')
        results.append(r)
    check(unissued+len(results)+len(issues)==state['planned'],'coverage')
    if state['state']=='complete':
        check(len(results)==state['done']==state['planned'] and state['full']==sum(r['full'] for r in results)
              and state['steps']==sum(r['steps'] for r in results), 'completion')
    parts={}
    for batch in sorted({r['batch'] for r in results}):
        rows = [r for r in results if r['batch']==batch]
        by_arm_task = defaultdict(list)
        by_arm_site_load = defaultdict(list)
        for r in rows:
            by_arm_task[r['arm']+'/'+r['task']].append(r)
            for slot in r['slots']:
                by_arm_site_load[r['arm']+'/'+slot['site']+'/'+r['load']].append(r)
        parts[batch]=dict(bias_xy_mm_yaw_deg=rows[0]['alignment_bias'],overall=group(rows),
                         by_arm_task={k:group(v) for k,v in by_arm_task.items()},
                         by_arm_site_load={k:group(v) for k,v in by_arm_site_load.items()},**compare(rows))
    return dict(plan=digest,deep=deep,privileged=True,onboard=False,
                roots=len(init),received=len(results),steps=sum(r['steps'] for r in results),
                decisions=sum(r['decisions'] for r in results),full=sum(r['full'] for r in results),
                candidate_cells_with_receipt=len(seen),not_issued=unissued,pending_or_fault=issues,
                rejected=[r for r in plan['rejected'] if r['batch']<state['authorized_batches']],batches=parts)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--deep',action='store_true')
    print(json.dumps(collect(OUT,parser.parse_args().deep),sort_keys=True,allow_nan=False))
