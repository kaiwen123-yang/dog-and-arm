"""Read historical git objects, never import or invoke a simulator. Use Python 3.10+ and NumPy."""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_LAZY_FETCH='1')
MAIN = 'b2184feeee2113142f57daafd4f4b5ef7a49301c'
NX = '461660dba6e387eed9018193d2b249c97b852e55'
D6 = '6632792dabb066dcccc782a9fba83dbbc93e6075'
D5 = '686562f2a25ce3cb04f872b9d9ea509d5f6ab101'
D4 = 'f4b79f5507c9636a18528af0fda0c188befd23fb'
COORD = 'cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1'
MM = '377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'


def git(*args, data=None):
    return subprocess.check_output(['git', '-C', sys.argv[2], *args], input=data)


def read(ref, path):
    return git('show', ref + ':' + path)


def json_at(ref, path):
    return json.loads(read(ref, path))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def batches(ref, folder, suffix):
    names = git('ls-tree', '-r', '--name-only', ref, folder).decode().splitlines()
    names = [n for n in names if n.endswith(suffix)]
    buf = ''.join(ref + ':' + n + '\n' for n in names).encode()
    source = io.BytesIO(git('cat-file', '--batch', data=buf))
    for name in names:
        oid, kind, size = source.readline().split()
        body = source.read(int(size))
        assert kind == b'blob' and source.read(1) == b'\n'
        assert hashlib.sha1(kind + b' ' + size + b'\0' + body).hexdigest().encode() == oid
        yield name, body


def archive(folder):
    def inventory(ident):
        lines = (folder / (ident + '.tsv')).read_text('utf-8-sig').splitlines()
        out = {}
        for line in lines:
            number, name, size, digest, state = line.split('\t')
            assert name not in out and state == 'uploaded' and digest.startswith('sha256:')
            out[name] = int(number), int(size), digest[7:]
        return out
    old, iros = inventory('476503110'), inventory('479398782')
    path = 'results/multimodal/mm08_20261210/storage/'
    rec = json_at(MAIN, path + 'release-receipts.json')
    for r in rec['receipts']:
        assert r['verified'] and old.pop(r['name']) == (r['asset_id'], r['bytes'], r['sha256'])
    volumes = json_at(MM, path + 'b0-restore-check.json')['volumes']
    for r in volumes:
        assert old.pop('B0-contact-recovery-' + r['volume'] + '.zip')[1:] == (r['bytes'], r['sha256'])
    assert not old
    out = dict(mm07_parts=len(rec['receipts']), mm07_members=sum(r['members'] for r in rec['receipts']),
               b0_parts=len(volumes))
    for fn in ('reports/iros_20261212/source-index.json', 'reports/iros_20261214/d004-d006-index.json'):
        b = read(MAIN, fn)
        assert iros.pop(Path(fn).name)[1:] == (len(b), sha(b))
        idx = json.loads(b)
        inputs = {}
        for part in idx['parts']:
            h = part.get('sha256') or part['digest'].removeprefix('sha256:')
            assert iros.pop(part['name']) == (part.get('id') or part['asset_id'], part['size'], h)
            assert not inputs.keys() & part['inputs'].keys()
            inputs.update(part['inputs'])
        alias = idx['aliases']
        assert inputs.keys().isdisjoint(alias) and set(alias.values()) <= inputs.keys()
        out[Path(fn).name] = dict(parts=len(idx['parts']), members=len(inputs), aliases=len(alias),
                                  distinct_sha256=len({r['sha256'] for r in inputs.values()}),
                                  aliases_by_type=Counter(Path(k).suffix for k in alias),
                                  by_root=Counter(k.split('/')[0] for k in inputs))
    assert not iros
    return out


def desk():
    path = 'results/piper_desktop/cycle_20261202/attempt_01/'
    j = json_at(NX, path + 'judge.json')
    b = read(NX, path + 'physics.npz')
    assert j['success'] and sha(b) == j['trace_sha256']
    with np.load(io.BytesIO(b)) as z:
        v = {k: z[k] for k in ('time_s', 'tcp_handle_m', 'finger_normal_n', 'net_door_n', 'hinge_deg')}
    assert len(v['time_s']) == j['registered_physics_steps'] and np.allclose(np.diff(v['time_s']), .002)
    i = round(j['transition_time_s'] / .002)
    out = dict(samples=len(v['time_s']), events=len(j['events']), transition_step=i,
               transition_angle=float(v['hinge_deg'][i]), transition_gap_mm=1000*float(v['tcp_handle_m'][i]),
               transition_Fn=v['finger_normal_n'][i].tolist())
    for op in ('open', 'close'):
        e = {r['phase']:r['end_step_exclusive'] for r in j['events'] if r['operation'] == op}
        w = slice(e['grasp'], e['hold'])
        weak = v['finger_normal_n'][w].min(axis=1)
        out[op] = dict(start_step=w.start, end_step_exclusive=w.stop, steps=len(weak),
                       off=int((weak <= .01).sum()), weak_min_N=float(weak.min()),
                       net_peak_N=float(v['net_door_n'][w].max()),
                       max_error_mm=1000*float(v['tcp_handle_m'][w].max()))
    return out


def d1_to_d5():
    def blob(oid):
        return json.loads(git('cat-file', 'blob', oid))
    a = blob('4309bec709d709fe0e5e22673cfd00f5ec2a7d84')
    b = blob('a22430796d9eb58edef994cefe9842bed8893e84')
    c = blob('f69aae323ab839454a5f02a4b27f647fc21f807d')
    report = dict(D001=Counter(str(x['delta']) for x in a['geo2']['pairs']),
        D002={k:Counter(str(int(x['events_G']==12))+str(int(x['events_K']==12)) for x in w)
              for k,w in b['tracking'].items()},
        D003={k:[g['hold']['E12'],g['recover']['E12']] for k,g in c['conditions'].items()})
    abc = json_at(D4,'reports/iros_d004/evidence/abc_gate.json')
    report['D004'] = {k:[r['changed'],r['n'],r['K_E12'],r['E12'],r['gains'],r['losses']]
                      for k,r in abc['summary'].items()}
    p = 'reports/iros_d005/evidence/'
    ref = json_at(D5,p+'24refine.json')
    cut = json_at(D5,p+'25ablation.json')
    result = defaultdict(dict)
    for name, rows in ref.items():
        for r in rows:
            result[r['id']][name] = r['E12']
    report['D005'] = dict(K=sum(result['K'].values()), refined=sum(result['refined'].values()))
    for name, rows in cut.items():
        for r in rows:
            result[r['id']][name.removeprefix('cut_')] = r['E12']
    for key in ('analytic','arm','no_wheel','no_leg','clock'):
        w = result[key]
        assert len(w)==12
        report['D005'][key] = dict(passed=sum(w.values()), changed_vs_refined=sum(
            v != result['refined'][k] for k,v in w.items()))
    return report


def d6():
    get = lambda name: json_at(D6, 'reports/iros_d006/evidence/' + name + '.json')
    panel, cut, dom = map(get, ['20panel', '21ablate', '22domain'])
    group = defaultdict(list)
    for name, rows in panel.items():
        k, p, q = rows
        assert [r['id'] for r in rows] == ['K', 'refined', 'policy']
        group[q['task']].append([int(r['clean_full']) for r in rows] + [int(p['trace']==q['trace'])])
    out = dict(panel_K_refined_policy_same_trace={k: np.sum(v, axis=0).tolist() for k,v in group.items()})
    diff = defaultdict(list)
    for name, (p,q) in dom.items():
        assert (p['id'],q['id']) == ('refined','policy')
        diff[name.rsplit('_',1)[0]].append([int(r['clean_full']) for r in [p,q]])
    out['domains_refined_policy'] = {k: np.sum(v, axis=0).tolist() for k,v in diff.items()}
    cases = defaultdict(dict)
    for name, rows in cut.items():
        for r in [panel[name.replace('cut','panel')][-1], *rows]:
            cases[r['id']][name] = r['clean_full']
    out['failed_pull25'] = {key: sorted(k for k,v in vals.items() if not v) for key,vals in cases.items()}
    return out


def mm10(jobs):
    p6 = 'results/p6/rail_bridge_front60_v2_20261120T133724Z/conditions.csv'
    p = list(csv.DictReader(io.StringIO(read(MM,p6).decode('utf-8-sig'))))
    report = dict(p6={})
    for kind in ('mobile', 'push'):
        rows = [r for r in p if r['stage']==kind]
        lost = [round(500*(float(r['open_s'])-float(r['open_both_s']))) for r in rows]
        report['p6'][kind] = dict(passed=sum(r['passed']=='True' for r in rows), n=len(rows),
                                  loss_samples=sum(lost), min_J5_phase=Counter(r['J5_phase'] for r in rows))
    bank = {}
    folder = 'results/multimodal/mm10_replan_20261211/batches'
    for name, b in batches(MM, folder, '/receipts.jsonl'):
        for line in b.splitlines():
            if b'panel-gru-' not in line:
                continue
            x = json.loads(line)
            r = x.get('result')
            if r and r['job'].startswith('panel-gru-') and x['receipt']['verdict']=='done':
                assert r['job'] not in bank and x['receipt']['job']==r['job'] and not r['assisted']
                bank[r['job']] = r
    assert len(bank)==8448
    rows = [r for r in bank.values() if not r['inherited']]
    assert len(rows)==4224
    top = [r for r in rows if 'gru-K-1901-g1-u131072' in r['job']]
    assert len(top)==128 and all(r['events']==0 for r in top)
    report['from_start'] = dict(n=len(rows), pass_count=sum(r['full_from_start'] for r in rows))
    report['K1901_u131072_start'] = dict(phase=Counter(r['first_failure']['phase'] for r in top),
        failure=Counter(r['failure'] for r in top),
        min_max_step=[f(r['first_failure']['step'] for r in top) for f in (min,max)],
        min_max_tilt_deg=[f(r['first_failure']['tilt_deg'] for r in top) for f in (min,max)])
    report['K1901_u131072_from2_grip'] = sum(r['new_grip'] for r in bank.values()
        if 'gru-K-1901-g1-u131072' in r['job'] and r['inherited']==2)
    for task in ('pull15','pull25','push15','push25'):
        groups = defaultdict(list)
        for r in bank.values():
            if r['task']==task and r['inherited']==2:
                groups[r['i']].append(r)
        assert len(groups)==32 and all(len(v)==33 for v in groups.values())
        def selected(f):
            return {i for i, v in groups.items() if any(map(f,v))}
        near, reach = selected(lambda r:r['nearest_tcp_m']<=.005), selected(lambda r:r['new_reach'])
        assert reach <= near
        report[task] = dict(near=len(near), reach=len(reach), grip=len(selected(lambda r:r['new_grip'])),
            passed=len(selected(lambda r:r['outcome']=='pass')), near_no_reach=sorted(near-reach))
    if jobs:
        runs = {}
        for index in [33,44]:
            job = 'panel-gru-K-1901-g1-u65536-2-%03d' % index
            r = bank[job]
            b = (Path(jobs)/job/'motion.npz').read_bytes()
            assert sha(b)==r['files']['motion.npz']
            with np.load(io.BytesIO(b)) as x:
                wave = x['wave']
            m = wave[:,1] <= .005
            edges = np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
            spans = (2*(edges[:,1]-edges[:,0])).tolist()
            assert sum(spans)==r['dwell5_ms'] and not r['new_reach']
            runs[job] = dict(ms=spans, continuous_ready_max_s=float(wave[:,5].max()), sha256=sha(b))
        report['retained_wave'] = runs
    return report


def coord():
    rows = [json.loads(b) for _, b in batches(COORD,'reports/iros_20261214/coordination/receipts','.json')]
    assert len(rows)==684 and len({r['id'] for r in rows})==684
    panel = defaultdict(dict)
    for r in rows:
        key = (r['group'],r['task'],r['env'],r['profile'],r['domain'])
        assert r['law'] not in panel[key]
        panel[key][r['law']] = r
    m = [(k, r['GA'],r['GE']) for k,r in panel.items() if 'GA' in r and 'GE' in r]
    out = dict(n=len(m), GA=sum(a['pass_strict'] for k,a,b in m), GE=sum(b['pass_strict'] for k,a,b in m),
        changed=[(k, b['pass_strict']) for k,a,b in m if a['pass_strict']!=b['pass_strict']])
    for law in ['GA','GE','Gstructured','arm']:
        dr = {(i,p,d):r[law] for (g,t,i,p,d), r in panel.items() if g=='dr'}
        assert len(dr)==48
        out[law+'_dr'] = {}
        for x,y in [('nominal','sensor'),('physics','both'),('nominal','physics'),('sensor','both')]:
            pairs = [(a,dr[i,p,y]) for (i,p,d),a in dr.items() if d==x]
            assert len(pairs)==12
            out[law+'_dr'][x+'_'+y] = dict(
                pairs=Counter(str(int(a['pass_strict']))+str(int(b['pass_strict'])) for a,b in pairs),
                same_digest=sum(a['digest']==b['digest'] for a,b in pairs),
                same_prefix=sum(a['marks']['0']==b['marks']['0'] for a,b in pairs),
                max_abs_peak_change_N=max(abs(a['peak_N']-b['peak_N']) for a,b in pairs))
    return out


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'desk':
        result = dict(archive=archive(Path(sys.argv[3])), fixed_arm=desk(), D006=d6(), **d1_to_d5())
    elif mode == 'mm10':
        result = mm10(sys.argv[3] if len(sys.argv)>3 else None)
    elif mode == 'coord':
        result = coord()
    else:
        raise ValueError('use desk, mm10 or coord')
    print(json.dumps(result, indent=2, sort_keys=True))
