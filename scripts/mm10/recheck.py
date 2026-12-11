"""Read-only MM09 control and routing review for Git commit 9cd6e559.

Run from the repository root with Python 3.10 or later. The optional positional
argument is a directory containing the original batches/ folder. No GPU, external
package, network, checkpoint deserialization, or MuJoCo installation is required.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, correlation


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def load(root):
    done, seq, tokens = {}, [], set()
    for path in sorted((root / 'batches').glob('*/receipts.jsonl')):
        lo, hi = map(int, path.parent.name.split('-'))
        numbers = []
        for text in path.read_text(encoding='utf-8').splitlines():
            x = json.loads(text)
            receipt = x['receipt']
            data = json.dumps(receipt, sort_keys=True, separators=(',', ':')).encode()
            verify(sha256(data).hexdigest() == x['digest'], f"Receipt digest {path}#{x['seq']}")
            token = receipt['token']
            verify(token not in tokens, f"Duplicate token {path}#{x['seq']}")
            tokens.add(token)
            numbers.append(x['seq'])
            if receipt['verdict'] == 'done':
                name, record = receipt['job'], x['result']
                verify(name not in done and record['name'] == name and record['token'] == token,
                       f"Job identity {name}")
                verify(record['paid'] == receipt['paid'], f"Job charge {name}")
                done[name] = record
        verify(numbers == list(range(lo, hi+1)), f"Noncontinuous batch {path}")
        seq.extend(numbers)
    verify(seq == list(range(1, 7947)) and len(done) == 7909, "Expected fixed MM09 run at 9cd6e559")
    return done


def summary(done):
    def pick(prefix):
        return [v for k, v in sorted(done.items()) if k.startswith(prefix)]
    clean = pick('clean-')
    verify(len(clean) == 512 and all(x['events'] == 12 for x in clean), 'Teacher set')
    def gap(x, stage, event):
        return x['switches'][stage][0]*20 - x['event_log'][event]['end_step']*2
    result = {'jobs': Counter(v['kind'] for v in done.values()),
              'clean_stage_minus_event_ms_median': {
                  f'stage_{stage}_vs_completed_{event+1}': median(gap(x, stage, event) for x in clean)
                  for stage, event in [(1, 1), (3, 2), (4, 3), (5, 5), (6, 6), (7, 7)]}}
    eng = pick('estimated-')
    early = [x for x in eng if x['vision']['armed'] and x['events'] < 2]
    result['engineering'] = dict(
        n=len(eng), events_at_least={str(i): sum(x['events'] >= i for x in eng) for i in range(1, 13)},
        armed=sum(x['vision']['armed'] for x in eng), armed_without_settle=len(early),
        armed_without_arrival=sum(x['events'] == 0 for x in early),
        armed_without_settle_failures=Counter(x['failure'] for x in early),
        armed_without_settle_final_station_mm_median=1000*median(x['first_failure']['station_error_m'] for x in early),
        cases_with_refusal=sum(x['vision']['refused'] > 0 for x in eng))
    ctrl = [(done[f'E0-none-{i:04}'], done[f'E0-handle-{i:04}']) for i in range(32)]
    verify(all(x['draw'] == y['draw'] and x['actor_sha'] == y['actor_sha'] for x, y in ctrl), 'Negative controls')
    result['handle_negative_control'] = dict(
        motion_digest_mismatches=Counter(x['task'] for x, y in ctrl
                                         if x['files']['motion.npz'] != y['files']['motion.npz']),
        event_differences=[x['draw'] for x, y in ctrl if x['events'] != y['events']])
    for label in ['hybrid', 'visible']:
        trials = pick(label+'-')
        pulls = [x for x in trials if x['task'].startswith('pull')]
        def p(x):
            return max(x['peaks_N'][4:6])
        def err(x):
            return x['event_log'][3]['station_error_m']
        result[label] = dict(n=len(trials), full=sum(x['full_from_start'] for x in trials),
                             pull_grip_station_vs_peak_r=correlation([err(x) for x in pulls], [p(x) for x in pulls]))
        for name, part in [('lt5', [x for x in pulls if err(x)<.005]), ('ge5', [x for x in pulls if err(x)>=.005])]:
            result[label][name] = dict(n=len(part), above_5p5=sum(p(x)>5.5 for x in part),
                                       above_6=sum(p(x)>6 for x in part), max_N=max(map(p,part)))
    models = {k:v for k,v in done.items() if k.startswith('pilot-') and v['kind']=='fit'}
    tests = [x for k in models for x in pick(k+'-test-')]
    result['pilot'] = dict(packages=len(models), n=len(tests), draws=len({x['draw'] for x in tests}),
                           reach=sum(x['events']>=3 for x in tests), grip=sum(x['new_grip'] for x in tests))
    for k in ['pilot-V1-A-c1-r1','pilot-V2-A-c0-r1']:
        tests = pick(k+'-test-')
        f = [x['first_failure'] for x in tests]
        result[k] = dict(sha=models[k]['actor_sha'], sampled=models[k]['sampled'], parents=models[k]['distinct_draws'],
                         nearest_mm_min=1000*min(x['nearest_tcp_m'] for x in tests),
                         nearest_mm_median=1000*median(x['nearest_tcp_m'] for x in tests),
                         nearest_lt20=sum(x['nearest_tcp_m']<.020 for x in tests),
                         drift_xy=sum(y['station_error_m']>.020 for y in f),
                         drift_yaw=sum(y['heading_error_deg']>2 for y in f),
                         failures=Counter(x['task']+' '+x['failure'] for x in tests))
    dagger, dart = pick('dagger-'), pick('dart-')
    post_reach = [x for x in dagger if x['inherited']==3]
    grasped = [x for x in post_reach if x['new_grip']]
    result['dagger'] = dict(n=len(dagger), draws=len({x['draw'] for x in dagger}), eligible=sum(x['valid']>0 for x in dagger),
                            full=sum(x['full_from_start'] for x in dagger), suffix_success_by_inheritance=Counter(x['inherited'] for x in dagger if x['success']),
                            already_reached=len(post_reach), grip_after_reach=len(grasped),
                            after_grip_violations=Counter(f"tcp={x['first_failure']['tcp_handle_m']>.005} force={x['first_failure']['net_door_n']>6}" for x in grasped))
    result['dart_nonzero'] = {str(i): dict(n=len(a), eligible=sum(x['valid']>0 for x in a))
                              for i in range(1,12) for a in [[x for x in dart if x['inherited']==i and x['pulses']]]}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('results/multimodal/mm09_20261210'))
    print(json.dumps(summary(load(parser.parse_args().root)), ensure_ascii=False, indent=2))
