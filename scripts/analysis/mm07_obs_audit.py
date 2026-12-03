"""Read-only arithmetic over published MM06-OBS JSON receipts; no simulator import."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument('--output-dir', type=Path)
args = parser.parse_args()
REPO = args.repo.resolve()
ROOT = REPO / 'results/multimodal/mm06_observability_20261203'
OUT = args.output_dir or REPO / 'results/planning/multimodal_mm07_20261203'
OUT.mkdir(parents=True, exist_ok=True)
SHA = 'a4fb103732a333a89dd62b2173e12372288853a0'

def read(path):
    return json.loads(path.read_text())

tq = read(ROOT / 'B/teacher-quality.json')
phase = {k: v['high9_valid'] for k, v in tq['judge_phase_validity'].items()}
teacher = {
    'completed': tq['completed'],
    'cases_by_task': tq['cases_by_task'],
    'labels': tq['retained_BC_labels'],
    'phase_valid_labels': phase,
    'settle_raw_label_share': phase['1'] / tq['retained_BC_labels'],
    'settle_within_sampler_group0_share': phase['1'] / (phase['0'] + phase['1']),
    'physical_outcomes': tq['physical_outcomes'],
}

seeds = {}
for seed in (1701, 1702, 1703):
    rounds = []
    phase_valid = Counter()
    phase_queries = Counter()
    invalid = Counter()
    for r in range(5):
        d = ROOT / f'C/O-ANA/{seed}/r{r}'
        tr = read(d / 'train.json')
        mem = read(sorted((d / 'members').glob('*.json'))[-1])
        counts = Counter(x['source'] for x in mem['episodes'])
        labels = Counter()
        for x in mem['episodes']:
            labels[x['source']] += x['valid']
        row = {
            'round': r,
            'updates': tr['updates'],
            'sampled_valid_decisions': tr['valid_sampled_decisions'],
            'train_source_counts': tr['train_source_counts'],
            'last_membership_counts': dict(counts),
            'last_membership_valid_labels': dict(labels),
        }
        if r:
            diag = read(d / 'dagger/query-diagnostics.json')
            complete = read(d / 'dagger/complete.json')
            row['dagger_behavior_policy'] = complete['policy']
            row['dagger_behavior_sha'] = complete['policy_sha']
            row['dagger_label_valid_by_phase'] = {
                p: v['high9_valid'] for p, v in diag['by_judge_phase'].items()
            }
            for p, v in diag['by_judge_phase'].items():
                phase_valid[p] += v['high9_valid']
                phase_queries[p] += v['queries']
            invalid.update(diag['explicit_invalid_reasons'])
            if r == 4:
                row['dagger_by_judge_phase'] = diag['by_judge_phase']
                p1 = diag['by_judge_phase'].get('1')
                if p1:
                    err = p1['mean_abs_high9_error']
                    row['settle_label_disagreement_MAE'] = {
                        'vx_mm_per_s': err[0] * 1000,
                        'wz_deg_per_s': math.degrees(err[1]),
                    }
        rounds.append(row)
    seeds[str(seed)] = {
        'rounds': rounds,
        'total_optimizer_updates': sum(x['updates'] for x in rounds),
        'total_sampled_valid_decisions': sum(x['sampled_valid_decisions'] for x in rounds),
        'all_dagger_valid_by_judge_phase': dict(phase_valid),
        'all_dagger_queries_by_judge_phase': dict(phase_queries),
        'all_dagger_invalid_reasons': dict(invalid),
    }

initial_schedule = []
for f in sorted((ROOT / 'C/O-ANA/1701/r0/members').glob('*.json')):
    m = read(f)
    initial_schedule.append({
        'update': int(f.stem),
        'episode_count': len(m['episodes']),
        'valid_rows': sum(x['valid'] for x in m['episodes']),
    })

formal = {}
formal_task_totals = defaultdict(Counter)
conditional = {}
for seed in (1701, 1702, 1703):
    f = read(ROOT / f'F/formal/O-ANA/{seed}/new-test/score.json')
    formal[str(seed)] = {k: f[k] for k in ('policy', 'sha256', 'n', 'full', 'reach', 'settle', 'grip', 'reasons')}
    for task, score in f['by_task'].items():
        formal_task_totals[task].update({k: score[k] for k in ('n', 'full', 'reach', 'settle', 'grip')})
    c = {}
    for source in ('teacher', 'upstream-student'):
        folder = ROOT / f'F/conditional/O-ANA/{seed}/{source}'
        score = read(folder / 'score.json')
        info = read(folder / 'conditional.json')
        c[source] = {
            'attempted': score['n'],
            'grip': score['grip'],
            'reasons': score['reasons'],
            'opportunities': info['opportunities'],
            'actual_settled_exits': info['actual_settled_exits'],
        }
    conditional[str(seed)] = c

formal_total = {k: sum(v[k] for v in formal.values()) for k in ('n', 'full', 'reach', 'settle', 'grip')}
formal_total['reach_rate'] = formal_total['reach'] / formal_total['n']
formal_total['settle_rate'] = formal_total['settle'] / formal_total['n']
conditional_totals = {}
for source in ('teacher', 'upstream-student'):
    rs = [x[source] for x in conditional.values()]
    failures = Counter()
    for x in rs:
        failures.update(x['reasons'])
    conditional_totals[source] = {
        'attempted': sum(x['attempted'] for x in rs),
        'grip': sum(x['grip'] for x in rs),
        'reasons': dict(failures),
    }

result = {
    'source_commit': SHA,
    'scope': 'Published receipts and static source audit only; no MuJoCo reproduction.',
    'teacher': teacher,
    'seeds': seeds,
    'initial_pilot_membership_schedule_reused_by_all_seeds': initial_schedule,
    'r0_exposure_equivalents_over_final_r0_corpus_lower_bound': 1048576 / initial_schedule[-1]['valid_rows'],
    'frozen': read(ROOT / 'F/frozen.json'),
    'new_formal': formal,
    'new_formal_total': formal_total,
    'new_formal_totals_by_task': {k: dict(v) for k, v in formal_task_totals.items()},
    'conditional': conditional,
    'conditional_totals': conditional_totals,
}
dest = OUT / 'oracle_learning_calculations.json'
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({
    'output': str(dest),
    'formal': formal_total,
    'conditional': conditional_totals,
    'settle_raw_label_share': teacher['settle_raw_label_share'],
    'r0_min_row_exposure_equivalents': result['r0_exposure_equivalents_over_final_r0_corpus_lower_bound'],
}, ensure_ascii=False, indent=2))


# Independent cross-file budget and case reconciliation.
import hashlib
rows = [json.loads(line) for line in (ROOT / 'cases.jsonl').read_text().splitlines() if line]
roles = {}
for role in sorted({r['role'] for r in rows}):
    group = [r for r in rows if r['role'] == role]
    roles[role] = {
        'runs': len(group),
        'unique_draw_ids': len({r['id'] for r in group}),
        'approach': sum(r['ordered_event_count'] >= 1 for r in group),
        'settled': sum(r['ordered_event_count'] >= 2 for r in group),
        'grip': sum(r['ordered_event_count'] >= 4 for r in group),
        'success': sum(bool(r['success']) for r in group),
        'substeps': sum(r['paid_substeps'] for r in group),
        'decisions': sum(r['paid_decisions'] for r in group),
        'truncated': sum(bool(r['truncated']) for r in group),
        'first_failure_counts': dict(Counter(str(r['failure']) for r in group)),
    }
budget = read(ROOT / 'budget.json')
totals = {k: sum(v[k] for v in budget['new'].values())
          for k in ('attempts','retained_substeps','retained_decisions','in_flight_or_unresolved')}
case_steps=sum(r['paid_substeps'] for r in rows)
case_decisions=sum(r['paid_decisions'] for r in rows)
restore=read(ROOT / 'B/restore.json')
assert len({r['source'] for r in rows}) == len(rows), 'duplicate source record'
assert totals['attempts']-len(rows) == 3
assert totals['retained_substeps']-case_steps == 400
assert totals['retained_decisions']-case_decisions == 40
teacher_rows=[r for r in rows if r['role']=='teacher' and r['draw']['split']=='train']
forces=sorted(float(r['peak_net_door_n']) for r in teacher_rows)
def quantile(values, p):
    at=(len(values)-1)*p; i=int(at); j=min(i+1,len(values)-1)
    return values[i]+(values[j]-values[i])*(at-i)
estimates={}
for size in (64,128,256):
    a=read(ROOT / f'A/estimators/{size}/development.json')
    estimates[str(size)]={k:a['groups'][k] for k in ('near_station','operation')}
summary={
 'source_commit': SHA,
 'analysis_status':'published_receipt_recalculation_no_new_physics',
 'case_rows':len(rows),
 'case_unique_sources':len({r['source'] for r in rows}),
 'reused_draw_id_rows':len(rows)-len({r['id'] for r in rows}),
 'draw_reuse_explanation':'Draw identifiers repeat across policies and diagnostic roles; source paths are unique. Do not deduplicate by draw id.',
 'roles':roles,
 'case_role_caveat':'Conditional and prefix records may inherit earlier teacher events; inherited counts are not student achievements.',
 'budget':totals,
 'budget_case_gap':{'attempts':3,'substeps':400,'decisions':40,'reason':'Three restore checks (16,16,8 controls), not missing full cases.','receipt':'B/restore.json'},
 'teacher_training':{'runs':len(teacher_rows),'success':sum(r['success'] for r in teacher_rows),'peak_net_force_p95_N':quantile(forces,.95),'peak_net_force_max_N':max(forces),'force_scope':'whole-episode peak; original 6N termination applies only in open/hold','physics_recipe':'nominal'},
 'frozen':result['frozen'],
 'new_formal_total':formal_total,
 'new_formal_by_task':{k:dict(v) for k,v in formal_task_totals.items()},
 'conditional':conditional_totals,
 'estimator':estimates,
 'resources_last_sample':read(ROOT/'F/resources-summary.json'),
 'equivalent_cpu_estimate':{'elapsed_s':10532,'substeps_per_s':totals['retained_substeps']/10532,'assumed_single_core_steps_per_s':1100,'equivalent_cores':totals['retained_substeps']/10532/1100,'not_measured_cpu_average':True},
 'manifest_states':read(ROOT/'manifest.json')['states'],
 'inputs':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'cases.jsonl',ROOT/'budget.json',ROOT/'F/frozen.json',ROOT/'B/teacher-quality.json']},
}
(OUT/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'cases':len(rows),'new_physical_substeps':totals['retained_substeps'],'new_decisions':totals['retained_decisions'],'budget_gap_explained':True},ensure_ascii=False))
