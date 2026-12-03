"""Recompute MM05 published summaries without simulation, learning, or remote access.

Run from the repository root:
  python scripts/multimodal/review_mm05_published.py
This checks published package aggregates, not the unavailable AutoDL raw episodes.
"""
import collections
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'results/multimodal/mm05_20261202'
DEST = REPO / 'results/planning/multimodal_mm06_20261203'
SOURCE_COMMIT = '74f8af7101c3d55e01a257bdc375f63928f32564'


def read(name):
    return json.loads((SOURCE / name).read_text())


def main():
    ledger, formal = read('final-ledger.json'), read('formal.json')
    groups = {}
    for package in formal['packages']:
        name, p = package['method'], package['public']
        g = groups.setdefault(name, dict(cases=0, success=0, substeps=0,
            ordered_events=0, event_reach=[0]*12, first_failure=collections.Counter(),
            candidates=[]))
        g['cases'] += p['denominator']
        g['success'] += p['success']
        g['substeps'] += p['physics_substeps']
        g['ordered_events'] += p['ordered_events']
        g['event_reach'] = [a+b for a,b in zip(g['event_reach'],p['event_reach_counts'])]
        g['first_failure'].update(p['failures'])
        g['candidates'].append(dict(seed=package['seed'], checkpoint=package['checkpoint'],
                                    sha256=package['sha']))
    for original in ledger['formal_physics']:
        g = groups[original['method']]
        for key in ('cases','success','substeps','event_reach','first_failure'):
            assert g[key] == original[key], (original['method'],key)
        assert sum(g['event_reach']) == g['ordered_events']
        assert sum(g['first_failure'].values()) == g['cases']
        # These are copied published aggregate statistics. No case-level quantile is reconstructed.
        for key in ('peak_settle_s','bilateral_substeps','robot_door_contact_substeps',
                    'terminal_station_m_p95','terminal_parking_m_p95'):
            g[key] = original[key]
        g['timeout_cases'] = sum(n for k,n in g['first_failure'].items() if k.startswith('timeout:'))
    assert sum(g['cases'] for g in groups.values()) == formal['public_denominator'] == 300
    assert sum(g['success'] for g in groups.values()) == formal['public_success'] == 0
    paid = {}
    for row in ledger['chains']:
        name = row['stage'] + '/' + row['method']
        g = paid.setdefault(name, dict(blocks=0, student_decisions=0, student_substeps=0,
            solver_substeps=0, frame0=0, restored=0, updates=collections.Counter(),
            missing_or_inapplicable_rows=collections.Counter()))
        g['blocks'] += 1
        for key in ('student_decisions','student_substeps','solver_substeps','frame0','restored'):
            if row.get(key) is None:
                g[key] = None
                g['missing_or_inapplicable_rows'][key] += 1
            elif g[key] is not None:
                g[key] += row[key]
        g['updates'].update(row['updates'])
    assert sum(v['student_decisions'] for v in paid.values()) == ledger['total_retained_student_decisions']
    assert sum(v['student_substeps'] for v in paid.values()) == ledger['student_substeps']
    by_stage = dict(native_low=0, full_task=0, GPU_low=0)
    for key,g in paid.items():
        stage = 'native_low' if key.startswith('B/') else 'GPU_low' if key.startswith('GPU/') else 'full_task'
        by_stage[stage] += g['student_decisions']
    visibility = []
    for seed,rec in read('C.json')['seeds'].items():
        for kind,v in rec['results'].items():
            geom = v['geometry']; n = geom['visible']['rows'] + geom['out_of_view']['rows']
            visibility.append(dict(seed=int(seed),kind=kind,rows=n,visible_rows=geom['visible']['rows'],
                visible_fraction=geom['visible']['rows']/n,never_seen_rows=geom['never_seen']['rows'],
                never_seen_fraction=geom['never_seen']['rows']/n,relative_error=geom['relative_error'],
                ordered_events=v['score']['ordered_events']))
    videos=[]
    for p in sorted((SOURCE/'videos').glob('*.json')):
        m=json.loads(p.read_text())
        if 'first_failure' not in m: continue
        videos.append(dict(file=m['file'],metadata=str(p.relative_to(REPO)),case=m['case'],
            source_sha=m['source_sha'],ordered_events=m['ordered_events'],first_failure=m['first_failure'],
            teacher_decisions=m['teacher_decisions'],duration_s=m['physical_duration_s'],
            original_source=m['source'],actual_new_integration_steps=m['actual_new_integration_steps']))
    result=dict(schema='MM05-published-review-v1',source_commit=SOURCE_COMMIT,
        scope='Published aggregate arithmetic and 19 video metadata records; not all raw AutoDL rows',
        formal=groups,public_packages=len(formal['packages']),heldout_opened=formal['heldout_opened'],
        heldout_success=formal['heldout_success'],heldout_denominator=formal['heldout_denominator'],
        paid=paid,decisions_by_stage=by_stage,total_retained_student_decisions=ledger['total_retained_student_decisions'],
        student_substeps=ledger['student_substeps'],resource_windows=read('status.json')['resource_windows'],
        C_visibility=visibility,videos=videos,video_metadata_count=len(videos),
        numerical_checks=dict(gamma_20ms=.99,discount_half_life_s=.02*math.log(.5)/math.log(.99),
            discount_at_32s=.99**1600,infinite_step_cost_0015_at_099=-.0015/(1-.99),
            proposed_delta_015_025_rad_per_20ms_is_rad_s=[.015/.02,.025/.02]),
        limitations=['No raw per-case MM05 trajectories were fetched from AutoDL in this review.',
            'Terminal P95 is copied from published formal_physics, not recomputed from 300 raw cases.',
            'Current Git source lacks GPU native-score/handoff and per-seed E fit small receipts.',
            'Formal CUR block1 versus MEM blocks3/4 is not an equal-budget causal comparison.',
            'MEM adds a separate bounded adapter before online residual; treatment changes action center/envelope.',
            'Original source reports 645 early native episode arrays and 10 GPU temporary rollouts unavailable.'],
        this_review_new_work=dict(actor_updates=0,critic_updates=0,world_model_updates=0,
                                 native_physics_substeps=0,GPU_physics_substeps=0,hardware_motion_commands=0))
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'audit_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(public_packages=len(formal['packages']),public_complete='0/300',
        heldout='NA',student_decisions=by_stage,video_metadata=len(videos),
        arithmetic_matches=True),ensure_ascii=False))


if __name__ == '__main__':
    main()
