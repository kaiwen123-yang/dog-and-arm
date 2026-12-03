"""First-success evidence, public reloads, conditional held-out evaluation and final decision."""
import argparse
from pathlib import Path
from scripts.multimodal.obs_budget import read,put,digest,result_root
from scripts.multimodal.obs_eval import SEEDS,TASKS,REG,REPO,locked,formal,frame_cases,run_suite,legacy_draw,verify_freeze
from scripts.multimodal.obs_video import render

def repeat(root,policy,where,job):
    return run_suite(root,policy,where,frame_cases([job]),'reload','reload',1)['full']
def first(root):
    base=root/'F/first-success';a=read(base/'source.json')
    policy=Path(a['policy']);assert digest(policy)==a['sha256']
    render(root,a['case'],root/'F/videos/first-V-ANA-overview-wrist.mp4','first V-ANA from home, no teacher takeover')
    results=[repeat(root,policy,base/f'reload-{i}',a['draw']) for i in range(3)]
    four=[]
    for side,g in TASKS:
        # Use the canonical nominal reset of each distinct task; keep assessment identities explicit.
        job=legacy_draw('tr_nominal',side,g)|dict(look=a['draw']['look'],size=a['draw']['size'])
        four.append(repeat(root,policy,base/f'{side}{g}',job))
    put(base/'checks.json',dict(reloads=results,four_nominal_tasks=four,sha256=a['sha256']))
def finish(root,w):
    frozen=verify_freeze(root);reports=[]
    visual=[a for a in frozen['packages'] if a['method']=='V-ANA']
    eligible=[]
    for a in frozen['packages']:
        reports.append(read(root/f"F/formal/{a['method']}/{a['seed']}/summary.json"))
    for a in visual:
        s=a['seed'];policy=Path(a['policy']);public=read(root/f'F/formal/V-ANA/{s}/legacy-public/score.json')
        wins=[read(c) for c in public['cases'] if read(c)['success']]
        if wins:
            results=[repeat(root,policy,root/f'F/public-reload/{s}/{i}',wins[0]['draw']) for i in range(3)]
            put(root/f'F/public-reload/{s}/scores.json',dict(reloads=results,condition=wins[0]['draw']))
            if sum(results)>=2:eligible.append(s)
    heldout=None
    if len(eligible)>=2 and len(visual)==3:
        oldreg=read(REPO/'results/planning/multimodal_mm06_20261203/registration.json')['heldout']
        split=REPO/oldreg['source_file'];assert digest(split)==oldreg['source_sha256']
        scenes={r['id']:r for r in read(split)['scenes']}
        locked(root/'F/heldout-open.json',dict(scenes=scenes,eligible_seeds=eligible,freeze=digest(root/'F/frozen.json')))
        heldout=[]
        for a in visual:
            rows=[legacy_draw(sc,side,g)|dict(look=frozen['look'],method='V-ANA') for sc in scenes for side,g in TASKS]
            heldout.append(run_suite(root,Path(a['policy']),root/f"F/heldout/V-ANA/{a['seed']}",frame_cases(rows),'legacy-heldout','frozen',w))
    vis_scores=[p['test'] for p in reports if p['method']=='V-ANA']
    full=sum(s['full'] for s in vis_scores);n=sum(s['n'] for s in vis_scores)
    meets=n>0 and full/n>=.3 and sum(s['full']/s['n']>=.3 for s in vis_scores)>=2 and all(
            any(s['by_task'][f'{side}{g}']['full'] for s in vis_scores) for side,g in TASKS)
    put(root/'F/complete.json',dict(packages=reports,visual_admission=read(root/'F/visual-admission.json'),
         new_visual_test_denominator=n or None,new_visual_full_success=full if n else None,matched_public_reload=eligible,
         heldout=heldout,eligible_to_discuss_new_RL_registration=bool(meets and len(eligible)>=2),automatic_RL_WM=False,
         engineering_teacher=read(root/'F/formal/engineering/summary.json'),registration_sha=digest(REG)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('op',choices=['first','finish']);p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();r=result_root(a.root)
    if a.op=='first':first(r)
    else:finish(r,a.workers)
