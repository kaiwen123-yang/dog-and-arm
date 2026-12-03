"""Seal the old MM06 at real quanta and record the independent MM06-OBS run."""
import argparse
import subprocess
from pathlib import Path
import torch
from scripts.multimodal.obs_budget import OLD,REPO,REG,digest,now,put,read,result_root

OLD_REPO=OLD.with_name('dog-and-arm-mm06')
OLD_REG=OLD_REPO/'results/planning/multimodal_mm06_20261203/registration.json'
SOURCE='75f317a2a690a60b3b941da66572c501545e2128'

def active_processes():
    rows=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().split(b'\0')
            if b'-m' not in args:continue
            module=args[args.index(b'-m')+1].decode()
            if module.startswith('scripts.multimodal.mm06_') and (p.parent/'cwd').resolve()==OLD_REPO:
                rows.append(dict(pid=int(p.parent.name),module=module,command=' '.join(x.decode(errors='replace') for x in args if x)))
        except (OSError,IndexError):continue
    return rows

def drain(root):
    folder=root/'handoff';queue=read(OLD/'F/queue.json');processes=active_processes()
    services={'scripts.multimodal.mm06_queue','scripts.multimodal.mm06_account','scripts.multimodal.mm06_publish'}
    workers=[p for p in processes if p['module'] not in services or ' worker ' in p['command']]
    holds=read(OLD/'F/method-holds.json',{})
    methods=read(REG)['handoff']['hold_methods']
    if queue['running'] or queue['queued'] or workers or not set(methods)<=holds.keys():raise RuntimeError('Old queue is still draining')
    chains=[];unknown=[];budget=read(OLD_REG)['main_budget']
    for p in sorted(OLD.glob('D/main/*/*/block1/full.pt')):
        row=read(p.parent/'progress.json');cp=torch.load(p,map_location='cpu',weights_only=False)
        q=row['paid']['students']//8192;receipt=p.parent/f'quantum-{q:02d}.json'
        assert cp['paid']==row['paid'] and row['paid']['students']==8192*q and receipt.is_file()
        assert not cp['unconsumed_queue'] and all(v==0 for v in cp['credit'].values())
        for path,n in cp['replay']:assert Path(path).is_dir() and n>0
        native=cp['sampler']['paths']
        for path in native.values():assert Path(path).is_file()
        consumed=len(list((p.parent/'rollouts').glob('*/consumed.json')))
        assert consumed==cp['chunk']==cp['BC_cursor']
        chains.append(dict(method=row['method'],seed=row['seed'],paid_retained=row['paid'],updates=row['updates'],
               checkpoint=str(p),sha256=digest(p),last_quantum=str(receipt),quantum_sha256=digest(receipt),replay=cp['replay'],
               retained_decisions=cp['replay_cursor'],committed_transactions=consumed,unconsumed_queue=cp['unconsumed_queue'],
               credits=cp['credit'],fields=list(cp),optimizers_and_RNG=list(cp['learner']),native_snapshots=native,
               history_fields=list(cp['sampler']['group']),BC_members_sha=cp['BC_members_sha']))
    assert len(chains)==9
    for p in sorted((OLD/'F/paid-reservations').glob('*.json')):unknown.append(read(p))
    retained=sum(r['retained_decisions'] for r in chains)
    lo=sum(x['student_decisions_lower_bound'] for x in unknown);hi=sum(x['student_decisions_upper_bound'] for x in unknown)
    reg_hash=digest(OLD_REG)
    assert reg_hash==read(REG)['current_run']['registration_sha256']
    aux={'teacher':read(OLD/'D/teacher/ready.json')['count'],'common_BC_updates':{str(s):read(OLD/f'H06-common/{s}/best.json')['updates'] for s in (1701,1702,1703)},
         'closed_native_dev_suites':[str(f) for f in (OLD/'F/eval').glob('*/*/*/*/cases.json')],
         'closed_preparation_jobs':len(list((OLD/'F/jobs').glob('*/done.json'))),
         'world_startup_present':(OLD/'E/startup.json').is_file(),'world_fit':list(map(str,OLD.glob('E/*/fit.json'))),
         'iql':list(map(str,OLD.glob('C/IQL/*/progress.json'))),'world_or_iql_processes':[p for p in processes if p['module'].endswith(('_world','_iql'))],
         'complete_blocks':list(map(str,OLD.glob('D/main/*/*/block*/complete.json'))),'first_success':(OLD/'F/first-success/source.json').exists(),
         'continuation':(OLD/'F/continuation.json').exists(),'formal':(OLD/'F/formal.json').exists(),
         'aux_admission':'Existing prep/teacher complete. No unfinished eligible auxiliary job in queue. Frozen old blocks cannot meet unopened block-2 prerequisites. The method hold applies only to train workers.'}
    if aux['world_fit'] or aux['iql'] or aux['complete_blocks']:raise RuntimeError('Inspect newly satisfied auxiliary prerequisites')
    out=dict(at=now(),old_work_drained=True,queue_observation=queue['at'],old_source_sha=subprocess.check_output(['git','-C',str(OLD_REPO),'rev-parse','HEAD'],text=True).strip(),
             old_registration_sha256=reg_hash,chain_count=len(chains),chains=chains,retained=retained,
             retained_native_substeps=sum(r['paid_retained']['substeps'] for r in chains),paid_unretained_decision_interval=[lo,hi],
             paid_unretained_substep_interval=[sum(x['physics_substeps_lower_bound'] for x in unknown),sum(x['physics_substeps_upper_bound'] for x in unknown)],
             paid_total_decision_interval=[retained+lo,retained+hi],unknown_incidents=unknown,auxiliary=aux,active_old_processes=processes,
             initial_effective_budget_suspended=budget['initial_student_decisions']-retained,
             absolute_old_total_remaining_conservative=read(OLD_REG)['total_main_plus_WM_student_decisions_max']-retained-hi,
             original_unspent='suspended; not transferred',old_open_faults=list(map(str,(OLD/'F/faults').glob('*.json'))))
    put(folder/'old_work_drained.json',out)
    return out

def write_handoff(root):
    folder=root/'handoff'
    out={k:read(folder/(k+'.json')) for k in ['requested','old_admissions_held','old_work_drained','new_work_started']}
    out.update(source_commit=SOURCE,new_registration_sha256=digest(REG),new_repository=str(REPO),new_root=str(root),
               new_session='dog-arm-mm06-obs-20261203',runtime=read(root/'runtime.json'),at=now())
    put(folder/'handoff.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=result_root(a.root)
    if not (root/'handoff/old_work_drained.json').exists():drain(root)
    write_handoff(root)
