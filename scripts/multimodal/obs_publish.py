"""Publish small measured OBS receipts and representative videos; full assets remain on D54."""
import argparse
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import subprocess
import time
from scripts.multimodal.obs_budget import REPO,REG,digest,guard,now,put,read,result_root

DEST=REPO/'results/multimodal/mm06_observability_20261203'
REPORT=REPO/'reports/MM06_OBSERVABILITY_RESULTS_20261203.md'
SMALL=['runtime.json','handoff/*.json','A/kinematic.json','A/selection.json','A/dev-members.json','A/dev-full.json','A/old-look-pairs.json',
       'A/estimators/*/fit.json','A/estimators/*/development.json','A/estimator-best.json','A/estimator-selection.json','A/paired-diagnostics.json',
       'A/vp6*.json','A/navigation-diagnosis.json','B/prefix.json','B/gate.json','B/initial.json','B/teacher-quality.json','B/evidence-closed.json','F/commands-verified.json','B/draw-registry.json','B/restore.json',
       'C/actor-schema.json','C/matched-initial-sequence.json','C/matched-initial-readback.json','C/*/stream-readback.json','C/*/*/r*/conditional-restore-check.json','C/*/*/r*/dagger/query-diagnostics.json','C/*/*/r*/answer-leakage-check.json','C/*/*/r*/supervision*.json','C/*/*/r*/members/*.json','C/*/*/r*/train.json','C/*/*/r*/dagger/complete.json',
       'F/*admission*.json','F/frozen.json','F/complete.json','F/heldout-open.json','F/*/*/*/*/score.json','F/conditional/*/*/*/conditional.json',
       'F/formal/*/*/summary.json','F/formal/engineering/summary.json','F/first-success/source.json','F/first-success/checks.json',
       'F/videos/*.json','F/videos/*.mp4','F/resources-summary.json','F/faults/*.json','F/repairs/*.json']
PATTERNS=['A/prefixes/*/result.json','A/full-development/*/result.json','A/vp6*/**/result.json','B/prefix/*/result.json','B/full/*/result.json',
          'C/*/*/r*/dagger/*/result.json','F/dev/*/*/r*/*/result.json','F/conditional/**/result.json','F/formal/**/result.json','F/heldout/**/result.json','F/first-success/**/result.json','F/public-reload/**/result.json']

def stages(root):
    return dict(teacher_prefix=(root/'B/prefix.json').is_file(),teacher_gate=(root/'B/gate.json').is_file(),
        teacher_512=(root/'B/initial.json').is_file(),teacher_evidence=(root/'B/evidence-closed.json').is_file(),estimator=len(list(root.glob('A/estimators/*/development.json'))),A=(root/'A/estimator-selection.json').exists(),
        trained=len(list(root.glob('C/*/*/r*/train.json'))),dagger=len(list(root.glob('C/*/*/r*/dagger/complete.json'))),
        dev=len(list(root.glob('F/dev/*/*/r*/score.json'))),visual_admission=read(root/'F/visual-admission.json'),
        video=len(list(root.glob('F/videos/*.mp4'))),first=(root/'F/first-success/checks.json').exists(),frozen=(root/'F/frozen.json').exists(),
        formal=len(list(root.glob('F/formal/*/*/summary.json'))),complete=(root/'F/complete.json').exists(),
        faults=[p.name for p in sorted(root.glob('F/faults/*.json'))])

def accounts(root):
    out={}
    for d in (root/'budget').glob('*'):
        if not d.is_dir():continue
        started=steps=decisions=closed=pending_cap=0
        for p in d.glob('*/started.json'):
            a=read(p);b=read(p.parent/'retained.json')
            started+=1
            if b:
                steps+=b['steps'];decisions+=b['decisions'];closed+=1
            else:pending_cap+=a['maximum_steps']
        out[d.name]=dict(attempts=started,retained=closed,retained_substeps=steps,retained_decisions=decisions,
            in_flight_or_unresolved=started-closed,additional_substep_upper_bound=pending_cap)
    return out
def add_section(p,tag,body):
    s=p.read_text();a='<!-- '+tag+' -->';b='<!-- /'+tag+' -->';section=a+'\n'+body+'\n'+b
    if a in s:
        pre,tail=s.split(a,1);_,post=tail.split(b,1);s=pre+section+post
    else:
        head,_,rest=s.partition('\n');s=head+'\n\n'+section+'\n'+rest
    p.write_text(s)
def snapshot(root,label):
    DEST.mkdir(parents=True,exist_ok=True)
    for pat in SMALL:
        for src in sorted(root.glob(pat)):
            if src.is_file():
                if src.suffix=='.mp4' and not src.with_suffix('.json').is_file():continue
                out=DEST/src.relative_to(root);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out)
    for p in (DEST/'F/faults').glob('*.json'):
        if not (root/p.relative_to(DEST)).exists():p.unlink()
    key_fields=['id','side','goal','method','role','origin','success','pure_frame0_success','ordered_event_count','teacher_steps',
                'paid_substeps','paid_decisions','truncated','shadow_failure','shadow_low16_invalid','actual_executor_infeasible',
                'peak_net_door_n','force_rms_N','force_impulse_Ns','net_force_censored_at_first_failure','maximum_hinge_deg','max_tcp_error_m',
                'missing_support_s','validity_by_phase','draw']
    distinct=set()
    with (DEST/'cases.jsonl').open('w') as stream:
        for pat in PATTERNS:
            for p in sorted(root.glob(pat)):
                if p in distinct:continue
                distinct.add(p);d=read(p);v={k:d[k] for k in key_fields if k in d}
                v['source']=str(p.relative_to(root));v['failure']=(d.get('first_failure') or {}).get('reason')
                stream.write(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
    budget=accounts(root);put(DEST/'budget.json',dict(at=now(),old='handoff/old_work_drained.json',new=budget,
        supervision=[dict(path=str(p.relative_to(root)),updates=read(p)['updates'],sha=read(p)['sha256']) for p in sorted(root.glob('C/*/*/r*/train.json'))],
        optimizers=dict(RL=0,Q=0,IQL=0,WM=0)))
    old=read(root/'handoff/old_work_drained.json');prefix=read(root/'B/prefix.json',{});gate=read(root/'B/gate.json',{})
    done=read(root/'F/complete.json');sel=read(root/'A/estimator-selection.json',{});f=stages(root)
    dev=[]
    for p in sorted(root.glob('F/dev/*/*/r*/score.json')):
        d=read(p);m,s,r=p.relative_to(root/'F/dev').parts[:3];dev.append((m,s,r,d['n'],d['reach'],d['settle'],d['grip'],d['full']))
    oldtxt=f"旧 MM06 的九条学习链已在真实量子边界收束，保留 {old['retained']:,} 个学生决策与 {old['retained_native_substeps']:,} 个原生子步。已付未留存决策合计为 {old['paid_unretained_decision_interval'][0]}–{old['paid_unretained_decision_interval'][1]}。"
    current=f"新同接口教师前缀的驶近与停稳为 {prefix.get('successes','NA')}/{prefix.get('attempts','NA')}，首批完整流程为 {gate.get('successes','NA')}/{gate.get('attempts','NA')}。已闭合监督训练节点 {f['trained']} 个、DAgger 采集批次 {f['dagger']} 个、原生开发评测套件 {f['dev']} 个。"
    report='# MM06-OBS 在途接续与同接口原生实验\n\n'+oldtxt+'\n\n'+current+'\n\n'
    if dev:
        report+='| 方法 | 种子 | 轮次 | 案数 | 到站 | 停稳 | 夹持 | 完整 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in dev)+'\n'
    if (root/'A/vp6-navigation.json').exists():
        records=read(root/'A/vp6-navigation.json')
        evid=sel.get('navigation_evidence',{})
        if evid:
            report+=f"选定估计器的实际导航短前缀停稳 {evid['numerator']}/{evid['denominator']}，相同初态教师停稳 {evid['same_start_teacher_numerator']}/{evid['denominator']}。部分特权控制器仍使用 P6 的臂与阶段状态，达到子步额度按截断登记。\n\n"
    if sel:report+=f"腕视精度与短闭环总体门槛通过状态为 {sel.get('gate_passed')}。完整逐阶段误差在 A/estimator-selection.json。\n\n"
    if (root/'B/gate.json').is_file():
        report+='首 64 个完整教师回合的拉/推与 15°/25° 四项任务各 16 案，首批 512 尝试包含这 64 案。\n\n'
    if sel.get('selected'):
        model=sel['selected'];ev=read(root/f"A/estimators/{model['resolution']}/development.json",{}).get('groups',{})
        near,operation=ev.get('near_station',{}),ev.get('operation',{})
        if near.get('xy_p95_m') is not None and near.get('yaw_p95_deg') is not None and operation.get('handle_p95_m') is not None:
            report+=f"实际选择 {model['resolution']}×{model['resolution']}。相同开发初态近停车区平移 p95 为 {near['xy_p95_m']*1000:.2f} mm，朝向 p95 为 {near['yaw_p95_deg']:.3f}°，操作区把手位置 p95 为 {operation['handle_p95_m']*1000:.2f} mm。\n\n"
    report+=('O-ANA 使用相对几何与进度真值。V-ANA 单列为“视觉学习高层＋解析低层、无教师接管”。教师与两种学生采用相同实际低层，影子教师随实际轨迹积分并提供标签。\n\n'
             '[现场交接](../results/multimodal/mm06_observability_20261203/handoff/handoff.json) · [逐案记录](../results/multimodal/mm06_observability_20261203/cases.jsonl) · [预算](../results/multimodal/mm06_observability_20261203/budget.json)\n')
    if done:report+=f"\n冻结新域 V-ANA 完整成功数 {done['new_visual_full_success']}，分母 {done['new_visual_test_denominator']}。旧保留集开启情况见 F/complete.json。\n"
    REPORT.write_text(report)
    link='[实际运行报告](reports/MM06_OBSERVABILITY_RESULTS_20261203.md)'
    add_section(REPO/'PROJECT_STATE.md','mm06-obs-execution','## MM06-OBS 现场进展\n\n'+current+' '+link)
    add_section(REPO/'DAILY_WORK_LOG.md','mm06-obs-'+str(f['trained'])+'-'+str(f['dev'])+'-'+str(f['estimator'])+'-'+str(f['formal'])+'-'+str(int(f['complete'])),
        '## '+now()[:10]+' · '+label+'\n\n'+oldtxt+' '+current+' '+link)
    files=[p for patt in ['C/*/*/r*/deploy.pt','A/estimators/*/deploy.pt'] for p in root.glob(patt)]
    launch='cd '+str(REPO)+' && bash scripts/multimodal/obs_session.sh '
    put(DEST/'manifest.json',dict(at=now(),session='dog-arm-mm06-obs-20261203',worktree=str(REPO),root=str(root),registration_sha256=digest(REG),
          states=f,launch_commands={a:launch+a for a in ['start','resume','status']} if (root/'F/commands-verified.json').exists() else None,
          native_case_arrays='Located beside each case receipt in episode/',large_assets=[dict(path=str(p),sha256=digest(p)) for p in files],
          restore='Keep complete run root, C/*/*/r*/resume.pt, immutable member lists, same-ABI snapshots, replayable draws and cursor/intent ledgers.'))
def git(*args):
    return subprocess.check_output(['git','-C',str(REPO),*args],text=True).strip()
def publish(root,label):
    with guard(root/'F/publication.lock'):
        state=stages(root);snapshot(root,label)
        os.environ['GIT_SSH_COMMAND']='ssh -i /root/.ssh/mm04_publish -o IdentitiesOnly=yes -o BatchMode=yes'
        paths=[str(p.relative_to(REPO)) for p in sorted((REPO/'scripts/multimodal').glob('obs_*')) if p.is_file()]
        paths += [str(DEST.relative_to(REPO)),str(REPORT.relative_to(REPO)),'PROJECT_STATE.md','DAILY_WORK_LOG.md']
        git('add','--sparse','--',*paths)
        staged=git('diff','--cached','--name-only').splitlines()
        if any(p not in paths and not p.startswith(str(DEST.relative_to(REPO))+'/') for p in staged):raise RuntimeError('Unexpected staged path')
        if staged:git('commit','-m','MM06-OBS: '+label)
        head=git('rev-parse','HEAD')
        git('fetch','--no-tags','origin','refs/heads/main:refs/remotes/origin/main')
        other=git('rev-parse','origin/main')
        outgoing=head
        base=git('merge-base',head,other)
        if other!=base:
            if head==base:outgoing=other
            else:
                # Integrate remote advances using an isolated index. Do not change the live source tree.
                import tempfile
                with tempfile.TemporaryDirectory(dir=root/'F') as tmp:
                    args=['git','-C',str(REPO),'-c','core.sparseCheckout=false']
                    env=os.environ.copy();env['GIT_INDEX_FILE']=str(Path(tmp)/'index')
                    subprocess.run(args+['read-tree','-i','-m',base,other,head],env=env,check=True)
                    unmerged=subprocess.check_output(args+['ls-files','-u','-z'],env=env).split(b'\0')
                    conflicts={}
                    for line in filter(None,unmerged):
                        data,name=line.split(b'\t',1);mode,blob,stage=data.decode().split()
                        conflicts.setdefault(name.decode(),{})[int(stage)]=(mode,blob)
                    for name,entries in conflicts.items():
                        if name not in ('PROJECT_STATE.md','DAILY_WORK_LOG.md') or set(entries)!={1,2,3}:
                            raise RuntimeError('Overlapping upstream change in '+name)
                        files=[]
                        for i in [1,2,3]:
                            f=Path(tmp)/str(i);f.write_bytes(subprocess.check_output(args+['cat-file','blob',entries[i][1]],env=env));files.append(str(f))
                        combined=subprocess.check_output(['git','merge-file','-p',files[1],files[0],files[2]])
                        commitblob=subprocess.check_output(args+['hash-object','-w','--stdin'],input=combined,env=env).decode().strip()
                        subprocess.run(args+['update-index','--add','--cacheinfo','100644,'+commitblob+','+name],env=env,check=True)
                    tree=subprocess.check_output(args+['write-tree'],text=True,env=env).strip()
                    outgoing=git('commit-tree',tree,'-p',other,'-p',head,'-m','Merge independent MM06-OBS publication with upstream')
        if outgoing!=other:git('push','origin',outgoing+':refs/heads/main')
        remote=git('ls-remote','origin','refs/heads/main').split()[0]
        git('fetch','--no-tags','origin','refs/heads/main:refs/remotes/origin/main')
        if remote!=outgoing or git('rev-parse','origin/main:'+str(DEST.relative_to(REPO)))!=git('rev-parse',head+':'+str(DEST.relative_to(REPO))):
            raise ValueError('GitHub readback mismatch')
        put(root/'F/published.json',dict(at=now(),commit=remote,source_commit=head,states=state,remote='refs/heads/main',remote_results_tree=git('rev-parse','origin/main:'+str(DEST.relative_to(REPO)))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--watch',action='store_true');p.add_argument('--label',default='原生采集、训练和评测进度')
    x=p.parse_args();r=result_root(x.root)
    if x.watch:
        version=Path(__file__).stat().st_mtime_ns
        while True:
            if Path(__file__).stat().st_mtime_ns!=version:
                import sys
                os.execv(sys.executable,[sys.executable,'-m','scripts.multimodal.obs_publish','--root',str(r),'--watch'])
            if stages(r)!=read(r/'F/published.json',{}).get('states'):
                try:publish(r,x.label)
                except Exception as exc:put(r/'F/publication-error.json',dict(at=now(),error=str(exc)));time.sleep(30)
            if read(r/'F/published.json',{}).get('states',{}).get('complete'):break
            time.sleep(15)
    else:publish(r,x.label)
