"""Publish measured MM06 milestones, native case records and original-speed video to main."""
import collections
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.multimodal.mm05_common import digest, read, write, REPO
from scripts.multimodal.mm06_account import R,F,now,get,accounting

DEST=REPO/'results/multimodal/mm06_20261203'
REPORT=REPO/'reports/MULTIMODAL_MM06_RESULTS.md'
REG='results/planning/multimodal_mm06_20261203/registration.json'
SOURCE='ssh://git@ssh.github.com:443/kaiwen123-yang/dog-and-arm.git'
SESSION='dog-arm-mm06-20261203'
START='cd '+str(REPO)+' && bash scripts/multimodal/mm06_session.sh '
DOCS=['AGENTS.md','DAILY_WORK_LOG.md','PROJECT_STATE.md','prompts/NEXT_RUN.txt',str(REPORT.relative_to(REPO))]
PATTERNS=['A/clock.json','F/prewarm/*/*.json','A/teacher-observation.json','C/start-check/*.json','F/resources/main-disk-estimate.json','A/members.json','A/fixed-histories/*.json','A/*manifest*.json','A/features/*/ready.json','A/*/*fixed*.json','A/*estimate*.json',
 'B/interface/*.json','B/interface/anchors/*.json','B/action-map-v1.json','C/reward-v2.json','C/IQL/*/complete.json',
 'H06-common/*/*.json','D/teacher/ready.json','D/teacher/*/look.json','D/main/*/*/block*/complete.json',
 'D/main/*/*/block*/progress.json','D/main/*/*/block*/fault.json','D/main/*/*/block*/quanta/*.json',
 'E/*/directions/summary.json','E/*/collection/sealed.json','E/*/pair/*/dev/cases.json','E/*.json','E/*/*.json','F/cpu-pool.json','F/handoff.json','F/performance/graph-readback.json','F/authorizations/*.json','F/budget-gate-abi.json','F/funded-blocks.json','F/paid-reservations/*.json','F/resources/*.json','F/performance/transfer-*.json','F/performance/quantum-runtime/*.json','F/incidents/*/*.json','D/main/*/*/block*/paid-hold.json','F/history-dev.json','F/origin.json','F/MM05-readback.json','F/*best*.json','F/*frozen*.json',
 'F/*same*block*.json','F/continuation.json','F/formal.json','F/heldout*.json','F/videos.json','F/first-success/*.json',
 'F/first-success/*.mp4','F/videos/*.json','F/videos/*.mp4','F/eval/*/*/*/block*/cases.json','F/resolved/*.json','F/faults/*.json',
 'F/workflow-complete.json','F/*selection*.json','F/confirmations/*.json','F/wm-confirmations/*.json']
def cmd(*args,cwd=REPO):
    return subprocess.check_output(['git','-C',str(cwd),*map(str,args)],text=True).strip()
def milestone():
    progress=[read(p) for p in R.glob('D/main/*/*/block*/progress.json')]
    return {'all_nine_first_quanta':len(list(R.glob('D/main/*/*/block1/quantum-01.json')))>=9,
            'first_paid_joint_actor':any(v['updates'].get('joint_actor',0)>0 for v in progress),
            'common_parents':len(list(R.glob('H06-common/*/best.json'))),
            'common_segments':len(list(R.glob('F/eval/common/*/*/block*/cases.json'))),
            'first_main_quantum':any(R.glob('D/main/*/*/block1/quantum-01.json')),
            'finished_main_blocks':len(list(R.glob('D/main/*/*/block*/complete.json'))),
            'initial_data':(R/'D/teacher/ready.json').exists(),'interface_frozen':(R/'B/interface/frozen.json').exists(),
            'WM_fit_seeds':len(list(R.glob('E/*/fit.json'))),'WM_admission':(R/'E/admission.json').exists(),
            'first_video':(F/'first-success/first-frame0-1080p25.mp4').exists(),
            'first_checks':(F/'first-success/checks.json').exists(),'complete':(F/'workflow-complete.json').exists(),
            'approved_replacements':sorted(p.name for p in (F/'authorizations').glob('*.json')),
            'faults':sorted(p.name for p in (F/'faults').glob('*.json'))}

def window_stats():
    groups=collections.defaultdict(list)
    p=F/'resources.jsonl'
    if p.exists():
        for line in p.open():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            group=','.join(sorted(set(v.split('-')[0] for v in r['jobs']))) or 'other'
            groups[group].append(r)
    out={}
    for k,v in groups.items():
        g=sorted(r['gpu']['busy_pct'] for r in v)
        rate=[r['student_decisions_per_s'] for r in v if 'student_decisions_per_s' in r]
        cpu=[r['busy_cpu_cores'] for r in v if 'busy_cpu_cores' in r]
        out[k]=dict(samples=len(v),first=v[0]['at'],last=v[-1]['at'],gpu_p50_pct=g[len(g)//2],gpu_p95_pct=g[int((len(g)-1)*.95)],
                    peak_gpu_MiB=max(r['gpu']['used_MiB'] for r in v),mean_busy_cores=sum(cpu)/len(cpu) if cpu else None,
                    mean_committed_decisions_per_s=sum(rate)/len(rate) if rate else None)
    write(DEST/'resource-windows.json',out)
    from datetime import datetime
    import re
    waves=collections.defaultdict(dict)
    for file in (F/'jobs').glob('train-*/done.json'):
        m=re.fullmatch(r'train-(M06-[A-Z-]+)-(170[1-3])-b([1-4])-q([0-9]{2})',file.parent.name)
        if not m:continue
        method,seed,block,q=m.groups()
        stamp=read(file)['at']
        waves[(seed,block,q)][method]=datetime.fromisoformat(stamp)
    barrier=[]
    for k,v in sorted(waves.items()):
        if len(v)<2:continue
        end=max(v.values())
        barrier.append(dict(seed=int(k[0]),block=int(k[1]),quantum=int(k[2]),
                    completed_at={m:t.isoformat() for m,t in v.items()},
                    wait_after_chain_finish_s={m:(end-t).total_seconds() for m,t in v.items()}))
    write(DEST/'cohort-barriers.json',dict(cohorts=barrier,definition='Wall time between a chain receipt and the last observed receipt of that matched quantum. Includes scheduler and fault delays; waiting slots can serve legal auxiliaries.'))

def cases():
    patterns=['D/teacher/*/result.json','D/main/*/*/block*/episodes/*/result.json','F/eval/**/result.json','F/first-success/**/result.json',
              'F/confirm-runs/**/result.json','E/*/pair/*/dev/*/result.json','E/*/pair/*/confirm*/**/result.json','E/*/screen/**/result.json','E/*/confirm*/**/result.json']
    index=[]
    p=DEST/'all_case_results.jsonl'
    with p.open('w') as stream:
        for pat in patterns:
            for path in sorted(R.glob(pat)):
                r=read(path)
                if 'success' not in r or 'ordered_event_count' not in r:continue
                keys=('scene','side','goal','method','seed','role','origin','id','checkpoint','sha','success','ordered_event_count','next_phase',
                      'peak_continuous_settle_s','constraint_valid_grip_open_deg','paid_substeps','paid_decisions','truncated','terminated','teacher_steps')
                entry={k:r[k] for k in keys if k in r}
                entry['source']=str(path.relative_to(R))
                entry['first_failure']=(r.get('first_failure') or {}).get('reason')
                stream.write(json.dumps(entry,ensure_ascii=False,separators=(',',':'))+'\n')
    if p.stat().st_size>44_000_000:
        with p.open('rb') as src, gzip.open(str(p)+'.gz','wb') as dst:shutil.copyfileobj(src,dst)
        p.write_text(json.dumps({'complete_compressed_jsonl':p.name+'.gz'})+'\n')

def copy_receipts():
    for target in (DEST/'receipts/F/faults').glob('*.json'):
        if not (F/'faults'/target.name).exists():target.unlink()
    for pattern in PATTERNS:
        for src in R.glob(pattern):
            if not src.is_file():continue
            target=DEST/'receipts'/src.relative_to(R)
            target.parent.mkdir(parents=True,exist_ok=True)
            if src.suffix=='.mp4':
                side=src.with_suffix('.json')
                if not side.exists():continue
                if src.stat().st_size>=100_000_000:raise RuntimeError(f'Video exceeds normal Git blob allowance: {src}')
            shutil.copy2(src,target)
    window_stats()
    cases()

def asset_index():
    target=F/'large-asset-index.jsonl.gz'
    tmp=target.with_suffix('.part')
    if target.exists():return target
    with gzip.open(tmp,'wt',encoding='utf8') as out:
        for base,dirs,files in os.walk(R):
            for name in sorted(files):
                p=Path(base)/name
                if p.suffix not in ('.pt','.pkl','.npz','.npy','.zst','.mp4','.gz','.bin'):continue
                if p==target or p==tmp:continue
                out.write(json.dumps({'file':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':digest(p)},separators=(',',':'))+'\n')
    tmp.replace(target)
    return target
def update_section(path,mark,body):
    old=path.read_text()
    a='<!-- '+mark+' -->';b='<!-- /'+mark+' -->'
    entry=a+'\n'+body.strip()+'\n'+b+'\n'
    if a in old:
        before,rest=old.split(a,1);_,after=rest.split(b,1)
        new=before+entry.rstrip('\n')+after
    else:
        heading,_,rest=old.partition('\n')
        new=heading+'\n\n'+entry+'\n'+rest
    path.write_text(new)

def artifacts(m,label):
    DEST.mkdir(exist_ok=True,parents=True)
    a=accounting();write(DEST/'budget.json',a)
    copy_receipts()
    if m['complete']:
        asset=asset_index()
    else:asset=None
    manifest=dict(ssh='d54',code=str(REPO),output=str(R),tmux=SESSION,start=START+'start',resume=START+'resume',
          status=START+'status',attach='tmux attach -t '+SESSION,registration=REG,registration_sha256=digest(REPO/REG),
          at=now(),source=read(F/'origin.json'),milestones=m,wall_clock_stop=False,physics='MuJoCo 3.3.0, 2/20/100 ms, 23 channels, 12 ordered events',
          paths={'BC':'H06-common/{seed}', 'chains':'D/main/{method}/{seed}/block{block}','replay':'rollouts/{chunk}/rows.npz',
                 'training_resume':'full.pt + all immutable rollouts/native snapshots, source locks, common feature cache and BC schedule',
                 'teacher':'D/teacher','WM':'E/{seed}','IQL':'C/IQL/{seed}','queue':'F/queue.json','resource_series':'F/resources.jsonl',
                 'asset_index':str(asset) if asset else None,'asset_index_sha256':digest(asset) if asset else None})
    write(DEST/'manifest.json',manifest)
    B=get(R/'B/interface/frozen.json',{})
    E={str(seed):dict(fit=get(R/f'E/{seed}/fit.json'),coverage=get(R/f'E/{seed}/collection/sealed.json'),
                      screen=get(R/f'E/{seed}/screen.json')) for seed in [1701,1702,1703]}
    roles=collections.Counter();counts=collections.Counter()
    for suite in (F/'eval').glob('*/*/*/block*/cases.json'):
        record=read(suite);role=suite.relative_to(F/'eval').parts[0]
        roles[role]+=record['physics_substeps'];counts[role]+=record['denominator']
    unknown={k:read(k) for k in R.glob('D/main/*/*/block*/fault.json')}
    write(DEST/'ledger.json',dict(at=a['at'],main=a['main_chains'],committed_main_decisions=a['main_retained_decisions'],
          common_BC=a['common_BC'],engineering_teacher=dict(attempts=a['teacher_attempts'],complete=a['teacher_finished'],
               actual_confirmed_substeps=a['teacher_actual_substeps_lower_bound']),
          local_anchors=dict(total=B.get('anchor_count'),complete=B.get('complete_anchors'),retained_substeps=B.get('paid_substeps'),
               interrupted_substeps_upper_bound=B.get('unknown_max_substeps')),
          restoration=dict(comparisons=len(B.get('restore_checks',[])),substeps=sum(c.get('paid_substeps',0) for c in B.get('restore_checks',[]))),
          closed_eval_suite_cases=counts,closed_eval_suite_substeps=roles,
          E=E,IQL={str(s):get(R/f'C/IQL/{s}/complete.json') for s in (1701,1702,1703)},
          paid_unretained_reservations={f.stem:read(f) for f in (F/'paid-reservations').glob('*.json')},
          approved_replacements={f.stem:read(f) for f in (F/'authorizations').glob('*.json')},
          unknown_main_transactions={str(k):v for k,v in unknown.items()},heldout_denominator=a['heldout']))
    p=read(R/'F/origin.json')
    b=get(R/'B/interface/frozen.json',{})
    formal=get(F/'formal.json')
    main=a['main_retained_decisions']
    summary=(f"截至北京时间 {a['at']}，教师原生采集完成 {a['teacher_finished']}/{a['teacher_attempts']} 回合，"
             f"教师完整成功 {a['teacher_success']} 回合，已记录 {a['teacher_actual_substeps_lower_bound']:,} 个教师物理子步。"
             f"共同 H06 已选出 {m['common_parents']}/3 个种子父包。三主方法及条件增强已保留 {main:,} 个学生决策。")
    results=[]
    bc=', '.join(str(v['updates']) if v['updates'] is not None else 'NA' for v in a['common_BC'].values())
    summary+=f" 种子 1701、1702、1703 的共同 BC 最新进度分别为 {bc} 次，每次 256 个有效决策。"
    if formal:
        results.append(f"正式公开成绩 {formal['public_success']}/{formal['public_denominator']}；保留集分母 {formal.get('heldout_denominator') or 'NA'}。")
        by=collections.defaultdict(lambda:[0]*6)
        for item in formal['packages']:
            d=item['public'];ev=d['event_reach_counts'];v=by[item['method']]
            for i,x in enumerate([d['denominator'],ev[0],ev[1],ev[3],ev[4],d['success']]):v[i]+=x
        results+=['','| 方法 | 公开案 | 到站 | 停稳 | 夹持 | 开门 | 全流程 |','|---|---:|---:|---:|---:|---:|---:|']
        results+=['| '+k+' | '+' | '.join(map(str,v))+' |' for k,v in by.items()]
    else:results.append('正式原生评测尚无完整分母，学生完整成功率与保留集均记 NA。')
    report='# MM06 真实执行记录\n\n'+summary+'\n\n'+'\n'.join(results)+'\n\n'
    report+='\n教师原速录像与每案物理记录位于 receipts/F/videos 与 all_case_results.jsonl。48 案采集包含 3 个训练场景、4 个任务、4 种观察动作变体。\n\n'
    graph=get(F/'performance/graph-readback.json',{})
    if graph.get('approved'):
        speed=[x['speedup'] for x in graph['rows']]
        report+=f"三个种子在 5、6 个环境下的固定 FP32 推理图均通过逐位核对。保存观测上的推理组件加速 {min(speed):.2f}–{max(speed):.2f} 倍。原生物理、渲染、进程通信和检查点各自计时。\n\n"
    if b:
        report+=f"48 个局部锚点有 {b.get('complete_anchors')} 个完整对照。第一次快照恢复异常涉及其余锚点，计费的不确定上限为 {b.get('unknown_max_substeps',0):,} 个物理子步。\n\n"
        report+=f"最终执行接口选择与锚点计费见 receipts/B/interface/frozen.json。已保留的局部响应支付 {b.get('paid_substeps','NA')} 子步。\n\n"
    losses=[read(x) for x in sorted((F/'paid-reservations').glob('*.json'))]
    if losses:
        n=sum(x['reserved_decisions'] for x in losses)
        paid_lo=sum(x['student_decisions_lower_bound'] for x in losses)
        approvals=[x['seed'] for x in losses if get(F/f"authorizations/{x['seed']}-CUR-replacement.json",{}).get('approved') is True]
        report+=f"CUR 首个事务的短终止记录曾中断，{len(losses)} 个种子合计已付未留存 {paid_lo}–{n} 个学生决策，优化更新 0。原日志和事务已保全。每链以完整预算先预扣其不确定上限，已确认可补采的种子为 {approvals or '无'}。\n\n"
    if a['outstanding_faults']:report+='待恢复的作业为 '+', '.join(a['outstanding_faults'])+'。\n\n'
    first=[get(F/f'eval/common/H06-common/{seed}/block1/cases.json') for seed in [1701,1702,1703]]
    if all(first):
        report+=f"共同 BC 第一段原生开发合计 {sum(x['event_reach_counts'][0] for x in first)}/12 到站，{sum(x['settled'] for x in first)}/12 停稳，{sum(x['success'] for x in first)}/12 完整成功。\n\n"
    teacher=get(R/'A/teacher-observation.json',{})
    same=[get(R/f'A/fixed-histories/{n}.json') for n in (1701,1702,1703)]
    if all(same):
        old='、'.join(format(x['strata']['all']['MM05_MEM_normalized_MAE'],'.3f') for x in same)
        new='、'.join(format(x['strata']['all']['H06_normalized_MAE'],'.3f') for x in same)
        report+=f"同一批四条公开开发历史共 {same[0]['strata']['all']['rows']:,} 个状态。按种子顺序，旧 MM05-MEM 的归一化几何 MAE 为 {old}，H06 为 {new}。三个种子的误差均上升。\n\n"
    if teacher:report+='腕部有效曝光与各阶段监督行数见 receipts/A/teacher-observation.json。\n\n'
    report+=('三方法共享各自种子的 H06 父包。前两块登记总额 9,437,184 个学生决策。延续和接触模型增强服从同块进展及配对验证。\n\n'
          '[逐案成绩](../results/multimodal/mm06_20261203/all_case_results.jsonl) · [预算](../results/multimodal/mm06_20261203/budget.json) · '
          '[恢复位置与命令](../results/multimodal/mm06_20261203/manifest.json) · [历史回执](../results/multimodal/mm06_20261203/mm05-readback/inventory.json)\n')
    REPORT.write_text(report)
    short='## MM06 原生实训\n\n'+summary+'\n\n'+results[0]+' [运行报告](reports/MULTIMODAL_MM06_RESULTS.md) · [恢复清单](results/multimodal/mm06_20261203/manifest.json)'
    update_section(REPO/'PROJECT_STATE.md','mm06-execution-live',short)
    update_section(REPO/'AGENTS.md','mm06-actual-entry','## MM06 实际执行入口\n\nMM06 已在 d54 启动。当期训练、预算预留与物理评测状态按 [运行报告](reports/MULTIMODAL_MM06_RESULTS.md) 和 [恢复清单](results/multimodal/mm06_20261203/manifest.json) 读取。下方原启动登记保留其登记时点。')
    log=REPO/'DAILY_WORK_LOG.md'
    entry=f"## {now()[:10]} · MM06 {label}\n\n"+summary+'\n\n'+results[0]+' 本节点在 d54 的 dog-arm-mm06-20261203 中执行，数据、权重与原始轨迹位置见 [实际运行清单](results/multimodal/mm06_20261203/manifest.json)。'
    update_section(log,'mm06-node-'+hashlib.sha256(str(m).encode()).hexdigest()[:12],entry)
    nxt=REPO/'prompts/NEXT_RUN.txt'
    old=nxt.read_text()
    marker='MM06 运行入口（d54）'
    if not old.startswith(marker):nxt.write_text(marker+'\n'+START+'status\n'+START+'resume\n先核对 F/queue.json、预算和故障回执。\n\n'+old)
def merge_concurrent_docs(args,env,temp):
    import re
    entries=collections.defaultdict(dict)
    staged=subprocess.check_output(args+['ls-files','-u','-z'],env=env).split(b'\0')
    for entry in filter(None,staged):
        meta,path=entry.split(b'\t',1)
        mode,blob,stage=meta.decode().split()
        entries[path.decode()][int(stage)]=(mode,blob)
    sections=re.compile(r'<!-- (mm06-(?:execution-live|actual-entry|node-[0-9a-f]+)) -->.*?<!-- /\1 -->',re.S)
    def names(text):return {m[1]:m[0] for m in sections.finditer(text)}
    for path,stages in entries.items():
        if path not in DOCS or set(stages)!={1,2,3} or {m for m,_ in stages.values()}!={'100644'}:
            raise RuntimeError('Concurrent edits need manual reconciliation in '+path)
        contents=[subprocess.check_output(args+['cat-file','blob',stages[i][1]],env=env) for i in (1,2,3)]
        files=[]
        for i,content in enumerate(contents):
            file=Path(temp)/str(i);file.write_bytes(content);files.append(str(file))
        merged=subprocess.run(['git','merge-file','-p',files[1],files[0],files[2]],capture_output=True)
        if merged.returncode==0:output=merged.stdout
        else:
            base,upstream,local=[c.decode('utf8') for c in contents]
            baseline=[line for line in sections.sub('',base).splitlines() if line.strip()]
            same=[line for line in sections.sub('',local).splitlines() if line.strip()]
            if baseline!=same:
                raise RuntimeError('Overlapping main edits in '+path)
            old,other=names(base),names(upstream)
            for key,block in reversed(list(names(local).items())):
                if block==old.get(key):continue
                if key in other:
                    if other[key] not in (old.get(key),block):raise RuntimeError('Concurrent edit of '+key)
                    upstream=upstream.replace(other[key],block,1)
                else:
                    first,_,rest=upstream.partition('\n');upstream=first+'\n\n'+block+'\n'+rest
            output=upstream.encode()
        sha=subprocess.check_output(args+['hash-object','-w','--stdin'],input=output,env=env).decode().strip()
        subprocess.run(args+['update-index','--add','--cacheinfo','100644,'+sha+','+path],env=env,check=True)

def remote_readback(local):
    # Preserve concurrent histories. Build a normal two-parent merge only when
    # every tree entry merges trivially; never check out another project's files.
    import tempfile
    cmd('fetch','--no-tags',SOURCE,'refs/heads/main:refs/remotes/origin/main')
    remote=cmd('rev-parse','origin/main')
    common=cmd('merge-base',local,remote)
    outgoing=local
    if common==local:
        outgoing=remote
    elif common!=remote:
        with tempfile.TemporaryDirectory(dir=F) as temp:
            env=os.environ.copy()
            env['GIT_INDEX_FILE']=str(Path(temp)/'merge-index')
            args=['git','-C',str(REPO),'-c','core.sparseCheckout=false']
            subprocess.run(args+['read-tree','-i','-m',common,remote,local],env=env,check=True)
            merge_concurrent_docs(args,env,temp)
            tree=subprocess.check_output(args+['write-tree'],env=env,text=True).strip()
            outgoing=cmd('commit-tree',tree,'-p',remote,'-p',local,'-m','Merge MM06 milestone with concurrent main')
    if outgoing!=remote:cmd('push',SOURCE,outgoing+':refs/heads/main')
    seen=cmd('ls-remote',SOURCE,'refs/heads/main').split()[0]
    cmd('fetch','--no-tags',SOURCE,'refs/heads/main:refs/remotes/origin/main')
    if cmd('merge-base',outgoing,seen)!=outgoing:raise RuntimeError('Remote readback lineage differs')
    if cmd('rev-parse',seen+':'+str(DEST.relative_to(REPO)))!=cmd('rev-parse',local+':'+str(DEST.relative_to(REPO))):
        raise RuntimeError('Published MM06 results tree differs from locally recorded tree')
    return seen

def publish(label):
    with (F/'publication.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        os.environ.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='url.ssh://git@ssh.github.com:443/.insteadOf',GIT_CONFIG_VALUE_0='https://github.com/')
        os.environ['GIT_SSH_COMMAND']='ssh -i /root/.ssh/mm04_publish -o IdentitiesOnly=yes -o BatchMode=yes'
        m=milestone()
        artifacts(m,label)
        code=[str(p.relative_to(REPO)) for p in sorted((REPO/'scripts/multimodal').glob('mm06*')) if p.is_file()]
        code.append('scripts/multimodal/mm05_native.py')
        cmd('add','--sparse','--',*DOCS,*code,str(DEST.relative_to(REPO)))
        staged=cmd('diff','--cached','--name-only').splitlines()
        if any(p not in DOCS+code and not p.startswith(str(DEST.relative_to(REPO))+'/') for p in staged):
            raise ValueError('Unexpected staged path')
        if staged:cmd('commit','-m','MM06: '+label)
        sha=cmd('rev-parse','HEAD')
        remote=remote_readback(sha)
        tree=cmd('rev-parse','origin/main:'+str((DEST/'manifest.json').relative_to(REPO)))
        if tree!=cmd('hash-object',DEST/'manifest.json'):raise RuntimeError('Manifest readback differs')
        receipt=dict(at=now(),commit=remote,remote='refs/heads/main',manifest_blob=tree,milestone=m,label=label)
        write(F/'published.json',receipt)
        if m['complete']:write(F/'published-final.json',receipt)
        if (F/'publish-failure.json').exists():os.replace(F/'publish-failure.json',F/'publish-last-recovered.json')
        print(json.dumps(receipt,ensure_ascii=False),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='watch':
        version=Path(__file__).stat().st_mtime_ns
        while not (F/'published-final.json').is_file():
            if (F/'release-enabled.json').exists() and get(F/'published.json',{}).get('milestone')!=milestone():
                try:publish('原生数据、学习与评测进展')
                except Exception as exc:
                    write(F/'publish-failure.json',{'at':now(),'error':str(exc)})
                    print(repr(exc),flush=True)
                    time.sleep(45)
            if Path(__file__).stat().st_mtime_ns!=version:
                os.execv(sys.executable,[sys.executable,'-m','scripts.multimodal.mm06_publish','watch'])
            time.sleep(15)
    else:publish(' '.join(sys.argv[1:]))
