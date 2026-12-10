"""Durable ordered batches. Never advance a cursor from the current live status."""
from scripts.mm09.common import *
from scripts.mm08.runtime import mutex
from collections import Counter
import fcntl,shutil,traceback,io
B=P['background']['new_branch'];BOX=R/'outbox';LOG=REPO/'logs/MM09_DAILY.md'
def remote(branch):
    x=git('ls-remote','--heads','origin','refs/heads/'+branch)
    return x.split()[0] if x else ''
def merge_safe(base,left,right,env=None):
    # A temporary index. An actual file conflict leaves both objects and the pending batch intact.
    e={**os.environ,**(env or {}),'GIT_INDEX_FILE':str(BOX/'integration.index')}
    def cmd(*a):return subprocess.check_output(['git',*a],env=e,text=True).strip()
    cmd('read-tree','-i','-m',base,left,right)
    if cmd('ls-files','-u'):raise ValueError('competing changes to the same paths; keep both tips')
    return cmd('write-tree')
def send(commit,branch):
    tip=remote(branch);candidate=commit
    if tip and tip!=commit:
        git('fetch','--no-tags','origin','refs/heads/'+branch)
        base=git('merge-base',tip,commit)
        if base==commit:return tip
        if base!=tip:
            tree=merge_safe(base,tip,commit)
            candidate=git('commit-tree',tree,'-p',tip,'-p',commit,'-m','MM09 保留远端并发更新和科学回执')
    if tip!=candidate:git('push','origin',candidate+':refs/heads/'+branch)
    head=remote(branch)
    if head!=candidate:raise RuntimeError('remote advanced; re-fetch and reconcile')
    return head
def pack(q,rows,live):
    first=rows[0][0];last=rows[-1][0];tag=f'{first:07}-{last:07}';box=BOX/tag
    box.mkdir(parents=True,exist_ok=True)
    pending=box/'pending.json'
    if pending.exists():return pending
    records=[];tokens=[];files=[];clips=[];models=[];bad=[]
    def stage(p):files.append(str(p.relative_to(REPO)))
    dest=OUT/'batches'/tag;dest.mkdir(parents=True,exist_ok=True)
    for seq,token,digest,body in rows:
        rec=json.loads(body);name=rec['job'];tokens.append([token,digest])
        if rec['verdict']=='done':
            path=dst(name)/'result.json'
            assert sha(path)==rec['evidence_sha'];r=read(path)
            if r['kind']=='video':
                clips.append(name)
                if len(clips)<=4 and (dst(name)/'movie.mp4').stat().st_size<20*2**20:
                    for fname in ('movie.mp4','loads.npz'):
                        p=dest/(name+'-'+fname);shutil.copyfile(locked(name,fname),p);stage(p)
            if r['kind'] in ('fit','visionfit','ppo','residual'):models.append(name)
        else:
            r=read(dst(name)/(token+'.fault.json'));bad.append([name,r['error']])
        records.append(dict(seq=seq,receipt=rec,digest=digest,result=r))
    p=dest/'receipts.jsonl'
    with atomic(p) as f:
        for x in records:f.write((json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode())
    stage(p)
    for name in ['acceptance.json','preflight.json','disconnected.json','nodes.json','lock.json','replay.json']:
        if (R/name).exists():
            t=OUT/name;shutil.copyfile(R/name,t);stage(t)
    for section in ('decisions','scores','release','seals'):
        for part in (R/section).glob('*'):
            if part.is_file() and not part.name.startswith('.'):
                t=OUT/section/part.name
                if not t.exists():t.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(part,t);stage(t)
    write(OUT/'status.json',live);stage(OUT/'status.json')
    data=[x['result'] for x in records if x['receipt']['verdict']=='done']
    native=[x for x in data if x['kind']=='native'];at=now();day=at[:10]
    docs=LOG.read_text()
    if '## '+day not in docs:docs+='\n## '+day+'\n'
    if '<!-- MM09 '+tag+' -->' not in docs:
        by_role=Counter((x['mode'],x['task']) for x in native)
        failed=Counter(x['failure'] for x in native if x.get('failure'))
        by_lane=Counter(r['lane'] for r in data);sample=live['sample'];gpu=sample.get('gpu') or {}
        units='，'.join(f"{k} {v['paid']}（预留 {v['held']}）" for k,v in live['caps'].items() if v['paid'] or v['held'])
        last_ack=read(BOX/'last.json')['commit'] if (BOX/'last.json').exists() else git('rev-parse','HEAD')
        docs+=f"\n<!-- MM09 {tag} -->\n### {at[11:19]} · 回执 {tag}\n\n"
        docs+=f"- {HOST}，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 {live['code'][:12]}，登记 {REG[:12]}，前序提交 {last_ack}。各线新结算 {dict(by_lane)}。[逐案、输入和产物 SHA](../{p.relative_to(REPO)})。\n"
        docs+=f"- 物理回合与后缀共 {len(native)} 次，分组 "+'、'.join(f"{k[0]}/{k[1]} {n}" for k,n in sorted(by_role.items()))+f"。首败 {dict(failed)}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。\n"
        docs+=f"- 累计实付 {units}。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 {sample['cpu']} 核，GPU {gpu.get('utilization')}%，显存 {gpu.get('used_MiB')} MiB，剩余盘 {sample['disk_GiB']:.1f} GiB。\n"
        docs+=f"- 新权重 {models}，影片 {clips}。大文件留 D54 的 jobs/对应节点目录。失败与重试 {bad}。队列 {live['state']}，未解决 {list(live['unresolved'])[:12]}。\n"
        if first==1:
            acc=read(R/'acceptance.json')
            docs+=f"- 控制端退出后在服务器独立完成 8 条教师回归，512 次更新后冻结、重载并评测 8 条后缀，新增抓持 {acc['grips']}/8，自动完成 {acc['triggered']}。这是断线验收，未计入开发或确认。\n"
        for r in data:
            if r['kind'] in ('fit','visionfit','ppo','pair','diagnose','calibrate','residual'):
                docs+=f"- {r['name']}，{r['begin'][11:19]} 至 {r['at'][11:19]}。实付 {r['paid']}，"+'，'.join(f"{k}={r[k]}" for k in ('actor_sha','cohort','updates','sampled','passed','failure','wins','denominator','eligible','next','reloaded','withheld') if k in r)+'。\n'
        with atomic(LOG) as f:f.write(docs.encode())
    stage(LOG)
    files=sorted(set(files));git('add','-f','--',*files)
    if git('diff','--cached','--name-only','--',*files):git('commit','-qm','MM09 D54 分阶段回执 '+tag,'--',*files)
    write(pending,dict(created=at,range=tag,tip=git('rev-parse','HEAD'),tokens=tokens,files={name:sha(REPO/name) for name in files},
                       payload=str(p.relative_to(REPO)),status=key(live)))
    return pending
def remote_file(head,name):
    return subprocess.check_output(['git','show',head+':'+name],cwd=REPO)
def flush(q,pending):
    item=read(pending);tip=send(item['tip'],B)
    for name,h in item['files'].items():
        blob=remote_file(tip,name)
        if hashlib.sha256(blob).hexdigest()!=h:raise ValueError('SHA mismatch '+name)
    content=remote_file(tip,item['payload']).splitlines()
    assert len(content)==len(item['tokens'])
    for (token,digest),line in zip(item['tokens'],content):
        receipt=json.loads(line)['receipt']
        q.confirm(token,digest,json.dumps(receipt,sort_keys=True,separators=(',',':')).encode())
    ack=dict(at=now(),commit=tip,batch=item['range'],manifest=sha(pending),branch=B)
    write(pending.parent/'ack.json',ack);write(BOX/'last.json',ack);append(BOX/'history.jsonl',ack)
    print('ack',ack,flush=True)
def finished_legacy():
    status=read(OLD/'queue/published.json')
    if not status.get('finished_shipping') or (OLD/'queue/push-pending.json').exists():return False
    with (OLD/'follow.lock').open() as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    return len(list((OLD/'storage/release-v1/done').glob('*.json')))==len(read(OLD/'storage/release-v1/groups.json'))
def integrate():
    if not finished_legacy() or not (BOX/'last.json').exists():return
    from scripts.mm09.admission import restore_idle
    restore_idle()
    latest=read(BOX/'last.json')['commit']
    if (BOX/'integrated.json').exists() and read(BOX/'integrated.json')['run_tip']==latest:return
    git('fetch','origin','refs/heads/main:refs/remotes/origin/main')
    main=git('rev-parse','origin/main')
    branch=latest
    tree=merge_safe(git('merge-base',main,branch),main,branch)
    env=dict(os.environ,GIT_INDEX_FILE=str(BOX/'integration.index'))
    for fname in ('AGENTS.md','PROJECT_STATE.md','prompts/NEXT_RUN.txt','logs/DAILY_PROGRESS.md','DAILY_WORK_LOG.md'):
        source=remote_file(tree,fname).decode()
        if '<!-- MM09-active -->' in source:continue
        msg='<!-- MM09-active -->\n## MM09 · D54 仿真进度\n\n参见 logs/MM09_DAILY.md、results/multimodal/mm09_20261210/status.json 和 prompts/MM09_START.txt。先核查服务器账本与同名 tmux，按 bash scripts/mm09/session.sh start-or-resume 接续。禁止重复启动、硬件运动或本地回档。以下含历史节点。\n\n'
        contents=(source+'\n'+msg if 'LOG' in fname or 'PROGRESS' in fname else msg+source)
        h=subprocess.check_output(['git','hash-object','-w','--stdin'],input=contents.encode()).decode().strip()
        subprocess.run(['git','update-index','--add','--cacheinfo','100644',h,fname],env=env,check=True)
    tree=subprocess.check_output(['git','write-tree'],env=env,text=True).strip()
    commit=git('commit-tree',tree,'-p',main,'-p',branch,'-m','MM09 同步运行分支并保留 MM08 完整迁移记录')
    git('push','origin',commit+':refs/heads/main')
    assert remote('main')==commit
    emit(BOX/'integrated.json',run_tip=latest,main=commit)
def loop():
    q=db()
    while True:
        try:
            pending=next((p for p in sorted(BOX.glob('*/pending.json')) if not (p.parent/'ack.json').exists()),None)
            if pending:flush(q,pending);continue
            records=q.db.execute('select rowid,token,digest,body from receipts where confirmed=0 order by rowid limit 256').fetchall()
            live=read(R/'queue/live.json')
            if records and live.get('accepted') and (not (BOX/'last.json').exists() or len(records)>=96 or not live['active']
                or any(json.loads(b)['verdict']!='done' or json.loads(b)['job'].startswith(('pilot-','special-','visionfit-','pair-compare','confirm-')) and 'test-' not in json.loads(b)['job'] for _,_,_,b in records)
                or (BOX/'last.json').exists() and read(BOX/'last.json')['at'][:10]!=now()[:10]):
                flush(q,pack(q,records,live))
            integrate()
        except Exception:
            traceback.print_exc();append(BOX/'failures.jsonl',dict(at=now(),type=sys.exc_info()[0].__name__))
        time.sleep(25)
if __name__=='__main__':
    with mutex(BOX/'publisher.lock',False):loop()
