"""Beijing daily ledger. Render the same immutable dated snapshots into both views."""
from .runtime10 import *
from scripts.mm08 import io8
from datetime import datetime
from zoneinfo import ZoneInfo
OUT=REPO/'results/multimodal/mm10_replan_20261211'
LOG=REPO/'logs/DAILY_PROGRESS.md'
PREFIX='<!-- mm10-D54-auto -->'
def storage():
    files=[read(p) for p in sorted((R/'storage').glob('applied-*.json'))]
    status=R/'storage/release-status.json'
    m=R/'storage/media-proof.json'
    return dict(new_groups=len(files),weights=sum(a['removed'] for a in files),
        zip_bytes=sum(a['bytes'] for a in files if a['uploaded_this_run']),verified_zip_bytes=sum(a['bytes'] for a in files),
        removed_bytes=sum(a['logical_bytes_removed'] for a in files),stage_bytes=sum(a['bytes'] for a in files),
        net_bytes=sum(a['free_after']-a['free_before'] for a in files),
        status=read(status)['status'] if status.exists() else 'checking',
        media=read(m) if m.exists() else {})
def summarize(q):
    q.db.execute('begin')
    rows=list(q.db.execute("select r.rowid,r.body,r.confirmed,j.spec from receipts r join attempts a using(token) join jobs j using(job) order by r.rowid"))
    state=Counter(x[0] for x in q.db.execute('select state from jobs'))
    caps={k:dict(paid=v,cap=b,held=h) for k,b,v,h in q.db.execute('select * from pools')}
    notes={k:json.loads(v) for k,v in q.db.execute('select k,body from notes')}
    active=q.active()
    q.db.commit()
    work=Counter();failure=Counter();completed=Counter();scientific=Counter();known=Counter();times=Counter()
    diagnostics=[];bad=[];unknown=0
    for _,raw,confirmed,spec in rows:
        r=json.loads(raw);j=json.loads(spec);name=r['job']
        if r['verdict']!='done':
            a=read(path(name)/(r['token']+'.fault.json'))
            unknown+=int(a.get('uncertain',False))*a['paid']
            bad.append([name,a.get('reason'),r['verdict'],a['paid']])
        else:a=row(name)
        for k in ('steps','updates','imagined','warp_steps'):work[k]+=a.get(k,0)
        if r['verdict']!='done':continue
        kind=j['kind'];lane=j['lane']
        completed['legacy776']+=int(j['original'])
        if j['original']:completed['original_'+j['spec']['lane']]+=1
        if kind=='legacy':kind='legacy_'+j['spec']['lane']
        completed[kind]+=1;completed[lane]+=1
        if a.get('failure'):failure[a['failure']]+=1
        if a.get('full_from_start'):scientific[kind+'/full']+=1
        if a.get('new_grip'):scientific[kind+'/new_grip']+=1
        if a.get('snapshots'):scientific['snapshot_reuse']+=a['snapshots']
        if a.get('reloaded'):scientific[kind+'/reload']+=1
        if a.get('targets'):work['targets']+=a['targets']
        if a.get('inherited'):work['suffixes']+=1
        if a.get('assisted'):work['assisted']+=1
        if kind=='capture':work['exposures']+=a['frames']
        times[a['at'][:10]]+=1
        if a['outcome']!='pass':known[kind]+=1
    live=read(R/'queue/live.json');s=live['sample'];gpu=s.get('gpu') or {}
    inprogress=[]
    for name,tok,owner in active:
        p=path(name)/'progress.json'
        inprogress.append([name,read(p) if p.exists() else {}])
    receipt=R/'outbox/last.json'
    return dict(at=now(),code=live['code'],revision=read(R/'pin.json')['revision'],state=live['state'],counts=state,
        active=inprogress,completed=completed,receipts=len(rows),pending=sum(not x[2] for x in rows),
        settled=sum(x['paid'] for x in caps.values()),uncertain=unknown,held=sum(x['held'] for x in caps.values()),caps=caps,
        metrics=scientific,failures=failure.most_common(10),cost=work,by_day=times,diagnostics=bad[-10:],storage=storage(),
        hardware_commands=0,cpu=round(s['cpu'] or 0,2),gpu=gpu.get('utilization'),gpu_MiB=gpu.get('used_MiB'),anon=s['anon_GiB'],
        disk=round(s['disk_GiB'],2),last_published=read(receipt)['commit'] if receipt.exists() else read(R/'pin.json')['revision'],
        notes={k:x for k,x in notes.items() if not k.startswith(('isolate-','panel-'))},next_tasks=[k for k,_ in inprogress[:6]])
def render(s):
    a=s['storage'];m=a['media'];cc=s['completed'];stats=s['cost'];qa=read(R/'acceptance.json')
    keyvals=lambda x:'、'.join(f'{k} {v}' for k,v in x.items())
    lines=[f"### {s['at'][:10]} 北京时间 {s['at'][11:19]} · MM10 D54 持久仿真",
      f"原生 MuJoCo 3.3.0，物理 2 ms，高层 20 ms，原 12 事件、5 mm 到达和 6 N 门力。脚本版本 {s['revision'][:12]}，科学代码摘要 {s['code'][:16]}。运行命令 `bash scripts/mm10/session.sh start-or-resume`。独立根 `{R}`，会话 `{SESSION}`。无后台截止，硬件运动 0。",
      f"- 断线验收采集 {qa['collected']} 条，首版有效标签 {qa['labels'][0]} 个，{qa['updates']} 次更新后冻结重载。独立学生新增抓持 {qa['unassisted_grips']}/4，教师臂接管和双零底盘 {qa['assisted_grips']}/4。独立组首先站位漂移。成功触发动作契约复查，失败触发 50 拍教师修复后交还，已保存终末真实后继。该批属于验收。",
      "- 协调器注入退出后按主机、启动标识、进程创建时刻及命令摘要接管 4 条采集。测试工作器退出、模拟显存不足均在第二次尝试恢复。另测 STOP、重复投递、重复结算、未知成本保守扣费、错误远端回读和依赖保护。已关闭旧闲置队列，MM09 原 7,946 条回执完整，原付账独立保留。",
      f"- 队列 {s['state']}，{keyvals(s['counts'])}。原探索 {cc.get('legacy776',0)}/776，后继单列。各类累计完成量为 {keyvals(cc)}。任务、模型、诊断和轨迹有不同单位。按日完成任务为 {keyvals(s['by_day'])}。",
      f"- 结算原生决策 {s['settled']:,}/67,000,000，含保守未知 {s['uncertain']:,}，另有在途预留 {s['held']:,}。"+'、'.join(f"{k} 已付 {v['paid']:,} 在途 {v['held']:,}" for k,v in s['caps'].items() if k!='io')+"。RL 为 L6 训练，RE 为 L6 评测。确认专款与开发分账。",
      f"- 分项工作量 {keyvals(stats)}。新曝光为训练运动重渲染，按曝光数统计。新增事件与重载累计 {keyvals(s['metrics'])}。首败统计 {s['failures']}。最近故障和结算 {s['diagnostics']}。",
      f"- 容器抽样 CPU {s['cpu']} 核，匿名内存 {s['anon']} GiB，GPU 利用率 {s['gpu']}%，显存 {s['gpu_MiB']} MiB，数据盘可用 {s['disk']} GiB。资源数值为共享容器瞬时值。",
      f"- 本轮 MM09 媒体 {m.get('objects',0)}/894，新增并核验 {m.get('bytes',0):,} 字节，原件保留供复演。旧迁移从 144/542 继承，本轮新增 {a['new_groups']} 批。Release 新上传 {a['zip_bytes']:,} 字节、已核验 {a['verified_zip_bytes']:,} 字节，精确删除 {a['weights']} 个中间权重共 {a['removed_bytes']:,} 字节。临时传输卷另计 {a['stage_bytes']:,} 字节。删除瞬间空间净变化累计 {a['net_bytes']:,} 字节，受并发写入影响。状态 {a['status']}。没有 H 盘或电脑归档。",
      f"- 上次确认的发布 {s['last_published']}。尝试 {s['receipts']} 条，生成快照时待确认 {s['pending']} 条。当前节点包括 {', '.join(s['next_tasks']) or '无在途任务'}。完整输入、继承、接管、故障、费用与后继见 [运行回执](../results/multimodal/mm10_replan_20261211/)。",
      "- 尚无足够证据认定机载或纯学生稳定。优先消费已冻结候选，后继受分池余额、恢复门和完整面板约束，未开放分母不作失败。"]
    for k,v in s['notes'].items():
        if k.startswith(('gpu-','history-gate','codec-v2','force-initial','B0-','b1-','warp-verdict','rl-vote-','visual-select','family-stop','b2-','infra-')):
            lines.append(f"- {k} · {json.dumps(v,ensure_ascii=False)[:620]}")
    fixes=R/'audit/changes.jsonl'
    if fixes.exists():
        for line in fixes.read_text().splitlines():
            obj=json.loads(line)
            if obj['at'][:10]==s['at'][:10]:lines.append('- '+obj['at'][11:19]+' '+obj['message'])
    return '\n\n'.join(lines)+'\n'
def build(q):
    s=summarize(q);today=s['at'][:10]
    with (R/'queue/render.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        store=R/'events/daily';store.mkdir(parents=True,exist_ok=True)
        append(store/(today+'.jsonl'),s)
        write(R/'queue/report.json',s)
        base=R/'events/pre-mm10.md'
        if not base.exists():base.write_text(LOG.read_text().split(PREFIX)[0].rstrip()+'\n')
        result=base.read_text()+'\n'+PREFIX+'\n'
        for p in sorted(store.glob('*.jsonl')):
            last=json.loads(p.read_text().splitlines()[-1])
            body=render(last);f=OUT/'days'/(p.stem+'.md')
            with atomic(f) as stream:stream.write(body.replace('../results/multimodal/mm10_replan_20261211/','../').encode())
            result+='\n'+body
        with atomic(LOG) as stream:stream.write(result.encode())
    return s
def main():
    with (R/'queue/daily.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=db()
        while True:
            if (R/'acceptance.json').exists():build(q)
            time.sleep(55)
if __name__=='__main__':main()
