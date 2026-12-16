"""Summarize the observed anchor and independent stage receipts and validate final counts."""
from pathlib import Path as P
from preflight import read,sha,key,verified
import os, sys, json, datetime, collections
from statistics import median
out=P("delivery")
def row(name,folder=P('.')):
    r=read(folder/'receipts'/(name+'.json'))
    assert r['id']==name and r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
    return r
def write(path,blob):
    p=P(path);q=p.with_suffix('.pending')
    q.write_bytes(blob);os.replace(q,p)
def flags(r):
    return [int(r['pass_strict']),int(r['pass_strict'] and r['open_steps']>0 and r['both_steps']==r['open_steps'])]
def report():
    old=P('../iros-high-20261215')
    d=read('design.json')
    pick={r['env']['slot']:key(r) for batch in read(old/'delivery/balance_plan.json').values()
                              for r in batch if r['balance']==.4 and r['task']=='pull60'}
    assert len(pick)==43
    win=read('delivery/transfer-registry.json')['source_winner']
    records=[]
    for i,k in sorted(pick.items()):
        ref=row(k,old)
        suffix=k.split('-',1)[1]
        cases=[k,'handcombined-'+suffix,'mid%02d-'%win+suffix]
        group=[ref]
        for u in cases[1:]:
            v=row(u) if (P('receipts')/(u+'.json')).is_file() else None
            if v:
                assert all(v[j]==ref[j] for j in ['prefix','opening','initial','task','profile'])
                assert v['case']['env']==ref['case']['env']
            group.append(v)
        records.append(group)
    text=['# 抓持干预、旧样本回归与新扰动结果','',
        '本页由已落盘的回执生成。缺项不记作失败，完成较快的轨迹可能偏短。原始主判与要求开启每个子步双指连续承载的结果分列。旧 43 条仅前拉。','',
        '## 已见起点的手端干预','',
        '| 版本 | 已到 / 43 | 整程 | 整程且连续 | 整程失败 | 成功但有缺载 |',
        '|---|---:|---:|---:|---|---|']
    data={}
    for j,label in enumerate(['原 0.40','抓深、重叠减载与末段辅助','加入中段助力 mid%02d'%win]):
        rr=[a[j] for a in records if a[j]]
        losses=[r['env'] for r in rr if not flags(r)[0]]
        dropped=[r['env'] for r in rr if flags(r)==[1,0]]
        full=sum(flags(r)[0] for r in rr);strict=sum(flags(r)[1] for r in rr)
        data[label]=dict(n=len(rr),full=full,continuous=strict,fail=losses,dropped=dropped)
        text.append(f"| {label} | {len(rr)} | {full} | {strict} | {losses or '无'} | {dropped or '无'} |")
    if (out/'hand.done.json').is_file():assert list(data.values())[1]['n']==43
    if (out/'mid.done.json').is_file():assert list(data.values())[2]['n']==43
    text+=['','403 用于选择中段参数，93、411、510 也参与过方法设计，旧组不能替代未知样本。逐项核对初态、抓稳前缀与物理环境。没有更改原判。','',
           '## 新扰动 48 个起点，每个起点 4 个方法','']
    if (out/'transfer.done.json').is_file():
        tt=read(out/'transfer.done.json')
        assert tt['winner']==win and tt['n']==192
        text+=['| 范围 | 方法 | 整程 | 整程且连续 |','|---|---|---:|---:|']
        for label,tag in [('相邻分布','local'),('更宽范围','broader'),('合计','all')]:
            y=tt['panels'][tag]
            for method,name in [('refStill','旧手端驻车'),('refMoving','旧手端联动'),('newStill','新手端驻车'),('newMoving','新手端联动')]:
                t=y['scores'][method]
                text.append(f"| {label} | {name} | {t['full']}/{y['roots']} | {t['strict']}/{y['roots']} |")
        text+=['','[每组净救回、退化和配对检验](delivery/transfer.done.json)。同一手端内比较移动和驻车，固定机身方案后比较手端。两分布均为同门型参数扰动，不能据此推断未知门几何和硬件表现。']
    else:text+=['待齐。先冻结手端参数，分别比较驻车与移动，未启动或未齐的条件不提前作结论。']
    text+=['','## 外载开发','']
    if (out/'load_report.json').exists():
        a=read(out/'load_report.json')
        text+=["已复核 %s/480 条，%s/24 个母起点已齐。见[外载分析](delivery/load_report.md)。"%(a['n'],a['completed_roots'])]
    else:text+=['未结算。']
    text+=['','## 持续外载下的额外手端诊断','']
    if (out/'react.done.json').is_file():
        results=read(out/'react.done.json')
        text+=['| 固定机身路径上的手端控制 | 整程 / 32 | 连续 / 32 | 持续受阻 / 8 |','|---|---:|---:|---:|']
        for k,name in [('previous','原固定路径'),('static','mid04'),('depth','mid04 加早期抓深'),('coupled','mid04 加早期抓深与估力')]:
            a=results['summary'][k]
            text.append(f"| {name} | {a['full']} | {a['both']} | {a['sustain']} |")
        text+=['','[96 项新增对照](delivery/react.done.json)复用已见的 8 个拉门起点和 4 种外载，原版重用已有 32 条。属于看过失败后的开发诊断。']
    else:text+=['96 项早期抓深、估力和新手端对照与原 480 项分列，在两组都完成后配对。']
    write('followup.md',('\n'.join(text)+'\n').encode())
    write(out/'matched_summary.json',json.dumps(data,ensure_ascii=False,indent=1).encode())
    return data
def close():
    for s in ['factor','hand','mid','load','transfer']:assert (out/(s+'.done.json')).is_file()
    import time,subprocess
    while not (out/'react.issued.json').is_file() or not (out/'gate709.done.json').is_file():time.sleep(15)
    subprocess.run([sys.executable,'-B','src/react.py','--collect'],check=True)
    subprocess.run([sys.executable,'-B','src/evidence.py','--complete'],check=True)
    assert read(out/'react.done.json')['n']==96
    assert read('analysis.json')['complete'] and read(out/'load_report.json')['complete']
    assert all(v['n']==43 for v in report().values())
    touched=set();stages={};total=0
    for p in sorted(out.glob('*.plan.json')):
        cfg=read(p);stage=cfg['stage']
        for f,h in cfg['sources'].items():assert sha(P(f).read_bytes())==h
        assert sha(json.dumps(cfg['sources'],sort_keys=True).encode())==cfg['build']
        n=len(cfg['jobs']);stages[stage]=n
        assert read(out/(stage+'.verified.json'))['count']==n
        for c in cfg['jobs']:
            k=key(c);assert k not in touched
            r=row(k);assert r['build']==cfg['build'] and r['case']==c
            verified(P.cwd(),r)
            total+=r['steps'];touched.add(k)
    assert len(touched)==1069 and touched=={p.stem for p in P('receipts').glob('*.json')}
    write(out/'closed.json',json.dumps(dict(at=datetime.datetime.now().isoformat(timespec='seconds'),counts=stages,
        verified_new_receipts=len(touched),physics_steps=total,training=0,arrays=3*len(touched)),indent=1).encode())
if __name__=='__main__':
    if '--close' in sys.argv:close()
    else:print(report(),flush=True)
