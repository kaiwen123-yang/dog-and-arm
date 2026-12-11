"""Local human-readable status produced by the worker. No Git or hardware side effects."""
import os
from collections import Counter,defaultdict
from pathlib import Path

def write_report(path,lines):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid()))
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def update(root,latest,completed,faults):
    p=Path(root)/'reports'/'auto'
    today=latest['at'][:10]
    lines=['# MM10 仿真探索进度','',f"{latest['at']} 北京时间，状态为 {latest['state']}。",
           '',f"已完成 {latest['complete']} / 已生成 {latest['total']}，在跑 {len(latest['active'])}，就绪 {latest['ready']}，隔离 {len(faults)}。后继会按结果增加。",
           '',f"已完成部分的原生决策 {latest['actual_paid']['native']}，优化步 {latest['actual_paid']['optimizer']}。异常预留另列。实机指令 0。",'',
           '各干预与继承事件分开。表内完整只统计从头跑完，教师与混合系统在各自行内计数。所有结果只供开发。','',
           '| 组 | 样本 | 继承事件 | 接管或辅助 | 新停稳 | 新到达 | 新抓持 | 完整 | 放行未停稳 | 失败原因及次数 |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    trainers=[]
    for key,r in sorted(latest['results'].items()):
        if 'updates' in r:
            trainers.append(f"- {key} 已重载，更新 {r['updates']} 次，采样 {r['sampled']}")
            continue
        causes='、'.join(f'{x} {n}' for x,n in sorted(r['failures'].items())) or '—'
        lines.append('| '+' | '.join(str(x) for x in [key,r['n'],r['inherited'],r['assisted'],r['settled_new'],
                 r['reach_new'],r['grips'],r['full'],r['armed_without_settle'],causes])+' |')
    lines+=['','## 拟合','',*(trainers or ['暂未完成拟合。']),'','## 异常隔离','']
    for k,r in sorted(faults.items()):
        lines.append(f"- {k}，预留 {r.get('reserved','未知')}，见对应作业 fault.json。")
    if not faults:lines.append('暂无隔离。')
    write_report(p/'latest.md',lines)
    days=defaultdict(lambda:defaultdict(Counter))
    days[today]
    for status,rows in [('ok',completed),('fault',faults)]:
        for r in rows.values():
            day=r.get('at','unknown')[:10]
            spec=r['spec'];lane=spec['lane'];key=(lane,spec['trial'],spec['model'],spec['intervention'],spec['stage'])
            a=days[day][key];a[status]+=1
            a['held']+=r.get('reserved',0)
            if status=='ok':
                a['paid']+=r['cost']['paid']
                if lane=='fit':a['updates']+=r['updates']
                else:
                    a['reach']+=int(r['inherited']<3<=r['events'])
                    a['grip']+=int(r['new_grip'])
                    a['full']+=int(r['full_from_start'])
                    if r.get('failure'):a['cause-'+r['failure']]+=1
    for day,groups in sorted(days.items()):
        doc=[f'# MM10 工作日报 · {day}','','按北京时间的完成日期分组，异常记入隔离日。fit 计更新，其他计高层拍。每次重建按作业身份去重。','',
             '| 线和试验 | 模型与干预 | 继承 | 完成 | 隔离 | 已完成成本 | 异常预留 | 新到达 | 新抓持 | 从头完整 | 主要失败 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for (lane,trial,model,iv,s),a in sorted(groups.items()):
            causes='、'.join(f'{k[6:]} {v}' for k,v in a.most_common() if k.startswith('cause-')) or '—'
            stages=[a['reach'],a['grip'],a['full']] if lane!='fit' else ['—']*3
            doc.append('| '+' | '.join(map(str,[lane+' / '+trial,model+' '+iv,s,a['ok'],a['fault'],
                         a['paid'],a['held'],*stages,causes]))+' |')
        write_report(p/'daily'/(day+'.md'),doc)
