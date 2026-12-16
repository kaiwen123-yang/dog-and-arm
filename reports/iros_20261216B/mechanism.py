"""Read frozen new_audit outputs only. No simulation, network or model access.
python -B src/mechanism.py [--input .|cells.csv|analysis.json] [--output extra/mechanism.md]
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile

ARMS = tuple('joint'+str(i) for i in range(6))
NAMES = ('驻车','固定路径','几何','联合','去增量力','仅轮动')
MODES = ('park','fixed','geometry','whole','whole','wheels')
OTHERS = (0,1,2,4,5)
TASKS = ('pull60','push25','push15')
TITLE = dict(zip(TASKS,('拉 60°','推 25°','推 15°')))
LOADS = ('quiet','sustain','release','reverse')
LOAD = dict(zip(LOADS,('无额外力矩','持续后渐撤','突撤','反向')))
WHY = {'door_force_limit':'超力','timeout:open':'开启超时','grip_base_or_handle_error':'夹偏或站位越界',
       'lost_grip':'失握','persistent_grip_phase_wheel_slip':'持续轮滑','':'未列原因'}


def insist(test,reason):
    if not test:
        raise ValueError(reason)


def task_of(slot):
    insist(901<=slot<=924,'unknown development slot '+str(slot))
    return TASKS[(slot-901)//8]


def nfmt(x):
    return '—' if x is None else f'{x:.3f}'


def ordered(keys):
    return sorted(keys,key=lambda z:(z[0],LOADS.index(z[1])))


def describe(keys):
    return '、'.join(f'{s} {LOAD[p]}' for s,p in ordered(keys)) or '无'


def normal(row):
    r=row.copy()
    for k in ('slot','full','continuous','chosen','ticks','both_missing'):
        r[k]=int(r[k])
    for k in ('body_peak_mm','forward_cmd_mm_s','load_t','cut_t','end_deg','seconds','force_N','gap_mm'):
        r[k]=float(r[k])
        insist(isfinite(r[k]),'nonfinite '+k)
    r['load_first_s']=float(r['load_first_s']) if r['load_first_s'] else None
    insist(r['load_first_s'] is None or isfinite(r['load_first_s']),'invalid trigger time')
    insist(r['exposed'] in ('True','False','0','1'),'fork flag')
    r['exposed']=r['exposed'] in ('True','1')
    k=r['id']
    i=ARMS.index(r['variant'])
    insist(r['task']==task_of(r['slot']) and r['profile'] in LOADS,k+' unknown task or profile')
    insist(r['body']==MODES[i] and r['hand']==('noforce' if i==4 else 'proposed'),k+' controller')
    insist(k==f"{ARMS[i]}-{r['task']}-{r['slot']}-both-{r['profile']}-p6",k+' identity')
    insist(r['full'] in (0,1) and r['continuous']==int(r['full'] and not r['both_missing'] and r['seconds']>0),k+' verdict')
    insist(0<=r['chosen']<=r['ticks'] and 0<=r['body_peak_mm'] and r['load_t']<r['cut_t'],k+' telemetry')
    insist(re.fullmatch('[a-f0-9]{64}',r['digest']) is not None,k+' digest')
    return r


def from_csv(payload):
    groups=defaultdict(dict)
    for row in csv.DictReader(StringIO(payload.decode('utf-8-sig'))):
        if not row['variant'].startswith('joint'):
            continue
        r=normal(row)
        arm=ARMS.index(r['variant'])
        key=(r['slot'],r['profile'])
        insist(arm not in groups[key],'duplicate '+r['id'])
        groups[key][arm]=r
    # A complete cohort is 3 tasks x 4 profiles x 6 variants. Never count partial roots.
    good=[]
    incomplete=[]
    selected={}
    for wave in sorted({(s-901)%8+1 for s,_ in groups}):
        slots=[900+wave+8*t for t in range(3)]
        expected=[(s,p) for s in slots for p in LOADS]
        if any(len(groups.get(k,{}))!=6 for k in expected):
            incomplete.append(wave)
            continue
        for s in slots:
            records=[r for p in LOADS for r in groups[s,p].values()]
            insist(len({(r['prefix'],r['load_t'],r['cut_t']) for r in records})==1,
                    f'{s} shared history or timing mismatch')
            if any(r['seconds']>0 for r in records):
                insist(re.fullmatch('[a-f0-9]{64}',records[0]['prefix']) is not None,f'{s} prefix')
        good.append(wave)
        selected.update({k:groups[k] for k in expected})
    totals={t:{f:[sum(v[i][f] for (s,p),v in selected.items() if task_of(s)==t) for i in range(6)]
               for f in ('full','continuous')} for t in TASKS}
    differences={f:{i:({k for k,v in selected.items() if v[3][f]>v[i][f]},
                       {k for k,v in selected.items() if v[3][f]<v[i][f]}) for i in OTHERS}
                 for f in ('full','continuous')}
    return good,incomplete,selected,totals,differences


def from_json(payload):
    """Full/continuous disagreement IDs suffice to recover the oracle and paired deltas.
    They cannot identify every unanimous failure or reconstruct individual motion."""
    a=json.loads(payload)
    waves=sorted(int(w[-2:]) for w in a['stages'] if re.fullmatch('joint0[1-8]',w))
    slots={900+w+8*t for w in waves for t in range(3)}
    insist(len(slots)==len(waves)*3==a['roots'] and a['joint']==72*len(waves),'analysis.json coverage')
    totals={}
    differences={}
    for t in TASKS:
        tab=a['tables'][t]
        insist(all(tab[g]['n']==4*len(waves) for g in ARMS),'uneven method counts')
        totals[t]={f:[tab[g][f] for g in ARMS] for f in ('full','continuous')}
    for f in ('full','continuous'):
        differences[f]={}
        for i in OTHERS:
            stats=a['pairs']['all'][str(i)+'-3'][f]
            def parse(raw):
                pairs={(int(k.split('-')[0]),k.split('-')[1]) for k in raw}
                insist(len(pairs)==len(raw) and all(s in slots and p in LOADS for s,p in pairs),'foreign or duplicate ID')
                return pairs
            plus,minus=parse(stats['gain']),parse(stats['loss'])
            insist(not plus&minus,'same ID on both sides')
            differences[f][i]=(plus,minus)
    return waves,[],None,totals,differences


def read_data(src):
    if src.is_dir():
        src=src/'cells.csv' if (src/'cells.csv').exists() else src/'analysis.json'
    raw=src.read_bytes()
    insist(src.name in ('cells.csv','analysis.json') or src.suffix in ('.json','.csv'),'need .json or .csv input')
    waves,pending,items,totals,delta=(from_csv if src.suffix=='.csv' else from_json)(raw)
    slots=sorted(900+w+8*j for w in waves for j in range(3))
    summary=json.loads(raw) if src.suffix=='.json' else None
    for f,methods in delta.items():
        for t in TASKS:
            scores=totals[t][f]
            insist(all(0<=v<=len(waves)*4 for v in scores),'invalid totals')
            for i,(g,l) in methods.items():
                net=sum(task_of(s)==t for s,p in g)-sum(task_of(s)==t for s,p in l)
                insist(scores[3]-scores[i]==net,'pair IDs inconsistent with totals')
        insist(not set().union(*(g for g,l in methods.values()))&set().union(*(l for g,l in methods.values())),
                'inconsistent joint outcome in paired comparisons')
    return src.name,sha256(raw).hexdigest(),waves,pending,slots,items,totals,delta,summary


def by_root(slots,g,l):
    return {s:sum(int((s,p) in g)-int((s,p) in l) for p in LOADS) for s in slots}


def sign_flip(d):
    """Exact two-sided conditional sign flips of paired root sums. Only under sign symmetry."""
    hist=Counter({0:1})
    for x in d.values():
        if x:
            alt=Counter()
            for k,w in hist.items():
                alt[k+x]+=w
                alt[k-x]+=w
            hist=alt
    observed=abs(sum(d.values()))
    return sum(v for k,v in hist.items() if abs(k)>=observed)/sum(hist.values())


def ceilings(slots,totals,delta,key):
    selected=[t for t in TASKS if any(task_of(s)==t for s in slots)]
    fixed=[sum(totals[t][key][i] for t in selected) for i in range(6)]
    best=max(fixed)
    task_best=sum(max(totals[t][key]) for t in selected)
    methods=delta[key]
    gains=set().union(*(g for g,l in methods.values()))
    losses=set().union(*(l for g,l in methods.values()))
    mixed={(s,p) for s,p in gains|losses if s in slots}
    all_pass=fixed[3]-sum(s in slots for s,p in gains)
    any_pass=fixed[3]+sum(s in slots for s,p in losses)
    root_choice=fixed[3]+sum(max(0,*[-by_root([s],g,l)[s] for g,l in methods.values()]) for s in slots)
    n=4*len(slots)
    insist(best<=task_best<=root_choice<=any_pass<=n and 0<=all_pass and any_pass-all_pass==len(mixed),
            'inconsistent oracle')
    return fixed,best,task_best,root_choice,any_pass,n-any_pass,all_pass,len(mixed)


def patterns(rows):
    failed={k:v for k,v in rows.items() if all(not r['full'] for r in v.values())}
    grouped=defaultdict(list)
    for k in ordered(failed):
        reasons={r['failure'] for r in failed[k].values()}
        reason=WHY.get(next(iter(reasons)),next(iter(reasons))) if len(reasons)==1 else '多种终止原因'
        grouped[reason].append(k)
    output=[]
    for reason,keys in grouped.items():
        vals=[r for k in keys for r in failed[k].values()]
        mixed_reasons=Counter(WHY.get(r['failure'],r['failure']) for r in vals)
        detail='（'+'、'.join(f'{why} {n} 条' for why,n in sorted(mixed_reasons.items()))+'）' if len(mixed_reasons)>1 else ''
        output.append(f"- {reason}共 {len(keys)} 个条件，{describe(keys)}{detail}。六版终角范围 "
                      f"{min(x['end_deg'] for x in vals):.2f}°–{max(x['end_deg'] for x in vals):.2f}°。")
    if not output:
        output.append('目前没有六版同时失败的条件。')
    triple=[]
    for s in sorted({s for s,p in failed}):
        if not all((s,p) in failed for p in LOADS[1:]):
            continue
        if all(len({rows[s,p][i]['digest'] for p in LOADS[1:]})==1 and
               not any(rows[s,p][i]['exposed'] for p in LOADS[1:]) for i in range(6)):
            triple.append(str(s))
    if triple:
        output.append(f"\n{'、'.join(triple)} 在六版中都没有到达分叉，各版三种受载后继物理摘要分别相同。"
                      '保留三项整程失败，但不能解释为三种独立的分叉后响应。')
    mixed={k:v for k,v in rows.items() if 0<sum(r['full'] for r in v.values())<6}
    if mixed:
        output.append('\n**有方法分歧的条件**')
        for k in ordered(mixed):
            winners=[NAMES[i] for i in range(6) if mixed[k][i]['full']]
            losers=[NAMES[i] for i in range(6) if not mixed[k][i]['full']]
            output.append(f"- {describe([k])}，"+('、'.join(winners)+'通过。' if len(winners)<=3 else '、'.join(losers)+'失败。'))
    return '\n'.join(output)


def gate(r):
    first=r['load_first_s']
    if first is None:
        return '未越线'
    if r['profile']=='quiet':
        return '静态越线'
    if first<r['load_t']:
        return '加载前'
    return '加载至分叉前' if first<r['cut_t'] else '分叉后'


def movement(rows,slots,raw):
    out=['## 3　触发、决策与机身位移','']
    if rows is None:
        tab=raw['tables']['all']
        out+=['| 方法 | 峰值纵移 ≥5 mm | 峰值纵移中位 mm | 静态越线 | 加载前越线 | 加载至分叉前首次越线 |',
              '|---|---:|---:|---:|---:|---:|']
        for i,g in enumerate(ARMS):
            v=tab[g];e=raw['events'][g]
            out.append(f"| {NAMES[i]} | {v['body_moved_5mm']}/{v['n']} | {nfmt(v['body_mm'])} | "
                       f"{e['quiet']}/{e['nq']} | {e['before']}/{e['nl']} | {e['within']}/{e['nl']} |")
        out+=['','仅有汇总 JSON，不能还原六版共败的具体 ID、逐条触发与实际位移的联合分布，或逐母起点的首次触发时间。']
    else:
        out+=['联合分配中的首次越线按每 100 ms 记录的负载系数首次大于 0.25 计算。按实际出现的组合分列。','',
              '| 外载与首次越线 | 条件 | 非零决策 | 有纵向请求 | 实测纵移 ≥5 mm | 纵移峰中位 mm | 通过 | 对去增量力同轨 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        for status in ('静态越线','静态未越线','加载前','加载至分叉前','分叉后','受载未越线'):
            keys=[k for k,v in rows.items() if
                  (gate(v[3]) if gate(v[3])!='未越线' else ('静态未越线' if k[1]=='quiet' else '受载未越线'))==status]
            v=[rows[k][3] for k in keys]
            if not v:continue
            out.append(f"| {status} | {len(v)} | {sum(r['chosen']>0 for r in v)} | "
                       f"{sum(r['forward_cmd_mm_s']>0 for r in v)} | {sum(r['body_peak_mm']>=5 for r in v)} | "
                       f"{median(r['body_peak_mm'] for r in v):.3f} | {sum(r['full'] for r in v)} | "
                       f"{sum(rows[k][3]['digest']==rows[k][4]['digest'] for k in keys)} |")
        roots=Counter()
        lat=[]
        for s in slots:
            v=[rows[s,p][3] for p in LOADS[1:]]
            times={r['load_first_s'] if gate(r) in ('加载前','加载至分叉前') else None for r in v}
            if len(times)!=1:
                roots['分叉前记录不一致']+=1
            elif None in times:
                roots['分叉前未越线']+=1
            else:
                roots[gate(v[0])]+=1
                if gate(v[0])=='加载至分叉前':
                    lat.append(v[0]['load_first_s']-v[0]['load_t'])
        out+=['',f"将三条受载轨迹按共同历史折叠到 {len(slots)} 个母起点。联合组"
              f"加载前越线 {roots['加载前']} 个，加载至分叉前首次越线 {roots['加载至分叉前']} 个，"
              f"分叉前未越线 {roots['分叉前未越线']} 个，共同历史记录不一致 {roots['分叉前记录不一致']} 个。"
              f"仅对窗内首次越线的母起点计算延迟，中位 {nfmt(median(lat) if lat else None)} s。"
              '提前终止会截短观察窗口，未越线不能直接算漏检。']
        out+=['','| 联合组 | 条件 | 非零决策但纵移不足 5 mm | 无非零决策且纵移 ≥5 mm | 与几何同轨 | 与去增量力同轨 |',
              '|---|---:|---:|---:|---:|---:|']
        for task in TASKS:
            group=[v for k,v in rows.items() if task_of(k[0])==task]
            out.append(f"| {TITLE[task]} | {len(group)} | "
                       f"{sum(v[3]['chosen']>0 and v[3]['body_peak_mm']<5 for v in group)} | "
                       f"{sum(v[3]['chosen']==0 and v[3]['body_peak_mm']>=5 for v in group)} | "
                       f"{sum(v[2]['digest']==v[3]['digest'] for v in group)} | "
                       f"{sum(v[4]['digest']==v[3]['digest'] for v in group)} |")
        active=[v for k,v in rows.items() if k[1]!='quiet' and gate(v[3])=='加载至分叉前']
        if active:
            net=[v[3]['full']-v[4]['full'] for v in active]
            move=[v[3]['body_peak_mm']-v[4]['body_peak_mm'] for v in active]
            out+=['',f"仅看加载至分叉前首次越线的 {len(active)} 对，联合相对去增量力新增成功 {net.count(1)} 个、"
                  f"新增失败 {net.count(-1)} 个，实测纵移峰值的配对中位差 {median(move):+.3f} mm。"
                  '这一分组由联合策略的响应确定，存在选择偏差，不能替代全体配对。']
    out+=['','越线是观察信号，非零决策包括转向和姿态，纵向请求取分配器输出。5 mm 是开启期实测纵向位移绝对峰的描述阈值。'
          '驻车仍有稳定校正，固定路径不经过同一分配器。未见非零决策不能推出轮子静止。'
          '同轨以状态及指令摘要完全一致判定。摘要不同仅说明至少一个数值改变。'
          '去增量力同时影响手端和机身共享的负载信号，不能把差异只归给机身或某个单独分支。']
    return '\n'.join(out)


def render(src):
    name,digest,waves,pending,slots,rows,totals,delta,raw=read_data(src)
    lines=['# 动态开门六策略的配对复核','']
    if not slots:
        return lines[0]+'\n\n当前尚无完整联合批次。未计算通过率、选择上界与配对效应。\n'
    n=len(slots)*4
    current=ceilings(slots,totals,delta,'full')
    fixed,best,task_max,root_max,upper,fail,passed,mixed=current
    lines+=[f"**{'八批已齐' if len(waves)==8 else '阶段快照'}**　已纳入 {len(waves)}/8 批，母起点 {len(slots)}/24，"
            f"{n} 个同起点同载荷条件，每个条件 6 种控制。联合通过 {fixed[3]}/{n}，"
            f"单一方法最高 {best}/{n}（{'、'.join(NAMES[i] for i,v in enumerate(fixed) if v==best)}）。"
            f"逐条件事后任选最多再救回 {upper-best} 个，六版共败 {fail} 个。"]
    if pending:
        lines.append(f"\n不完整的第 {'、'.join(map(str,pending))} 批整批排除，缺项不计为失败。")
    lines+=['','## 1　失败和选择上界','',
            '| 样本或判据 | 条件 | 六版同成 | 同败 | 分歧 | 单一方法最高 | 按任务选 | 按母起点选 | 按条件选 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,sub,endpoint in [('整程',slots,'full'),('整程且双指连续',slots,'continuous')]+[
            (TITLE[t],[s for s in slots if task_of(s)==t],'full') for t in TASKS]:
        _,b,t,r,u,f,p,m=ceilings(sub,totals,delta,endpoint)
        lines.append(f'| {label} | {4*len(sub)} | {p} | {f} | {m} | {b} | {t} | {r} | {u} |')
    lines+=['','按母起点选时，同一起点四种载荷使用同一策略。按条件选时允许事后知道后继载荷和结果。'
            '两项仅给出在现有六种完整策略中一次性选择的上界，不能限制中途切换、连续纠偏或新控制策略。']
    if rows is not None:
        lines+=['',patterns(rows)]
    lines+=['','## 2　同母起点下联合分配的净变化','',
            '| 参照 | 参照通过 | 联合救回 / 退化 | 整程净差，百分点 | 连续净差，百分点 | 母起点正 / 负 / 零 | 双侧 p |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for i in OTHERS:
        g,l=delta['full'][i]
        x,y=delta['continuous'][i]
        u=by_root(slots,g,l)
        positive=sum(v>0 for v in u.values())
        negative=sum(v<0 for v in u.values())
        lines.append(f'| {NAMES[i]} | {fixed[i]}/{n} | {len(g)} / {len(l)} | {100*sum(u.values())/n:+.2f} | '
                     f'{100*(len(x)-len(y))/n:+.2f} | {positive} / {negative} / {len(slots)-positive-negative} | {sign_flip(u):.4g} |')
    for i in (0,1,4):
        g,l=delta['full'][i]
        if g or l:
            gain='救回 '+describe(g) if g else '无新增成功'
            loss='退化 '+describe(l) if l else '无新增失败'
            lines.append(f"\n- 对{NAMES[i]}，{gain}，{loss}。")
    lines+=['','每个母起点把四个同条件胜负差相加，再按母起点整体翻转符号。'
            '双侧 p 以起点独立且零效应下差值符号对称为前提，仅作探索性诊断，未校正多重比较。'
            '零差起点不增加符号信息。若只有 1 至 5 个非零差起点，即使方向一致，双侧最小 p 也不低于 0.0625。'
            '相同母起点的三种加载在分叉前共享历史，不能把它们当成三次独立检验。','',
            movement(rows,slots,raw),'',
            f"数据来自上游整批核验导出 {name}，SHA-256 为 `{digest}`。本程序不重新积分或核验原始数组。"
            '资料属于已知几何上的开发试验，不外推到独立门型或实机。']
    return '\n'.join(lines)+'\n'


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('extra/mechanism.md'))
    args=parser.parse_args()
    result=render(args.input).encode('utf-8')
    target=args.output
    target.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=target.parent,suffix='.part',delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(result)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    print(target,len(result),sha256(result).hexdigest())


if __name__=='__main__':
    main()
