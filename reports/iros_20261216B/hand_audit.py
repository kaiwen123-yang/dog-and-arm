"""Paired pull60 audit, only settled receipts, no model import and no integration.
Run from iros-dynamic-20261216. --stdout avoids even report file writes.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np


ROOT = Path.cwd()
OLD = ROOT.parent/'iros-factor-20261216'
PROFILES = ('quiet','sustain','release','reverse')
METHODS = ('static','depth','noforce','proposed','whole')
TAGS = dict(zip(METHODS,('reactstatic','reactdepth','handBlind','handGrip','handBody')))
PILOT = {(617,'sustain'),(619,'release'),(621,'reverse'),(622,'quiet')}
PAIRS = [('static','depth'),('static','proposed'),('depth','proposed'),
         ('noforce','proposed'),('proposed','whole'),('static','whole')]
NAMES = {'static':'旧 mid04','depth':'旧抓深','noforce':'新手端去增量','proposed':'新手端','whole':'新手端与全身分配'}
GROUPS = {'quiet':'无外载','sustain':'持续后渐撤','release':'突撤','reverse':'反向'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def uid(i,p,g):
    tag = 'pilotA' if g=='whole' and (i,p) in PILOT else TAGS[g]
    return f'{tag}-pull60-{i}-both-{p}-p6'


def spread(values):
    v = [float(x) for x in values if x is not None]
    if not v:
        return dict(n=0,median=None,low=None,high=None)
    return dict(n=len(v),median=statistics.median(v),low=min(v),high=max(v))


def arrays(root,r):
    key=r['id']
    def get(name,fields,digest):
        f=root/name/(key+'.npz')
        with np.load(f,allow_pickle=False) as z:
            values=[z[k] for k in fields]
        check(all(np.isfinite(a).all() for a in values),key+' nonfinite '+name)
        h=sha(f.read_bytes()) if name=='decisions' else sha(b''.join(a.tobytes() for a in values))
        check(h==r[digest],key+' checksum '+name)
        return values
    y,=get('films',['sample'],'physical_sha')
    c,=get('contacts',['sample'],'contact_trace_sha')
    x,d=get('snapshots',['x','door'],'trace_sha')
    z=None
    if root!=OLD:
        z,=get('decisions',['sample'],'decision_sha')
        check(z.shape==(r['allocation']['ticks'],31),key+' body log')
    n=r['open_steps']
    check(y.shape[1]==69 and np.array_equal(y[:,0],np.arange(0,r['steps'],10)),key+' film clock')
    check(c.shape==(n,9) and np.array_equal(c[:,0],np.arange(n)),key+' contact clock')
    check(x.shape==(r['obs_count'],75) and np.array_equal(d[:n,0],c[:,0]),key+' sensor clock')
    check(int(np.sum(c[:,7]>0))==r['both_steps'] and n-r['both_steps']==r['off_fingers'],key+' contact count')
    check(r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0),key+' result')
    check(n>0 and r['opening'] and r['prefix'],key+' expected a verified grasp')
    opened=y[y[:,65]>0]
    j=opened[:,0].astype(int)-r['opening']
    check(np.array_equal(opened[:,60:62],c[j,5:7]),key+' finger mismatch')
    if z is not None:
        check(np.array_equal(z[:,0],j[::5]),key+' decision clock')
    return y,c,d[:n],z


def first_delta(ya,yb,opening):
    n=min(len(ya),len(yb))
    check(np.array_equal(ya[:n,0],yb[:n,0]),'unequal simulation step clock')
    a=ya[:n]
    b=yb[:n]
    def diff(cols,eps):
        loc=np.flatnonzero(np.max(np.abs(a[:,cols]-b[:,cols]),axis=1)>eps)
        return 2*(int(a[loc[0],0])-opening) if len(loc) else None
    return dict(arm_ms=diff(slice(49,55),1.e-6),jaw_ms=diff(slice(55,56),1.e-6),
                body_ms=diff(slice(33,49),1.e-6),q_ms=diff(slice(1,33),1.e-7),
                common_samples=n)


def failure(r,c,d):
    if r['pass_strict']:
        return '成功但短时缺载' if r['off_fingers'] else '成功且连续'
    if r['failure']=='grip_base_or_handle_error':
        if r['tcp_mm']<=5.:
            return '位置或航向约束'
        if abs(c[-1,1])<.65*d[-1,4]:
            return '非轴向夹偏占比较大'
        return '向外退出越界' if c[-1,1]>0 else '向内压入越界'
    if r['failure']=='timeout:open':
        return '末段超时' if r['door_deg']>=54 else '中段超时' if r['door_deg']>=26 else '早段超时'
    return r['failure'] or '关节余量不足'


def measure(r,c,d,z):
    g=r['case']
    onset,cut=g['env']['onset'],r['off_tick']
    check(cut==onset+g['env']['ramp']+g['env']['duration'],r['id']+' branch time')
    ctl=r.get('contact',{})
    events=ctl.get('first',{})
    def step(tag):
        # _mark_hand inside observe occurs after k has advanced. Subtract one
        # physical step for the packet, not for the first usable control time.
        return round(events[tag]['t_s']*500)-1 if tag in events else None
    hit=step('delta_gate')
    brake=step('brake_gate')
    if hit is not None:
        check(0<=hit<len(c) and (hit+r['opening'])%10==0,r['id']+' gate clock')
    if g.get('hand')=='noforce':
        check(hit is None and ctl['features']==0 and not np.any(z[:,2]),r['id']+' force leaked')
    if g.get('body')=='fixed':
        check(not np.any(z[:,15:19]),r['id']+' solver request on fixed path')
    state='not_scored'
    if g.get('hand')=='proposed':
        if r['profile']=='quiet':
            state='false_positive' if hit is not None else 'quiet'
        elif hit is not None and hit<onset:
            state='early'
        elif hit is not None and hit<cut:
            state='detected'
        elif len(c)<=cut:
            state='early_stop'
        else:
            state='late' if hit is not None else 'miss'
    def sample(j):
        if j<0 or j>=len(c):
            return None
        return dict(ms=2*j,angle=float(c[j,8]),degrees_s=float(np.rad2deg(d[j,2])),
                    depth_mm=float(c[j,1]),gap_mm=float(d[j,4]),net_N=float(d[j,3]))
    post=d[cut:cut+150]
    body=z[(z[:,0]>=cut)&(z[:,0]<cut+150)] if z is not None else None
    # The recorded decisions sample every 100 ms. Missing this audit window
    # is distinct from a valid window in which no brake command was requested.
    post_brake=None if body is None or not len(body) else bool(np.any(body[:,3]>.25))
    window=None
    if len(post)==150:
        window=dict(max_abs_speed=float(np.rad2deg(abs(post[:,2]).max())),
                    max_net_N=float(post[:,3].max()),max_gap_mm=float(post[:,4].max()),
                    progress_deg=float(np.rad2deg(post[-1,1]-post[0,1])))
    angles=c[:,8].astype(float)
    drawdown=np.maximum.accumulate(angles)-angles
    back=int(drawdown.argmax())
    start=int(angles[:back+1].argmax())
    retreating=np.r_[np.diff(angles),0.]<0.
    return dict(id=r['id'],digest=r['digest'],prefix=r['prefix'],initial=r['initial'],build=r['build'],
                passed=r['pass_strict'],continuous=bool(r['pass_strict'] and not r['off_fingers']),
                reason=r['failure'],outcome=failure(r,c,d),missed=r['off_fingers'],
                open_steps=len(c),angle=r['door_deg'],peak_force=r['peak_N'],gap_mm=r['tcp_mm'],
                pulses=r['refresh_count'],depth_latch=r.get('mode_time'),late_latch=ctl.get('extension_s'),
                advance_window=ctl.get('quiet_window_s'),onset_ms=2*onset,cut_ms=2*cut,
                first_delta_ms=None if hit is None else 2*hit,
                usable_ms=None if hit is None else 2*(hit+1),
                first_brake_ms=None if brake is None else 2*brake,
                detection=state,delay_ms=2*(hit-onset) if state=='detected' else None,
                decision_brake_300=post_brake,post300=window,
                onset=sample(onset),branch=sample(cut),last=sample(len(c)-1),
                opening_peak=sample(int(np.argmax(d[:,3]))),
                rollback_deg=float(drawdown[back]),rollback_start=sample(start),rollback_end=sample(back),
                retreat_during_pulse_deg=float(-np.sum(np.diff(angles)[retreating[:-1] & (c[:-1,2]>.05)])),
                last_second_progress=float(c[-1,8]-c[max(0,len(c)-501),8]),
                low_z=float(c[:,1].min()),high_z=float(c[:,1].max()),
                requested=ctl.get('peak',{}),actions=events,
                body_nz=r.get('allocation',{}).get('nonzero'))


def load_plans():
    out={}
    for root,names in [(OLD,('react01','react02','react03','react04')),
                       (ROOT,('equivalence','legacy0','legacy1'))]:
        for stage in names:
            path=root/'delivery'/(stage+'.plan.json')
            if not path.is_file():
                continue
            p=read(path)
            if root==ROOT:
                reg=read(ROOT/'delivery/registry.json')
                check(reg['version']==p['build'] and sha(json.dumps(p['jobs'],sort_keys=True).encode())==
                      reg['hashes'][stage],stage+' registry')
            for c in p['jobs']:
                k='-'.join((c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']))
                check(k not in out,k+' duplicate')
                out[k]=(p['build'],c)
    return out


def collect():
    plans=load_plans()
    missing=[]
    rows={}
    branches=[]
    comparisons={a+'__'+b:{} for a,b in PAIRS}
    for i in range(617,625):
        facts={}
        for p in PROFILES:
            key=f'{i}/{p}'
            rows[key]={}
            film={}
            for g in METHODS:
                root=OLD if g in ('static','depth') else ROOT
                k=uid(i,p,g)
                if k.startswith('pilotA'):
                    check(not (root/'receipts'/(k.replace('pilotA','handBody')+'.json')).exists(),
                          k+' duplicate pilot')
                source=root/'receipts'/(k+'.json')
                if not source.is_file():
                    missing.append(k)
                    continue
                r=read(source)
                check(r['id']==k and r['env']==i and r['task']=='pull60' and r['profile']==p,k+' identity')
                check(k in plans and plans[k]==(r['build'],r['case']),k+' plan/receipt mismatch')
                old=facts.setdefault('common',r)
                check(all(old[f]==r[f] for f in ('initial','opening','prefix')),k+' mismatched prefix')
                common=lambda o:{a:b for a,b in o['case'].items() if a not in ('group','hand','body','probe','profile')}
                check(common(old)==common(r),k+' mismatched controller or plant')
                if g in ('static','depth'):
                    check(r['case']['probe']==g,k+' probe')
                else:
                    check(r['case']['hand']==('noforce' if g=='noforce' else 'proposed')
                          and r['case']['body']==('whole' if g=='whole' else 'fixed'),k+' policy')
                y,c,d,z=arrays(root,r)
                facts.setdefault(g,{})[p]=r
                rows[key][g]=measure(r,c,d,z)
                film[g]=y
            for a,b in PAIRS:
                if a not in film or b not in film:
                    continue
                va,vb=rows[key][a],rows[key][b]
                delta=first_delta(film[a],film[b],facts['common']['opening'])
                delta.update(changed=va['digest']!=vb['digest'],success=int(vb['passed'])-int(va['passed']),
                      strict=int(vb['continuous'])-int(va['continuous']),
                      time_delta_s=.002*(vb['open_steps']-va['open_steps']) if va['passed'] and vb['passed'] else None)
                if delta['arm_ms'] is not None:
                    check(delta['arm_ms']>=0,key+' arm before OPEN')
                comparisons[a+'__'+b][key]=delta
        for g in METHODS:
            block=facts.get(g,{})
            if any(p not in block for p in PROFILES[1:]):
                continue
            loaded=[block[p] for p in PROFILES[1:]]
            ref=loaded[0]
            check(all(r['branch']==ref['branch'] for r in loaded),g+' branch mismatch '+str(i))
            onset=str(ref['case']['env']['onset'])
            check(all(r['marks'].get(onset)==ref['marks'].get(onset) for r in block.values()),
                  g+' injected before onset '+str(i))
            distinct=len({r['digest'] for r in loaded})
            if ref['branch'] is None:
                check(distinct==1 and len({r['failure'] for r in loaded})==1,g+' mismatch before stop')
            times=[rows[f'{i}/{p}'][g]['first_delta_ms'] for p in PROFILES[1:]]
            pre=[v if v is not None and v<ref['off_tick']*2 else None for v in times]
            check(len(set(pre))==1,g+' inconsistent pre-branch change detection')
            branches.append(dict(root=i,method=g,reached=ref['branch'] is not None,
                  post_unique=distinct,cut_ms=ref['off_tick']*2,prefix=ref['branch'],
                  onset_hash=ref['marks'].get(onset),quiet_checked='quiet' in block))
    return rows,missing,comparisons,branches


def summarize(rows,missing,comparisons,branches):
    summaries={}
    for g in METHODS:
        cells={k:v[g] for k,v in rows.items() if g in v}
        groups={}
        for p in (*PROFILES,'all'):
            part=[v for key,v in cells.items() if p=='all' or key.endswith('/'+p)]
            groups[p]=dict(n=len(part),passed=sum(x['passed'] for x in part),
                both=sum(x['continuous'] for x in part),
                result=dict(Counter(x['outcome'] for x in part)),
                brake_300=sum(x['decision_brake_300'] is True for x in part),
                observed_300=sum(x['decision_brake_300'] is not None for x in part),
                speed_300=spread(x['post300']['max_abs_speed'] for x in part if x['post300']),
                peak_300=spread(x['post300']['max_net_N'] for x in part if x['post300']))
        gated=Counter(v['detection'] for v in cells.values())
        roots={k.split('/')[0]:v['delay_ms'] for k,v in cells.items() if v['delay_ms'] is not None}
        forks=[b for b in branches if b['method']==g]
        summaries[g]=dict(groups=groups,gate=dict(gated),delay_by_root_ms=roots,delay=spread(roots.values()),
              verified_branches=len(forks),reached=sum(b['reached'] for b in forks),
              different=sum(b['post_unique']>1 for b in forks),
              activation={field:[k for k,v in cells.items() if v[field] is not None]
                          for field in ['late_latch','advance_window']},
              interventions={a:sum(a in x['actions'] for x in cells.values())
                     for a in ('axis_mm','side_mm','pull_mm','brake_gate','stall_gate')})
    deltas={}
    for key,v in comparisons.items():
        first=[x['arm_ms'] for x in v.values() if x['arm_ms'] is not None]
        deltas[key]=dict(n=len(v),different=sum(x['changed'] for x in v.values()),
            sampled_arm=spread(first),sampled_body=spread(x['body_ms'] for x in v.values()),
            before_load=[k for k,x in v.items() if not k.endswith('/quiet') and x['arm_ms'] is not None
                         and x['arm_ms']<rows[k][key.split('__')[1]]['onset_ms']],
            gain=[k for k,x in v.items() if x['success']==1],loss=[k for k,x in v.items() if x['success']==-1],
            strict_gain=[k for k,x in v.items() if x['strict']==1],strict_loss=[k for k,x in v.items() if x['strict']==-1],
            common_time_s=spread(x['time_delta_s'] for x in v.values()))
    return dict(complete=not missing,expected=160,received=160-len(missing),missing=missing,
        aliases={f'{i}/{p}':uid(i,p,'whole') for i,p in sorted(PILOT)},summary=summaries,
        pairs=deltas,branch_checks=branches,rows=rows,differences=comparisons)


def show(v):
    return '、'.join(v) or '无'


def display(v):
    return '—' if v is None else f'{v:.4g}'


def render(data):
    out=['# 前拉 60° 的外载、抓持与机身分配配对复核','',
         f"已核验 {data['received']}/160 份回执，含旧 64 条和计划新增 96 条。"+
         ('五组齐全。' if data['complete'] else '当前为中间结果。未完成条目不计失败，运行较快的短轨迹可能先结算。'),
         '','八个已见母起点各有四种载荷后继。全身组的 617 持续、619 突撤、621 反向、622 无外载来自 pilotA，不重复计入。5 mm、6 N、55 s 和原整程判据沿用。数据是开发组仿真结果。','',
         '| 方法 | 无外载 | 持续后渐撤 | 突撤 | 反向 | 整程 | 整程且双指连续 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for g,row in data['summary'].items():
        vals=[f"{v['passed']}/{v['n']}" if v['n'] else '—' for v in row['groups'].values()]
        v=row['groups']['all']
        out.append('| '+' | '.join([NAMES[g],*vals,f"{v['both']}/{v['n']}" if v['n'] else '—'])+' |')
    out+=['','## 实际命令与整程收益','',
          '同格要求物理参数、初始状态、开启时刻、抓稳前缀一致。整条摘要含位置、速度和实发命令。机械臂及机身列按 20 ms 采样对齐公共时段，比较实发六轴臂及轮腿命令，任一通道绝对差超过 0.000001 即计一次不同。手臂命令含偏置补偿，不能单凭差异定位某个控制模块。','',
          '| 对照 → 候选 | 已配对 | 摘要改变 | 臂命令改变 | 轮腿命令改变 | 净增成功 | 救回 | 新增失败 |',
          '|---|---:|---:|---:|---:|---:|---|---|']
    for key,v in data['pairs'].items():
        a,b=key.split('__')
        out.append(f"| {NAMES[a]} → {NAMES[b]} | {v['n']} | {v['different']} | {v['sampled_arm']['n']} | {v['sampled_body']['n']} | {len(v['gain'])-len(v['loss']):+d} | {show(v['gain'])} | {show(v['loss'])} |")
    out+=['','固定身体下比较去增量与新手端，检验附加估力增量的作用。两者都保留旧抓持过程的初始估力与已知几何。比较新手端和全身分配时，手端代码相同，实际观测和触发状态会随机身运动变化。','',
          '## 载荷检出与分叉核验','',
          '增量门控首次超过 0.25 的观测步计作检出。记录的下一可用控制时刻减去 2 ms 恢复采样步，命令执行与接触变化还要另看。分叉前的三个有载条件共享同一段历史，延迟按已检出的母起点去重。无外载误报与加载前误报分开。去增量组没有估力增量，旧两组未记录这项门控，均不计为漏检。','',
          '| 方法 | 无载误报 | 加载前误报 | 加载后且分叉前检出 | 分叉后才触发 | 未触发 | 分叉前先终止且未检出 | 延迟中位 ms | 母起点 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in ('proposed','whole'):
        v=data['summary'][g];count=Counter(v['gate']);q=v['groups']['quiet']['n'];m=v['groups']['all']['n']-q
        out.append(f"| {NAMES[g]} | {count['false_positive']}/{q} | {count['early']}/{m} | {count['detected']}/{m} | {count['late']} | {count['miss']} | {count['early_stop']} | {display(v['delay']['median'])} | {v['delay']['n']} |")
    out+=['','| 方法 | 三后继齐全 | 到达分叉 | 分叉后摘要不同 | 延长抓深观察触发 | 暂缓重复回正 | 额外轴向动作 | 额外切向动作 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,v in data['summary'].items():
        stats=[len(v['activation']['late_latch']),len(v['activation']['advance_window']),
               v['interventions']['axis_mm'],v['interventions']['pull_mm']] if g in METHODS[2:] else ['—']*4
        out.append(f"| {NAMES[g]} | {v['verified_branches']} | {v['reached']} | {v['different']} | "+' | '.join(map(str,stats))+' |')
    out+=['','同方法三条后继须在外载分叉前具有相同积分状态、命令与观测摘要，提前终止时要求完整轨迹一致。按进入不同后继时刻向后 300 ms 检查峰速和峰力，只统计有完整窗口的开启记录。制动门控按 100 ms 决策日志抽样，瞬态可能漏记，未记录不代表没有制动。持续载荷一列对应继续施力的相同时钟。','',
          '| 方法 | 后继 | 300 ms 内采到制动 / 有决策 | 峰速中位 °/s | 峰力中位 N | 完整窗口 |',
          '|---|---|---:|---:|---:|---:|']
    for g in METHODS[2:]:
        for p in PROFILES[1:]:
            v=data['summary'][g]['groups'][p]
            out.append(f"| {NAMES[g]} | {GROUPS[p]} | {v['brake_300']}/{v['observed_300']} | {display(v['speed_300']['median'])} | {display(v['peak_300']['median'])} | {v['peak_300']['n']} |")
    out+=['','## 动作在什么时刻发生','',
          '同一固定移动控制下比较去增量和新手端，按实发六轴臂参考首次在采样中出现差异计时。每 20 ms 才有一次实发抽样，发生时刻可能更早。机身和手端的观测相互影响，不同命令不能直接推出成功原因。','',
          '| 后继 | 已配对 | 臂差异首次在加载前 | 加载至分叉前 | 分叉后 | 未采到差异 | 由失败到成功 | 由成功到失败 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in PROFILES:
        cells={k:q for k,q in data['differences']['noforce__proposed'].items() if k.endswith('/'+p)}
        times=Counter()
        for k,q in cells.items():
            ms=q['arm_ms']
            v=data['rows'][k]['proposed']
            times['none' if ms is None else 'before' if ms<v['onset_ms'] else 'during' if ms<v['cut_ms'] else 'after']+=1
        gains=sum(q['success']==1 for q in cells.values())
        losses=sum(q['success']==-1 for q in cells.values())
        out.append(f"| {GROUPS[p]} | {len(cells)} | {times['before']} | {times['during']} | {times['after']} | {times['none']} | {gains} | {losses} |")
    out+=['','无外载行用相同母起点的虚拟时标切段。以下逐例列出新固定手端相对旧抓深发生的成败翻转和仍未解决的持续负载失败。回退为开启阶段任一历史最高角到随后任一较低角的最大差值。抓深退出为正，压入为负。轴向峰是额外位置参考的绝对峰值。','',
          '| 条件 | 新手端结果 | 最大回退 ° | 末秒推进 ° | 终止抓深 mm | 轴向峰 mm | 峰力 N | 回正次数 |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for k,q in data['differences']['depth__proposed'].items():
        v=data['rows'][k]['proposed']
        if q['success']==0 and (not k.endswith('/sustain') or v['passed']):
            continue
        out.append(f"| {k} | {v['outcome']} | {v['rollback_deg']:.3f} | {v['last_second_progress']:.3f} | {v['last']['depth_mm']:.3f} | {v['requested'].get('axis_mm',0):.3f} | {v['peak_force']:.3f} | {v['pulses']} |")
    out+=['','## 失败现象和回归','',
          '括号内为终角。早、中、末段按终角小于 26°、26° 至 54°、至少 54° 描述。若夹偏越界，末步轴向误差绝对值占三维误差至少 65% 时按符号标记退出或压入。此分类描述观测现象，不推断唯一原因。数值、动作首次触发、末秒进度和每个配对首次命令差异见 [逐案记录](hand_report.json)。','',
          '| 条件 | 旧 mid04 | 旧抓深 | 新手端去增量 | 新手端 | 新手端与全身分配 |',
          '|---|---|---|---|---|---|']
    for k,row in data['rows'].items():
        if len(row)==5 and all(r['continuous'] for r in row.values()):
            continue
        cells=['—' if g not in row else '通过' if row[g]['continuous'] else
               f"{row[g]['outcome']}（{row[g]['angle']:.2f}°）" for g in METHODS]
        out.append('| '+k+' | '+' | '.join(cells)+' |')
    return '\n'.join(out)+'\n'


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--require-complete',action='store_true')
    cli.add_argument('--stdout',action='store_true')
    args=cli.parse_args()
    data=summarize(*collect())
    md=render(data)
    enc=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    if args.stdout:
        print(md)
    else:
        dest=ROOT/'extra'
        dest.mkdir(exist_ok=True)
        for ext,s in [('json',enc),('md',md)]:
            path=dest/('hand_report.'+ext)
            tmp=path.with_suffix('.pending.'+str(os.getpid()))
            tmp.write_text(s,encoding='utf8')
            tmp.replace(path)
    print('matched pull60 receipts',data['received'],'missing',len(data['missing']))
    if args.require_complete and not data['complete']:
        raise SystemExit(2)


if __name__=='__main__':
    main()
