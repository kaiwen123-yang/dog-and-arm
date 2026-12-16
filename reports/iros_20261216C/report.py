"""Matched development report. Does not run the plant. Atomic, idempotent; stays live to final markers."""
import sys,io,json,hashlib,csv,fcntl,time,statistics,os
from pathlib import Path as P
from collections import Counter,defaultdict
import numpy as np
from preflight import verified,read,key,sha
D=P('delivery');C=P('extra/closing')
def put(p,s):
    p=P(p);v=s.encode()if isinstance(s,str) else (json.dumps(s,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode()
    if p.exists()and p.read_bytes()==v:return
    tmp=p.with_suffix('.next');tmp.write_bytes(v);tmp.replace(p)
def load(sealed=False):
    a={};rows={};plans={}
    for p in sorted(D.glob('*.plan.json')):
        w=read(p);tag=w['stage'];name=D/(tag+'.verified.json')
        assert sha(json.dumps(w['sources'],sort_keys=True).encode())==w['build']
        for k,h in w['sources'].items():assert sha(P(k).read_bytes())==h,k
        cases=w['jobs']
        if tag=='rotateA'and (D/'rotateA.aborted.json').exists():
            accepted=set(read(D/'rotateA.aborted.json')['preserved'])
            cases=[c for c in cases if key(c) in accepted]
        if tag in ('routeA','routeB','routeC'):
            assert not list(P('receipts').glob('route*.json')) and read(D/'route.aborted.json')['accepted']==0
            continue
        if tag.startswith('resume'):
            ids=set(read(D/'resume.aborted.json')['accepted'])
            cases=[c for c in cases if key(c) in ids]
            if not cases:continue
        valid=0;steps=0
        for c in cases:
            k=key(c);assert k not in plans;plans[k]=tag
            f=P('receipts')/(k+'.json')
            if not f.exists():continue
            r=read(f)
            assert r['id']==k and r['case']==c and r['build']==w['build'] and r['steps']>0
            assert r['pass_strict']==(r['pass_p6']and r['arm_min_rad']>=0)
            if sealed:
                verified(P.cwd(),r)
                assert sha((P('decisions')/(k+'.npz')).read_bytes())==r['decision_sha']
            valid+=1;steps+=r['steps']
            r['phase_label']=tag;r['passed']=bool(r['pass_strict']and not r['off_fingers'])
            rows[k]=r
        done=tag in ('rotateA','resumeA') or name.exists()
        if name.exists():
            q=read(name);assert q['count']==len(cases) and q['build']==w['build']
            if sealed:assert steps==q['steps']
        if sealed:assert done and valid==len(cases),(tag,done,valid)
        a[tag]=dict(n=valid,expected=len(cases),steps=steps,settled=done and valid==len(cases))
    if sealed:
        assert set(rows)==set(plans)=={p.stem for p in P('receipts').glob('*.json')}
    return a,rows
def closed(final):
    spec=read(C/'registry.json')
    stamp=sha((C/'registry.json').read_bytes());groups=[];total=[]
    assert spec['source']==sha(P('src/random_close.py').read_bytes())
    for block in spec['blocks']:
        stage=[]
        for j in block:
            tag=j['wave']['kind']
            p=C/('fresh60_%d_%s_%s.json'%(j['root'],tag,j['law']))
            if p.exists():
                r=read(p)
                assert r['plan']==stamp and r['job']==j
                if final:
                    assert sha((C/r['array']).read_bytes())==r['array_sha']
                    with np.load(C/r['array'],allow_pickle=False)as z:
                        x=z['dense'];u=z['external_Nm']
                        assert len(x)==len(u)==r['steps'] and abs(.002*u.sum()-r['impulse'])<1e-9
                        assert np.count_nonzero(u)==r['exposed'] and np.isfinite(x).all()
                        if r['strict']:assert r['full'] and r['peak_N']<=6 and r['both_n']==r['loaded_n']
                stage.append(r)
        total+=stage
        if len(stage)==len(block) and tag!='pin':
            by=defaultdict(dict)
            for r in stage:by[r['job']['root']][r['job']['law']]=r
            assert len(by)==6
            for group in by.values():
                x=group['fixed']
                assert len(group)==3 and all(r['integration_sha']==x['integration_sha'] and
                    r['job']['wave']==x['job']['wave'] and r['job']['cal']==x['job']['cal']for r in group.values())
            groups.append((tag,by))
    if final:
        assert len(total)==164 and len(groups)==9
        assert read(D/'closing.done.json')['steps']==sum(r['steps']for r in total)
    return total,groups
def grouped(rows,names):
    d=defaultdict(dict)
    for r in rows:
        if r['group']in names:
            k=(r['env'],r['profile']);assert r['group']not in d[k]
            d[k][r['group']]=r
    out={k:x for k,x in d.items()if set(x)==set(names)}
    for k,a in out.items():
        ref=a[names[0]]
        if names[0]=='extraBase':
            assert all(r['initial']==ref['initial'] and r['case']['env']==ref['case']['env']for r in a.values())
            assert a['extraStart']['prefix']==a['extraNew']['prefix']
        else:
            assert all(r['prefix']==ref['prefix']and r['case']['env']==ref['case']['env']and r['opening']==ref['opening']for r in a.values())
    return out
def desc(g,names):
    return ' / '.join(str(sum(x[h]['passed'] for x in g.values()))for h in names)
def pairs(g,l,r):
    d=[[],[]]
    for (slot,p),v in sorted(g.items()):
        if v[l]['passed']!=v[r]['passed']:d[int(v[l]['passed'])].append(f'{slot}-{p}')
    return d
def joined(v):return '、'.join(map(str,v))or'无'
def compare_table(rows,avail,methods,title,lines,record):
    g=grouped(rows,methods)
    if not g:return
    out={}
    for source in avail:
        z={k:v for k,v in g.items() if source[1]<=k[0]<=source[2]}
        if not z:continue
        lines.extend(['','### '+source[0],'',title,'','| 后继 | 每法完整条件 | 各法整程且连续通过数 |','|---|---:|---:|'])
        for p,t in [('all','全部'),('quiet','无外载'),('sustain','持续后渐撤'),('release','突撤'),('reverse','反向')]:
            v={k:x for k,x in z.items() if p=='all'or k[1]==p}
            if v:lines.append(f'| {t} | {len(v)} | {desc(v,methods)} |')
        a={}
        for i in range(len(methods)):
            for j in range(i+1,len(methods)):
                gain,loss=pairs(z,methods[i],methods[j])
                same=sum(q[methods[i]]['digest']==q[methods[j]]['digest']for q in z.values())
                a[methods[i]+'-'+methods[j]]=dict(gain=gain,loss=loss,same=same)
        lines+=['','| 目标版本与参照 | 新增成功 | 退化 | 同轨 |','|---|---|---|---:|']
        for left,right in ([('extraBase','extraNew'),('extraStart','extraNew')] if methods[0]=='extraBase' else [('testFixed','testGate'),('testJoint','testGate'),('testHold','testGate')] if methods[0]=='testFixed' else [('bodygeom','bodyall'),('bodyroll','bodyyaw'),('bodyyaw','bodylift'),('bodylift','bodyall'),('bodyyaw','bodyall')]if methods[0]=='bodygeom'else
                             [('mix0','mix4'),('mix0','mix2'),('mix1','mix2'),('mix2','mix4'),('mix3','mix4')]):
            q=a[left+'-'+right]
            lines.append(f"| {right} 对 {left} | {joined(q['gain'])} | {joined(q['loss'])} | {q['same']}/{len(z)} |")
        out[source[0]]=dict(n=len(z),scores=desc(z,methods),contrasts=a)
    record[methods[0]]=out
def relief_records(final):
    base=P('extra/relief')
    plan=read(base/'registry.json')
    h=sha((base/'registry.json').read_bytes())
    assert plan['source']==sha(P('src/closing_relief.py').read_bytes())
    assert plan['parent']==sha((C/'registry.json').read_bytes())
    rows=[]
    for j in plan['jobs']:
        f=base/("fresh60_%d_%s_relief.json"%(j['root'],j['wave']['kind']))
        if not f.is_file():continue
        r=read(f)
        assert r['job']==j and r['plan']==h
        q=read((C/r['reference']).with_suffix('.json'))
        assert r['integration_sha']==q['integration_sha']and r['reference_sha']==q['array_sha']
        if final:
            assert sha((base/r['array']).read_bytes())==r['array_sha']
            with np.load(base/r['array'],allow_pickle=False)as v:
                assert len(v['retreat_deg'])<=r['steps']and v['retreat_deg'].max()<=.2300001
                if not r['identical']:assert len(v['dense'])==r['steps']
                else:assert r['suffix_sha']==q['suffix_sha']
        rows.append((r,q))
    if final:assert len(rows)==54 and sum(r['steps'] for r,q in rows)==read(D/'relief.done.json')['steps']
    return rows
def report(final):
    phases,allrows=load(final)
    close,groups=closed(final)
    relief=relief_records(final)
    close.extend(r for r,q in relief)
    rows=[r for r in allrows.values()if phases[r['phase_label']]['settled']]
    n=len(allrows)+len(close);steps=sum(r['steps']for r in [*allrows.values(),*close])
    record=dict(physical_complete=final,opening=len(allrows),closing=len(close),total=n,steps=steps,phases=phases)
    l=['# 有效推进、腿部贡献、推门整合与随机关门','',
       ('物理与配对核验已完成，最终发布状态见 [远端回执](delivery/published.json)。'if final else'在途快照。'),
       f"已收 {n:,} 条回执，含开启 {len(allrows)} 条、关门后继 {len(close)} 条，共 {steps:,} 个 2 ms 步。含复演、失败、诊断和共享起点。下表仅计已结算批次，关门按三法六起点齐全的整组更新。",'',
       '## 1　旧前拉持续受阻八个起点','',
       '旧基线六种方法在 901–908 的持续后渐撤均为 0/8。各组保留 5 mm、握持期 6 N 和 55 s 原判据。成功同时要求原整程、关节余量和开启双指连续。不同版本的成功不能拼起来。','',
       '| 版本 | 成功 | 通过起点 | 906 终角 | 908 终角 |','|---|---:|---|---:|---:|']
    rmap=defaultdict(dict)
    for r in rows:
        if r['profile']=='sustain' and 901<=r['env']<=908 and r['group'].startswith(('drive','body','grip','entry','join','align','buffer','admit','reopen','shear')):
            rmap[r['group']][r['env']]=r
    for g,v in sorted(rmap.items()):
        if len(v)!=8:continue
        win=[k for k,x in sorted(v.items())if x['passed']]
        l.append(f"| {g} | {len(win)}/8 | {joined(win)} | {v[906]['door_deg']:.2f}° | {v[908]['door_deg']:.2f}° |")
    l+=['','resume 首版存在张口累加，只保留已落盘的实现诊断。reopen 使用非累积偏置。route 首版变量冲突未出具回执，由 buffer 独立重跑。seat 组有开门首拍参考不连续，仅列工程诊断，不作为控制优劣证据。entry 修正连续性后独立计分。align 改变接近姿态，首轮在 906、908 后选取部分方案，未完成的组合不计作八起点成绩。','',
        '## 2　机身分配','',
        '每 100 ms 计算 0.5 s 实测进度、限制下可达角速度和机身动作。bodygeom 是本轮使用同一可行性框架去掉进度项的对照，与历史原版几何控制不同。']
    compare_table(rows,[('已见 901–908',901,908),('新起点 1201–1208',1201,1208)],['bodygeom','bodyroll','bodyyaw','bodylift','bodyall'],
        '顺序为去进度项、仅纵向、纵向加偏航、再加升降、再加俯仰。加入自由度后允许重新选其他通道。',l,record)
    l+=['','### 固定其余参考，移除指定动作','',
        '先重算原轨迹并验同轨，再按原时钟保持纵向和偏航速度及其积分目标。手臂与轮腿稳定环仍实时闭环。设定耗尽后新增请求归零。仅用于事后解释，不属于可部署的自主版本。','',
        '| 同状态比较 | 去除项 | 保留 → 移除 | 终角 ° | 原计划耗尽 |','|---|---|---:|---:|---|']
    for v in sorted(rows,key=lambda q:q['id']):
        if v['group']not in ('flat','noheight','nopitch'):continue
        q=allrows[v['case']['reference']]
        l.append(f"| {v['env']} {v['profile']} | {v['group']} | {int(q['passed'])} → {int(v['passed'])} | {q['door_deg']:.2f} → {v['door_deg']:.2f} | {'是' if v['exhausted']is not None else '否'} |")
    l+=['','## 3　推门的整合控制与前拉迁移','',
        '五组沿用完全相同的机身策略、扰动、初态与抓稳前缀。旧 1001–1008 仅考察整合后有无退化，不计作新样本。松手反馈只允许延迟松手。']
    compare_table(rows,[('后推 15°，1301–1308',1301,1308),('后推 25°，1311–1318',1311,1318)],['mix0','mix1','mix2','mix3','mix4'],
        '顺序为基础组、平面让位、让位加五步插值、仅反馈松手、三模块同时启用。',l,record)
    if (D/'noInterp.done.json').exists():
        designs=read(D/'noInterp.design.json')
        reused=set(designs['reuse'])
        assert len(reused)==26 and len(designs['fresh'])==38
        a=[]
        for r in rows:
            if r['group']!='mix4' or not 1301<=r['env']<=1318:continue
            if r['id']in reused:
                assert r['substep']['n']==0
                b=r
            else:
                b=allrows[r['id'].replace('mix4-','noInterp-')]
                assert b['case']['env']==r['case']['env'] and b['prefix']==r['prefix']
            a.append((r,b))
        assert len(a)==64
        gain=[f"{r['env']}-{r['profile']}" for r,b in a if r['passed'] and not b['passed']]
        loss=[f"{r['env']}-{r['profile']}" for r,b in a if b['passed'] and not r['passed']]
        l+=['','### 事后补充插值消融','',
            f"保持让位和反馈松手，去掉位置插值时严格完成 {sum(b['passed']for r,b in a)}/64。完整组合为 {sum(r['passed']for r,b in a)}/64。加回插值新增成功 {joined(gain)}，退化 {joined(loss)}。复用 26 个从未启用插值的条件，只补做 38 次。"]
        record['noInterp']=dict(reused=26,fresh=38,gain=gain,loss=loss,off=sum(b['passed']for r,b in a),on=sum(r['passed']for r,b in a))
    compare_table(rows,[('冻结的前拉迁移 1401–1408',1401,1408)],['testFixed','testJoint','testHold','testGate'],
        '四法为旧固定路径、旧联合分配、新抓持与推进但不切换机身策略、完整门控。1401–1408 在旧八例开发后重新抽取，使用相同扰动范围。单独统计，不能把同母起点的四种后继当作四个独立样本。',l,record)
    compare_table(rows,[('卸载恢复版本独立迁移 1501–1508',1501,1508)],['extraBase','extraStart','extraNew'],
        '旧联合版、相同预置抓深和卸载准备的参考版、在 908 持续案例筛出的 shear4。后两者抓稳前缀相同，旧联合只匹配开局和物理参数。未触发时两新版本必须同轨。',l,record)
    l+=['','## 4　随机动态载荷关门','',
        '六个既有真实握持状态各自分出九种后继。控制器不读计划时序和载荷。固定速度、含延迟和噪声的原柔顺、同观测条件加进度误差预测三法并排。严格成功包含正关门接触功、双指、限力与最终退离。','',
        '| 载荷 | 固定 / 原反馈 / 预测 | 各法完整分母 | 实际加载条数 | 峰力中位 N |','|---|---:|---:|---:|---:|']
    names=['fixed','soft','predict'];cs={}
    for tag,z in groups:
        tallies=[sum(x[g]['strict']for x in z.values())for g in names]
        exposed=[sum(x[g]['exposed']>0 for x in z.values())for g in names]
        peaks=[round(statistics.median(x[g]['peak_N']for x in z.values()),3) for g in names]
        cs[tag]=dict(strict=tallies,exposed=exposed,peak_N=peaks)
        l.append(f"| {tag} | {' / '.join(map(str,tallies))} | {len(z)} | {' / '.join(map(str,exposed))} | {' / '.join(map(str,peaks))} |")
    record['closure']=cs
    if groups:
        l+=['','| 闭门配对 | 完成 / 条件 | 比固定新增 | 相对固定退化 | 共同成功数 | 共同成功峰力差中位 N |','|---|---:|---:|---:|---:|---:|']
        for m in names:
            pairs_all=[(tag,k,v['fixed'],v[m])for tag,g in groups if tag!='none'for k,v in g.items()]
            if not pairs_all:continue
            gain=[str(i)+'-'+tag for tag,i,a,b in pairs_all if not a['strict'] and b['strict']]
            loss=[str(i)+'-'+tag for tag,i,a,b in pairs_all if a['strict'] and not b['strict']]
            delta=[b['peak_N']-a['peak_N'] for _,_,a,b in pairs_all if a['strict'] and b['strict']]
            l.append(f"| {m} | {sum(b['strict'] for _,_,a,b in pairs_all)}/{len(pairs_all)} | {joined(gain)} | {joined(loss)} | {len(delta)} | {round(statistics.median(delta),4) if delta else '—'} |")
    l+=['','### 事后增加闭门目标退让','',
        '同一组时序下，增加不超过 0.23° 的臂参考退让。沿用原柔顺估力与速度控制。受载组与零载回归分开。','',
        '| 条件 | 已齐 | 原柔顺 → 退让 | 新增 | 退化 |','|---|---:|---:|---|---|']
    for label in ['loaded','none']:
        z=[(r,q)for r,q in relief if (r['job']['wave']['kind']=='none')==(label=='none')]
        if not z:continue
        id_of=lambda r:str(r['job']['root'])+'-'+r['job']['wave']['kind']
        gain=[id_of(r)for r,q in z if r['strict']and not q['strict']]
        loss=[id_of(r)for r,q in z if q['strict']and not r['strict']]
        l.append(f"| {label} | {len(z)} | {sum(q['strict']for r,q in z)} → {sum(r['strict']for r,q in z)} | {joined(gain)} | {joined(loss)} |")
    record['supplemental_closure']=len(relief)
    l+=['','### 908 事后分解','',
        'shear4 在观察原失败后从 8 个版本中选出。分解使用相同握持状态与真实的早期受阻过程，11.732 秒前要求接触记录相同。fixed 类型的参考重播只用于归因，不能当作新起点。','',
        '| 版本 | 整程且双指连续 | 终角 ° | 开启时长 s | 峰力 N | 参考耗尽 |','|---|---:|---:|---:|---:|---|']
    for v in sorted(rows,key=lambda x:x['group']):
        if v['env']==908 and v['profile']=='sustain'and v['group'].startswith(('split','shear')):
            l.append(f"| {v['group']} | {int(v['passed'])} | {v['door_deg']:.3f} | {.002*v['open_steps']:.3f} | {v['peak_N']:.3f} | {v.get('exhausted') is not None} |")
    l+=['','none 为无扰动回归，rise 为渐增后突撤，reverse 为途中反向，assist 为助推，late 为晚到，double 为双脉冲，sharp 为陡增，sustained 为较长阻挡，ripple 为周期波动。各次从同一分叉恢复，不能视为独立整程开关门。','',
        '## 证据范围','',
        '仿真开发使用已知几何、门角和门速，动力学估力带有模型假设。每个母起点的不同外载后继并非独立样本。只出现移动或激活信号不能证明该动作是成功所需。','',
        '[主线方法与交接](https://github.com/kaiwen123-yang/dog-and-arm/tree/main/reports/iros_20261216C)']
    l+=['','### 原八例全部载荷后继','',
        '只有满足每种后继八个起点、共 32 个条件的整组版本才能进入下表。整程列不扣短暂缺指，严格列要求开启期双指连续。不同抓取准备的成绩按初始条件配对。','',
        '| 控制器 | 无载 | 持续后渐撤 | 突撤 | 反向 | 整程 | 严格 |','|---|---:|---:|---:|---:|---:|---:|']
    def oldlaw(tag):
        parent=P('../iros-dynamic-20261216/receipts')
        out=[read(p) for p in sorted(parent.glob(tag+'-pull60-90[1-8]-*.json'))]
        assert len(out)==32
        return out
    record['old_all']={}
    for g in ['joint1','joint3','bodygeom','bodyroll','bodyyaw','bodylift','bodyall','admit','shear4']:
        full=oldlaw(g) if g.startswith('joint') else [v for v in rows if v['group']==g and 901<=v['env']<=908]
        if len(full)!=32:continue
        assert len({(v['env'],v['profile'])for v in full})==32
        ns=[sum(v['pass_strict']and not v['off_fingers'] for v in full if v['profile']==pr)for pr in ('quiet','sustain','release','reverse')]
        record['old_all'][g]=dict(profiles=ns,strict=sum(ns),full=sum(v['pass_strict'] for v in full))
        l.append(f"| {g} | {ns[0]} | {ns[1]} | {ns[2]} | {ns[3]} | {sum(v['pass_strict']for v in full)}/32 | {sum(ns)}/32 |")
    flat=[r for r in rows if r['group']=='flat']
    if flat:
        flips=[x['id']for x in flat if x['passed']!=allrows[x['case']['reference']]['passed']]
        early=sum(x['exhausted']is not None for x in flat)
        l+=['',f"固定参考后移除两项腿姿的 flat 组已有 {len(flat)} 个配对，{len(flips)} 个严格成败变化，{early} 个在原时钟用完后继续执行。变化项为 {joined(flips)}。"]
    l+=['','### 进度不足是否引起真实动作','',
        '| 组别 | 已核验 | 切换或附加恢复 | 比较版本 | 相同摘要 |','|---|---:|---:|---|---:|']
    for g,other,col in [('testGate','testHold','handoff_to_allocator'),('extraNew','extraStart','recovery_trigger')]:
        a=grouped(rows,[g,other])
        if not a:continue
        changed=sum(v[g][col]is not None for v in a.values())
        same=sum(v[g]['digest']==v[other]['digest']for v in a.values())
        l+=[f"| {g} | {len(a)} | {changed} | {other} | {same} |"]
    l+=['','原姿态消融中 flat 是去除升降和俯仰，noheight 只去升降，nopitch 只去俯仰。实际非零控制量需要另看逐次命令，触发不意味着完整流程受益。']
    s=io.StringIO()
    w=csv.writer(s);w.writerow('stage id task slot profile group passed strict_continuous reason angle peak_N gap_mm margin_rad open_steps steps digest'.split())
    for x in sorted(allrows.values(),key=lambda r:r['id']):
        w.writerow([x['phase_label'],x['id'],x['task'],x['env'],x['profile'],x['group'],int(x['pass_strict']),int(x['passed']),x['failure'],x['door_deg'],x['peak_N'],x['tcp_mm'],x['arm_min_rad'],x['open_steps'],x['steps'],x['digest']])
    put('cells.csv',s.getvalue());put('analysis.md','\n'.join(l)+'\n');put('analysis.json',record)
    print(time.strftime('%F %T'),n,len(allrows),len(close),steps,'final',final,flush=True)
    if final:
        assert len(allrows)==sum(read(D/(g+'.done.json'))['received']for g in read('phases.json')['opening'])+6+2+len(read(D/'resume.aborted.json')['accepted'])
        put('delivery/final.json',dict(receipts=len(allrows),close=len(close),n=n,steps=steps,training=0,
                 masks=read(D/'clamp.done.json')['received'],stages=phases,local_time=time.strftime('%F %T')))
def loop():
    last=None
    while True:
        v=read('phases.json')
        finish=v['frozen'] and all((D/(g+'.done.json')).exists()for g in v['opening']+v['separate'])
        stamp=(len(list(P('receipts').glob('*.json'))),len(list(C.glob('fresh*.json'))),len(list(P('extra/relief').glob('fresh*.json'))),len(list(D.glob('*.verified.json'))),finish)
        if stamp!=last:
            report(finish);last=stamp
        if finish or '--now'in sys.argv:return
        time.sleep(55)
if __name__=='__main__':
    with P('report.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        loop()
