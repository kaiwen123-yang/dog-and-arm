"""Publish paired scores in the evidence branch. No imports of simulation code."""
from pathlib import Path as P
from statistics import median
from collections import Counter
import sys,json,fcntl,time,subprocess as sp
def read(s):return json.loads(P(s).read_bytes())
def put(s,t):
    p=P(s);tmp=p.with_suffix('.next')
    if p.exists() and p.read_bytes()==t.encode():return
    tmp.write_bytes(t.encode());tmp.replace(p)
profs={'all':'合计','quiet':'无外载','sustain':'受阻渐撤','release':'突撤','reverse':'反向'}
def join(v):return ' / '.join(str(x) for x in v)
def ids(v):return '、'.join(str(a)+' '+profs[b]for a,b in v) or '无'
def score():
    a=read('analysis.json')
    z=read('delivery/xy_panel.checked.json')
    x=read('delivery/components.checked.json') if P('delivery/components.checked.json').exists()else None
    h=read('extra/handover/progress.json')
    smooth=read('delivery/substep.checked.json') if P('delivery/substep.checked.json').exists() else None
    done=smooth and a['complete'] and z['complete'] and x and h['n']==104 and P('delivery/closed.json').exists() and P('delivery/handover.checked.json').is_file()
    l=['# 动态外载、机身分配与松手时机','',
    ('物理和配对已经结算，原始数组的发布还需通过 Git 对象核验。' if done else '阶段报告。只纳入已通过配对核验的条件，后续自动更新。'),
    '各项均为已知门几何的仿真开发实验。四种外载共享起点，使用重复观察，不将执行条数当作独立样本量。','',
    '## 六种控制与分配方式','',f"机身主表完成 {a['joint']}/576 条，{a['roots']} 个母起点。各行依次列整程、整程且双指连续、纵移峰值超过 5 mm 的条件数。力信号参与估计和控制的权限随方法改变。",'',
    '| 控制 | 整程 | 连续 | 纵移 | 无载 / 渐撤 / 突撤 / 反向 |','|---|---:|---:|---:|---:|']
    for j,k in enumerate(['原站','固定移动','几何分配','联合分配','去新增估力','仅纵向']):
        r=a['tables']['all']['joint'+str(j)]
        l+=[f"| {k} | {r['full']}/{r['n']} | {r['continuous']} | {r['body_moved_5mm']} | {join(r['by_profile'])} |"]
    l+=['','## 25° 后推的平面让位','',
    '同一受限机身策略。完整响应由径向估力修正和切向速度跟随组成，共用门速与受载历史构成的触发器。零响应保留原反馈。先冻结零与完整两组，再在已看到部分结果后补单项。','',
    '| 条件 | 配对 | 零响应 → 完整 | 双指连续且整程 | 同轨 |','|---|---:|---:|---:|---:|']
    for p,t in profs.items():
        r=z['summary'].get(p)
        if r:l+=[f"| {t} | {r['n']} | {r['old']} → {r['new']} | {r['old_cont']} → {r['new_cont']} | {r['same']} |"]
    r=z['summary']['all']
    l+=['',f"新增成功 {ids(r['gain'])}。新增失败 {ids(r['loss'])}。下面的峰力是整条记录的峰值。超力停止后没有记录后续过程，不把早停当作完成任务后的力峰。",'',
        '| 反向起点 | 关闭 / 启用峰力 N | 关闭 / 启用整程 |','|---|---:|---:|']
    for r in z['pairs']:
        if r['profile']=='reverse':
            l+=[f"| {r['i']} | {join([round(r[t]['peak'],3)for t in ('old','new')])} | {join(['过' if r[t]['full'] else '败'for t in ('old','new')])} |"]
    if x:
        assert z['complete'] and x['n']==64
        l+=['','### 分量解释','',
            '每列沿用同一门速门控。径向单项只去掉切向的速度位移输出，仍会间接使用门速。四组增益在本组内不再调整。','',
            '| 条件 | 零 / 径向 / 速度 / 完整 | 四法同轨 |','|---|---:|---:|']
        for p,t in profs.items():
            q=x['table'][p];rr=z['summary'][p]
            assert q['n']==rr['n'] and q['full'][::3]==[rr['old'],rr['new']]
            l+=[f"| {t} | {join(q['full'])} | {q['same']}/{q['n']} |"]
        l+=['','| 反向起点 | 零 / 径向 / 速度 / 完整的峰力 N | 各组整程 |','|---|---:|---:|']
        for q in x['cases']:
            if q['profile']=='reverse':
                l+=[f"| {q['slot']} | {join([round(t,3)for t in q['peak']])} | {join(['过'if f else '败'for f in q['full']])} |"]
    else:l+=['','独立分量消融待核验，复用以上两组。']
    if smooth:
        assert smooth['n']==32
        l+=['','### 关节参考分步执行','',
            '检测到平面参考首次超过 0.01 mm 后，在每次更新后的五个 2 ms 步中线性插值六轴手臂位置，保留瞬时偏置补偿。事后处理沿用同样本，复用两个原条件。','',
            '| 条件 | 零响应 / 原让位 / 让位加插值 | 整程且双指连续 |','|---|---:|---:|']
        for p,t in profs.items():
            q=smooth['summary'][p]
            l+=[f"| {t} | {join(q['full'])} | {join(q['continuous'])} |"]
        w=smooth['window']
        if w:
            l+=['',f"三组均有反向后 0 至 90 ms 完整窗口的 {smooth['window_n']} 对，门力总变差中位数依次为 {join([round(t,3)for t in w['tv90']])} N。最大相邻步变化的中位数为 {join([round(t,3)for t in w['largest']])} N。该时间窗按原失败最早终点选取，不代表整程稳定性。"]
    l+=['','## 15° 后推与松手交接','',
        '920 只用于提出机制。原联合在四种载荷通过 2/4，增加固定等待和反馈放手均通过 4/4。以下只看 1101–1108 晚到载荷起点，按三法齐全的整组统计。保持时间差限三组均已完成保持者，故另列有效分母。','',
        '| 条件 | 每法条件 | 原 / 固定 / 反馈 | 整程且双指连续 | 可比 | 固定 / 反馈保持时间增量中位 s |',
        '|---|---:|---:|---:|---:|---:|']
    for p,t in profs.items():
        if p not in h['table']:continue
        q=h['table'][p];v=q['hold_delta_s']
        l+=[f"| {t} | {q['n']} | {join(q['success'])} | {join(q['both'])} | {q['comparable_hold']} | {join([round(r,3)for r in v[1:]]) if v else '—'} |"]
    cases=[q for q in h['cases']if q['id']!=920]
    l+=['','| 至少一法未完成 | 原 / 固定 / 反馈保持时间 s | 原 / 固定 / 反馈判决 |','|---|---|---|']
    for q in cases:
        if all(q['passed']):continue
        l+=[f"| {q['id']} {profs[q['profile']]} | {join([v if v is not None else '—' for v in q['hold_s']])} | {join([v or ('过'if ok else '关节余量')for v,ok in zip(q['last'],q['passed'])])} |"]
    l+=['','反馈根据之前六个已结束的估力窗口决定是否允许松手，不清除原稳定性和超时限制。提前在开门或保持阶段失败的起点保留在整程分母。与固定等待相比，应同时考虑新增成功、退化和耗时。','',
        '## 主动关门','',
        '8 个新开门起点中 6 个进入关门。全身联动完成 6 个，驻车完成 0 个。后续在相同的 6 个有效分叉上实施动态阻挡，固定 2.4 N·m 条件由 5/6 提高到 6/6，六次峰力均下降。该修正是在观察到失败之后开发的。','',
        '[方案与记录](https://github.com/kaiwen123-yang/dog-and-arm/tree/main/reports/iros_20261216B)']
    put('extra/overview.md','\n'.join(l)+'\n')
    print('joint',a['joint'],'xy',z['n'],'components',bool(x),'release',h['n'],'done',bool(done),flush=True)
    if done:
        put('extra/summary_done.json',json.dumps(dict(joint=a['joint'],xy=z['n'],components=x['n'],handover=h['n'],substep=smooth['n'],records=1394,training=0))+'\n')
    return bool(done)
def run():
    with P('rollup.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None
        while True:
            inputs=[P(k)for k in ('analysis.json','delivery/xy_panel.checked.json','delivery/components.checked.json',
                'extra/handover/progress.json','delivery/closed.json','delivery/handover.checked.json','delivery/substep.checked.json','src/mechanism.py')]
            stamp=tuple(p.stat().st_mtime_ns if p.exists()else None for p in inputs)
            if stamp!=last:
                if inputs[-1].exists():sp.run([sys.executable,'-B','src/mechanism.py'],check=True)
                if score() or '--once'in sys.argv:return
                last=stamp
            time.sleep(27)
if __name__=='__main__':run()
