from pathlib import Path as P
import json
base=P(__file__).parent
v=json.loads((base/'activity.json').read_bytes())
q=v['summary']
x=q['all']
assert x['n']==len(v['phases'])*12
def triple(arr):
    return ' / '.join('—' if a is None else str(round(a,5)) for a in arr)
labels=dict(all='全部',pull60='前拉 60°',push25='后推 25°',push15='后推 15°')
l=['# 分配器实际上调用了多少腿部自由度','',
    '[统计脚本](activity.py) · [每次运动、命令与摘要](activity.json) · [分配实现](allocation.md) · [抓持仍在、前拉停滞的 906](pair_review/pull906.md)','',
    f"按已完整通过核验的 {len(v['phases'])}/8 批计。每个条件比较联合分配和只保留纵向分配的版本。两个版本保留同一手端代码和车身稳定环。前者还可请求偏航、升降、俯仰。分别比较 100 ms 请求、20 ms 实发命令和姿态轨迹。",'',
    '| 条件 | 配对 | 联合 / 仅纵向通过 | 联合纵移超过 5 mm | 偏航 / 升降 / 俯仰非零 | 腿 / 轮 / 臂命令有差异 | 同物理摘要 |',
    '|---|---:|---:|---:|---:|---:|---:|']
for k,n in labels.items():
    t=q[k];l+=[f"| {n} | {t['n']} | {triple(t['pass_count'])} | {t['moved']} | {triple(t['active'])} | {triple(t['changed_commands'])} | {t['same']} |"]
l+=['',f"全部 {x['ticks']:,} 个联合分配时刻中，偏航、升降、俯仰分别有 {triple(x['active_ticks'])} 个非零请求。只有 {x['n_leg']}/{x['n']} 个条件主动请求过升降或俯仰。转向也会通过支撑补偿改变腿部指令，三种动作有重叠。归零只指分配器请求，实际平衡与轮腿控制仍在工作。",'',
    '## 幅度和实际运动','',
    '下表各列按偏航角（度）、升降（毫米）、俯仰角（度）排列。每项先限定到该通道至少发过一次非零请求的条件。请求列为积分整形后的参考位姿峰值中位数，实际列对两组各自扣除开门起始姿态，再取同一公共时间段内两者之差的绝对峰值中位数。','',
    '| 条件 | 非零请求覆盖的母起点数 | 请求姿态 | 实际姿态差 |','|---|---:|---:|---:|']
for k,n in labels.items():
    t=q[k];l+=[f"| {n} | {triple(t['active_roots'])} | {triple(t['medians'])} | {triple(t['actual_medians'])} |"]
l+=['','判断请求非零的阈值为 1e−7，按各通道 m/s 或 rad/s。动作差异按任一通道实发指令之差超过 1e−6 统计，包含偏置补偿。实测轨迹采样间隔为 20 ms，可能低估峰值。实际姿态差还包括纵向运动改变产生的耦合，不能归给单个自由度。','',
    '正面意义在于确认程序确实产生了不同的物理动作。局限在于升降和俯仰的运动幅度很小，当前比较又把它们与转向一同移除。要证明腿部价值，需要同手端、同进度控制、同释放条件，分别保留轮动与转向，再单独允许升降和俯仰。先报告需要这种姿态的工作空间和接触力裕量，避免靠强制运动制造对照差异。']
(base/'activity.md').write_bytes(('\n'.join(l)+'\n').encode())
