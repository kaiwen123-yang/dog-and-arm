"""Render a developer-facing extract from collected evidence; offline and deterministic."""
from collections import Counter
from statistics import mean
from pathlib import Path
import json
E=Path(__file__).resolve().parent
D=E/'evidence'
def load(name):return json.loads((D/(name+'.json')).read_bytes())
def display(x):return '、'.join(f'{a:.4f}' if a is not None else '无' for a in x)
def calculate():
 all_rows=load('episodes')
 panels=['reference','motion','environment','mixed']
 names=['原名义','仅携臂变化','仅门参数变化','两者均变']
 data={k:v for k,v in all_rows.items() if k.startswith('domain-')}
 lines=['# IROS-D004 执行数据报告','', '所有结果来自 D54 的原生仿真。每个方向和目标角使用 1 个训练根、1 个域内开发根。未见动作另用 4 个开发根。实际进入情况以表内分母为准。多次改变同根的命令和门参数会增加轨迹数。物理根数保持不变。','',
 '## 原生采集与提前许可','', '| 数据组 | 物理根 | 轨迹 | E4 | E5 | E6 | E7 | E12 | 早许可 | 物理步 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 counts=Counter()
 for split in ('train','dev','shift_dev'):
  for phase in ('nominal','single','mixed_subset'):
   seq=[r for r in data.values() if r['split']==split and r['config']['stage']==phase]
   if not seq:continue
   roots={v['root'] for v in seq}
   counts[split]+=len(seq)
   stages=[sum(int(r['events']>=i) for r in seq) for i in (4,5,6,7,12)]
   early=sum(bool((r['entry'] or {}).get('early')) for r in seq)
   lines.append('| '+' | '.join(map(str,[f'{split} / {phase}',len(roots),len(seq),*stages,early,sum(r['physics_steps'] for r in seq)]))+' |')
 lines+=['','E12 属于采集时的 K 及其动作变体。所有学习模型只在记录上估力，均未参与发令。早许可按原生日志在 E2 前发出伸臂许可计。','',
 '## 统一的估力训练预算','', '| 组别 | 轨迹 | 窗口 | 训练根 | 更新 | 重载核对 | 64 个锚点最大误差 |','|---|---:|---:|---:|---:|---:|---:|']
 for panel,name in zip(panels,names):
  source='nominal' if panel=='reference' else panel
  paths=[f'force-{source}-train-{seed}' for seed in (4101,4102,4103)]
  if not all((D/(k+'.json')).exists() for k in paths):continue
  rr=[load(k) for k in paths]
  assert all(z['training_updates']==3584 for z in rr)
  checks=[q for r in rr for q in r['reload']['verified'].values()]
  assert len(checks)==21 and all(q['verified_steps']==512 and q['exact'] for q in checks)
  pp=rr[0]['training_plan']['parents']
  assert all(r['training_plan']['parents']==pp for r in rr)
  assert len({p['root'] for p in pp})==4
  lines.append(f"| {name} | {len(pp)} | {rr[0]['train_windows']} | 4 | 10,752 | 21/21 | {max(q['delta_max'] for q in checks)} |")
 lines+=['','每种网络、每个种子使用 512 次 AdamW 更新，批大小 128，按训练窗口有放回抽样。数据量和重复抽样比例随训练组改变。独立训练种子均为 4101、4102、4103，结果按此顺序排列。均值与 P95 先对相同开发窗计算，表中的三种子均值取算术平均。','']
 for text,seq in [('名义开发', [('nominal','名义')]),('同一混合开发集',list(zip(panels,names)))]:
  if not all((D/f'force-{p}-summary.json').exists() for p,n in seq):continue
  first=load('force-'+seq[0][0]+'-summary')
  lines+=[f"## {text}的三维力误差",'',f"共 {first['n_roots']} 根、{first['trajectories']} 条轨迹、{first['windows']} 个窗口。每个控制拍估计刚完成的 20 ms 区间所受合力。传感器前 16 拍按统一历史预算排除。行驶未接触窗以速度大于 0.05 m/s、接触前连续 80 个物理子步无门力划分。带载窗要求先前连续 80 个子步处于转门或保持阶段。",'',
  '| 训练组 | 方法 | 行驶 >0.5 N 窗口 | 带载向量均差 N | 带载 P95 N | 带载均差按种子 N |','|---|---|---:|---:|---:|---|']
  for panel,name in seq:
   report=load('force-'+panel+'-summary')
   assert report['windows']==first['windows'] and report['trajectories']==first['trajectories']
   by=report['by_group']
   for model in ['zero','analytic','body1','body5','body9','body17','arm9','direct9','clock']:
    if model in ('zero','analytic') and panel!=seq[0][0]:continue
    mov=by['moving'][model];loadm=by['loaded'][model]
    a,b=[u.get('by_seed',[u]) for u in (mov,loadm)]
    values=[v['vector_mean_N'] for v in b]
    nums='、'.join(str(v['over05']) for v in a)
    lines.append(f"| {name if len(a)>1 else '固定参照'} | {model} | {nums} / {a[0]['n']} | {mean(values):.4f} | {mean(v['vector_p95_N'] for v in b):.4f} | {display(values)} |")
  lines+=['',f"带载计 {by['loaded']['analytic']['n']} 窗。body1 使用单拍神经输入和两状态解析量，arm9 同时去除机身通道和解析角加速度。clock 是任务与模板时钟对照。",'']
 if (D/'force-comparison-summary.json').exists():
  lines+=['## 持续合力超阈的时间偏差','', '取合力连续 3 拍超过 0.5 N 的首拍。相对于真实区间均力的同一判定，正数为滞后，负数为提前。孤立的早期触发另记。以下三种子共用 36 条轨迹，计数仅为模型与轨迹的配对次数。','',
  '| 训练组 | 方法 | 有真值起点 | 未触发 | 提前 / 同拍 / 延后 | 延迟最大值 ms | 有过较早触发 |','|---|---|---:|---:|---:|---:|---:|']
  for panel,name in zip(panels,names):
   histories=[row['onset'] for seed in (4101,4102,4103) for row in load(f'force-{panel}-eval-{seed}')['delay_by_trajectory'] if row['onset']]
   for model in ('analytic','body5','body9','arm9'):
    if model=='analytic' and panel!='reference':continue
    rr=[q[model] for q in histories if q[model]['eligible']]
    vals=[q['delay_ms'] for q in rr if not q['missed']]
    counts=[sum(v<0 for v in vals),sum(v==0 for v in vals),sum(v>0 for v in vals)]
    lines.append('| '+' | '.join(str(v) for v in [name if model!='analytic' else '固定参照',model,len(rr),len(rr)-len(vals),' / '.join(map(str,counts)),max(vals,default=None),sum(q['pretrigger'] for q in rr)])+' |')
  lines+=['','该时刻描述持续合力越过阈值，与首次指垫接触不等同。带载和未接触各自的误报、方向误差与分根结果见相应的逐种子文件。','']
  r=load('force-comparison-summary')
  lines+=['## 配对后各根等权的带载误差变化','', '以每个开发根内所有带载窗求均值，再对四根等权汇总。表中为相对于名义训练的误差下降量，单位 N。正数表示误差降低。交互项为两者一起改变的下降量减去各自单独改变的下降量。','',
  '| 模型 | 仅携臂变化 | 仅门参数变化 | 两者均变 | 交互项 |','|---|---|---|---|---|']
  for model in ['body5','body9','arm9','direct9']:
   rr=r['measures']['loaded'][model]
   lines.append('| '+model+' | '+' | '.join(display([u['root_mean_N'][k] for u in rr]) for k in ('motion','environment','joint','interaction'))+' |')
  lines+=['']
 if (D/'shifteval-summary.json').exists():
  r=load('shifteval-summary')
  lines+=['## 未见动作组合','',f"核对 16 个中阻计划，实际 {r['executed']} 条，独立根 {r['independent_roots']} 个，去重后 {r['unique_traces']} 条。直接重载名义与混合权重，未再训练。几何、视觉与驱动延迟都无偏移。",'']
  if 'body9' in r:
   lines+=['| 动作 | 带载窗 | 解析 N | 九帧名义训练 N | 九帧混合训练 N | 各根等权改善 N |','|---|---:|---:|---|---|---|']
   for name,v in r['body9'].items():
    m=v['loaded'];a=m['analytic']
    if a['n']:lines.append(f"| {name} | {a['n']} | {a['vector_mean_N']:.4f} | {display([u['vector_mean_N'] for u in m['nominal']])} | {display([u['vector_mean_N'] for u in m['mixed']])} | {display([u['equal_root_gain_N'] for u in m['paired_gain']])} |")
   lines+=['','novel_combinations 汇总低姿外侧制动和高姿内侧渐增加载。动作分量能否实测分离要同时查看独立动作复核。该聚合与上面的单动作行共用数据。','']
 lines+=['## 记录口径','', '四个旧 K 根只用于 ABC 选择。其余为新采开发材料。每个正式分组以同一物理父场景划分，速度和真实接触仅作标注与评估。完整矩阵的几何、传感、驱动等参数没有全部实施，本次 1,920 行完整条件的执行计数为 0。']
 if (D/'verify-domain-domain_audit.json').exists():
  tr=load('verify-domain-domain_audit')
  rows=tr['rows']
  sets=[a for a in rows if a['variant']!='nominal']
  carry=[a for a in sets if a['arm'] in ('low_carry','high_carry')]
  lines+=['','## 实测动作和支撑复算','',
   f"复算 {len(rows)} 条独立签发的轨迹，共 {tr['independent_roots']} 个新场景根。每条轨迹的模型、计划、命令、传感器、门参数和裁判事件均与回执核对。携臂变化通过 {sum(bool(a.get('arm_verified')) for a in carry)}/{len(carry)} 条，判据包括实际关节变化、按路径长度归一后的差异和手端高度变化方向。",
   '',f"全轮支撑建立之前最多 {max(r['initial_unsupported_steps'] for r in rows)} 个物理子步未全部支撑，此后合计 {sum(r['subsequent_unsupported_steps'] for r in rows)} 个子步未全部支撑。带载时未全部支撑共 {sum(r['loaded_unsupported_steps'] for r in rows)} 个子步。相对各自直接对照，新增提前许可 {sum(r['early_added'] for r in sets)} 条，支撑退化 {sum(r['supported_regressed'] for r in sets)} 条。"]
 return '\n'.join(lines)+'\n'
if __name__=='__main__':
 body=calculate()
 (E/'results.md').write_text(body,encoding='utf8')
 print(len(body))
