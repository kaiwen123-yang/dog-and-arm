# 从第一套单门实验到移动拉门基线，哪些证据能沿用

2026 年 12 月 15 日晚，按 [主线 b2184fee](https://github.com/kaiwen123-yang/dog-and-arm/tree/b2184feeee2113142f57daafd4f4b5ef7a49301c) 及各执行提交复核。只重算已保存的数据。未训练、未推进物理仿真、未运行实机。

**已有三种可以复用的能力。** 老 P6 固定站位能在已知几何下完整操作。固定臂支线已经做过主动关门。12 月 15 日的新基线证明带载移动与手臂调节可以同时执行。三项的机器人、状态输入或接触过程不同。当前最值得验证的是，面对不同的门和握持状态，机器人能否选对何时驻车、何时调姿、何时滚动，以及何时改变分工。

## 1　主动关门已有可用的物理参照

[固定臂开关同回合判定](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/results/piper_desktop/cycle_20261202/attempt_01/judge.json)中的 18 项是**一个回合、开关各九项事件**。逐项比对 [原始 500 Hz 数组](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/results/piper_desktop/cycle_20261202/attempt_01/physics.npz) 的 SHA-256 与裁判登记，连续记录 71,340 步。62.18 秒从开门切换到关门时门角 60.03764°，TCP 距把手 **761.23 mm**，两个指垫的法向力均为零。关门前经历第二次接近和抓持。[原速视频](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/results/piper_desktop/cycle_20261202/attempt_01/simulated_open_close.mp4)

从各自抓持确认结束步起，至保持确认结束步前，按每指法向力大于 0.01 N 复核。[本次复算](desk.json)使用同一段连续仿真，未拼接两次运行。

| 固定臂 | 双指同时有载 / 全部子步 | 较弱指法向力最低值 | 净门力峰值 | TCP 距把手最大值 |
|---|---:|---:|---:|---:|
| 开门 | 17,819 / 17,819 | 1.366 N | 5.776 N | 3.945 mm |
| 重抓后关门 | 21,342 / 21,342 | 1.711 N | 4.687 N | 4.680 mm |

[原关门方法](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/deployment/piper_desktop/prepare_close.py)对已知门弧设计 42 秒参考，起止各 2 秒平滑变速。[失败记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/reports/PIPER_DESKTOP_SIM_CLOSE_20261202.md)中未插值版 57 个超力步均落在更新后的首个 2 ms。插值后仍需修正抓取位置才能完成。这与[高阻拉门的命令相位问题](../../high_diagnosis.md)相呼应，支持优先检查实发指令与接触力时序。两个实验的平台和伺服不同，不能直接迁移增益或将关联视为同一因果机制。

建议先从移动拉门达到目标且仍握持的状态接续，保留 qpos、qvel、驱动器状态、积分器与估计历史，验证减速、换向、主动关门、稳定和脱离。另测放手退臂后重新抓持关门，复用[原固定臂判据的事件结构](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/config/piper_desktop_close_judge.json)。同时从同一门状态放手测自由回摆，比较关门进度、接触方向和制动，避免把自行回落算为主动控制。固定臂 0° 附近的成功不涉及锁舌、开锁或移动机身。

## 2　时间线与剩余问题

早期原件逐项入口见[历史全表](../../early.md)。本次重新用 [history_audit.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/review/history_audit.py) 从 MM10 执行树读 219 个对象，237,130,793 字节，结果与[历史计分表](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/review/history_audit.json)逐字段相同。以下只列能改变当前试验设计的转折。按各轮原生判据给分，开发起点、训练回合、条件后缀与独立确认分列。

| 日期与版本 | 核验结果 | 对当前工作的影响 |
|---|---|---|
| 11 月 15–21 日，P0–P6 | 单自由根装配，固定基座接触，自由轮行，最后形成 P6。复查 [P6 逐案表](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/p6/rail_bridge_front60_v2_20261120T133724Z/conditions.csv)，前拉 60° 与背推 25° 各 20/20，按开启时长与双指时长之差换算均无缺失子步 | 前拉 20 次 J5 最小余量均在**释放期**。开门段改善关节余量，不保证松爪和撤臂改善。原 P6 用[真实门角、铰链和把手位置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L39-L48) |
| 11 月 21–25 日，B0 与 SuperMimic | [监督及参考混合整程](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_FULL_TASK.md)两侧各 9/20。标准流程至 u10000，跨 15 个节点的完整评测 0/52，39 条先遇站位漂移或驶近、停稳、预抓超时 | 分段成功、参考驱动成功和从头学习成功分别计分。接触案例不足以衡量导航和交接 |
| 11 月 25 日至 12 月 2 日，MM01–05 | MM01/02 两支均未停稳。MM03 纯学生主段 23,400 次，14 种初态，抓持 80 次，开门一次，整程零。MM04 五组共 0/540，MM05 公开冻结 0/300 | 训练覆盖集中，后段极少。新增优化前先保证真实失败后继、短终止、历史和动作记录有效 |
| 12 月 3–10 日，MM06–08 | MM06 观察姿态改线后工程 120/120，新域学习组到达 0/300。MM07 两种特权策略各停稳 300/300，抓持均为零。MM08 P6-v2 资格 256/256，教师接管 96/96，学生给定停稳后 3,744 次未到达 | 驶近技能可用，停车后如何接续仍有缺口。给定状态后缀不能代替自然停车接续 |
| 12 月 10–11 日，MM09–10 | MM09 交接按裁判 126/128，真几何 125/128，估计与模板 2/128。只给真平移与只给真航向，停稳分别 29/32、4/32。MM10 特权教师与混合各确认 512/512，压力组分别 254/256、252/256，纯学生从头 0/4,224 | 控制上界和机载观测的差距很大，须保留相同动作接口下的真几何、估计几何与纯学生三组 |
| 12 月 11 日，MM11 | [规格](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/config/mm11_dag.yaml)明确 execution 为 specification_not_training。[计分板](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/results/mm11/SCOREBOARD.md)中 J1–J5 均待验收 | 六线是计划。后续在同一未满分父策略上比较监督纠偏、切断模型梯度和保留梯度 |
| 12 月 12–14 日，RZ、D001–006、P6-DR01、COORD | 准确几何的 RZ 128/128。控制干预在部分高阻条件有效，学习估力的独立闭环作用尚未稳定出现。下节另列 | 同一动作历史与信息条件下比较，避免将模块调用、控制改变、任务收益混为一项 |
| 12 月 15 日，移动推拉 | [90 号](../../pull90.md)和[高阻](../../high.md)已经能带载后退配合手臂。旧 COORD 的原站小幅调姿和新轮动实验分开 | 需要对比强驻车、固定移动与观测驱动分配。安静门的铰链阻力随机化无法代替突加、突卸外力 |

## 3　D001–006 真正改变结果的条件

以下数字来自[逐组复算](desk.json)。E12 表示原流程完整通过。配对比较按请求任务、起点和参数对应。

| 轮次 | 复核 | 有效解释 |
|---|---|---|
| [D001](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/IROS-腿臂协同开门/训练协同/首批核验.json) | H2 替换几何估计的 8 对闭环，6 对不变、2 对退化 | 近站定位误差变小仍需检验夹持后的偏移和整程 |
| [D002](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/IROS-腿臂协同开门/训练协同/D002配对复核.json) | G→K 开发 4→9/12，新组 5→9/12，分别新增 5 和 4，均未丢原成功 | 夹爪预置、逆解与进度共同变化。两组 K 剩余失败均集中在高阻拉 15°、高阻和中阻拉 25° |
| [D003](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/IROS-腿臂协同开门/训练协同/D003/D-summary.json) | 同 8 根无扰均 6/8，两种扰动各由 0/8 提至 6/8 | 撤回复测在接触前有用，仍剩带载保持问题 |
| [D004](https://github.com/kaiwen123-yang/dog-and-arm/blob/f4b79f5507c9636a18528af0fda0c188befd23fb/reports/iros_d004/evidence/abc_gate.json) | 七个 A/B/C 组合中六个改变全部 12 条，C 改变 8 条。合计 80/84 次动作变化，成败翻转 0 次，各 6/12 | 已改变动作，尚无任务增益。单列估力训练与离线指标 |
| [D005](https://github.com/kaiwen123-yang/dog-and-arm/blob/686562f2a25ce3cb04f872b9d9ea509d5f6ab101/reports/iros_d005/evidence/25ablation.json) | Refined 16→19/24。拉门 12 条与解析、仅臂、去轮速版本逐案一致，均 9/12。固定计时 6/12 | 该组支持反馈相对固定计时的局部价值，无法分配给特定网络或轮动 |
| [D006](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/evidence/20panel.json) | K、Refined、Policy 为 18、20、21/24。Policy 与 Refined 的推门 12 条和拉 15° 六条轨迹摘要全部相同 | [任务路由](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/plans/20panel.json)只在拉 25° 更换方法。有效新比较是两根三档的 4→5/6，另 18 条检验回归 |

D006 的 [11 组消融](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/evidence/21ablate.json)中，完整版、去轮速、去预调、卷积、TX9、计时替代累计量的失败集合都只有 45 号高阻。去腿版本额外丢了 41 高阻和 41、45 中阻。仅臂版还可通过两个中阻，在此配置上，**保留轮动却撤去腿部姿态修正**比两者都撤去更差。不能由此断定任何轮动都有害。消融同时去掉了提前和带载通道，仍需按阶段拆开。

换至[两个新起点的交叉试验](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/evidence/22domain.json)，Refined→Policy 的 49 号为 8→4/12，53 号为 4→10/12，合计仅净增 2。高、中、低阻分别 0→4、4→8、8→2，各 8 个条件。**低阻退化应成为选择性移动控制的直接验收项。** 各根四种变体共享起点，不能凭这两个根估计人群平均收益。

## 4　12 月 14 日为什么看起来做了很多，仍难以归因

重读 [COORD 全部 684 份矩阵回执](https://github.com/kaiwen123-yang/dog-and-arm/tree/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts)，按任务、起点、载荷、随机化和实验组匹配。门控仅臂 GA 与联合 GE 分别 80、81/118，只有 45、46 的持续阻力获益和 47 的反向载荷退化。对照见[机制审查](../../mechanism.md)，其中冷启动回退、门控后实发状态未回写仍会干扰归因。

新增[两因素复算](coord.json)取推 25° 的 60–63 四个起点，每根助力、突卸和持续三类载荷。GE 固定名义物理时，加传感偏差、噪声和延迟前后均 6/12。固定随机物理时，前后均 10/12。只变传感的 **24 对同前缀、全程摘要全部改变，成败一对也未改变**，峰力差绝对值最大 0.158 N。改动物理时，两种传感设置下各有 6 个救回、2 个退化，开门前摘要全部已不同。

[物理处理](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/experiment.py#L30-L38)同时改变站位、门参数、轮地和指垫摩擦。服务器现存结果无法分出哪个因素造成变化。下一批保留完整流程，又从同一已握持快照将后续附加负载单独分叉。几何、支撑参数须从物理一致的初态生成，不在接触状态下强改几何。比对换向前的接触余量、每指法向力与实际轮速，再核对最终任务。

## 5　长期学习的两个可定位断点

从 [MM10 批次回执](https://github.com/kaiwen123-yang/dog-and-arm/tree/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/batches)筛出 8,448 条纯学生记录，33 包、同一批 128 个起点、两种入口。[本次复算](mm10.json)

1. **抓持最好的包在驶近时失去支撑。** K1901/u131072 从已停稳状态可抓持 67/128。从头跑，128 条全部在驶近的第 50–125 个 2 ms 步结束，首败均为 wheel_support_or_tilt。终止倾角 0.53°–2.16°，均未达到 [5° 判据](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml#L26-L32)。据[原裁判](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/learning/multimodal/judge.py#L68-L111)，触发的是连续 100 ms 未能满足四轮同时支撑。无法由此指定同一车轮持续离地或确定控制原因。首先对比开头 250 ms 的臂与底盘各自命令、执行器输出和轮载，再做教师单通道替换。
2. **进过 5 mm 范围与稳定到位差得很远。** 给定停稳状态，每个起点允许事后从任意包挑最好结果。拉 25° 共 32 个起点，最近距离达标 15 个，正式到达 6 个，抓持 5 个，片段通过 4 个。拉 15° 对应为 29、27、22、22 个。推 15° 和推 25° 各四项均为 32 个。这一宽松覆盖帮助定位缺口，不能作为某个策略的分数。

[plant10.py 的 dwell5_ms](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/plant10.py#L250-L255)累加全轨迹的区内时间。[到达判据](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/learning/multimodal/judge.py#L123-L148)则要求在站位范围内连续 60 ms。核对 D54 留存的 K1901/u65536 两份 motion.npz，摘要均匹配 Git 回执。033 号累计 62 ms，分为 8 和 54 ms。044 号累计 122 ms，分为 10、28、4、28、12、10、30 ms。两条原判失败正确。后续模型选择单列最长连续时间与区内速度，避免把反复穿过误认为停得住。

## 6　发布与复算边界

- [恢复清单](../476503110.tsv) 544 项分别对应 [542 份 MM07 回执](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/results/multimodal/mm08_20261210/storage/release-receipts.json)和 [B0 两卷](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm08_20261210/storage/b0-restore-check.json)，名称、大小、摘要全部匹配。MM07 回执覆盖 5,180 个成员。
- [IROS 清单](../479398782.tsv) 中两个索引与 Git 文件的大小和 SHA-256 一致，[早期索引](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261212/source-index.json)含 22 卷、935 个成员、50 个别名。[D004–006 索引](https://github.com/kaiwen123-yang/dog-and-arm/blob/b2184feeee2113142f57daafd4f4b5ef7a49301c/reports/iros_20261214/d004-d006-index.json)含 96 卷、5,742 个成员、579 个别名。118 卷逐条匹配资产编号、名称、大小和摘要。两个索引内部全部别名均指向已列出的实项，不能重复算作更多轨迹。
- 这是回执和恢复路径审查。没有再下载全部压缩卷、校验卷内每一数组或重建全部环境。留存的 MM10 物理数组能直接解释上述连续时间缺口，回执不含这些逐步数据。仅因回执已推送而删除它们会损失复核能力。

[recheck.py](recheck.py) 在完整仓库根目录可按下列方式复算。脚本依赖 Python 和 NumPy。部分克隆需分别指向已有相应 Git 对象的仓库，默认禁止自动下载。MM10 最后一个参数为服务器原运行的 jobs 目录，省略时不读取两份留存的逐步数组。JSON 里 01 表示原失败改成功，10 表示原成功改失败。D004 的六列依次为动作改变数、条件数、旧版通过、新版通过、救回、退化。

```bash
root=reports/iros_20261215/review
python -B "$root/history/recheck.py" desk . "$root"
python -B "$root/history/recheck.py" mm10 . /root/autodl-tmp/mm10-replan-20261211/jobs
python -B "$root/history/recheck.py" coord .
```
