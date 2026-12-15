# 开门控制的直接对照和待验证假设

2026-12-15，北京时间。服务于 IROS 开门研究和后续多模态自主移动操作。以下将论文报告、仓库所见和下一轮提案分开。论文百分比只用于解释原文，未在 M1 上复现。

## 最值得先解决的一个问题

**同一段阻力历史下，等到能判断门会继续受阻还是突然卸载，是否已经来不及靠机身补救？** 若手臂来得及，先用仅臂反馈。若手臂可用行程、夹持方向或速度即将不足，考察在两种后继尚不可区分时，机身提前做少量调姿，能否同时保住两种后继。对持续反向力矩且必须放手的任务，先验证接触结束后门本身能否满足终点要求。

[COORD-02 的实现](https://github.com/kaiwen123-yang/dog-and-arm/tree/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261214/coordination)有三个具体缺口。

1. **何时可以改变动作。** `prediction.py::Forecast.first` 的候选在前两拍共享，从第 3 拍起给撤力分支不同参考，等价于在局部预测模型中假定 40 ms 后可以区分。实际 `experiment.py::roots` 给估力通道增加 0–3 拍延迟，最大 60 ms，另有聚合、滤波、触发和执行过程。预测器并未直接获得未来撤力标签。问题是预测假定的辨识时刻尚未与实测对齐。即时本体速度也可能先提供线索，不能把 60 ms 当全部观测共同的下限。
2. **机身是否真的出力。** `body.py::Allocator.allocate` 用升降、俯仰、横滚分配参考，`summary54.py::read_one` 的 body_frames 计的是姿态请求。应对齐请求、限幅后命令、实测机身、臂补偿后的手端残差，最后再看门扇。只有请求发生，不能判断实际贡献。G 系列冻结基线的初始状态、滤波历史和最终实发预算要先与对照配平。
3. **哪些状态可在部署时获得。** `contact_ik.py::arc` 固定了门轴坐标，`sense.py::MomentumWindow` 使用仿真惯性与驱动力项，`engine.py` 和上游 P6 仍有阶段或几何依赖。把额外控制器的输入限制好，只覆盖了整条链的一部分。先用共同 P6 前端比较控制机制，替换门轴、阶段和驱动代理后另计部署候选结果。不能将两层成绩合并。

## 昨日引用中需要更正的不确定性

2026-09-03 首发，09-04 修订的 [FWBC-VLA: Force-Aware Whole-Body Compensation for Contact-Rich Loco-Manipulation，v2](https://arxiv.org/html/2609.03889v2) 在论文内部有两处数字冲突。已核对 [PDF 第 6 页表 2、3](https://arxiv.org/pdf/2609.03889#page=6) 与[第 7 页正文](https://arxiv.org/pdf/2609.03889#page=7)。

| 项目 | 表中 | 正文 | 本项目引用原则 |
|---|---:|---:|---|
| 门操作 Manipulate | 64% | 56% | 昨天的文献笔记取自正文。引用时保留冲突，或省去该项 |
| 增加机身补偿后的四项均值 | 65% | 59.5% | 表中四项 60、72、52、76 的算术均值为 65%。原始试次无法由此核定 |
| 带闭门器的推动，只有力接口 → 再加机身补偿 | 0% → 52% | 增加 52 个百分点 | 一致，可以说明在这套设备和任务里，机身补偿的收益随负载变化 |

该文使用关节力矩残差与身体补偿，控制链含 VLA 和 WBC。最值得复用的是固定力接口后分开测有、无闭门器。P6 原站调姿、目标角保持及退离与原文穿越不同。文中受力条件也不能当作本项目 6 N 约束下的基准。

## 直接竞争与控制方案

日期按 arXiv 首版，链接指向原文或作者论文页。表中“摘要”表示此处判断仅依赖作者摘要。当原文同时报告多种任务，只转述被引用的部分。

| 原文与核查位置 | 已公开的机制与实验 | 我们可以复用的对照与边界 |
|---|---|---|
| 2026-09-12 [Force-Aware Reinforcement Learning with Hybrid Sensorless Force Estimation for Wheeled-Legged Loco-Manipulation](https://arxiv.org/html/2609.13779v1)，§IV-C、图 6 | 轮腿平台用广义动量、接触约束投影和时序残差估力，低层策略按轴切换力位模式。上层状态序列调整方向和移动命令，实机展示弹簧门 | 加一套随门旋转的分轴力位反馈，公平匹配机身动作范围。该文门任务是展示，阀门和擦拭的定量结果不能当作开门成功率。无腕力计加腿臂协调已有先例 |
| 2024-09-07 [Learning to Open and Traverse Doors with a Legged Manipulator](https://arxiv.org/pdf/2409.04882#page=5)，§3.2、4.3、5.2，[CoRL 论文页](https://proceedings.mlr.press/v270/zhang25g.html) | 特权教师训练，带噪本体和门外感知输入的循环学生。去掉门型估计损失对训练影响有限。实机失效包括解锁不足和 AprilTag 延迟 | 比较相同学生有无估计头，并对外感知增加时间偏移。能从隐藏变量读出门型不代表更能操作。保留角度、解锁、退离与穿越的不同分母 |
| 2025-04-12 [DoorBot: Closed-Loop Task Planning and Manipulation for Door Opening in the Wild with Haptic Feedback](https://tx-leo.github.io/data/ICRA2025_DoorBot.pdf#page=4)，ICRA，§III-D、图 4 | 用肘关节电流变化判断解锁停止和推拉方向，结合夹爪阻力选择重试。实测对象包括 20 扇未见门 | 先试低成本的关节残差、开合量与时序门控。Piper H 有效电流字段、频率和标定须单独核实。仿真驱动力不自动等于设备的电流测量 |
| 2026-01-04 [Online Estimation and Manipulation of Articulated Objects](https://arxiv.org/html/2601.01438v1)，共享自主实机试验 | 视觉给运动先验。抓住却施力不动时用力因子调整机构估计，发生位移后加入运动学。实机由人指定抓点，使用腕部力传感器 | 比较固定几何、仅运动估计、受阻时再加入残差证据。停住也可能是静摩擦或夹持打滑，应保留歧义。该文没有给本机实现自动抓点和无传感器力辨识 |
| 2023-08-17 [Versatile Multi-Contact Planning and Control for Legged Loco-Manipulation](https://arxiv.org/pdf/2308.09179#page=6)，图 3 及相邻段落 | 在预建模环境中搜索接触时序和全身动作。文中拉门方案包含用足临时支撑、手从把手切换到门面。实机图 3 展示的是推门 | 单夹爪持续夹持的物理边界需要单独检查。若必须借助门面或足支撑，作为另一个任务协议评价，原任务失败仍保留 |
| 2026-09-18 [FORTE: Task-Adaptive Force Capability Optimization for Mobile Manipulators](https://arxiv.org/abs/2609.21497)，摘要 | 用任务力不确定集合与剩余力多面体的有符号距离衡量能力，加入全身优化。验证以举升、持物为主 | 比较关节行程、方向出力和二者联合。没有可靠驱动力边界时只称作运动余量或模型代理，不能声称手端能稳定施加指定的力 |
| 2026-05-03 [Optimizing Trajectory-Trees in Belief Space: An Application from Model Predictive Control to Task and Motion Planning](https://arxiv.org/pdf/2605.01860#page=8)，MPC 部分 | 单次分支轨迹树的 MPC 使用下一个规划周期可辨的近似，只执行分支前控制。与文中后续任务规划的观测模型要分开 | 加固定分支时刻的同约束基线。预测中容许下一步区分两种载荷并不能保证观测链能做到 |
| 2026-05-21 [Branch-Stochastic Model Predictive Control for Motion Planning under Multi-Modal Uncertainty with Scenario Clustering](https://arxiv.org/pdf/2605.22600#page=5)，§4.3、5 | 用预测模式轨迹的动态时间规整距离自适应估计分支时机，并与固定两拍分支对照。实验为公路仿真 | 在本机用实际观测历史的可分性，比较固定两拍和动态时机。以接触后可撤回量、执行延迟和双指保持为增量。自适应分支本身已有先例 |

## 近几周的论文如何改实验

| 原文与核查位置 | 值得借鉴的机制 | 执行建议和不能外推之处 |
|---|---|---|
| 2026-12-11 [CLAMPS: Trans-Dimensional Uncertainty Calibration for Contact-Rich Tasks](https://arxiv.org/pdf/2612.17805#page=3)，定理 1 | 通过模式内距离和局部椭球处理不同维度的接触状态，按组校准误差 | 自由接近、单侧接触、双指承载、卸力分组报告覆盖、拒绝与宽度。同一轨迹的相邻窗口相关，不能直接用其数量宣称满足可交换条件 |
| 2026-12-10 [Informing the Base Policy with Manipulator State for Coordinated Quadrupedal Loco-Manipulation](https://arxiv.org/pdf/2612.16279#page=7)，表 1、4 | 传递手端剩余位移三分量、模长和可操作性，训练时另加分档奖励。表 4 移除模长后成绩明显改变 | 固定控制骨干和训练预算，单换五维消息与双向余量。当前 C 仅为启发式标量版本，无法代表论文训练方案。原任务是动态抓取 |
| 2026-12-10 [Reflexshield: force-estimated action blending for compliant humanoid control](https://arxiv.org/pdf/2612.16264#page=2)，方法、图 3 | 冻结名义策略，用本体历史估力，根据身体部位和关节分配动作权重。实机演示顺应及撤力恢复 | 用同一热启动历史比较硬切换、连续混合和零权重。零权重时应逐步核对实发。文中下肢顺应带运动命令限制，演示不能替代受阻开门验收 |
| 2026-12-10 [DexReach: GPU-Accelerated, Task-Driven Whole-Body Grasp and Contact-Aware Motion Generation with Online Safety Filtering](https://arxiv.org/abs/2612.17331)，摘要 | 手部抓稳能力在接上手臂 IK 后可能变化。作者做全链姿态复核、批量线性规划和受扰动后继 | GPU 批量筛抓前偏置、臂姿、身体姿态及撤回路径。原生物理仿真仍须复验，保留一部分筛掉的候选来估计误拒。多指手的力闭合条件不直接用于平行双指 |
| 2026-12-08 [Contact-Informed Visuomotor Interface: Learning Force-Vision Fusion in Image Space for Contact-Rich Manipulation](https://arxiv.org/pdf/2612.13510#page=4)，方法，12 月 10 日修订 | 固定图像和接触开关，用配对力矩历史监督教师响应差，蒸馏到视觉路径 | 长期线先问固定图像换力历史会不会换动作，再去原生环境检验结果。离线强换信号只能检验依赖性，不能当作真实的物理干预 |
| 2026-12-07 [Feasibility Over Force: A Friction-Cone Wrench Representation for Tactile Dexterous Manipulation](https://arxiv.org/pdf/2612.10615#page=4)，图 1、表 I | 由接触几何和近似摩擦锥求沿任务方向的归一化可用力旋量。表中是相同早期预算下的配对仿真 | 分开记录沿门弧出力、双指法向承载和滑移余量。无触觉阵列时，接触点与摩擦系数只放在离线诊断，不能把归一化能力写成实际牛顿数 |
| 2026-12-07 [WorldTruth: Benchmarking Failure Fidelity in Robotic World Models](https://arxiv.org/abs/2612.11851)，摘要 | 单独考察真实执行失败却被模型模拟为成功，按接近、抓持、运动协同等阶段分类 | 长期世界模型评估提前脱开、门回弹、夹偏越界等失败的漏报与时刻误差。原文的视觉生成分数不能替代本项目动力学验证 |
| 2026-12-02 [ActiveMoMa: Distilling Verified Active Recovery for Efficient Agentic Mobile Manipulation](https://arxiv.org/pdf/2612.03729#page=8)，图 5、附录 | 从学生失败状态复演教师、学生和网格候选，保留可恢复、无已验证恢复及证据不足样本 | 对 MM10 类交接和开门偏夹问题，在真实访问的失败前状态比较继续、提前调姿、减载和重新接近。有限选项均失败仅表示已试候选未救回，不构成物理不可行证明 |
| 2026-12-01 [Knowing When to Yield: An Anatomy of Runtime Failure Alarms for Chunked Diffusion Policies](https://arxiv.org/pdf/2612.02664#page=5)，表 1、§5 | 终止早晚会影响监测指标。作者用保持长度的置换和固定决策时刻评价，报警后盲目重采样未显示明确净收益 | 给只看时钟、只看速度、只看力和联合版本同一可决策前缀。另做报警后接管的真实成败对照。触发者成绩不替代全部起点成绩 |
| 2026-11-29 [Pose Estimation for Peg Insertion from Proprioceptive and Haptic Feedback via Learned Contact-Conditional Measurement Models](https://arxiv.org/pdf/2611.39633)，表 III | 同时预测运动、力与条件协方差，根据观测似然更新粒子假设 | 在几何偏差、摩擦和突卸难以区分时，比较固定与随接触状态变化的观测噪声。插孔几何和载荷与门不同，精度不能移用 |
| 2026-11-28 [Hold Before You Step: The Information Requirement of In-Place Push Recovery on Force-Sensorless Humanoids](https://arxiv.org/pdf/2611.38538#page=5)，图 3、§VI–VIII | 固定决策律，分开注入观测延迟、误差和执行延迟。四个估计器中三个的可恢复边界可用进入控制的延迟解释，另一个反映早期误差符号的重要性 | 首选借鉴。测卸载后首次正确判断、首次实发和实际生效，按早期方向错误分层。G1 特定倒立摆关系和力阈值不适用于门 |
| 2026-11-27 [RT²C: Closing the Tactile Feedback Loop in Real-Time Chunking for Dexterous Manipulation](https://arxiv.org/abs/2611.38170)，摘要 | 新动作块到达时重放推理期间遗漏的触觉纠偏，减少交接跳变 | 在 P6 交接时重放或持续维护同一基线滤波状态，比较首次不同的实发。这里适配的是历史对齐思想，P6 没有原文的扩散动作块接口 |
| 2026-11-20 [FoRe: A Force-Guided Framework for Autonomous Grasp Recovery in Vision-Language-Action Models](https://arxiv.org/abs/2611.27011)，摘要 | 用力反馈和抓取命令共同决定是否前进，专门从失败状态训练重试策略 | 以双指承载证据和手爪动作决定是否允许切到开门。若协议不许中断抓持，重试单列，不能覆盖首次失败。吸盘与平行夹爪判据不同 |
| 2026-11-18 [Hierarchical Admittance-Impedance Control for Mobile Manipulator Load Transfer](https://arxiv.org/pdf/2611.24771#page=8)，§4.3 | 在手臂工作区边缘把一部分平移交给底盘，余量分给手臂。行李搬运试验还有载荷回正 | 作为简单剩余动作分配对照，给它与联合版本相同的姿态权限。原文允许底盘平移、偏航，本项目驻车时必须限制这些自由度 |
| 2026-11-18 [Phantom Success, Silent Failure: Auditing the Success Checkers of Simulated Manipulation Benchmarks](https://arxiv.org/pdf/2611.25179#page=3)，方法 | 用可构造的反例测试裁判，再由多视角判断是否真的符合任务 | 测开到角度却提前脱夹、放手后被门带走、手端附近但单侧接触、保持完成后门自行回弹。原判与物理诊断并列，其他基准的缺陷不等于 P6 已有同类错误 |
| 2026-11-17 [Learning Accurate End-Effector Trajectory Tracking with Inertial Feedback for a Quadruped Manipulator](https://arxiv.org/pdf/2611.22695#page=4)，方法 | 末端 IMU 加残差学习，用实测运动检验关节和基座估计未解释的偏差。任务保留名义姿态与支撑配置 | 仿真先比较由关节估计的 TCP 与真实运动的误差。末端 IMU 是额外传感条件，不能把机身 IMU 当作同等输入，也不能据此推断接触下机身动作有效 |

## 由上述工作导出的最小判别实验

**第一步，先确定失败是否还能改。** 复演同一物理起点时一并恢复滤波、队列、积分、已发送动作、伪随机状态和阶段机。测试不干预的后缀能否复原原结果。用原先失败和成功的起点做开发诊断，留新门机构和独立起点做确认。按物理起点切分，禁止同根不同后继跨训练与测试。

**第二步，逐时检查机身介入价值。** 在每个开发快照固定此前所有动作，分别尝试原臂、改良仅臂、简单工作区分配、与仅臂等预测预算的联合分配。持续受阻、撤力和反向助力各自由同一快照生成。先跑无机身动作的强对照，包括相同的预测与触发，再移除机身。不能只用 GA 对 GE 判断机身效应。若快照恢复无法做到逐步一致，则从起点完整复演到动作分歧前，再分叉。

**第三步，比较辨识时刻和最后可修正时刻。** 离线用真事件时间对齐。在每个分支只给策略当时可用的观测。记录第一次达到预置识别条件的时刻、控制器首次发出有用差异的时刻、夹爪或机身第一次可测响应。单列未检出、误报、早期判反。对同一物理起点，在等间隔网格推迟首次允许改指令的时刻，每个时刻均复演两种后继。列出能使两种后继均通过的所有时刻及最后一个时刻。可行集合可能不连续，先画全曲线，避免默认单调。若用的是允许发指令的最晚时刻，不再重复扣掉已经包含在仿真中的执行延迟。

[这批结果的具体检验顺序](mechanism.md)宜从 45 号持续受阻开始。无机身分配也能过，适合隔离预测作用。再测 46 号持续受阻，保留简单几何分工 GB 和无预测 GD。最后用 47 号反向助力检查是否因过早或过晚撤回指令而退化。三者均为见过结果后挑选的开发例，不能作为独立确认。

**第四步，决定是否值得提前调姿。** 对照始终共享参考、固定两拍后分支、按开发集估计的可区分时间分支、可见真实分支时刻的诊断上界。各组共用预测时域、动作范围、运算预算与原判据。真值上界不参加主排名。预测和预算应作用于经过触发混合、限幅和下游跟踪后预计能兑现的指令。若预测时域内仍不能辨认，不给控制器假定的后续瞬时自由度。若仅臂足够，以接近原位、用时、超调和力峰尾部决定是否还有独立收益。

**抓点改变的边界。** 优先在首次闭爪前，按可见把手区域选择抓点和手腕预姿，验证该抓点能否持续保持到退离。夹住后只能把不丢失接触的微调纳入原任务。重新张爪、换抓点或先让门靠住其他部位另开恢复协议，报首次成功、含重试成功和额外用时。2026-12-10 的 [REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation](https://arxiv.org/abs/2612.16579)（摘要）把继续、总是换抓、按需换抓三者用后续任务表现比较。其验证对象是仿真多指手和工具，不能由此推定双指能带载换抓。

**第五步，落到真实输入约束。** 保持门相对几何的初始视觉估计及其不确定性，限置信任已核对时戳和传感来源的关节、机身 IMU、夹爪及命令历史。可靠双侧接触且有位移时才用手端轨迹更新门切向。静止且受力时，同时保留方向错误、静摩擦未克服和滑移假设。用遮挡、延迟、驱动力代理偏差和未见机构检查误触发。接触标签、门轴精确坐标、力矩程序、未来分支和裁判相位仅用于仿真、训练监督与离线诊断。若某项信息仍由上游名义控制器读取，整程继续标为工程对照。

**能够推翻假设的结果**包括以下三种。机身提前或滞后都没有改变独立起点上的可恢复集合，此时降低机身部分优先级。相同预测预算的仅臂方法达到同等效果，此时贡献限于手臂反馈或更低代价。新调姿只改善开发个案、使拉门或反向助力退化，此时保留分场景失败，不提出统一增益。世界模型长期线可复用动作分叉，先考察能否预报哪项动作会新增失败，再评估模型梯度是否值得接入策略。

## 检索记录

截至核查时，[cs.RO 新公告](https://arxiv.org/list/cs.RO/new)最晚为 2026-12-14。重新读取 [11 月前 2,000 条](https://arxiv.org/list/cs.RO/2026-11?show=2000)、[余 170 条](https://arxiv.org/list/cs.RO/2026-11?skip=2000&show=2000)和 [12 月 1,131 条](https://arxiv.org/list/cs.RO/2026-12?show=2000)，三份页面内容的 SHA-256 与[昨日检索记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261214/search.json)一致。沿用昨日 315 个标题命中，补检近期条目的 delay、latency、inertial、disturbance、tactile、contact、posture、articulation、grasp 等词，并按开门、观测更新、分支时间等主题追查早期资料。这里只列对下一步有具体影响的论文。索引条目数不代表精读篇数，预印本不视为已经过同行评审。网页、摘要和正文核查未覆盖所有版本，也没有复跑外部论文。
