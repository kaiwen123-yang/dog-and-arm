# 与现有算法的距离和优先对照

检索截至 2026 年 12 月 14 日。先检索机器人直接近邻，再检索部分可观测控制、物理可行域、联合策略、动作效应学习和约束优化。近期工作包含预印本。以下按已公开的方法机制比较，未独立重现论文中的性能。检索不能证明首创。

## 控制主线

| 已有论文 | 已经涉及的内容 | 本项目怎样构成更严格的检验 |
|---|---|---|
| [Karayiannidis 等，未知门的自适应力与速度控制](https://www.csc.kth.se/~ccs/Publications/syroco12a.pdf) | 开门中的约束方向与力、速度调节 | 同一输入与执行权限，加入自适应分轴控制，不和弱固定轨迹单独比较 |
| [Constraint-Decomposed Impedance Control，2026](https://arxiv.org/abs/2610.16316) | 从策略采样的运动方向分布求允许和受限子空间，设置阻抗 | 只做切向与径向阻抗拆分不够。比较保留夹持和退出可行性时是否需要提前介入 |
| [Zeng 等，轮腿臂无末端力传感器控制，2026](https://arxiv.org/abs/2609.13779) | 混合估力、残差、按轴力位控制、全身强化学习和开门验证 | 给同一估计器和同样动作权，比较当前估力控制与未来可纠偏性控制 |
| [Safe Whole-Body Loco-Manipulation，2026](https://arxiv.org/abs/2603.02443) | 模型与学习结合的全身力响应，Reference Governor 与速度估计 | 需要同权限制、同样延迟、同样动作幅值的联合控制基线。原文机器人有腕部力矩传感器，比较需说明输入差别 |
| [FORTE，2026](https://arxiv.org/abs/2609.21497) | 将任务方向的力能力、可操作性等放入移动机械臂全身轨迹优化 | 可操纵度和力多面体是强对照。拟议问题强调在信息到来前后，哪些纠偏方向仍可持续实施 |
| [Orsolino 等，Feasible Region](https://arxiv.org/abs/1903.07999) | 将执行器限制纳入支撑可行域 | 支撑域本身属于已有基础。M1 需明确滚动、速度环、滑移和原站约束 |
| [Wang 等，带任务优先级切换的全身 MPC](https://wbmpc.github.io/static/pdfs/paper.pdf) | 底盘与臂的整体预测优化和任务优先级切换 | 比较同预测时域、相同约束和相同计算预算的集中求解 |
| [Informing the Base Policy with Manipulator State，2026-12-10](https://arxiv.org/abs/2612.16279) | 传递末端剩余位移、大小、可操作性，并配合分档奖励 | 直接对照“状态向量”和“未来约束对可实现机身动作的敏感性”，验证哪些额外量真正有用 |
| [Javdani 等，决策区域判别](https://proceedings.mlr.press/v33/javdani14.pdf) · [Koval 等，接触前后策略分解](https://personalrobotics.cs.washington.edu/publications/koval2015pomdp.pdf) | 为行动而辨识、利用接触和分阶段决策均有基础 | 把待辨识对象从精确门阻力缩小到纠偏动作需求。需比较简单的接触触发策略、已知分叉时刻的场景控制 |
| [Generalized Benders 分解加速混合 MPC](https://arxiv.org/abs/2406.00780) | 子问题、对偶切平面和热启动 | 不能把优化技术改名当贡献。求解器需回到相同问题的集中解校对 |

**可能有价值的差异**是把实际执行延迟和可观测证据到达时刻共同放进手臂可纠偏范围，检验相同终端任务下的抓前计划如何改变之后能否纠正。相同信息的多阶段鲁棒 MPC 也可能已有相同能力。如果它在同预算下实现相同表现，论文必须进一步缩窄到可解释的简化、计算效率或新的实验规律。

## 学习主线

| 已有论文 | 已覆盖的思路 | 需要新增的证据 |
|---|---|---|
| [Fu 等，Deep Whole-Body Control](https://proceedings.mlr.press/v205/fu23a/fu23a.pdf) | 统一策略，给臂和腿混合操作与移动优势 | 保持两个边缘动作分布固定，比较仅改变联合配对与改变两侧边缘的增益 |
| [RoboDuet](https://arxiv.org/abs/2403.17367) | 运动和操作策略协作 | 双 actor 和双 critic 本身没有足够区分度 |
| [CoPPO](https://proceedings.neurips.cc/paper/2021/hash/de73998802680548b916f1947ffbad76-Abstract.html) · [COMA](https://arxiv.org/abs/1705.08926) | 协调策略步长与反事实信用分配 | 除去单侧作用，按当前物理可行图的配对自由度更新。需要和联合 PPO、优势混合、反事实基线实测比较 |
| [AgentMixer](https://arxiv.org/abs/2401.08728) · [Multi-Agent Imitation Learning with Copulas](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/former-websites/2021/wp-content/uploads/2021/07/sub_179.pdf) | 学习相关联合策略以及将边缘行为与依赖关系分开建模 | 固定边缘的概念已有先例。需要显示执行约束改变支持图时的可识别作用及真正的样本效率 |
| [Eisenberger 等，隐式 Sinkhorn 微分](https://arxiv.org/abs/2205.06688) | 矩阵缩放及隐式梯度 | 不是本项目原创数学。研究点是同一物理可行图能否联合约束表示、更新与因果检验 |
| [SomaForce-Cross，2026-12-02](https://arxiv.org/abs/2612.03218) | 力方向与幅值表征、动作历史和全身残差 | 以同动作和受力输入比较仅预测力、直接动作残差、显式交叉响应预测 |
| [Wrench-ACT，2026](https://arxiv.org/abs/2609.37552) · [TacForeSight，2026](https://arxiv.org/abs/2606.11184) | 力控制动作和预测触觉先验 | 直接用动作查询、多模态交叉注意力或加力预测头不是充分创新。可用信号与传感器权限必须配平 |
| [Counterfactual Quotient Models，2026](https://arxiv.org/abs/2608.22092) · [AD-WM，2026](https://arxiv.org/abs/2609.30264) | 同步反事实、消除公共项和学习动作可区分性 | 应证明去除单侧主效应后保留的配对量在执行器约束下额外改变决策。加性世界模型和普通动作条件模型都要比较 |
| [DiffGR00T，2026](https://arxiv.org/abs/2611.32665) | 经世界模型和冻结执行器向上游 VLA 回传执行损失 | 需验证接触切换附近的真实方向，比较同父策略、同预算、切断模型梯度和不切断梯度 |
| [Learning Structured Locomotion References，2026](https://arxiv.org/abs/2610.24779) | 学习结构化参考，交由优化式全身控制器执行 | 不能将“学习参考接 WBC”直接写为方法创新。需要具体说明投影保留什么、消除什么 |

**审稿人最强的质疑**。集中式普通策略本来也能学任意配对，投影和边缘约束是否人为限制性能？必须保留无约束联合策略作为强对照，先在相同物理样本数下看增益，再增加预算观察是否只是样本效率优势。在策略已近确定性时，配对空间可能趋于零，方法应回退而非制造无效随机化。

