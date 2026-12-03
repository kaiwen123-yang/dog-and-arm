# MM06 研究依据：把论文机制落到当前任务缺口

> 运行中接续修订：MM06已经启动。后续准入与研究顺序以 [MM06_OBSERVABILITY_REDIRECT_20261203.md](MM06_OBSERVABILITY_REDIRECT_20261203.md) 为准；本文原方案/研究核读保留为历史依据，不要求继续旧大预算。原registration不修改，旧结果和成本保留。

研究截至2026-12-03（北京时间）。对应[MM05结案审查](../reports/MULTIMODAL_MM05_REVIEW_20261203.md)与[MM06执行计划](MULTIMODAL_MM06_EXECUTION_20261203.md)。本次核读13篇论文的方法和相关官方实现，其中4篇为2026年稿件、2篇为2025年会议/更新版本；既检查近期方向，也回查关键算法原式。预印本身份、方法前提与本项目的推断分开记录。

## 1. 这次研究改变了什么

MM05的问题不只是roll/pitch不稳：正式RL没有保住停稳，BC偶尔抓住但在净门力/TCP边界失败，合法相机历史的信息质量也不足。因此采用六项能在同一轮结合的改动：真实有效观察、统一因果历史、稳定参考接口、每步BC约束、物理时间价值目标、来自真实学生前缀的后向课程。共同表示/接口先训练成一个新父包，再做BC/RL/CUR三方法；世界模型保留为有当前接触数据和物理方向证据的条件增强。

这不是将论文算法名叠加。主线上只保留一种在线RL配方；IQL是有明确更新额度的离线对照，AWAC和Cal-QL本轮不另起完整支线。论文中的高成功率、训练时长与额外传感器不作为本项目的承诺。

## 2. 方法、版本与迁移边界

以下是方法核读记录，不是仅看摘要的论文清单。除 WHOLE-MoMa 使用作者公开的全文 HTML 外，其余均读到原文方法段；TD3+BC 和 IQL 另核对了官方代码。PDF 在临时研究目录下载并提取文本；Ng 等的老 PDF 文本编码损坏，实际渲染阅读了第 3–4 页及 Theorem 1。文献性能数字不作为本项目的成功率预测。

| 文献 / 已核对版本 | 核读位置与核心方法 | 对本项目可借鉴 / 不能照搬 |
|---|---|---|
| **Eye, Robot**，CoRL 2025，PMLR 305；arXiv 初版 2025-06-12 | §3.1–3.3。360° 演示视频允许重渲染独立相机云台视角；先视觉搜索预训练，再用手臂 BC 预测的 FK 轨迹误差奖励注视策略。每段开头允许 30 帧观察。 | 支持先获得有用视野再动作，以及用下游动作质量评估视野。Piper 单腕相机的移动会改变机器人动力学与碰撞状态，不能只重渲染固定手臂演示轨迹。 |
| **EyeRobot 2.0**，arXiv **2610.03710v1，2026-10-02** | §3.1–3.2。先训练物体条件的立体注视伺服，冻结后训练目标选择器与 BC；动作和本体在注视相对 SE(3) 坐标系表示。 | 支持分层训练和统一相对坐标；作者明确研究本已可见场景中的精细注视。其头部双目和独立眼球运动不等于单腕 RGB-D，不能用来证明本项目不可观测。 |
| **NeuralActuator**，arXiv **2607.11734v2，2026-07-17** | §III-A/B/D、附录。九帧命令、状态、误差和遥测产生扭矩 surrogate、3D 外力、接触门及电机条件输出；外力需要标签监督，默认隐式耦合中外力头不驱动状态推进。 | 支持把误差历史当有价值输入；反驳“天然六维力觉”。扭矩 surrogate 可吸收接触效应，不能解释为可辨识物理驱动力矩。论文未在 Piper 验证。 |
| **ContactFlowFilter**，T-RO 2026；作者接受稿 **2610.29568v1，2026-10-21** | §III-C、V。从关节扭矩传感器及基座 F/T 读数先扣除自身动力学，再由 flow matching 与 PF 的双 proposal 表示接触多峰分布、滑动和增减事件。 | 支持带历史和不确定性的接触状态估计；其“本体感知”含 JTS 与基座 F/T，不能迁移成仅用关节目标误差就能得到相同结果。 |
| **WHOLE-MoMa**，arXiv **2604.12509v1，2026-04-14**，预印本 | 作者全文 §IV-A/B、V、VII。随机化 WBC 生成有好有坏的完整轨迹；IQL 学习 chunk Q，优势加权 diffusion BC；chunk 的奖励及后继按真实 H 步构造。 | 支持教师多样性和用完整后续结果判断交接质量。其 TIAGo++、关节速度动作、marker/6D 物体位姿输入不同；不能搬运“98%开门”。精确位姿噪声仍造成实机停滞。 |
| **TD3+BC**，NeurIPS 2021；**2106.06860v2，2021-12-03** | §5 Eq.3–5；官方 `TD3_BC.py` 的 `actor_loss`。每次 actor 更新同时包含 Q 项与 BC 项，Q 的绝对尺度用于无梯度归一化。 | 支持在每次 RL 更新中保护数据动作；四次无约束 Q 更新之后一次 BC 不是同一个目标。仅归一化不保证闭环不退化。 |
| **IQL**，ICLR 2022；本次核读 PDF 标注 **2110.06169v1，2021-10-12** | §4.2–4.3 Eq.5–7；官方 `actor.py`。V 对数据动作 Q 做 expectile 回归；Q 的后继是 V；actor 用指数优势权重做似然训练，代码将权重上截为 100。 | 有利于先利用合格旧数据，避免 critic 直接查询分布外 actor 动作。负优势权重仍非零；“仅正优势”是改型，不是原始 IQL。 |
| **AWAC**，**2006.09359v6，2021-04-24**（初版 2020） | §IV Eq.8–13、附录 A/B。离策略 TD critic，加上由 KL 约束推导的指数优势加权最大似然 actor；新旧数据混用。 | 可作为离线到在线的小对照；不能假定 critic 不准时优势门就可靠。原始 actor 更新没有硬 `A>0` 门。 |
| **Cal-QL**，NeurIPS 2023；**2303.05479v4，2024-01-20** | §5 Eq.5.1、附录 A。修改 CQL 对分布外 Q 的下压项，以行为参考价值设校准下界；回报到终点用于参考估计。 | 提醒检查 Q 尺度、真实回报与继续学习初期退化；不是给现有 TD3 任意加 `max` 即可。当前不建议再开一条完整 CQL 实现。 |
| **Policy invariance under reward transformations**，ICML 1999 | 第 4 页 Theorem 1：势函数奖励采用 `F=γΦ(s′)−Φ(s)`。 | 支持完整位置、航向、运动状态势函数的可审计设计。增加步罚、事件分、风险罚通常改变目标，不能统称“保持最优策略不变”。 |
| **HIL-SERL**，2024 初版，arXiv **2410.21845v3，2025-03-20** | 本次方法核读的是官网 53 页 PDF（首页 Oct 2024）的 §D.1–D.2，第 52–53 页；相对末端坐标动作，1000 Hz 阻抗内环接收 10 Hz setpoint，限制参考误差。 | 借鉴 reference limiting 及实时控制层，而不是照搬论文训练时长。人类纠正、Franka 扭矩接口等前提与本项目不同。 |
| **Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs**，ICML 2022，PMLR 162 | §4、§5.2、附录 B。分别构建 recurrent actor 与 recurrent critic；序列 replay、上下文长度与输入选择影响效果。 | 支持先补齐 critic 的历史和序列训练，而不是只增加 actor GRU。论文部分配置输入历史 reward；本项目若 reward 含真值，不能把它塞进部署 actor。 |
| **Unbiased Asymmetric RL under Partial Observability**，AAMAS 2022 | §4–5，Theorem 5.1–5.2。history-state critic `V(h,s)`/`Q(h,s,a)` 与 history value 在条件期望上匹配；单纯 state-only critic 一般不满足相同性质。 | 非对称 critic 可用训练真值，但仍应保留历史。该理论不直接保证有限神经网络和离策略实现无偏；只给出正确的价值函数定位。 |

### 原始来源

1. Eye, Robot：[PMLR](https://proceedings.mlr.press/v305/kerr25a.html)；[原文 PDF](https://raw.githubusercontent.com/mlresearch/v305/main/assets/kerr25a/kerr25a.pdf)；[官方项目](https://www.eyerobot.net/)。
2. EyeRobot 2.0：[版本页](https://arxiv.org/abs/2610.03710)；[原文 PDF](https://arxiv.org/pdf/2610.03710)；[官方方法页面](https://eyerobot2.github.io/)。
3. NeuralActuator：[版本页](https://arxiv.org/abs/2607.11734)；[原文 PDF](https://arxiv.org/pdf/2607.11734)；[作者方法说明](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html)。
4. ContactFlowFilter：[作者接受稿 PDF](https://arxiv.org/pdf/2610.29568)；[T-RO DOI](https://doi.org/10.1109/TRO.2026.3723975)；[实验室方法说明](https://irsl-robotics.github.io/research/projects/contactflowfilter/)。作者接受稿首页确认版本、日期及 DOI。
5. WHOLE-MoMa：[版本页](https://arxiv.org/abs/2604.12509)；[作者全文 HTML](https://sjauhri.github.io/whole-moma/)。
6. TD3+BC：[论文](https://arxiv.org/pdf/2106.06860)；[官方实际实现](https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py)。
7. IQL：[论文](https://arxiv.org/pdf/2110.06169)；[官方 actor 实现](https://github.com/ikostrikov/implicit_q_learning/blob/master/actor.py)。
8. AWAC：[论文](https://arxiv.org/pdf/2006.09359)；[作者项目](https://awacrl.github.io/)；[作者推导讲解](https://bair.berkeley.edu/blog/2020/09/10/awac/)。
9. Cal-QL：[论文](https://arxiv.org/pdf/2303.05479)；[官方代码](https://github.com/nakamotoo/Cal-QL)。
10. 势函数奖励：[作者托管原文](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf)。
11. HIL-SERL：[版本页](https://arxiv.org/abs/2410.21845)；[本次实际核读的官网 PDF](https://hil-serl.github.io/static/hil-serl-paper.pdf)；[项目](https://hil-serl.github.io/)。
12. recurrent actor/critic：[PMLR](https://proceedings.mlr.press/v162/ni22a.html)；[原文 PDF](https://proceedings.mlr.press/v162/ni22a/ni22a.pdf)；[官方实现](https://github.com/twni2016/pomdp-baselines)。
13. 非对称 critic：[AAMAS 正式原文](https://www.ifaamas.org/Proceedings/aamas2022/pdfs/p44.pdf)；[作者长版本](https://www.khoury.northeastern.edu/home/abaisero/assets/publications/repository/baisero_unbiased_2022.pdf)。

## 3. 文献到本轮选择的对应关系

### 3.1 观察必须改善动作依据

Eye, Robot和EyeRobot 2.0启发的是让相机运动服务下游操作，并在任务相对坐标中表达信息。本项目选择有限的真实腕部观察行为、保留空间位置信息的轻量视觉表示、失视时的因果记忆。独立头部相机可以转动而不动手，Piper单腕相机做不到；所有观察动作必须真实执行并计入原流程。[1–2]

固定同一批观察历史后比较估计误差，另看闭环停稳/抓取。never_seen的投影统计不能证明全图没有信息；可见率提升也不能代替任务成功。任务clock从新动作头完整移除，训练数据加入时间变化；图像年龄和真实dt仍保留。这个新头需要真正BC训练，不能把旧头的时间输入置零作为成功的去时钟方法。

### 3.2 执行接口和负载估计要符合现有传感器

HIL-SERL的参考限制启发我们约束期望参考与实际执行状态的距离；这里仍使用原物理PD/力限，不能据此宣称自动保证6 N。选择每关节可恢复的参考速率/加速度/跟踪差约束与防积分累积，而不是直接采纳统一delta常数。[11]

NeuralActuator支持利用命令、状态与误差历史，但其力估计依赖监督标签；ContactFlowFilter还使用关节扭矩与基座F/T传感器。本项目先将合法历史称为接触/负载风险特征，校准其支持域；不把目标角误差说成无标定六维力觉。[3–4]

### 3.3 保留已有技能要落实到每一次优化

TD3+BC的联合目标启发主线在同一次Actor更新中包含Q项和BC项；原来多次裸Q优化后补一次BC并不等价。本项目采用阶段均衡的教师/纠正样本和物理尺度归一，属于面向在线数据与新执行映射的变体，并不照搬离线论文的全部设定。[6]

IQL只用共同冻结数据做小范围价值提取对照，检查避免直接最大化分布外Actor动作是否更保住前缀。它采用expectile V、数据动作Q与指数优势似然，不硬删负优势。Cal-QL提醒检查价值校准及从旧数据继续学习时的退化，但当前不再增加一整套保守Q算法。[7–9]

世界模型的H8项也并入既有Q＋BC同一次optimizer.step。匹配对照的BC样本与Actor步数一致，额外模型反传单列。模型准入不等于以后可以去掉技能保护。

### 3.4 部分可观测任务的Q也要知道历史

循环RL及非对称RL理论支持带历史的价值函数。本轮共同表示在BC后冻结，Actor与Critic使用同一合法因果历史；Critic额外使用明示的训练物理状态和计数器，Actor导出时没有这些输入。历史hidden、归一化、执行filter与图像曝光共同保存。[12–13]

Q(history,state,action)是理论上合适的函数定位，有限神经网络、离策略回放和数值优化仍可能有误差；不称实现“严格无偏”。旧轨迹的hidden由新编码器重建，不能直接搬旧向量；新ABI恢复与旧课程入口的边界初始化分开标识。

### 3.5 长程任务的目标按真实时间定义

项目中的20ms转移使用0.99折扣，32s终点权重只有约1.04e−7。MM06用按秒定义的折扣、按实际dt的连续成本和一次性事件奖励；40s时间常数是本轮登记候选，不是论文推荐的最优值。

若引用势函数的策略不变性质，必须满足gamma*Phi(next)−Phi(current)及终止条件；额外时间/风险成本会改变目标，需明说。已有工程终止语义保留：真实吸收终止的终点势为0，外部采集截断保留后继与bootstrap。[10]

### 3.6 课程不能只在教师状态上成功

WHOLE-MoMa的随机化WBC数据与对长程后续的评价，启发我们保留教师轨迹多样性和坏交接的后果；本轮不引入它的diffusion Actor或物体真位姿输入。[5]

先分别测教师快照、冻结学生真实前缀和原frame0的结果。后向课程从有支持的后缀向前扩展，至少一半主学生决策来自原frame0。完整成功始终要求原流程连续执行，教师后缀成功不能替代。

## 4. 对用户梳理中几项理论结论的修正

|原判断方向|本次能够支持的结论|尚不能声称的结论|
|等待/超时增多|折扣非常短、稠密目标漏关键状态，值得比较实际回报与Q排序|等待已被证明严格贝叶斯最优，或MEM的Critic已更准确|
|把手经常不在视野|有效腕视信息需要补充，未知偏置不能由重力方向凭空恢复|所有允许输入完全不可观测、任何算法数学上不可能|
|加入伺服误差|可作为负载/动态风险线索，需配对标定|误差严格正比外力、天然准确六维力觉|
|改用小delta|应校准参考约束、跟踪差和积分状态|0.015–0.025 rad/20ms天然柔顺或确保6 N|
|memory碰撞减少|当前选包确实有更少某类首败，也有更多驶近超时|GRU单因素已提高安全智能或完整任务能力|

例如每拍−0.0015、gamma=0.99、1600拍的折扣步罚约−0.15，并非未折扣的−2.4。加入步罚须结合成功、停滞、早败的分项回报检查。对同状态有限物理反事实和实际闭环结果的分析，是把上述候选机制变成实验证据的步骤。

## 5. 本轮不做的扩张及原因

暂不同时更换大视觉骨干、diffusion/VLA Actor、完整CQL、GPU整门后端与新的低层RL。MM05已有大量低层训练和GPU试验，其整门收益尚未成立；继续复制这些支线会分走任务高层和接触数据预算。

这不排除后续改架构。若共同BC与受约束RL在固定同历史/同执行接口上仍无法提高任务前缀，就有具体数据支持下一次选择；如果产生第一条完整成功，先保留独立重载和同包四任务证据，再扩大泛化评测。研究路线仍包含世界模型和可微优化，其贡献通过同父、同数据身份、同BC及真实物理对照验证。
