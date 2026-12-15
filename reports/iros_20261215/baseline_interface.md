# M1 与 Piper 在持续握持中的同步控制基线

2026 年 12 月 15 日，接口设计稿。只读既有代码与记录，未启动训练、仿真、硬件或队列。下文的移动任务、控制结构和验收用例均为提案。旧 P6、D005、D006、COORD-02 结果保留原口径。[研究目标](research_questions.md) · [轨迹分解](coordination.md) · [门控与时序复核](mechanism.md)

**最小改动应落在任务循环组装 23 维命令之前。** 抓稳后，仅有一个带时间戳的联合计划分配轮速、腿姿、腕姿、夹持与门弧进度。轮腿和臂从同一状态、同一计划生成下一段指令。机身实测位姿进入下一次手臂解算，手臂剩余行程、腕姿误差和握持偏差反过来改变机身计划。动作可以同时变化，也允许其中一路暂时不动。检验依据是同条件下能否解除约束并完成整程。

## 1　旧版能接什么，哪里会把动作抵消

| 接点 | 已核对的实现 | 移动版本的处理 |
|---|---|---|
| 轮驱动 | [四个 FOOT_JOINT 用速度伺服](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_scene.py#L45-L50)。[轮轴符号与横向轮距](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L16-L26)由当前几何确定 | 复用轮速映射。传入沿机身前方的有符号速度和绕世界竖直轴的转动请求，不给自由侧移 |
| 停车控制 | [握持时仍追踪停稳点](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L138-L157)，该点由[停稳末状态](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L338-L345)给定。[停车迟滞与转向积分](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L149-L192)使小偏差下轮速归零，偏差大时又拉回原站 | 原站分支照旧。移动带载阶段旁路旧停车律，明确由新分支独占轮速。不能让新轮速和原停车律相加 |
| 腿姿 | [12 个腿关节、轮子顺序与腿偏航映射](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L61-L87)。[腿目标](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L110-L122)包括站立值、已积累偏航修正和偏置补偿。旧 [pilot](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L110-L130) 在写入后另加腿目标 | 保留交接时已发腿姿和偏航偏置。统一生成 12 个关节参考，解除积分与姿态通道的重复写入。偏置补偿只加一次 |
| 臂与腕 | [原臂目标](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L39-L61)取真门角、铰链和把手位置，位置与腕姿在世界系中定义。[每次复制当前基座姿态](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L79-L88)后[求六关节 IK 并限速](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L139-L155) | 复用几何、关节边界和 IK 数值核。移动段由同一计划给一次世界目标，保留腕姿。不要再把机身已实现的位移从该世界目标中减一次 |
| 夹爪 | [单个耦合约束](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_scene.py#L81-L85)，[全开度命令最终除以二](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L128-L155)。[旧教师接口](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L167-L183)会把夹口变回全宽再转成半宽 | 统一传全宽 $g$，只在最后的驱动适配层做一次 $g/2$。实测宽度是两指位移差。左右法向载荷分开记录 |
| 参考与实发 | [位置伺服未开启 ctrlrange 限幅，另有力限幅](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p4_fixed_door.py#L33-L48)。[组装和积分时序](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L163-L199)在原臂更新之后才进入外接积分器 | 独立限制参考、检查伺服饱和，分别存推荐量、可发量、最终 ctrl、关节实际运动。不能用执行器力限幅替代关节参考限位 |
| 滤波及反馈 | [D006 姿态滤波](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/src/posture_control.py#L47-L81)先限幅限速再用五拍加权，线性段有 40 ms 群延迟。[早期轮速及手端改动](https://github.com/kaiwen123-yang/dog-and-arm/blob/686562f2a25ce3cb04f872b9d9ea509d5f6ab101/reports/iros_d005/src/ctrl5.py#L71-L105)与 [D006 姿态处理](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/src/act6.py#L62-L75)都有自己的时间调制 | 各版本各保留一套。移动基线只使用一个最终限速和滤波通路，不能把旧时钟脉冲、门控、新优化量连续叠加。保留滤波状态供预测 |

两处隐蔽副作用需要先隔离。

- [wheel_commands 的 emit 检查](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L174-L197)在更新积分、腿偏航和内部模式之后。调用 `emit=False` 仍会改状态。比较候选必须用纯函数或状态副本，选定后仅提交一次。原任务循环先算腿、再算轮，若轮速更新腿偏航，腿在后一物理步才读到更新。新移动分支把本步的偏航修正和姿态一起组装。
- [滑移计时](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L204-L219)依赖 `base_mode == "grip"`，握持误差与门力判断依赖 `phase in ("open", "hold")`。若直接新增移动或关门模式，相关检查可能失效。将“谁负责发命令”“是否计算带载滑移”“是否处于受限接触阶段”分别定义，逐项验收。旧版保留全部判断。

[六条 GE 复演的轮速记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/6053f78a868b7cc14f561078c7e04892b2f62a4c/reports/iros_20261215/wheels.json)中，11,652 个开启采样时刻四轮目标都为零，采样间隔 20 ms。[同一检查](https://github.com/kaiwen123-yang/dog-and-arm/blob/6053f78a868b7cc14f561078c7e04892b2f62a4c/reports/iros_20261215/wheel_check.py#L6-L38)在 D006 的 41 号中记录到 2,077 个开启物理步均有轮速。两者只描述这些记录的控制输出。轮速非零仍需与实测位姿、滑移及同条件收益一起看。

## 2　原站与移动任务如何分别计分

原站任务完整保留。[原始参数](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml#L9-L38)包括 20 mm 站位、2° 航向、5° 倾角、5 mm 夹偏、6 N 门净力和 3 秒脱手后保持。停车纵向纠偏在 4 mm 进入、1.8 mm 退出，航向纠偏在 1.10° 进入、0.55° 退出。[握持模式默认值](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L150-L172)中纵向速度上限是 0.012 m/s，期望偏航角速度上限为 0.035 rad/s，差速分配的转向输入上限为 0.12 rad/s。它们是旧仿真律参数，不是硬件能力证明。

移动任务另登记允许区域和动作界，所有方法共用，不能以控制器自己的目标位置作为裁判。固定三件事。

1. **任务空间。** 在世界系保存门框、门扇扫掠、机器人几何、最小间距及允许通道。每个门角对应允许基座位姿集合 $\mathcal C(\theta)$，可由多段凸区域保守近似。移动控制器可以选路径，裁判只读冻结区域与真实几何。驶近停车点、操作区域和退出停车点分开。到位后从当前操作末姿衔接退臂和撤离，禁止突然把目标切回原站。
2. **任务方向。** 令 $s=\operatorname{sign}(\theta_g-\theta_0)$，剩余有向角为 $s(\theta_g-\theta)$。开门时前侧拉与后侧推都可能取正，主动关门从已开状态开始取负。[原版单向 min 更新](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L151-L159)和[单向到达条件](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L318-L332)不能直接用于关闭。以 $s(\theta-\theta_0)$ 计算有向进度，保留绝对角误差、终端低速、持续接触、松手及退离。无锁舌模型时只报告闭合角稳定。额外关门力矩自行带回的角度不能计成机器人主动关闭。
3. **任务裁判。** 移动段只替换与固定停车点冲突的位置与朝向限制。原有非预期接触、支撑、滑移、夹持、饱和、倾角、真实关节余量、净力和连续计时按原含义独立保留。不得用“已经滚动”解释轮地滑移超限。[原接触测量](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_contacts.py#L117-L153)已计算接触点速度、各轮支持和双指载荷，滚动速度与接触滑移不同。移动版与原站版分别给整程分母。新走廊、速度、停止距离和关门判据均需在实验前明确，本文不指定数值。

## 3　一个可直接实现的普通联合基线

第一版采用有真几何的工程参照，先排除定位误差的干扰。外载时刻、未来分支、真实摩擦和门质量均不进入控制。对真门角、把手位置、真阶段、接触许可、驱动力及模型补偿逐项登记来源。过滤后的力估计可以用于同一套顺应律。该版本仅用于验证运动分配，不能作为机载自主成绩。

### 3.1　共同目标与短窗分配

每 20 ms 生成一个计划。第一版可用六个连续的 20 ms 控制区间覆盖 120 ms，作为设计起点。另给出通向终点的几何参考，避免短窗只追局部门角。节点变量为纵向速度 $v$、转向率 $\omega$、支撑姿态参考 $h=(z,\beta,\phi)$、六关节臂增量 $\Delta q_a$、夹口全宽 $g$、有向门弧参考速率 $\nu\ge0$。$\beta,\phi$ 分别为俯仰和横滚。不要将机身横向速度当作第六个底盘自由度。转向允许实际侧滑偏差，单独预测与记录。

以世界上向 $\hat z$、把手位置 $p_H$、铰链上一点 $o$、工具中心 $p_E$、机身原点 $b$ 表示。定义 $t=\hat z\times(p_H-o)/\rho$，其中 $\rho=\|\hat z\times(p_H-o)\|$。由同一门弧进度生成世界位姿参考 $T_E^*(\theta_{\rm ref},\xi)$。$\xi$ 由统一的握持偏置及腕姿规则给定，所有对照一致。局部平动目标可写为

$$
v_E^*=s\rho t\,\nu + K_p(p_E^*-p_E)+v_{\rm compliance}.
$$

若已将顺应速度积分入世界目标，式中不再另加同一项。腕姿基于 $R_E^*R_E^\top$ 的旋转向量误差与参考角速度。把上一段实发命令、滤波记忆及测量用于估计未来机身线、角速度 $\hat v_B,\hat\omega_B$。用世界系臂雅可比计算

$$
e=
\begin{bmatrix}
\hat v_B+\hat\omega_B\times(p_E-b)\\
\hat\omega_B
\end{bmatrix}
+J_a\frac{\Delta q_a}{\Delta t}
-\begin{bmatrix}v_E^*\\\omega_E^*\end{bmatrix}.
$$

第一版可令机身短期预测为“上一拍实测响应 + 已发命令的在途部分 + 新增命令的低阶有延迟响应”，各通道参数分别登记。无响应标定时，显式分列理想响应与保守延迟设定，不把参考当成已兑现运动。每个初态和方法共用相同模型。若可兑现性不足，应减慢进度或先预置机身。

按以下顺序解局部问题。

1. 先限制候选。用 $x^+=x+\Delta t\,v\cos\psi,\ y^+=y+\Delta t\,v\sin\psi,\ \psi^+=\psi+\Delta t\,\omega$ 作为局部参考，经一阶线性化后纳入姿态走廊、碰撞距离、各通道速率、原关节与角度边界、夹持容差及制动余量。轮端反应和侧滑需由真实反馈纠正。若无法预测力和支撑，只能用独立保护与事后裁判，不能声称运动学问题已保证动态可行。
2. 在上述限制下最小化各节点的加权任务误差 $\|e\|^2_W$、关节距中间位的尺度化偏差、相邻实发参考变化、几何路径误差与 $(\nu-\nu_{\rm nominal})^2$。每一项按单位归一。给定原任务进度要求和截止相位，不能以永久停住换取低误差。保留最后一拍的手臂前进及回收行程作为评价量。先用平滑的普通目标，不预设研究方法的分支预测一定有益。
3. 只用第一段。先用原[六轴 IK 数值核](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p4_fixed_door.py#L88-L114)对候选腕姿和位姿做非线性可达检查，用所求 $\Delta q_a$ 作为种子。真正下发时按**当前实测基座**和同一世界目标重解一次，再验证限速后的 FK 误差。若该动作不可发，缩短进度并重算整组命令。无可行候选则进入带载制动，保留握持，记录失败原因，不自动松手或换用教师续做。预测增量只作约束和热启动，不再加到已得到的 IK 解。

**消除双重补偿的检查。** 对同一时刻的手端目标，若机身已沿切向前移 1 mm，且手端世界目标前移 3 mm，臂相对机身只需约 2 mm。按当前基座解算世界目标已经完成这次扣减。若又沿切向从世界目标减 1 mm，手端会少走 1 mm。若预期前移 1 mm 但尚未兑现，当前 IK 仍以实际基座为准。机身与臂部分相反的运动也可能有用，例如保持手端不动时恢复腕部余量，需要对照验证。

### 3.2　映射到真实驱动

**车轮。** 采用[原轮速换算](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L16-L26) $u_i=\sigma_i(v-\omega_{\rm mix}y_i)/r$，$\sigma_i$ 是轮轴方向，$y_i$ 是当前机身系横向轮距，[配置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p5.yaml#L5-L12)给出 $r=0.096$ m。可保留偏航角速度 PI 与限幅，但其目标改为共同计划的 $\omega$。记录 $\omega$、PI 后的 $\omega_{\rm mix}$ 和实测偏航角速度。饱和时实施抗积分饱和，接管时用上一实发量无跳变初始化。不能把 PI 后的差速混合量当作真实机身角速度。

**支撑腿。** 零阶对照复用 [D005 站姿线性映射](https://github.com/kaiwen123-yang/dog-and-arm/blob/686562f2a25ce3cb04f872b9d9ea509d5f6ab101/reports/iros_d005/src/body_control.py#L8-L32) 和 [D006 横滚列](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/src/posture_control.py#L16-L44)。移动版每次姿态更新用当前轮端位置与每腿三个关节雅可比求增量。对机身系支点 $r_i$ 取 $\delta p_i=-\delta h_z\,\hat z_B-(\delta\phi,\delta\beta,0)\times r_i$，用阻尼最小二乘求 $J_{i,\rm leg}\delta q_i\approx\delta p_i$。这里高度沿机身上向，若上层使用世界竖直须先变换。轮子负责纵向滚动与差速转向，腿姿方程不再把滚动前进量抵消。原腿偏航修正只由一条通路拥有，首版在接管时锁住已积累的姿态偏置，新增偏航支撑若需要另作变量。明显侧滑或轮载不足时缩减整组动作，不靠增加腿关节幅度绕过。

**臂与夹爪。** 腕姿遵从当前侧的工具方向，初版只允许已登记的腕姿偏置。六维刚性跟踪时不假定六轴臂有额外零空间。保留原 1.4 rad/s 默认限速并按实际相邻更新间隔计算。新增夹持调节若未验证，首版所有组沿用 P6 的夹爪时序。[原闭合命令 10 mm 与抓稳确认宽度 12–35 mm](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml#L17-L33)是不同量，不能把指令宽度直接拿去判物理抓稳。双指对夹的内力可能在净力里相消，不能用总反力决定单侧夹紧余量。

## 4　每一拍由谁读、谁算、谁写

移动段建议新建独立任务循环，保留冻结的 P6 原版用于复现。在[原任务循环生成命令的位置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L151-L184)接入联合计划。外载注入仍在物理侧，积分器不再改写任何机器人指令。避免复用 `held_teacher` 作为通用接线，原代码会随其存在改变[关节越界行为](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L281-L284)和[末段保持条件](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L330-L336)。

| 频率 | 顺序及边界 |
|---|---|
| 每个 2 ms 物理步开始 | 读取当前状态与上一已完成区间的传感记录。预热从回合第零步开始。阶段由已发生的事件决定。即使阶段切换也不能读当前尚未积分的接触力 |
| 每 20 ms 决策边界 | 先结算过去十个物理步，再冻结同一观测快照。为各候选复制内部状态，选择并提交一个含共同起效步号的计划。各通道可有自己的执行迟滞，整组计划晚到则全组按同一规则延后或制动，禁止轮子先读取下一版 |
| 每 10 ms 或阶段切换 | 用同一计划和最新机身位姿解算臂、腕和夹爪。中途阶段改变使旧计划失效，按有界交接处理。不要将不满十步的力窗口冒充完整一拍 |
| 每 2 ms 发往仿真 | 依次算偏航与轮速、腿姿、臂与夹爪参考，合并并验证限幅，最后补一次伺服偏置。按关节名散射成 23 维，唯一写入 ctrl，再做一次物理积分。期望与实际施加的外载独立记录 |
| 每 2 ms 积分后 | 接触力、滑移与命令按所对应的起始步存档，积分后的关节余量标记为步末。独立裁判保留首个违反时刻及所有同时触发条件。反馈器按已发参考和实测结果更新下一拍状态 |

[暂停前的修订](https://github.com/kaiwen123-yang/dog-and-arm/blob/ed4a53e1918b58ccc4fe9fba458c7bd4c01e7b70/reports/iros_20261215/stopped/src/matched.py#L19-L57)已经把预热及部分实发回写纳入尝试。新基线仍需对轮速积分、腕姿、夹爪与执行队列建立同样的状态约束。参考功若只覆盖臂新增量，必须明确相对哪个共同基线计算。不能据此推断全机被动性或机械做功。

## 5　最小数据契约

所有长度用 m，角度用 rad，时间除整数物理步外用 s，力用 N，力矩用 N·m。世界系为 W，机身系为 B，TCP 为 E。机身四元数采用 MuJoCo 的 wxyz，$R_{WB}$ 将 B 中向量映到 W。每项都带采集步、可用步与有效标记。策略输入、命令、裁判标签分表保存。

| 记录 | 最少字段 |
|---|---|
| 每回合清单 | 版本、模型和配置摘要，裁判版本，任务方向与目标，走廊版本，独立根号、工况、方法和种子，观测权限，关节名到 qpos、qvel、ctrl 的映射，初态和共同前缀摘要 |
| 20 ms 观测 | 采样区间和可用时刻，机身位姿与速度、轮速、腿臂关节位置与速度、夹口与其变化、手端位姿、估计力与坐标系、观测有效性、前次已发命令。门几何和阶段若由特权接口给出需显式标注 |
| 每个计划 | 计划号、观测截止步、计划起效步、首个实际读入步、候选与选中原因，进度、纵向与偏航速度、升降俯仰横滚、手端世界目标与腕姿、夹口全宽、IK 种子与残差、预测余量、限幅和回退原因 |
| 每 2 ms 实发及响应 | 各通道计划号、补偿前参考、最终 ctrl[23]、实际执行器力、qpos[32]、qvel[31]、机身和末端实测或可重建姿态、真实关节余量。维数仅针对当前 P6，绑定时核验 |
| 独立裁判及外载 | 真实门角与角速度、外加力矩、门净力、两指法向与滑移有效性、各轮法向与纵横滑移、碰撞对、夹偏、站位或走廊余量、连续违规计时、阶段转移与终止原因。旧测量缺少的指垫切向滑移需单独实现，不能用夹偏替代 |
| 分叉点 | 完整积分状态、物理模型参数摘要、随机流、传感 FIFO、估计器与滤波状态、偏航积分、阶段时钟、IK 种子、夹口、上一段实发量、待执行计划及预算。先复现无干预后缀再比较改动 |

旧 [20 ms 记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/ed4a53e1918b58ccc4fe9fba458c7bd4c01e7b70/reports/iros_20261215/stopped/src/matched.py#L59-L73)适合复核运动分解，无法恢复任意时刻的全部内部记忆。分叉日志另存关键点，公共原始数据沿用摘要引用。

## 6　实现前先写的验收用例

以下均为待做检查，本文没有执行新测试。

| 检查 | 给定输入与预期 |
|---|---|
| 关节绑定与单位 | 按名绑定 12 腿、4 轮、6 臂、1 夹爪，集合互斥并覆盖 23 路。当前 P6 四轮 ctrl 索引为 3、7、11、15。全宽 0.010 m 对应补偿前夹爪目标 0.005 m。所有偏置只加一次 |
| 滚动与转向 | 纯前进时校正轮轴符号后四轮线速度相同。纯转向时左右侧符号相反。零请求和零积分不得产生旧停车律的回拉。打乱候选顺序或重复查询不能改变胜出计划与内部积分 |
| 腿姿与手端几何 | 对升降、俯仰、横滚分别做正负微扰，与支点和 TCP 的中心差分比方向及一阶误差。机身前移 1 mm、世界目标前移 3 mm 的理想算例应只由臂再补约 2 mm。机身未兑现时不能预扣 |
| 定时和传感 | 同一物理步所有通道引用同一计划号。提前改动未来外载或监督标签，分歧前命令和内部状态保持相同。事件切换不清空已有历史。强制旁路全部新增动作时与同一上游及同一裁判的基线逐步比较 |
| 约束与状态 | 构造饱和、能量不足、IK 不可达、观测过期和通道晚到。验证未选候选不消耗预算、下一拍只继承实发状态，未兑现动作留在响应队列。新移动模式与关门阶段仍能触发全部指定裁判 |
| 关门反例 | 目标低于初始角时，参考沿负方向推进。没有有效受控接触、仅靠外载自行回到目标的样例不得判主动关门。到位但未稳住或未退离不能判整程成功 |
| 科学对照 | 共享同一套臂、夹爪、观察器、起点和裁判。依次比较强原站仅臂、原站调姿、预设路径加相同手臂、普通联合分配、去新增腿姿、去主动轮速。分别报告开放权限后重求解与原命令遮断，后者用于诊断失配，不代表强基线 |

**论文所需的最低证据。** 持续握持时间内同时报告轮腿与臂命令、实际基座与相对臂运动、门弧进度、双向余量和失败时刻。若固定路径也有相同收益，证据只支持移动改善作业范围。若同一强手臂已经能处理所有负载，则不能主张身体运动必需。若联合方法在新起点上解除原先的约束，同时守住保持、释放和退出，才有依据继续研究何时预置机身以及如何在未知外载下分配动作。
