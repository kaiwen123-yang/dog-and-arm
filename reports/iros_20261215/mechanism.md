# COORD-02 的腿臂协同证据与实现缺陷

2026 年 12 月 15 日。依据 [执行提交 cfce7c62](https://github.com/kaiwen123-yang/dog-and-arm/tree/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination)、[任务矩阵](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/run/matrix.json)、[最终结算](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/run/complete.json) 以及 D54 的逐案回执和 NPZ。只重算已完成仿真。没有重训、重新积分或修改裁判。

**判断**　持续卡滞后追加手臂推进值得保留。证据尚不足以把成功归因于腿臂分工、结构化网络或分支预测。最影响下一轮的两个实现问题是回退控制器漏掉预热，以及门控改变指令后，候选器仍按自己原先的动作更新状态。先修这两处，才能解释后续同场景的成败变化。

## 1　哪些动作确实产生了差异

684 个矩阵回合含多个控制器、任务、负载和随机化版本。另有 52 个预检、复演及训练采集回合，不计入这 684 个。GA 是门控的仅臂改进，GE 同时加入机身分配与预测。两者有 118 个成对条件，严格通过各 80 和 81 次。42 对整程状态和命令摘要完全相同。成败互换只有下表三对。其余 115 对中有些轨迹不同，结果相同。

| 场景 | 仅臂 GA | 联合 GE | 可以检验的解释 |
|---|---|---|---|
| 45 号 sustain | 夹偏越界 | 通过 | 移除机身的 Gno_coord 也过。不能把救回归于机身 |
| 46 号 sustain | 夹偏越界 | 通过 | Gno_coord 失败，简单 GB 和无预测 GD 均通过。可在新根检验身体分工 |
| 47 号 reverse | 通过 | 开启超时，终角约 21.52° | 机身或预测的新动作可能有代价，须重放两者的独立干预 |

原记录见 [45 号](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts/ablation-push25-45-both-sustain-GE.json)、[46 号](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts/ablation-push25-46-both-sustain-GE.json) 和 [47 号](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts/additional-push25-47-both-reverse-GE.json)。同一根有多个负载和变体，不能将 118 对当作 118 个独立物理样本。

在 41、45、46 三个起点各四类外载的消融中，GE、GD、GB、Gellipse、Gfixed_axes、Gfixed_imp、Gno_return、Gno_delay、Gplain、Gstructured 均为 12/12。Gno_coord 为 11/12，仅 46 号 sustain 失败。46 号该条件下 GD 在 76.270 秒完成，最大夹偏 4.798 mm。GE 为 76.770 秒与 4.960 mm。新的试验应保留 GD 作强基线。单个起点不支持排序。

- **几何限幅。** Gno_ik 和 GE 的 12 条物理摘要一一相同。[control.py 43-58](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/control.py#L43-L58) 只跳过最终一次附加位移裁剪，仍计算活动余量供机身分配和预测，原 P6 非线性 IK 也保留。该消融只能检验这一步裁剪的作用。
- **预测头。** Gpredict_only 和 GE 的 12 条物理摘要也一一相同。两组 x 矩阵逐列比较，唯一不同的是零基第 71 列的预测量。按权重超过 0.0001 计，8,033 个触发帧中 7,936 帧预测切向变化的绝对值超过 0.001 N。[prediction.py 26-46](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/prediction.py#L26-L46) 让学习到的变化项进入超力惩罚，速度更新只使用模型增量和假设的卸载量。非零预测无需改变候选排序。应分别记录代价、最优索引、限幅结果和真实动作，避免把网络被调用算成动作受到影响。
- **机身分工。** [body.py 16-60](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/body.py#L16-L60) 将手端请求折算为升降、俯仰和横滚，[pilot.py 120-130](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L120-L130) 通过站立位线性映射加到腿部位置命令。轮速维持原稳定器。当前没有联合优化全身力矩、接触力和足端支持。要看腿是否承担负荷，须记录实际机身增量、足轮载荷、臂关节余量与手端滑移。

## 2　回退臂缺少预热，未触发也能改变成败

[engine.py 43-63](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/engine.py#L43-L63) 中旧 arm 每 20 ms 调用一次反馈，即使还未开门也更新力滤波。[feedback.py 29-37](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/feedback.py#L29-L37) 先更新滤波，再用使能开关阻止位移。新控制器只在启用或上一拍仍有动作时调用，因而 [guarded.py 30-49](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/guarded.py#L30-L49) 的内部 arm 从零记忆开始。二者共用同一段观测，却没有同一段内部状态。

| 可配对的旧 arm 与 GE | 复算值 |
|---|---:|
| 开门前物理摘要相同 | 106/106 |
| 首个控制时刻及全部 48 维输入相同 | 106/106 |
| 首拍附加通道关闭，最终附加位移却不同 | 106/106 |
| GE 在开门和保持记录中从未触发 | 39/106 |
| 以上未触发组与旧 arm 整程摘要相同 | 0/39 |
| 此面板严格通过 | arm 47/106，GE 69/106 |

[60 号 nominal sustain 的旧 arm](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts/dr-push25-60-nominal-sustain-arm.json) 峰力 5.924 N 并通过。[同条件 GE](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/receipts/dr-push25-60-nominal-sustain-GE.json) 从未触发，峰力 6.195 N，判超限。仅凭本批数据无法把两者相差的 22 次通过全部分给任何新模块。

90 号拉门 sustain 的首拍附加位移，以 mm 计，旧 arm 为 (0.0850, −0.0850, 0.0557)，GE 为 (0.0506, −0.0751, 0.0144)。对应开门前摘要和首拍输入相同。旧 arm 开门后 22 ms 已超限，外部附加转矩仍为零。93 号旧 arm 同样在 26 ms 结束。

**修复与验收**　让各组共用从回合起点运行的旧臂滤波器、相同的观测缓冲和使能时序。增加始终回退的版本，从第零步分别比较原臂、修复后回退、原始冷启动回退，逐拍对齐滤波、请求、实际命令和物理摘要。修复后始终回退应与旧臂同轨。完整策略在首次介入前应与同一基线同轨。触发后回退允许先前动作造成的物理差异，不要求恢复整程同轨。

## 3　功预算约束落在混合之前

[control.py 47-61](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/control.py#L47-L61) 对候选位移执行功约束。[guarded.py 39-49](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/guarded.py#L39-L49) 先推进候选器内部状态，再与旧臂参考混合并再次限速。候选器没有得到门控后的参考。[body.py 47-60](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/body.py#L47-L60) 以内部请求增量估计在途身体响应，权重为零时相关内部状态仍会推进。观察器可连续运行，但与动作相关的状态应由发出的命令更新。

沿用 [impedance.py 66-73](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/impedance.py#L66-L73) 的符号，对日志里的门控后参考另设一份只读账本。取 x 的零基列 49–51 为候选滤波力，52–54 为混合后的附加参考位移。首拍前位移为零，初始余额 0.012 J。以相同的补能系数核算，特意不截去负值，以便显示缺口。

$$
W_k=-\hat{f}_k^\top(s_k-s_{k-1}),\qquad
E_k=\min\{0.012, E_{k-1}-\max(0,W_k)+0.6\max(0,-W_k)\}.
$$

| 参考 | 回合 | 最低余额低于 −1 µJ | 其中严格通过 | 与第 65 列最大绝对差 |
|---|---:|---:|---:|---:|
| 未门控 E | 26 | 0 | 0 | 9.86 × 10⁻¹⁰ J |
| GA | 118 | 19 | 13 | 22.364 mJ |
| GE | 118 | 29 | 22 | 67.537 mJ |

GE 的 76 个触发回合中有 72 个在第一次触发前一拍，内部余额已低于 9 mJ。45 号 sustain 当时内部为 4.835 mJ，按门控后参考重算为 11.060 mJ，该回合重算最低为 −9.661 mJ。42 号 constant 最低为 −66.777 mJ。

这是对**候选预算是否覆盖最后输出的附加参考**的检查。该量取自位置参考和候选估力，不是电机功、接触实际做功或全身被动性的判据。只有先明确预算管的是候选、相对旧臂的残差还是完整附加参考，才可设计对应约束。若以旧臂为固定回退，可单独约束相对旧臂的新增量，另记总功。若约束总参考，需要给旧臂基线同样的约束并保留原始无约束版本。

**修复与验收**　观测更新、候选生成、混合与限速、共同约束、实发状态回写分开。对零权重、全权重、反复切换、能量耗尽和执行饱和建立逐拍不变量测试。机身的在途量用已发姿态增量和实测运动更新。比较切换处参考跳变、估计误差、接触功与原裁判，避免只在内部重新命名余额。

## 4　传感、学习和时间的边界

[上游 P6 手臂](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L39-L48) 读取真门角、铰链和把手位置。[任务循环](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L151-L184) 使用真门角、抓持丢失、滑移与饱和状态限速，驱动补偿读取仿真偏置。[contact_ik.py 5-9](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/contact_ik.py#L5-L9) 另固定铰链位置。因此分数适用于有特权名义控制器的 P6 工程仿真。未发现把未来力标签直接送进本批 Transformer 的证据。

1. **采样与执行。** [sense.py 20-47](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/sense.py#L20-L47) 每 2 ms 取速度差和模型内力，累积 10 步。[engine.py 91-115](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/engine.py#L91-L115) 在下一拍取上一窗口的接触力均值作监督。测量额外延迟为 0、20、40 或 60 ms，机器人运动学仍取当前拍。即使额外延迟为零，20 ms 窗口也有近 10 ms 的平均龄期。预测 100 ms 的目标是两个相隔五拍的窗口均值之差。预测器没有未来候选动作输入，不能据此声称学到不同命令的反事实后果。
2. **两路力共享随机误差。** [pilot.py 58-64](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L58-L64)、[pilot.py 105-126](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L105-L126) 与 [engine.py 37-50](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/engine.py#L37-L50) 为代理和动力学力各建一个同种子的随机流，逐拍使用相同噪声尺度、偏置和延迟。差分能消去共同注入噪声。动力学通道还使用仿真内部驱动力、偏置和被动力。下一轮要分开共同误差、各自独立误差、相关漂移、通道异步和时钟抖动，保留明确的样本龄期。
3. **训练历史与在线历史不完全一致。** [engine.py 43-70](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/engine.py#L43-L70) 在启用前已有 12 拍缓冲，存盘只保存 open 和 hold。[train54.py 7-20](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/train54.py#L7-L20) 从第 12 个存盘样本开始取窗。因此每条轨迹最早 11 个在线启用样本没有同口径的训练或开发验证。早期限力最需要覆盖这约 220 ms，需保存开门前至少 11 拍或显式标记冷启动。
4. **开门执行相位。** [P6 任务循环](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L160-L184) 先每 5 个物理步更新手臂，后由积分适配器进入 20 ms 回路。[pilot.py 120-128](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L120-L128) 的腿参考可在本步发出，手臂附加位移经 [pilot.py 211-218](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L211-L218) 到下一次 IK 更新才读取，稳定阶段约晚 10 ms，阶段切换时另测。[prediction.py 26-35](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/prediction.py#L26-L35) 的 20 ms 离散近似还未对齐这两路实际时延。分支在第 3 拍就可选择不同参考，传感额外延迟可达 60 ms。应以可辨识时刻约束共用前缀，并记录测量、命令、驱动读入和实际响应时间。候选里的条件反馈不代表在线访问了未来事件。
5. **随机化及验证。** [train54.py 38-67](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/train54.py#L38-L67) 分根训练和验证，归一化来自训练集。20–25 号训练窗 14,870 个，按 12 × 48 个 float32 输入精确去重为 13,838 个。26–27 号验证窗 3,344 个，去重 3,020 个。跨组相同输入为零。有未来监督的窗口分别为 14,780 和 3,314 个。训练额外延迟 0、20、40、60 ms 各有 4,768、2,519、4,619、2,964 个窗口，验证 **3,344 个全为 20 ms**。两个验证根不能检验完整延迟泛化，重叠窗口也不能当独立样本。
6. **学到了什么。** [训练回执](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/run/training.json) 记录普通与结构化模型各三种子，每个 360 步，闭环固定种子 3。当前三维力 RMSE 的动力学值为 0.1712 N，模型为 0.2155–0.2393 N。100 ms 变化 RMSE 从零预测的 0.3885 N 降至 0.3778–0.3819 N。只能说明本小面板上的预测误差略降。GE 使用动力学估计，[control.py 19-39](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/control.py#L19-L39) 仅在特定消融加载网络。没有训练可独立执行的腿臂策略。

## 5　拉门与恒载需要先分解失败时序

15° 推门中 P6 为 8/12，旧臂、GA、GE 均为 12/12。60° 拉门四种方法各 1/12，成功均为 91 号无附加载荷。GA 和 GE 在这唯一成功条件下均未触发。四个根的持续与突撤各有四个控制器，共 16 对、32 回合，均在分歧前终止。每对的整程摘要相同。应保留原始分母，讨论机理时每对仅观察到一次前段失效。

| 根 | GE 结束时刻，开门后秒 | 原定分歧，秒 | GE 触发帧 | 失败项 |
|---|---:|---:|---:|---|
| 90 | 3.542 | 4.020 | 1 | 握持或站位误差 |
| 91 | 1.554 | 3.780 | 0 | 门净力 |
| 92 | 2.494 | 4.220 | 0 | 握持或站位误差 |
| 93 | 2.916 | 4.720 | 8 | 握持或站位误差 |

[guarded.py 17-28](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/guarded.py#L17-L28) 先等待 75 拍，再至少累积 14 拍持续低速受阻证据。最早约在 1.76 秒后介入，另有限幅与混合爬升。91 号已经在此之前失败。建议从接触确认前保存完整物理与控制器状态，独立比较预热、夹爪预载、起步角速度、臂阻抗与站姿。先提高分歧前存活率，再评价撤载补偿。分歧前失败一律记入整程分母。

**恒载**　24 个回合均未通过，22 次开启超时，另 2 次为 41 号握持或站位误差。[experiment.py 37-46](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/experiment.py#L37-L46) 对 constant 保持关门转矩至结束。[pilot.py 131-153](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L131-L153) 在松手后也会施加。40–47 号的外加转矩减铰链摩擦损失依次为 1.577、1.272、2.314、1.871、1.139、1.722、0.625、0.238 N·m。均为正值，目标角附近无接触时无法静态平衡。[原末段条件](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L307-L335) 及 [参数](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml) 要求无接触、稳定并在目标角 ±2° 内连续 3 秒。缺少静态平衡不等于已证明所有有限时长轨迹都不可能。当前失败全部发生在开门阶段，末段冲突只是待验证的问题。

建议保留原成绩，另外登记两种物理任务。恒载任务单列带载角进展和持握时间。解除阻力后再释放的任务保留完整退离与停车。用无手接触的门自由响应对照，量化门自身回复对终局的影响。任何新增指标分开计分。

## 6　分母与轨迹去重

下表中初态指回执中初始 qpos 的摘要，开门前指 marks 中相对步 0 的物理与命令前缀摘要，整程指每个物理步的 qpos、qvel 和 ctrl 的顺序摘要。使用 [pilot.py 131-141](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L131-L141)、[pilot.py 224-240](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/pilot.py#L224-L240) 的字段。初态不含摩擦、阻尼、外力和传感条件，同初态不等于同任务。整程摘要来自原驱动，NPZ 没有逐步保存上述全部通道，复查能重算 x 与 door 的 trace_sha，不能据此重新推导整程 digest。

未触发定义为 G 版本所有存盘帧的第 70 列均不超过 0.0001，与 [原统计程序](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/summary54.py#L16-L25) 一致。将每条未触发 G 记录与同组、同任务、同根、同域、同外载且存在的参考方法比较，不把参考自己加入。两列所含方法和可配条件不同，0 / 0 表示无可配对照。跨组相同摘要可能重复，分组去重数不能相加。

| 分组 | 回合 | 初态 | 开门前 | 整程 | 未触发与 arm 同 / 异 | 未触发与 GA 同 / 异 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 | 684 | 21 | 21 | 520 | 0 / 106 | 118 / 0 |
| assist | 148 | 13 | 13 | 100 | 0 / 40 | 43 / 0 |
| constant | 24 | 8 | 8 | 24 | 0 / 0 | 0 / 0 |
| quiet | 116 | 16 | 16 | 91 | 0 / 8 | 21 / 0 |
| release | 180 | 21 | 21 | 137 | 0 / 34 | 39 / 0 |
| resist | 18 | 3 | 3 | 18 | 0 / 0 | 0 / 0 |
| reverse | 18 | 3 | 3 | 17 | 0 / 2 | 1 / 0 |
| sustain | 180 | 21 | 21 | 159 | 0 / 22 | 14 / 0 |

| 分组 | 回合 | 初态 | 开门前 | 整程 | 未触发与 arm 同 / 异 | 未触发与 GA 同 / 异 |
|---|---:|---:|---:|---:|---:|---:|
| A | 26 | 5 | 5 | 26 | 0 / 0 | 0 / 0 |
| D | 26 | 5 | 5 | 26 | 0 / 0 | 0 / 0 |
| E | 26 | 5 | 5 | 26 | 0 / 0 | 0 / 0 |
| GA | 118 | 21 | 21 | 110 | 0 / 39 | 0 / 0 |
| GB | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| GC | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| GD | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| GE | 118 | 21 | 21 | 110 | 0 / 39 | 42 / 0 |
| GF | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gellipse | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gfixed_axes | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gfixed_imp | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gno_coord | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gno_delay | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gno_ik | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gno_return | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gnominal | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gplain | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gpredict_only | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gproxy | 12 | 3 | 3 | 12 | 0 / 0 | 3 / 0 |
| Gstructured | 60 | 8 | 8 | 56 | 0 / 28 | 31 / 0 |
| arm | 106 | 21 | 21 | 96 | 0 / 0 | 0 / 0 |
| p6 | 24 | 8 | 8 | 18 | 0 / 0 | 0 / 0 |

<details>
<summary>外载 × 控制器逐格，回合数 / 初态去重 / 整程去重</summary>

| 控制 | assist | constant | quiet | release | resist | reverse | sustain |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 5 / 5 / 5 | — | 5 / 5 / 5 | 5 / 5 / 5 | 3 / 3 / 3 | 3 / 3 / 3 | 5 / 5 / 5 |
| D | 5 / 5 / 5 | — | 5 / 5 / 5 | 5 / 5 / 5 | 3 / 3 / 3 | 3 / 3 / 3 | 5 / 5 / 5 |
| E | 5 / 5 / 5 | — | 5 / 5 / 5 | 5 / 5 / 5 | 3 / 3 / 3 | 3 / 3 / 3 | 5 / 5 / 5 |
| GA | 24 / 13 / 24 | 8 / 8 / 8 | 16 / 16 / 16 | 32 / 21 / 32 | 3 / 3 / 3 | 3 / 3 / 3 | 32 / 21 / 32 |
| GB | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| GC | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| GD | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| GE | 24 / 13 / 24 | 8 / 8 / 8 | 16 / 16 / 16 | 32 / 21 / 32 | 3 / 3 / 3 | 3 / 3 / 3 | 32 / 21 / 32 |
| GF | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gellipse | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gfixed_axes | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gfixed_imp | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gno_coord | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gno_delay | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gno_ik | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gno_return | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gnominal | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gplain | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gpredict_only | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gproxy | 3 / 3 / 3 | — | 3 / 3 / 3 | 3 / 3 / 3 | — | — | 3 / 3 / 3 |
| Gstructured | 19 / 8 / 19 | — | 3 / 3 / 3 | 19 / 8 / 19 | — | — | 19 / 8 / 19 |
| arm | 21 / 10 / 21 | 8 / 8 / 8 | 13 / 13 / 13 | 29 / 18 / 29 | 3 / 3 / 3 | 3 / 3 / 3 | 29 / 18 / 29 |
| p6 | — | — | 8 / 8 / 8 | 8 / 8 / 8 | — | — | 8 / 8 / 8 |

</details>

### 复算方法

[exposure.py](exposure.py) 只依赖 Python 3.10 以上与 NumPy。可从 D54 原运行根或执行提交的 coordination 目录读取，向标准输出打印 JSON。逐项核对矩阵任务、严格通过、阶段分母和压缩轨迹内容的 SHA-256。统计取自 684 份矩阵轨迹和 24 份训练采集轨迹。其余 28 份前置轨迹未进入本脚本。D54 原运行根已实际读通，未重新派发仿真。

```bash
OPENBLAS_NUM_THREADS=1 /root/autodl-tmp/.mm04-py312/bin/python -B exposure.py /root/autodl-tmp/iros-coord-20261214-2026
```

完整分组见输出的 `dedup.profile_law`。未触发项数组按同轨、异轨排列。原始矩阵回执与训练回执保留各自的计分用途。原 P6 的三个关键文件 p6_arm.py、p6_single_door.py 和 p6_pull.yaml 在 D54 隔离目录的 SHA-256 均与 [既有清单](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/load_response/p6-sources.txt) 一致。
