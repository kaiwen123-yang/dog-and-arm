# MM11 补充评估复核 · 哪些能力可以直接继承

证据固定在 MM10 运行提交 377938e5。复核了 MM07 面板、MM09 批中 E0 的 160 条真值替换对照与 96 条融合诊断和 MM10 全批。以下数字沿用原有仿真，未作新的物理求解。完整检出本分支后，在仓库根执行 `python -B reports/joint_20261211/check_assessment.py` 即可[复算](check_assessment.py)。脚本按已完成且有对应任务身份的科学记录统计，故障重试不作物理分母。

## 1　组合应先做，但有两个接口陷阱

**导航权重的输入权限。** [MM07 逐包结果](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm07_20261203/panels.json)中，A1702/u524288 单包在 final 停稳 100/100，完整 0/100。300/300 是 A1701、A1702、A1703 三份权重共用相同 100 个起点。旧 [frozen](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm08/physical.py#L36-L59) 调用 [raw_feature](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm07/native.py#L14-L16) 附加 25 个真值字段。[实际构造](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/multimodal/obs_native.py#L114-L126) 包含裁判进度、教师进度、驻留和教师锁定参考。即使替换站位、航向和把手位置，仍然存在其他特权输入。应把原包放在工程能力对照。若要隔离“真值几何换成机载估计”的影响，须建立同结构同权重、两端都不读裁判和教师内部变量的导航接口，必要时先蒸馏。原 [language](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/multimodal/obs_actor.py#L30-L33) 仅对方向和角度作四类独热编码。

**导航指令会被覆写。** 1,280 次 K 从初态执行中，同时开启导航 pilot、机载估计、子步插值三项的次数各为 0。读 [plant10.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/plant10.py#L168-L216)，若只给同一任务同时填 system=H 与 model=K，循环先取 pilot 命令，随后独立的 student 分支又写入全部 high9。要显式规定底盘、臂、夹爪每拍由谁负责。驶近时 K 可以更新隐状态，不能把它的未采纳指令写入实际动作历史。交接后对比冻结底盘、导航闭环保位和联合可修正底盘。以实际落地动作及逐拍来源确认交接生效，工程对照中的裁判触发单独计分。

## 2　站位误差优先，但航向不能删

MM09 的同权重 E0 诊断（同一组 32 个 diagnostic 场景）只看停稳。原样 0/32，仅真 xy 为 29/32，仅真 yaw 为 4/32，两者都真 32/32，仅真把手 1/32。[真值替换实现](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm09/vision.py#L79-L86) 保留其余估计接口。

| 在 xy 与 yaw 两个单独替换组中的表现 | 场景数 |
|---|---:|
| 只有 xy 替换能停稳 | 27 |
| 只有 yaw 替换能停稳 | 2，编号 013、017 |
| 各自单独换都能停稳 | 2，编号 000、009 |
| 只有二者同换才停稳 | 1，编号 016 |

以 diagnostic-016 为例，[仅 xy](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0002251-0002424/receipts.jsonl#L112) 与 [仅 yaw](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0002251-0002424/receipts.jsonl#L156) 都止于停稳超时，[同时替换](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0002425-0002551/receipts.jsonl#L3) 通过。不可仅看尾号就把这个初态和工程视频 estimated-0016 配对。该证据可以决定导航训练优先级，无法直接解释新策略的抓持与开门失败。

### 机身相机与雷达已经试过哪些组合

[MM07 仿真接口](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm07/sensors.py#L14-L44) 设定机身前视 RGB 128×128，机身相对位置 (0.20, 0, 0.12) m，向前看，垂直视场 65°。模拟激光与相机共原点，使用 ±75° 范围的 32 个平面首回波，0.05–5 m，屏蔽机器人自身。理想同步 10 Hz。这里的 hardware_verified=False，不能把这些参数套用到实机。机身传感器接口、安装几何、有效量程和实际时延要与[已有腕相机记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/hardware_session.yaml#L57-L118) 分开登记。

[MM07 复核](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MM07_FINAL_REVIEW_20261210.md#L106-L108) 指出当时仅用 u16384 做了 32 个共享起点的闭环，还存在 E3 训练和部署里程计更新率差异。[MM09 实现](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm09/vision.py#L24-L69) 之后将 E0 和末档 E2/u262144 或 E3/u131072 做固定权重融合。平面激光拟合额外修正了航向。以下用同一组 32 个 diagnostic 起点，分别统计驶近和停稳。

| 方案 | 驶近 | 停稳 | 相比 filter 新增停稳 | 相比 filter 丢失停稳 |
|---|---:|---:|---|---|
| filter，腕视与运动传播 | 2/32 | 1/32 | — | — |
| front，另融合 E2 前视 | 0/32 | 0/32 | 无 | 008 |
| lidar，另融合 E3 前视、激光及里程计 | 3/32 | 2/32 | 000、016 | 008 |

filter→lidar 同时停稳 0，均未停稳 29，救回 2、丢失 1。三次变化均为拉 15°。原始证据见 [000 基础滤波](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0000302-0000355/receipts.jsonl#L6)、[000 融合](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0000356-0000470/receipts.jsonl#L38)、[008 对照](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0007764-0007867/receipts.jsonl#L69-L96) 与 [016 对照](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm09_20261210/batches/0007868-0007946/receipts.jsonl#L7-L18)。驶近阶段救回 012、016，丢失 008，共同通过 000。当前组合同时改变了估计权重、输入模态及融合方式，不能把净增 1 次直接归因给雷达。

后继固定主干、里程计、时钟和数据，分别做腕视、腕视加机身相机、腕视加雷达、三者全用。若雷达能形成门平面观测，先约束法向距离与朝向。沿门平面的平移还需门框、把手等可关联几何或可靠初始定位和运动传播。以真实输入权限、四任务配对停稳及完整结果共同判断。

## 3　0.057° 的门角误差没有覆盖开门过程

[定向 strict 审计](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/batches/0012108-0012427/receipts.jsonl#L155) 的 11,340 帧来自相同 64 条开发轨迹。按帧合并后，站位平面距离均值 / p95 为 6.10 / 21.74 mm，把手三维距离为 8.68 / 25.97 mm，航向为 0.384 / 1.370°，铰链角为 0.020 / 0.057°。[视觉损失与判据](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/vision10.py#L96-L112) 的 pass 只看站位均值小于 10 mm。[主组选择](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/graph10.py#L342-L352) 则看最后一档两个位置误差均值之和。若改看把手 p95，[temporal-1902-40960](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/batches/0002155-0002297/receipts.jsonl#L116) 为 21.73 mm，优于上述 strict。三个定向版本分别进入 [servo 闭环](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/revisions/live.py#L45-L57)，strict、residual、servo 来源组各停稳 15、15、13 次，分母各 32，全部零抓持。

[MM10 评测数据路径](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/vision10.py#L50-L65) 复用 [MM08 wideval 64 条开发计划](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm08/vision_online.py#L14-L36)，设定 end=3，[物理执行](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm08/physical.py#L128) 到达把手即停。旧 [5,000 条训练轨迹](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm08/plan.py#L70-L71) 也设 end=3。新增[四帧重渲染](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/vision10.py#L17-L45) 的中心选自 phase≤3。四帧可能跨界，仍不能代替完整带载开门时序。门角字段的确是铰链角，但当前低误差只证明开门前的表现。

下一步在抓持、开门、保持、释放、遮挡与退回分段补齐原生动态观测。与恒零、上一帧保持、基于 FK 的几何外推并排。按父轨迹与阶段报告 p50、p95、超差持续时间、实际交接瞬间误差、误放行与拒绝率。全帧把手三维误差和裁判 TCP 到把手的距离是两种量。仅比较两个阈值无法证明某个失败的原因。

## 4　K 失稳可进一步定位到支撑，但摆臂因果仍待干预

K 的 1,280 次初态执行均终止于驶近。1,081 次支撑或倾斜失败，185 次自碰，7 次撞门板，7 次超时。仅在 1,081 次复合失败中，失败子步的 p10 / 中位 / p90 为 81 / 93 / 124，倾角中位 1.261°、最大 2.179°。站位与 TCP 到把手距离的中位分别 0.307 m 与 0.608 m。

按 [P6 设定](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml#L26-L29)、[接触测量](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/multimodal/mm03_wheel_contacts.py#L77) 和 [裁判实现](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/learning/multimodal/judge.py#L71-L111)，5° 倾斜条件未达到。连续至少 0.10 s 四轮未能同时满足每轮法向力 ≥1 N 足以触发判定，期间欠载轮可以变化。仅凭这些记录无法断定某一轮始终几何离地。

[原 K 解码](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/learning10.py#L42-L53) 用当前关节作 IK 初值并限制上拍增量。[v2](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/revisions/contract.py#L16-L30) 换成上一指令初值，保留幅值裁剪和无解回退，移除了逐拍 ±0.028 rad 硬截断。其回退条件是位置误差 >2 mm 或转角误差 >0.02 rad，而 [ik_fallback 计数](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/plant10.py#L237-L238) 只计前者。1,081 次复合失败中该计数范围 0–14，p10 / 中位 / p90 为 1 / 8 / 12。需补记角度单独超差、关节指令与实测变化、逐轮法向力、支撑丢失起点及所有者。固定 IK 初值后单独改变限速，再做底盘与臂双因素干预，以分离不同原因。
