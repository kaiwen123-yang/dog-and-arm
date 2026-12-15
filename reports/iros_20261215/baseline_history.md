# 历史基线与带载移动的几何判据

2026 年 12 月 15 日 · 只读查阅本地 Git 历史与既有结果。以下新增数字是纸面几何计算，未运行物理仿真、训练、服务器或硬件。候选用例尚未注册。

**最值得先检验的是从原背推站抓住把手后推到 60°。** 对仓库中这套 M1、Piper H 和门模型，保持双指所对的抓取点误差在 5 mm 以内，即使允许任意偏航和腕姿，进入 58°–62° 目标带时，机身原点也必须至少偏离名义背推站约 100 mm。沿原航向直行仍然够不到。这个结论只针对给定起抓位置和指定把手，无法排除提前选一个更好的固定站，也尚未证明存在能无碰撞地移动到目标的路线。前拉 60° 已在原站完成过，适合作为防退化用例。

## 1　已有的移动能力从哪里接

| 历史环节 | 可复用实现 | 不能据此断定的能力 |
|---|---|---|
| [P5 承重、携臂和转向](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P5_FREE_BASE.md) | 机身带臂行驶、按实测航向制动。早期轮速指令积分 28.42°，实际只转 10.40°。闭环左右转向段达 +12.167° 和 −12.139° | 没有抓门。转向时轮地滑动峰值 0.117 m/s。携臂行驶时有效的速度和滑移范围需要在抓持后重新核验 |
| [P6 连续任务](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/docs/P6_SINGLE_DOOR_PLAN.md#L9-L20) | 同一自由基座连续完成驶近、停车、抓取、开门、释放、收臂、退车。轮地接触承担反力。旧前拉 60°、背推 25° 各 20/20 | mobile 是任务名。原实验明确允许开门时驻停，[实际控制](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L134-L165)把抓、开、保持、释放设为 grip，用固定站位反馈 |
| [P6 轮腿](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L14-L27) | 逐轮读取轮轴符号与横向偏置，以 `sign × (v − ω y) / r` 分配轮速。名义轮半径 [96 mm](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p5.yaml)。[腿部雅可比和支撑偏航](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L71-L111) 可作起点 | 固定轮轴无横向独立驱动。[控制律](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_base.py#L127-L197)只在驶近和退车积分腿部转向请求。抓门时允许有回差的纵向与偏航纠偏，纵向默认限幅 12 mm/s，不能把偶发纠偏称为随门跟行 |
| [P6 臂](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L40-L64) | 由门轴与把手位置生成世界坐标参考，闭门初角不必为零。[更新时](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_arm.py#L80-L93)把当时真实机身和关节位置复制给逆解副本。可沿用世界目标与实际机身反馈 | 读真实门角和把手。没有规划未来机身位姿和手臂剩余运动空间。按旧站成功不等于换成机载观测仍成功 |
| [P6 接触计量](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_contacts.py#L8-L32) | 每个物理子步保留双指、四轮载荷、轮地纵横滑速、门对机器人及单独对手的力、其他碰撞。[轮地速度](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_contacts.py#L118-L138)按受载接触点求得 | 轮速、机身实际速度和轮地滑速是三个量。完成转向时应同时报告，不能以车身速度代替打滑 |
| [B0 接触裁判](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/learning/b0/contact_events.py#L125-L178)、[MM 裁判](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/learning/multimodal/judge.py#L61-L141) | 可沿用物理步、关节限位、支撑、双指、抓偏、受力、释放与停车窗口 | 旧评价明确限制操作站漂移。B0 用参考停稳位置，MM 用配置站，P6 在[停稳时](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L336-L346)重设实测站。要保留原站回归，另立移动任务 |
| [MM11 候选筛选](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/scripts/smv/approach.py#L1-L51) | 铰链扇区与圆形机身可初筛远离门扇的静态站 | 没有求移动路径。圆与门相交仍须用有方向的三维轮腿、机身、手臂和相机再查。[既有筛查](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/站位可行性.md#L94-L107)已有圆形包络排除成功站位的反例 |

在所查的 IROS 前工程基线、B0 与 MM 评价路径中，未发现一组已验收的“夹住后，每拍根据剩余门弧主动规划底盘行进和转向，并保持到释放”的整机成功基线。最小可复用单元是 P6 的轮腿执行、世界系手端目标和接触测量。把原站控制换成新走廊时，要同步修改推进条件与评分。旧 P6 的 [有效目标角更新](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L150-L157) 依赖 in_zone，仅删除越站失败会留下另一处冻结进度的条件。[保持、释放后和终点](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_single_door.py#L306-L334)仍要核对停稳参照。

## 2　实际生效的尺寸

按 [装配配置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/assembly.yaml#L9-L32)、[生成模型](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/sim/scenes/assembly_preview.xml#L162-L216)、[P6 合并顺序](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/p6_scene.py#L22-L62)、[门配置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/door.yaml) 与 [门生成器](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/build_doors.py#L153-L218) 还原。以下为仿真参数，不代表实物测量。

- 机身原点为 m1_base_link。臂座在机身系为 (110, 0, 94.5) mm，J1、J2 同心，肩点再上移 123 mm。轮腿调整会改变肩的位置和姿态。
- 门轴的水平坐标为 (1.500, −0.425) m，门朝世界 +Z 正角开启。名义宽 850 mm，实体门板从轴外 4 mm 到 844 mm，厚 40 mm。握杆直径 24 mm，竖直段长 180 mm。握杆中心距实体自由边 120 mm，偏离板中面 95 mm。半径应取 `√(724²+95²) = 730.206 mm`。
- 通用门配置中高 1.00 m，实际 P6 从 [前拉](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p4_pull_60.yaml#L6-L15) 和 [背推](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p4_push.yaml#L6-L15) 继承 **0.85 m**。夹爪局部抓取点为 115 mm，不能换成名义工具点 138 mm。前、后把手闭门世界坐标分别为 (1.405, 0.299, 0.850)、(1.595, 0.299, 0.850) m。
- [前拉站](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_pull.yaml) 机身平面中心为 (0.600, 0.300) m、航向 45°。[背推站](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/config/p6_push.yaml) 为 (1.935, 0.000) m、航向 95°。两侧都是把门打开。门铰链范围 0–110°，无锁舌、弹簧与闭门器。主动关门另给已开启的初态和反向目标。

## 3　两层几何检查

### 已有检查能拒绝一条工具轨迹

按 [原推导与网格](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/站位可行性.md#L15-L49)，从目标抓点沿工具轴反向退 215.8 mm 得到所需腕心，肩腕最大直线长度为 541.723 mm。使用既有教师姿态作锚，拉门最紧在闭门，原站余 15.738 mm。推 25° 最紧在末端，原站余 16.676 mm。背推站沿世界 x 增 20 mm 后，精确 25° 缺 2.231 mm，在 23° 却仍余 18.343 mm。原判允许 ±2°。单一逆解、工具朝向或精确末角失败，不足以否决整项任务。先让强仅臂对照优化腕姿、闭合与目标带内的稳态角。

### 新增检查可在旧起抓站排除任意腕姿

令 $C$ 为机身原点水平投影，$P$ 为把手中心，$S$ 为肩点，$G$ 为任务抓取点。长度单位为米。沿各关节中心使用三角不等式，即使不考虑关节限位，仍有

$$
 \|G-S\|\le 0.28503+\sqrt{0.02198^2+0.25575^2}+0.0963+0.0045+0.115
 =0.757523.
$$

沿用原横滚和俯仰各不超过 5° 的限制，机身竖轴在水平面的投影长度至多 $\sqrt{1-\cos^4 5^\circ}$。允许任意偏航、任意腕姿和任意机身高度。由肩点相对机身的偏置与 5 mm 抓偏容差得到必要条件

$$
 \|P_{xy}-C\|\le 0.110+0.2175\sqrt{1-\cos^4 5^\circ}+0.757523+0.005
 \simeq 0.899280.
$$

门角为 $\theta$，背推令 $s=+1$，前拉令 $s=-1$。把手坐标为

$$
 P_{xy}=(1.500,-0.425)+R_z(\theta)(0.095s,0.724).
$$

若原站 $C_0$ 到把手的距离超过此界，差值就是机身相对名义站必须偏离的保守下界。同一已抓持状态开始的实验应代入**实际起抓坐标**。下表使用名义站，取目标带低端。背推 53–62°、前拉 103–107° 上距离递增，可将 $P_{xy}-C_0$ 与其角度导数点积检查。表内零仅表示此不等式无法排除原站。

| 任务与查看角度 | 名义机身至把手水平距离 | 所需偏离至少 | 适合检验什么 |
|---|---:|---:|---|
| 背推至 25°，看 25° | 708.9 mm | 0 | 旧站阳性回归 |
| 背推至 55°，看 53° | 960.0 mm | 60.7 mm | 中间难度，原站跟踪已受硬约束 |
| 背推至 60°，看 58° | 999.4 mm | 100.1 mm | 首选需要离开原站的候选。若起抓距名义站至多 20 mm，抓后净平移至少 80.1 mm |
| 前拉至 60°，看 60° | 499.1 mm | 0 | 旧站有真实成功的对照，先查力、腕姿和退出 |
| 前拉至 105°，看 103° | 1,003.9 mm | 104.6 mm | 仅为纸面边界。尚无移动可行性证据，旧时钟也无法完成 |

背推到 58° 时，把手相对名义机身的向量转进原 95° 车体系，纵向约 126 mm，横向约 991 mm。若机身始终在穿过原站、沿该航向的直线上，横向距离已超过 899.3 mm。仅沿这条直线前后移动无法解决。应首先检查改变方向的无碰撞轮行路径，或抓持前重选站。该计算没有把倾斜、横向打滑当成可直接任意控制的位移。

**两个容易误判的边界。** 第一，条件给出的是对原站的否决，不能推广到所有站位。若先换一个固定站就能完成，工程价值是选站。若固定轨迹与在线控制同样有效，证据仅支持移动有用。第二，P6 的原始角度时钟按 1.8°/s、1.5 s 线性起速、55 s 上限，从 0° 理论上最多推进约 97.65°。前拉 105° 在该时钟下先天超时，不能用它证明固定臂能力不足。要测更大角度，应另立时间协议并同等给予所有对照，历史结果保持不动。

## 4　优先带入下一份设计的旧例

| 验收问题 | 最早可定位的用例 | 判读 |
|---|---|---|
| 能否保住旧能力 | [前拉与背推 C01–C20](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/p6/rail_bridge_front60_v2_20261120T133724Z/conditions.csv)，优先 C01 无扰、C09 停稳、C14 退臂、C20 松爪 | [原表](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P6_FREE_BASE_DOOR.md#L258-L263)中，前拉 C09 停车窗口峰值 4.947 mm/s，C14 退出净空 9.394 mm，C20 松爪 J5 仅余 1.473°。不能只看门角 |
| 超时是否表明必须移动 | [前拉 C13 原控制与角度领先修订](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P6_FREE_BASE_DOOR.md#L169-L182) | 原站 55 s 只到 56.01962°，仍保持双指且峰值 2.957 N。领先上限改到 0.40° 后开门段 35.382 s，最终 60.05255°。先排除进度律瓶颈 |
| 移动路线是否清楚 | [背推 C20 撞柱](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P6_FREE_BASE_DOOR.md#L219-L224) 与 [95° 版本](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/p6/rail_bridge_front60_v2_20261120T133724Z/push95_A/C20/summary.json) | 90° 版初始净空 21.695 mm，1.642 s 左后轮触柱。95° 版改变了起始位置和航向。适合作为连续碰撞检查，不宜解释成只有偏航的因果试验 |
| 能否主动关门 | [12 月 2 日固定臂连续回合](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/reports/PIPER_DESKTOP_SIM_CYCLE_20261202.md) 和 [连续性校验](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/deployment/piper_desktop/judge_cycle.py#L66-L105) | 单次 18 个事件，通过切换前后状态、速度、历史、上次命令等核对，中间脱手再抓。可迁移检查程序和失败定义。固定臂与移动整机分别计分 |
| 接近闭合时能否收力 | [固定臂关门失败记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/reports/PIPER_DESKTOP_SIM_CLOSE_20261202.md#L7-L40) | 有一例已到 0.134°，保持期仍超力到 6.019 N。新任务须保留反向受控推进、闭合前减速、保持、释放后是否再弹开与退离。没有锁舌模型时只能证明闭合角稳定 |

**建议的最小比较。** 对同一外部任务先让各方法独立选定可行站并完成抓取，检验提前选站能否替代带载移动。另从同一实际已抓持状态分叉，比较原站强仅臂、原站调姿、预设可行底盘轨迹、几何反馈与受力反馈联合控制。两种比较回答不同问题。统一记录从双指稳定到释放的实际机身轨迹、轮速命令、轮地接触点滑速、肩腕余量、夹爪位置、门角速度和净力。含失败的整程与夹持后局部分列。推门、拉门和主动关门各有对应的初态，提前松手靠惯性滑进目标带不能计作持续抓持成功。
