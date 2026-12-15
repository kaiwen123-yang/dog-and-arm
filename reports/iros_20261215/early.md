# 从轮地接触到未知载荷推门

2026 年 12 月 15 日 · 历史实验复核与本轮选题的关系

**最早做成的是已知几何下的整机动作，后来学会的是特权条件下的驶近与停稳。** 纯学生一旦要自己把停车误差、夹爪闭合和开门受力接起来，现有策略仍有明显断点。短期 IROS 把问题缩小到负载改变时能否利用测得的交互信息重新分配手臂、机身和车轮的动作。长期项目仍要回答多模态感知与世界模型能否改善纯学生的整程行为。两项研究共用物理模型、测量和反例，各自计分。

## 复核依据与边界

- 从 [首提交](https://github.com/kaiwen123-yang/dog-and-arm/commit/2ce7916a) 至 [12 月 14 日主线](https://github.com/kaiwen123-yang/dog-and-arm/tree/64b361e1cbba33ca01d2b7c44f51c94faa63efa9) 对照时间线、工程报告及分支。下文的实验时间取自原始记录，后补日志和恢复上传不产生新实验。
- 本次在 D54 只读执行 [历史复算脚本](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/review/history_audit.py)，直接读取 [MM10 运行提交](https://github.com/kaiwen123-yang/dog-and-arm/tree/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d) 的 219 个对象，共 237,130,793 字节。校验 Git 对象标识、MM09 与 MM10 回执连续性和摘要。计算结果与 [既有 JSON](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/review/history_audit.json) 全字段一致。另按训练种子复查 MM10 抓持覆盖，下文给出算法。该脚本覆盖 P6、标准 B0 整程和多模态主要计分表。早期安装、其他 B0 分支、实机和 IROS 各轮另据对应记录。未重训或重放历史物理实验。
- [恢复预发布](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210) 544 件，含 MM07 的 542 件和 B0 恢复卷 0010、0011。[IROS 预发布](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/iros-dev-20261212) 本次起始快照有 120 件，含 2 个索引及 118 个压缩卷。父记录、迁移、RZ 各 2、6、3 卷，D001 至 D006 各 2、7、2、11、47、38 卷。以资产清单和索引定位原件。此处只核对元数据，未下载所有权重或逐帧观看全部录像。IROS 标签指向旧 MM10 提交，各轮算法与报告要看下列独立执行分支。
- 读数单位按原试验区分。一个物理起点可以派生多个阻力档、控制器、随机种子、训练节点和续跑片段。原生积分通常每 2 ms 一次，高层每 20 ms 一次。后期完整任务按顺序记录驶近、停稳、到达、抓持、开门、保持、释放、撤臂、释放后保持、收臂、退离、停车十二项事件。下文以 E1 至 E12 表示。早期旧判据另列。

## 11 月 15–21 日　机械与控制的能力边界

| 记录 | 实际突破和原始限制 | 后续应保留的检查 |
|---|---|---|
| [P0–P3](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/docs/BUILD_PLAN.md) 与 [装配](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/assembly_report.md) | M1 ZGWS 与 Piper H 分别建模后合为一个自由根。加入被动门后有 32 个位置坐标、31 个速度坐标、23 个执行器。早期曾处理轮网格穿地和门框惯量。腕相机刚性与正运动学有核对 | 在新版模型中分别标明光心、名义工具点和任务抓取点。早期工具与抓取点定义相差 23 mm，直接混用已超过后期 5 mm 判据。双门组件静置不代表已操作双门 |
| [P4 固定基座](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P4_FIXED_BASE_CONTACT.md) | 先拉到 19.261°，后拉到 59.963°。原严格 60° 字段为假。背推到 25.076°，发生过把手与夹爪基座接触 | 当门角足够时仍须核对接触对象和完整判据 |
| [P5 自由基座](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P5_FREE_BASE.md) | 开环转向指令积分 28.42°，实际 10.40°。按实测航向制动后，左右转向段分别 12.167°、−12.139° | 平地轮行已可用。轮速积分和机身实测位移应分别记录，尤其在卸力时 |
| [P6 自由基座单门](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/P6_FREE_BASE_DOOR.md) | 安装前移后曾出现腕部近限、门板接触、C13 超时和后侧立柱净空问题。冻结 front60_v2 后前拉 60°、背推 25° 各 20/20。最大停车漂移分别 2.414 和 2.525 mm。前拉最小 J5 余量约 1.47° | 这 40 项验证固定清单中的工程控制。P6 采用的初态、信息和负载与后来的高阻 25° 任务不同。复用时固定模型、安装和站位版本 |

**硬件证据另列。** [H0](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/H0_HARDWARE_REPORT.md) 完成 Piper H 与 DC1 接入、小幅腕动和夹爪测试。首轮 6,760 组机械臂反馈未变，第二轮 J6 有 1.962° 变化。运动时 RGB 存在批量到达，传输修正后验证了静态窗口。后续 [Q12 单姿态](https://github.com/kaiwen123-yang/dog-and-arm/tree/7ab40e388210c0d8d9eb8c5b6a5b8f9e37f48e31)、[到位与保持](https://github.com/kaiwen123-yang/dog-and-arm/tree/cf01b434011db7c443e2fc88b3b458dc280ef984) 分别处理运动确认和采样资格。[12 月 2 日 NX 支线](https://github.com/kaiwen123-yang/dog-and-arm/blob/461660dba6e387eed9018193d2b249c97b852e55/PROJECT_STATE.md) 的固定臂开关门 18/18 为仿真事件。现有 [实机原始证据索引](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/犬臂协同复核/早期工程与实机链.md) 不能支持整机自主开门或真实末端外力标定的结论。

## 11 月 21–25 日　B0 与 SuperMimic 迁移

| 实验 | 当时改变了什么 | 有效结论 |
|---|---|---|
| [自由跟踪](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_FREE_MOTION.md) | 早期失载后，重新对齐轮地支撑、低层伺服与动作。1,088,000 条在线转移，1,000 次策略更新 | 三类任务 Warp 和 CPU 3.16 各 60/60，原生 3.3.0 为 59/60。唯一失败 TCP 均方根误差 30.75 mm。无接触允许厘米级误差 |
| [接触分段](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_CONTACT_SEGMENTS.md) 与 [混合整程](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_FULL_TASK.md) | 参考前馈与监督补偿。接触分项两后端各 200/200，分项有独立起点。整程名义双侧可用 | 各侧开发条件 9/20，低于 18/20 门槛。后续 [恢复诊断](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_RECOVERY_TEACHER_20261123.md) 发现部分场景初始输入相同而把手位置不同。世界模型见到的位移量未必传给策略 |
| [标准机制](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_STANDARD_ROUND_REVIEW_20261123.md) 与 [配对到 u500](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_STANDARD_ROUND_REVIEW_20261124.md) | 恢复官方核心学习器，比较动作尺度、训练数据、奖励单位和重置。后轮八条配置、23 个节点组合重复十项接触 | 0/230，129 次首个 2 ms 就超力。训练进程退出正常无法证明接触动作可用 |
| [分环境重置](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_LANES_ROUND_REVIEW_20261124.md) 和 [首命令响应](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_CONTACT_RESPONSE_RESULTS_20261124.md) | 各做 6 个节点，后者用共同前缀比较不同夹爪与机械臂命令 | 两轮各 0/60，各有 36 次第一子步超力。优先保留真实首个失败后继 |
| [时间离散](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_TEMPORAL_TRANSFER_RESULTS_20261124.md)、[细步训练](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_DYNAMICS_TRANSFER_RESULTS_20261124.md)、[联合接触](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_JOINT_CONTACT_RESULTS_20261124.md) | 处理旁环境复位改变求解器偏置，比较直接 20 ms 和内部细步模型，试用 0.25 ms 训练数据，重标后联合更新 | 两支 H32 至 u10，原 2 ms 评分 0/50。后续 99 个联合块仅 +850 单点过检查，未连续保留。训练积分和评估积分分开 |
| [官方流程至 u10000](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_U10000_REVIEW_20261125.md) | 对齐采集与更新后连续训练。复算 15 个更新节点，原生 22 条、Warp 30 条整程 | 0/52。站位漂移 13、驶近超时 9、停稳超时 10、预抓超时 7，共 39/52。接触片段通常先超力，整程往往更早失败，二者不能互相替代 |
| [预抓](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_PREGRASP_COMPATIBILITY_RESULTS_20261125.md) 与 [RefXY2](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/B0_REFXY2_TRANSFER_RESULTS_20261125.md) | 原端点 4 案错过预抓窗口。随后从同父点比较真实相对平移输入与恒零输入，各 +200 次策略更新 | 包含原端点的三包整程 0/12。输入能影响命令，未产生整程增益。此结果限于该父点、预算和配方 |

B0 留给今天的检验是三层的。先核实策略输入确实足以区分环境，再证明动作经过低层限幅后仍发生改变，最后用同一起点比较完整行为。预测误差下降或程序内部梯度正确只能解释其中一部分。

## 11 月 25 日至 12 月 11 日　多模态、世界模型与技能交接

| 实验 | 复核得到的结果 | 下一轮真正需要解释的断点 |
|---|---|---|
| [MM01](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM01_RESULTS.md) 与 [MM02](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM02_RESULTS.md) | 监督对模型优化，各 0/12、各 0/20。分别只有 6、10 个不同的初始状态哈希。均未停稳 | 两支都没有进入操作，无法用整程同为零评价模型对接触的收益 |
| [MM03](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM03_REVIEW_20261201.md) | B 主段 23,400 次从头纯学生，来自 14 种初态、28 种初态与任务场景组合。驶近 7,331，停稳 1,363，到达 124，抓持 80，开门 1，最终 0 | 唯一走到第十事件的 r59 后来固定推理只复现到前一两项。训练、开发和回归不能转成独立确认 |
| [MM04](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM04_REVIEW_20261202.md) | 五种方法各 108，合计 0/540。H9 停稳 15、抓持 2，H9-WM 停稳 9、抓持 1。新增 M-BC、M-RL 均未驶近 | 查到不足十个子步的失败可从回放入口丢失，主任务仍绑定低层暖启版。须先修训练样本和实际执行版本 |
| [MM05](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM05_REVIEW_20261203.md) | 纠正短终止等问题后公开冻结 0/300，新保留集未开。旧 H9 与新 BC 各停稳 9/60，抓持 3 和 1。RL、课程和课程加记忆各停稳 0/60 | 即使补齐训练管线，仍需验证有效观测、制动和后段样本。保留集无成绩 |
| [MM06](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MULTIMODAL_MM06_RESULTS.md) 与 [观察姿态改线](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MM06_OBS_FINAL_REVIEW_20261203.md) | 共同开发驶近 11/24，停稳 0。改观察姿态后新域教师 512/512，工程正式 120/120，特权学习组停稳 12/300、到达 0。复算表中 teacher 角色共 520 条，和新域子集分列 | 看见把手、毫米定位、执行停车、建立双指接触分别检验 |
| [MM07](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MM07_FINAL_REVIEW_20261210.md) | 绝对关节 A 和分块 C 各停稳 300/300，三个种子重复 100 个起点。A 到达 6，C 到达 0，均无抓持。旧增量 B 停稳 23/300 | 依赖特权状态及解析轮腿低层。A 六条到达末端双指力均为零，夹口仍约 90 mm。按导航性能选包可能丢掉接近技能 |
| [MM08](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/MM08_FINAL_REVIEW_20261210.md) | P6-v2 教师 256/256，旧入口接管 96/96，A1702 交 P6-v2 为 4/4。给学生停稳状态后评测 3,744 次，128 个起点，新到达和抓持均为 0 | 历史状态、动作解码和接近策略均可能有错。教师接管不能给学生累计后段事件 |
| [MM09](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/mm09_20261211/control.md) | 相同开发初态上，按裁判交接 126/128，真几何交接 125/128，估计与模板 2/128。32 个定位对照中仅给真 xy、仅给真航向、都给、都不给，停稳分别 29、4、32、0 | 平面位移是这批导航的优先误差源。定位之外，学生继承停稳后的 448 次仍未到达，只有 16 个入口 |
| [MM10](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/README.md) | 特权教师与混合各 512/512。机载模板与严格交接各 2/128，成功的还是 MM09 那两个起点。持续伺服与加残差各 0/128。纯学生 33 包共 0/4,224 从头完整 | 残差试验两个局部父包各 32/32，要求比父多过一例在数学上不可达。必须在有失败可救的同一学生父包上验证模型增益 |

### 本次新增复算　旧包再怎么挑选，能补足停稳到抓持的缺口吗

MM10 每个冻结包都有相同 128 个起点，两次分别从第零帧和给定停稳状态开始。对每个任务的 32 个起点，先看所有包是否至少有一次新增抓持，再把训练种子相同的不同检查点合并。下表中“两个种子”允许跨结构和训练轮次事后挑选，属于宽松的覆盖诊断。它无法估计某一个部署策略的成功率。

| 给定停稳状态 | 单一最好总分包 K1901/u131072 | 任意包曾抓持 | 至少两个不同训练种子曾抓持 | 全部包都没有到达 |
|---|---:|---:|---:|---:|
| 拉 15° | 6/32 | 22/32 | 0/32 | 5/32 |
| 拉 25° | 0/32 | 5/32 | 0/32 | 26/32 |
| 推 15° | 31/32 | 32/32 | 19/32 | 0/32 |
| 推 25° | 30/32 | 32/32 | 22/32 | 0/32 |

三个结论改变后继实验的优先级。

1. 即使事后每个起点都挑最有利的包，最多 91/128 有抓持事件，拉门 27/64，距 J1 开发线分别还缺 9 和 13。若同时要求片段通过，最多 90/128。跨包选优无法填掉这个缺口。尤其拉 25° 有 26 个起点连到达都未出现，只改抓后受力控制无法修复这些失败。
2. 所有包中，从头曾停稳且给定停稳后曾抓持的同一起点有 38 个。再要求用同一个包，交集降至零。两次试验的停稳状态和策略历史可能不同，所以这项检查衡量技能覆盖重叠。下一步应从真实停车末状态直接续跑，与教师停车后缀、同状态重建历史和重置历史做配对。
3. K1901 从 u65536 训练到 u131072，推门新增 22、丢失 1，拉门新增 6、丢失 7。K1902 同期丢掉 36 条推门抓持。后继必须按任务、种子保留旧成功的退化名单，避免总分遮住负迁移。

复算方法如下。在 [复算结果](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/review/history_audit.json) 中读取各包的 `panels.*.from2_event_draws`，对同一编号去重。原始回执逐项核过 `draw` 为 `MM09-dev-` 加六位序号，任务按序号模四依次是拉 15°、拉 25°、推 15°、推 25°。训练种子取 `gru-K-1901-g1-u131072` 中的第三段。以下代码从既有复算输出重建前两列覆盖关系和跨种子数。

```python
import json
from pathlib import Path

audit = json.loads(Path("history_audit.json").read_text(encoding="utf-8"))
panels = audit["panels"]
best = set(panels["gru-K-1901-g1-u131072"]["from2_event_draws"])
for t, task in enumerate(("pull15", "pull25", "push15", "push25")):
    ids = range(t, 128, 4)
    seeds = [{name.split("-")[2] for name, r in panels.items()
              if i in r["from2_event_draws"]} for i in ids]
    print(task, len(best.intersection(ids)), sum(bool(x) for x in seeds),
          sum(len(x) >= 2 for x in seeds),
          len(audit["summary_check"][task]["never_reached_from2"]))
assert sum(r["same_draw_E2_frame0_E4_from2"] for r in panels.values()) == 0
```

## 12 月 12–14 日　IROS 从几何交接转入受力反馈

| 试验 | 关键干预和证据 | 对算法开发的限制 |
|---|---|---|
| [站位与 RZ](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/研究结论.md) | 新起点相同。照搬关节角 51/128，停后固定对齐 120，逐拍继承上次逆解偏置 112，从当拍参考重解 128 | 几何对位是强基线。RZ 是加做的准确位姿对照，不能推导腕部在线估计已有同等能力 |
| [D001](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/训练协同/首批结果.md) | H2 近站平移误差 P95 从 8.112 降至 5.686 mm。与几何法同条件的 8 对闭环没有救回，反丢 2 条，来自同根。五站对照在高阻下 RZ 为 0/20 | 近站定位指标无法预测遮挡后是否抓牢。改变选站也没有救回原站失败 |
| [D002](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/训练协同/续研/D002结果.md) | K 同时改指垫预置、带界逆解、模板进度。开发 4→9/12，冻结后新起点 5→9/12。低阻指定接触前撤回重测 4/4 | 两批合计 9→18/24，包含新起点组。三个改动的独立贡献未分清 |
| [D003](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261212/IROS-腿臂协同开门/训练协同/D003/中阻拉门保持复核.md) | 两种接触前扰动各 8 根，锁止各 0/8，撤回复测各 6/8。两个顽固拉门根即使无扰也在开到目标后越过 5 mm。失败时仍有双指接触且力低于 6 N | 力峰并非唯一失败模式。10 N·s 预警与固定计时均为命中 8/8、误报 16/24。需用改变时刻的干预测量力信号的独立作用 |
| [D004](https://github.com/kaiwen123-yang/dog-and-arm/blob/f4b79f5507c9636a18528af0fda0c188befd23fb/reports/iros_d004/results.md) | A/B/C 七组合与原 K 同为 6/12。混合域训练的九帧估计器在未见组合动作上改善估力。四套数据、七种模型、三种子共 84 个模型 | 估计器只作离线评估。高阻一例几何偏差减至 3.467 mm，却以 6.037 N 超力。必须同时检验力和位移 |
| [D005](https://github.com/kaiwen123-yang/dog-and-arm/blob/686562f2a25ce3cb04f872b9d9ea509d5f6ab101/reports/iros_d005/results.md) | Forward 18→19，Team 18→19，Refined 16→19，各 24 条，三组方法与起点都不同。Refined 拉门 9/12 与解析估力、仅臂、去轮速的逐案成败相同 | 支持部分受力调节可用。无法把完成增益专门归给网络或联合控制。推门在三组中保留 K |
| [D006](https://github.com/kaiwen123-yang/dog-and-arm/blob/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006/results.md) | 同 8 个开发根各 3 档，K 18、Refined 20、D006 21/24。新增 1 条为 41 号高阻拉 25°。该组 6 条中全方案、仅卷积、仅 TX9、去轮速和计时替换累计量均 5/6。另两根交叉变化 12→14/24，8 次救回全在 53 号根，6 次退化全属低阻 | 较强证据指向特定高阻条件下的姿态动作。普通带载窗三种子集成向量误差，五帧卷积 0.0473 N，九帧 Transformer 0.0736 N。9,230 个重叠窗来自四个开发根。没有充分证据要求在线主方法必须用 Transformer |

D006 补充实验也影响下一版计分。旧十条拉 15°，pull8 按原生判据 8/10，若把释放期也限定在 6 N 内只剩 4/10。另两个新根的三个候选均只得 1/6 无早许可完成。拉 25° 改卸力时机，旧组四法均 6/6，新增两根均 5/6。把卸力提前几拍没有改动整程成败。保留原判，同时单列从夹持到完全脱离的力峰、超限时长和接触变化。

## 两条路线怎样接续

**IROS 主线。** 依 [12 月 14 日目标](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261214/theory/priorities.md)，先解决同一扇门受到持续阻挡、突撤和顺向帮助时的可控推进与收回。匹配干预前状态，分开未知惯量、恒阻、反向外力和突然消失的外力。在同一观测条件下给解析反馈、仅臂、固定时钟、机身参与和完整策略相同的动作约束及调参预算。分别回答感知是否早于失败、输入能否改变实发命令、机身是否提供手臂无法完成的补偿、最终是否减少失误。拉门保留回归，历史名义整程作能力锚点。

**长期联合算法。** [路线 R0–R8](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/docs/RESEARCH_ROADMAP.md) 依次覆盖任务定义、多模态同步与自采、语言条件策略、世界模型、联合优化、未见组合与恢复、实机适配及完整实机任务。保留至少一种非门对象作为后期扩展。[MM11 现行计划](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_JOINT.md) 与 [计分板](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/results/mm11/SCOREBOARD.md) 将特权几何、腕部观测、机身增强分开。控制器不得读取裁判阶段和未来动作。训练所用监督或估力真值与部署输入分开登记。到此次起始快照，GitHub 仅见计划分支，D54 未发现计划指定运行根，不能据此认定已完成新一轮 MM11。

先用 IROS 数据记录执行前历史、低层实发动作和下一物理状态，做多步误差、动作效果排序、方向导数检查。随后在**同一非满分父策略**上比较监督加纠偏、切断梯度、保留模型反传。按 [原始任务图](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/config/mm11_dag.yaml)，开发集 128 条、独立确认 512 条。J1 停稳至抓持分别需 100 和 400 条通过，拉门至少 40 和 160，配对净增至少 12 和 48。J2 抓持至释放至少 120 和 480，力类失败最多 1 和 5。J3 纯监督从头整程至少 32 和 128。J1–J3 达标才触发相应 S2。语言、腕部、机身增强及完整 S1 另有独立考核。这些指标仍是研究目标。
