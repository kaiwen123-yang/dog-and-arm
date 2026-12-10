# MM09 逐日实验记录

本文件以北京时间每天一个标题，按节点追加。每批写起止时刻、实际主机与 tmux、代码/配置/环境版本、父包与面板哈希、命令、预算预留与实付、四任务分母、资源、影片、故障、原因、修复、回归、未决问题、下个节点触发理由与远端回读。未发生的工作不得写成结果。旧轮见 [总日报](DAILY_PROGRESS.md)。

## 2026-12-10

### MM08 收束节点复核

- 17:31 开始的主队列采样中，先受内存准入与并发设置限制。18:21:28 修复后采样段平均约 20.90 核。18:32:02 新教师通过 G2。18:56:27 新教师 256 条轨迹封版，共 715,048 个有效决策。九个学生使用同一干净数据，未纳入当前学生在线纠偏。
- 19:40:22 主队列结束，19:42:13 感知末档完成，19:47:39 u65536 条件复评结束，19:56:57 末档最后一包回载，20:04:01 完成筛选，20:24:17 扩展评测收束。三族九分支同数据同入口两个增量均无足够收益。G3、G4、G5 未过，无确认和终测。存储回执独立前进，21:05:12 为 110/542，21:27:42 为 121/542。这里只记固定时间点，不覆盖旧发布器。
- 本轮审计固定 b2c59b71，读取 11,621 条唯一回执，核 36 个训练权重、三段 MP4 与原轨迹，抽取 44 帧，复算 3,744 次停稳后开发测与资源账。原生 11,743,791 决策、117,406,570 子步，Warp 单列。无新增物理试验。
- 源码与视频交叉发现，推 25° 成功案例第一秒工具中心先远离目标。A 常在预抓完成前就站位越界，B-local 少量推进集中在 1803 推门，T-IK 多次到关节限位。对照旧教师在共同 48 个入口同样完成。E0-wide 离线仍未达门，大偏航采图缺少成功恢复。原学生从停稳开始，不能当作自主导航成功。
- 决定保持 MM07 S1 和 P6-v2，补足中段快照、底盘通道干预、时序和动作诊断以及学生纠偏数据。用户已同意机载阶段与计时、分专家、Warp 操作教师、工程分榜和迁移降级五项。无人值守不按墙钟收束。
- 完成 [复核和复算命令](../reports/MM08_FINAL_REVIEW_20261210.md)、[研究核读](../docs/MM09_RESEARCH_20261210.md)、[下一轮方案](../docs/MM09_EXECUTION_20261210.md)、[启动词](../prompts/MM09_START.txt)。本轮新增文件放独立分支，防止正在推送迁移回执的 main 写入器发生冲突。

### MM09 离线开发与测试

- 执行 `python scripts/mm09/flow.py`，读取同数据三个 128 案档位的 3,456 行，与九份 history 核对，均应结束旧配方，产生八类不同的后续任务，独立确认提名为空。`proposed_state=dispatch` 是回放判定。
- 执行 `python -m unittest discover -s scripts/mm09 -p 'test_*.py' -v`。决策 10 项、SQLite 事务账本 5 项通过。六个独立进程竞争同一任务只有一次领取，不同任务竞争同一额度未超支。重开无证据不重投，结算重放不重复扣款，故障注入事务回滚，确认必须校验指定收据字节匹配。
- D54 上还需要实现实际启动入口、六线工作器、跨进程协调与发布。下一证据为服务器在断开控制端后从真实评测进入下一节点的记录。本日离线工作没有启动 D54、改动旧任务、清理存储或发送任何真实硬件运动命令。

### D54 环境与历史回放

- 21:51—21:55，主机 autodl-container-pe4r4w4xj0-8b3376f6。未发现旧 MM09 实例。取 main 9daacdd3（已核验迁移 130/542），在隔离工作树以 bed493cf 接入固定 4b73e19f 新增的 24 个文件。MM08 继续发布，未改旧实验、未向个人盘回档。原始 CPU 配额 25 核，主存 120 GiB，显存 97887 MiB，初查 GPU 空闲。原生 MuJoCo 3.3.0、PyTorch 2.8.0+cu128。
- D54 执行 python -m unittest discover -s scripts/mm09 -p 'test_*.py' -v，15/15。python scripts/mm09/flow.py 重算 3456 行，九支平台、八类后继、提名零。已复核旧裁判、配置及关键模型哈希，冻结 5128 个互异 MM09 起点，确认与终测均未执行。入口运行根为 /root/autodl-tmp/mm09-20261210。此节点仅为预检。

### 22:02–22:04 原生分叉和重演

- 前次提交 cd7be9a438a08abde86cd66e495c729c952f1315 已按 SHA 回读。scripts.mm09.worker 调用原生 World，L6 预检账本已付 6,344 次决策，含恢复后继续执行的 72 次。诊断拉 15°、推 25° 各 1/1 通过原 12 事件，均为特权教师。六个预抓快照实际驻留分别为 0/74/134 ms 和 0/72/132 ms，各继续 12 拍，命令、qpos、事件序号、控制边界净力最大差均 0。
- B-local 1803/u131072 的旧开发 0147 同入口继承两事件。800 拍、7,993 个子步，到达超时。20 ms 最近 53.672 mm，2 ms 最近 53.615 mm，终止 343.512 mm，旧记录 343.517 mm。因末态存在微差，标为重演。峰值 21.97 N 出现在 reach_handle，不能按 open/hold 的 6 N 判断当时是否违规。两指与净力原始波形、401 帧完整解码的无声[影片](../results/multimodal/mm09_20261210/regression/0147-movie.mp4)随回执发布。尚未启动独立确认或终测。

### 22:06–22:18 工作器与故障验收

- 上次 eac840835465dacd18d7479d4c7c20ed24a0d83f 已回读。新诊断入口拉 25° 在线 B 编解码教师 1/1 从头 12 事件，拉 15° E0-wide 末包 0/1 驶近，32 秒物理时限结束。两组均不作晋级。五次原生预检累计 11,082 决策。
- 已实现单一 tmux 入口、SQLite 预扣与结算、复核后继、训练/重载、原生与单独的 Warp 开发、评测、无声视频及发布工作器。原生任务沿用原环境与裁判，单独记录后缀和干预。独立确认只允许相应冻结包，正式终测保持封存。尚未验证所有条件节点的运行结果。
- 22:15 旧传输入口仅在领取新 stage 前检查科学锁，在旧发布锁下核对原版本后安装。stream、回读、apply 与已存在清单的重试不受影响。旧发布者继续独立更新 main。无本机归档。
- 22:18 在 D54 临时目录注入进程退出、重复结算、预算短缺、故障隔离、待评测、STOP、文件缺失与本地 Git 断网、远端前进，逐项通过。真实断线流程另在同名 tmux 运行并单独报告。未发送实机命令。

### 22:20 首次断线验收未通过，保留原实例重试

- 22:19:03 同名会话 $58、窗格 %142 启动，SSH 退出已记录。调度器传入整份遥测而非 memory 子项，原有准入函数读取 stat 失败。8 条 A0 均待领取，新增活动租约 0，未放行扩量。更正内存参数后由原监督器重试，保留 queue/first-disconnect-failed.json、logs/coordinator.log 和此前实付。

<!-- MM09 0000001-0000025 -->
### 22:21:37 · 回执 0000001-0000025

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 03eec0903b2c，登记 c4e75e6cc40f，前序提交 6b546b0c27381e7663187313e6d12c3e8eb2852a。各线新结算 {'L6': 14, 'L1': 10, 'L2': 1}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000001-0000025/receipts.jsonl)。
- 物理回合与后缀共 23 次，分组 clean/pull15 3、clean/pull25 2、clean/push15 2、clean/push25 3、codec/pull25 1、old/push25 1、student/pull15 3、student/pull25 2、student/push15 2、student/push25 3、vision/pull15 1。首败 {'timeout:reach_handle': 3, 'timeout:approach_base': 1, 'operation_station_drift': 8}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 24116（预留 58212），L2 0（预留 29106），L3 0（预留 1200），L4 0（预留 19404），L5 0（预留 1952），L6 12836（预留 0），student 512（预留 0），vision 0（预留 5000）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 3.2485677975646228 核，GPU 0%，显存 0 MiB，剩余盘 371.3 GiB。
- 新权重 ['A1-fit']，影片 ['film-replay-0147']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- 控制端退出后在服务器独立完成 8 条教师回归，512 次更新后冻结、重载并评测 8 条后缀，新增抓持 0/8，自动完成 ['A3-hold-0000', 'A3-hold-0003']。这是断线验收，未计入开发或确认。
- A1-fit，22:21:13 至 22:21:20。实付 512，actor_sha=f31ed4f420c028a7ed779aec307debace9959cad80dbe5e16a19b4d1d6b9d5b5，cohort=ef74103910e0a028f88d6489a68904d0741a25af7fdd9ee3ce94a05571431a88，updates=512，sampled={'clean': 131072, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 46607}，eligible=22228，reloaded=True。

<!-- MM09 0000026-0000094 -->
### 22:22:22 · 回执 0000026-0000094

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 03eec0903b2c，登记 c4e75e6cc40f，前序提交 72711f33f01eed542e43ca93a013c07b23d0c7f5。各线新结算 {'L6': 7, 'L5': 5, 'L3': 2, 'L2': 4, 'L1': 15, 'L4': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000026-0000094/receipts.jsonl)。
- 物理回合与后缀共 27 次，分组 clean/pull15 2、clean/pull25 2、clean/push15 3、clean/push25 3、codec/pull15 2、codec/pull25 1、codec/push25 1、hybrid/pull15 1、hybrid/push15 1、hybrid/push25 1、old/push25 5、vision/pull15 4、vision/pull25 1。首败 {'timeout:settle': 1, 'operation_station_drift': 3, 'timeout:reach_handle': 2, 'door_contact_outside_manipulation': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 200133（预留 45120），L2 69271（预留 38808），L3 2400（预留 1200），L4 56821（预留 29106），L5 9150（预留 1952），L6 12836（预留 0），student 512（预留 0），vision 0（预留 5000），warp 1200（预留 1200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.999150589380726 核，GPU 29%，显存 11715 MiB，剩余盘 371.2 GiB。
- 新权重 []，影片 ['film-A2-eval-0000', 'film-A2-eval-0003', 'film-A3-hold-0000', 'film-A3-hold-0003', 'film-A0-data-0000', 'film-A0-data-0003', 'film-hybrid-0000']。大文件留 D54 的 jobs/对应节点目录。失败与重试 [['E0-none-0000', 'confirmed process exit without a complete receipt'], ['clean-0003', 'confirmed process exit without a complete receipt'], ['clean-0004', 'confirmed process exit without a complete receipt'], ['clean-0005', 'confirmed process exit without a complete receipt'], ['codec-A-0001', 'confirmed process exit without a complete receipt'], ['codec-A-0002', 'confirmed process exit without a complete receipt'], ['hybrid-0001', 'confirmed process exit without a complete receipt'], ['E0-none-0000', 'confirmed process exit without a complete receipt'], ['clean-0003', 'confirmed process exit without a complete receipt'], ['clean-0004', 'confirmed process exit without a complete receipt'], ['clean-0005', 'confirmed process exit without a complete receipt'], ['clean-0006', 'confirmed process exit without a complete receipt'], ['clean-0007', 'confirmed process exit without a complete receipt'], ['clean-0008', 'confirmed process exit without a complete receipt'], ['clean-0009', 'confirmed process exit without a complete receipt'], ['codec-A-0002', 'confirmed process exit without a complete receipt'], ['codec-A-0003', 'confirmed process exit without a complete receipt'], ['film-A2-eval-0003', 'confirmed process exit without a complete receipt'], ['hybrid-0001', 'confirmed process exit without a complete receipt'], ['hybrid-0002', 'confirmed process exit without a complete receipt'], ['E0-none-0000', 'confirmed process exit without a complete receipt'], ['clean-0004', 'confirmed process exit without a complete receipt'], ['clean-0005', 'confirmed process exit without a complete receipt'], ['clean-0006', 'confirmed process exit without a complete receipt'], ['clean-0008', 'confirmed process exit without a complete receipt'], ['clean-0009', 'confirmed process exit without a complete receipt'], ['codec-A-0002', 'confirmed process exit without a complete receipt'], ['codec-A-0003', 'confirmed process exit without a complete receipt'], ['film-A3-hold-0000', 'confirmed process exit without a complete receipt'], ['hybrid-0001', 'confirmed process exit without a complete receipt'], ['hybrid-0002', 'confirmed process exit without a complete receipt'], ['film-A3-hold-0000', 'confirmed process exit without a complete receipt'], ['pair-gpu', 'confirmed process exit without a complete receipt']]。队列 dispatch，未解决 ['clean-0004', 'clean-0005', 'codec-A-0002', 'hybrid-0001', 'E0-none-0000']。
- pair-native，22:21:37 至 22:21:52。实付 1200，。
- pair-matched，22:21:59 至 22:22:19。实付 1200，。

<!-- MM09 0000095-0000152 -->
### 22:23:07 · 回执 0000095-0000152

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 03eec0903b2c，登记 c4e75e6cc40f，前序提交 30f18031bead34dc8b5dc08a587c56e90b9b79d8。各线新结算 {'L1': 36, 'L6': 1, 'L5': 4, 'L2': 8, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000095-0000152/receipts.jsonl)。
- 物理回合与后缀共 52 次，分组 clean/pull15 1、clean/pull25 1、clean/push15 1、clean/push25 1、codec/pull15 1、codec/pull25 2、codec/push15 3、codec/push25 2、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、old/pull15 7、old/pull25 7、old/push15 10、old/push25 8、visible/pull15 1、vision/pull25 3。首败 {'timeout:reach_handle': 13, 'operation_station_drift': 12, 'unexpected_contact:other_robot_handle': 1, 'unexpected_contact:gripper_base_handle': 1, 'unexpected_contact:finger_non_grasp_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 228752（预留 0），L2 86354（预留 19404），L3 2400（预留 1200），L4 70881（预留 0），L5 12952（预留 0），L6 12836（预留 0），student 512（预留 0），vision 5000（预留 0），warp 3600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 9.517627177996618 核，GPU 20%，显存 11502 MiB，剩余盘 371.2 GiB。
- 新权重 ['visionfit-00']，影片 ['film-hybrid-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 [['pair-gpu', "FileNotFoundError [Errno 2] No such file or directory: '/root/autodl-tmp/mm09-20261210/pairing/input-0-1.npz'"], ['pair-gpu', "FileNotFoundError [Errno 2] No such file or directory: '/root/autodl-tmp/mm09-20261210/pairing/input-0-1.npz'"], ['fork-B-local-1802-raw-0129', 'confirmed process exit without a complete receipt'], ['E0-both-0001', 'confirmed process exit without a complete receipt']]。队列 dispatch，未解决 ['clean-0004', 'clean-0005', 'codec-A-0002', 'hybrid-0001', 'E0-none-0000', 'pair-gpu']。
- visionfit-00，22:21:37 至 22:23:05。实付 5000，actor_sha=3b62bd72d52651ed56b043665174d13425d1526a16a42774c16d4d2e360e02c6，updates=5000，reloaded=True。

<!-- MM09 0000153-0000161 -->
### 22:25:07 · 回执 0000153-0000161

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 03eec0903b2c，登记 c4e75e6cc40f，前序提交 4830f7b033099c210005cf0201d69c85aec8a056。各线新结算 {'L2': 2, 'L1': 3, 'L6': 1, 'L4': 1, 'L3': 1, 'L5': 1}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000153-0000161/receipts.jsonl)。
- 物理回合与后缀共 6 次，分组 codec/pull15 1、codec/pull25 1、old/pull15 1、old/pull25 1、old/push15 1、visible/pull25 1。首败 {}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 230239（预留 0），L2 92277（预留 0），L3 3600（预留 0），L4 73788（预留 0），L5 12952（预留 0），L6 12836（预留 0），student 512（预留 0），vision 10000（预留 0），warp 3600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 0.13433344804889735 核，GPU 0%，显存 12106 MiB，剩余盘 371.0 GiB。
- 新权重 ['visionfit-01']，影片 ['film-visible-0000']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 paused，未解决 ['clean-0004', 'clean-0005', 'codec-A-0002', 'hybrid-0001', 'E0-none-0000', 'pair-gpu']。
- pair-xml33，22:21:52 至 22:23:57。实付 1200，。
- visionfit-01，22:23:12 至 22:24:44。实付 5000，actor_sha=52b3ef835362110d36b52e3649629234fb4e74387c518d3c95c93367d060e3d8，updates=10000，reloaded=True。

### 22:20–22:26 断线复测和扩量纠偏

- 22:20:40，控制连接与启动命令退出后，原会话 $58/%142 的协调器 903784 接续。22:20:41–22:21:13 四任务各两个全程教师均通过 12 事件。22:21:13–20，V1-A 1901 进行 512 次更新，共 131,072 有效目标。冻结并重载 f31ed4f420c028a7ed779aec307debace9959cad80dbe5e16a19b4d1d6b9d5b5。22:21:20–25 八条闭环后缀均因操作站位漂移而失败，新增抓持 0/8。服务器在 22:21:26 自行派发 A3-hold 两案，22:21:36 均以到达超时结束，随即自行扩量。19 份验收回执、文件 SHA 和结算逐项回读。首份自动发布 72711f33f01eed542e43ca93a013c07b23d0c7f5。该链仅为断线验收。
- 扩量时个别新进程的 /proc 命令行暂为空，进程身份断言在物理执行前拒绝。Warp 批量回放还缺旧窗口的运行内路径。22:23:14 暂停发新任务，已领取的作业继续完成，两个视觉训练块累计 10,000 更新。待活动数归零后，仅重载本轮空闲协调器。修正命令行有效性和输入链接的 SHA 检查，36 次并发启动身份复测通过，原有 15 项测试和隔离故障验收重跑通过。保留首次失败的全部账项，未确认部分仍按上界占用，单列在 decisions/worker-repair.json。六项失败任务按修订实现重新领取，未经再次执行不能认定已恢复。
- 原 B-local 实测关节增量的在线教师重编码在推门上触发意外接触、到达超时。前四条干净训练轨迹的关节 6 绝对参考与实测差可达 0.266 rad。新增 Bcmd 用上次实际下发的命令作基准，仍使用 1.4 rad/s、每拍 0.05 归一化上限，单独编号重验。旧 B-local 的未通过结果保留。

<!-- MM09 0000162-0000261 -->
### 22:27:57 · 回执 0000162-0000261

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 b8639849a59e924497eb93df274b4fb24569f654。各线新结算 {'L1': 58, 'L2': 16, 'L5': 16, 'L4': 10}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000162-0000261/receipts.jsonl)。
- 物理回合与后缀共 99 次，分组 clean/pull15 3、clean/pull25 3、clean/push15 2、clean/push25 1、codec/pull15 4、codec/pull25 4、codec/push15 4、codec/push25 4、engine/pull15 1、engine/pull25 1、engine/push15 1、hybrid/pull25 1、old/pull15 11、old/pull25 11、old/push15 13、old/push25 14、visible/pull15 1、visible/pull25 1、visible/push15 2、visible/push25 2、vision/pull15 2、vision/pull25 2、vision/push15 6、vision/push25 5。首败 {'unexpected_contact:finger_non_grasp_handle': 2, 'timeout:settle': 1, 'timeout:reach_handle': 48, 'door_contact_outside_manipulation': 2, 'unexpected_contact:robot_frame': 4, 'timeout:approach_base': 5, 'grip_base_handle_or_load_limit': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 291795（预留 97020），L2 122584（预留 19404），L3 3600（预留 0），L4 97042（预留 29106），L5 26645（预留 3904），L6 12836（预留 0），student 512（预留 49152），vision 15000（预留 5000），warp 3600（预留 1200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.943285697639208 核，GPU 98%，显存 14995 MiB，剩余盘 371.1 GiB。
- 新权重 ['visionfit-02']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-02，22:26:21 至 22:27:52。实付 5000，actor_sha=7e00b37fbffa432a2dad0f2fe4a3d5163a6dc12e9ca49074aeaa9451ec5d4a18，updates=15000，reloaded=True。

<!-- MM09 0000262-0000301 -->
### 22:28:46 · 回执 0000262-0000301

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 4891ab79301488ed0b7a3cfc81ac9bc98ee24894。各线新结算 {'L1': 15, 'L4': 8, 'L2': 5, 'L5': 5, 'L3': 6, 'L6': 1}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000262-0000301/receipts.jsonl)。
- 物理回合与后缀共 35 次，分组 clean/pull15 4、clean/pull25 3、clean/push15 4、clean/push25 4、codec/push15 1、codec/push25 1、contact/pull15 2、engine/pull15 1、engine/pull25 1、engine/push15 1、engine/push25 2、entry/pull15 1、entry/pull25 1、entry/push15 1、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、vision/pull15 1、vision/pull25 1、vision/push15 1、vision/push25 2。首败 {'door_contact_outside_manipulation': 2, 'timeout:approach_base': 6, 'unexpected_contact:finger_non_grasp_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 333676（预留 106722），L2 131073（预留 2752），L3 7078（预留 7752），L4 113051（预留 29106），L5 34645（预留 1952），L6 12836（预留 0），student 512（预留 49152），vision 15000（预留 5000），rl 4（预留 4），warp 8000（预留 3200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 22.02925583444978 核，GPU 100%，显存 18210 MiB，剩余盘 370.6 GiB。
- 新权重 ['ppo-pull-3-128', 'ppo-push-3-128']，影片 ['film-estimated-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pair-gpu，22:26:21 至 22:28:32。实付 1200，。
- pair-compare，22:28:33 至 22:28:35。实付 0，passed={'native-matched': 14, 'native-gpu': 14, 'matched-gpu': 32}。
- ppo-pull-3-128，22:28:35 至 22:28:43。实付 3200，actor_sha=ef1f342ca3db990a7a1b448e43b0c79f2abf47860246d85877bbef17b6336667，wins=0，denominator=128，reloaded=True。
- ppo-push-3-128，22:28:44 至 22:28:46。实付 3200，actor_sha=240d9f34e442a67a3655ff64d0ab4b50a7bd6ffdfcb3fe574c0060ad3914ac10，wins=0，denominator=128，reloaded=True。

<!-- MM09 0000302-0000355 -->
### 22:29:30 · 回执 0000302-0000355

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 d1b822f44d2a73fe9cc7b8271aa6b34a2675afbd。各线新结算 {'L2': 12, 'L1': 31, 'L5': 3, 'L3': 4, 'L4': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000302-0000355/receipts.jsonl)。
- 物理回合与后缀共 52 次，分组 clean/pull15 5、clean/pull25 5、clean/push15 4、clean/push25 5、contact/pull15 4、dagger/pull15 3、dagger/pull25 3、dagger/push15 3、dagger/push25 3、entry/pull15 1、entry/pull25 1、entry/push15 1、entry/push25 1、hybrid/pull15 2、hybrid/pull25 1、hybrid/push25 1、student/pull15 2、student/pull25 2、student/push15 2、student/push25 1、vision/pull15 2。首败 {'timeout:settle': 13, 'operation_station_drift': 4, 'grip_base_handle_or_load_limit': 1, 'unexpected_contact:robot_frame': 3, 'timeout:approach_base': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 387260（预留 93072），L2 136029（预留 15504），L3 13783（预留 7752），L4 122644（预留 29106），L5 37016（预留 1952），L6 12836（预留 0），student 16896（预留 49152），vision 20000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.45504477136929 核，GPU 100%，显存 17430 MiB，剩余盘 370.1 GiB。
- 新权重 ['pilot-V1-A-c0-r0', 'visionfit-03']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-A-c0-r0，22:27:11 至 22:29:11。实付 16384，actor_sha=b846ffbaaa947e2b6f3b8523396bfa91933fe1b1631424554aeaa83bce749ef8，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1478949}，eligible=44824，reloaded=True。
- visionfit-03，22:27:53 至 22:29:26。实付 5000，actor_sha=3fd403c5d3587bd15ddbf86de8992752ffaf698fd9788e2564ee32aa94111b18，updates=20000，reloaded=True。

<!-- MM09 0000356-0000470 -->
### 22:30:18 · 回执 0000356-0000470

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 fd5ae9179f346803a927db537fb2556d33737991。各线新结算 {'L1': 65, 'L2': 20, 'L4': 6, 'L3': 6, 'L5': 2, 'L6': 16}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000356-0000470/receipts.jsonl)。
- 物理回合与后缀共 97 次，分组 clean/pull15 1、clean/pull25 2、clean/push15 2、clean/push25 2、contact/pull15 6、dagger/pull15 9、dagger/pull25 9、dagger/push15 9、dagger/push25 8、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 2、hybrid/push25 2、old/push25 26、student/pull15 4、student/pull25 4、student/push15 3、student/push25 4、vision/pull15 1、vision/pull25 1。首败 {'timeout:settle': 10, 'unexpected_contact:robot_frame': 18, 'operation_station_drift': 37, 'timeout:reach_handle': 3, 'door_contact_outside_manipulation': 1, 'unexpected_contact:finger_non_grasp_handle': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 432200（预留 10520），L2 141920（预留 15504），L3 20860（预留 7752），L4 139708（预留 29106），L5 38626（预留 1952），L6 12836（预留 0），student 49664（预留 32768），vision 20000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.758824927806902 核，GPU 99%，显存 16977 MiB，剩余盘 369.8 GiB。
- 新权重 ['pilot-V2-A-c0-r0', 'pilot-V3-A-c0-r0']，影片 ['film-pilot-V1-A-c0-r0-test-0008', 'film-pilot-V1-A-c0-r0-test-0012', 'film-pilot-V1-A-c0-r0-test-0004', 'film-pilot-V1-A-c0-r0-test-0010', 'film-pilot-V1-A-c0-r0-test-0006', 'film-pilot-V1-A-c0-r0-test-0011', 'film-fork-B-local-1802-handoff-0147-t83', 'film-fork-B-local-1802-handoff-0147-t3', 'film-fork-B-local-1802-teacher-0147-t3', 'film-fork-B-local-1802-teacher-0147-t83', 'film-fork-B-local-1802-servo-0147-t83', 'film-fork-B-local-1802-servo-0147-t420', 'film-fork-B-local-1803-handoff-0147-t559', 'film-fork-B-local-1803-handoff-0147-t567', 'film-fork-B-local-1803-servo-0147-t567', 'film-fork-B-local-1803-servo-0147-t559']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V2-A-c0-r0，22:27:42 至 22:29:53。实付 16384，actor_sha=9094d575b26093e70142eb81f6a2125682a65b9354f913c5852a4c105b995eef，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1478949}，eligible=44824，reloaded=True。
- pilot-V3-A-c0-r0，22:27:53 至 22:29:55。实付 16384，actor_sha=fad909c7a08ee0b575b5ec9e600f6a4276e5bd8aea26e4fd783a9d63316e03cf，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1478949}，eligible=44824，reloaded=True。

<!-- MM09 0000471-0000565 -->
### 22:31:03 · 回执 0000471-0000565

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 dca23fb8565131918baf2f85d9cd2021761d3778。各线新结算 {'L1': 53, 'L2': 11, 'L6': 20, 'L5': 4, 'L4': 5, 'L3': 2}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000471-0000565/receipts.jsonl)。
- 物理回合与后缀共 74 次，分组 contact/push15 2、hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 1、hybrid/push25 1、old/pull15 1、old/push15 27、old/push25 25、student/pull15 3、student/pull25 2、student/push15 3、student/push25 3、vision/pull25 2、vision/push15 1。首败 {'unexpected_contact:robot_frame': 5, 'operation_station_drift': 19, 'timeout:reach_handle': 17, 'unexpected_contact:robot_panel': 3, 'timeout:approach_base': 1, 'unexpected_contact:finger_non_grasp_handle': 2, 'door_contact_outside_manipulation': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 462815（预留 10520），L2 147555（预留 15504），L3 24264（预留 7752），L4 150679（预留 29106），L5 41519（预留 1952），L6 12836（预留 0），student 49664（预留 32768），vision 25000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.29543221826027 核，GPU 99%，显存 16763 MiB，剩余盘 369.8 GiB。
- 新权重 ['visionfit-04']，影片 ['film-fork-B-local-1803-teacher-0147-t559', 'film-fork-B-local-1803-teacher-0147-t567', 'film-fork-B-local-1803-handoff-0195-t506', 'film-fork-B-local-1803-handoff-0195-t505', 'film-fork-B-local-1803-teacher-0195-t506', 'film-fork-B-local-1803-teacher-0195-t505', 'film-fork-B-local-1803-servo-0195-t506', 'film-fork-B-local-1803-servo-0195-t505', 'film-fork-B-local-1803-servo-0239-t560', 'film-fork-B-local-1803-servo-0239-t589', 'film-fork-B-local-1803-teacher-0239-t589', 'film-fork-B-local-1803-teacher-0239-t560', 'film-fork-B-local-1802-handoff-0195-t3', 'film-fork-B-local-1802-handoff-0195-t50', 'film-fork-B-local-1802-teacher-0195-t3', 'film-fork-B-local-1802-teacher-0195-t50', 'film-fork-B-local-1802-servo-0195-t3', 'film-fork-B-local-1802-servo-0195-t50', 'film-fork-B-local-1803-teacher-0166-t645', 'film-fork-B-local-1803-teacher-0166-t621']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-04，22:29:27 至 22:30:56。实付 5000，actor_sha=7ef281a718c03ee71078810691bb53773221e1f0d664fcd858e42c2e8615830e，updates=25000，reloaded=True。

<!-- MM09 0000566-0000722 -->
### 22:31:48 · 回执 0000566-0000722

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 811df9300a313d1dfd7f5c97bb55c1a360a24d0d。各线新结算 {'L1': 115, 'L2': 14, 'L6': 19, 'L3': 3, 'L4': 4, 'L5': 2}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000566-0000722/receipts.jsonl)。
- 物理回合与后缀共 137 次，分组 contact/push15 3、dagger/pull15 11、dagger/pull25 11、dagger/push15 11、dagger/push25 11、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、old/pull15 25、old/pull25 23、old/push15 13、old/push25 10、student/pull15 3、student/pull25 4、student/push15 3、student/push25 3、vision/push15 2。首败 {'timeout:reach_handle': 26, 'operation_station_drift': 87, 'door_contact_outside_manipulation': 1, 'timeout:settle': 5, 'unexpected_contact:robot_frame': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 494739（预留 10520），L2 156102（预留 23256），L3 29230（预留 7752），L4 165032（预留 29106），L5 43717（预留 1952），L6 12836（预留 0），student 66048（预留 16384），vision 25000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.24033677415913 核，GPU 88%，显存 15562 MiB，剩余盘 369.7 GiB。
- 新权重 ['pilot-V2-Bcmd-c0-r0']，影片 ['film-fork-B-local-1803-servo-0166-t645', 'film-fork-B-local-1803-servo-0166-t621', 'film-fork-B-local-1803-handoff-0170-t525', 'film-fork-B-local-1803-handoff-0170-t546', 'film-fork-B-local-1803-teacher-0170-t546', 'film-fork-B-local-1803-teacher-0170-t525', 'film-fork-B-local-1803-servo-0170-t546', 'film-fork-B-local-1803-servo-0170-t525', 'film-pilot-V2-A-c0-r0-test-0005', 'film-pilot-V2-A-c0-r0-test-0001', 'film-pilot-V2-A-c0-r0-test-0000', 'film-pilot-V2-A-c0-r0-test-0011', 'film-pilot-V2-A-c0-r0-test-0003', 'film-pilot-V2-A-c0-r0-test-0014', 'film-pilot-V2-A-c0-r0-test-0007', 'film-pilot-V2-A-c0-r0-test-0015', 'film-pilot-V2-A-c0-r0-test-0009', 'film-fork-B-local-1803-handoff-0128-t334', 'film-fork-B-local-1803-handoff-0128-t357']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V2-Bcmd-c0-r0，22:29:12 至 22:31:15。实付 16384，actor_sha=c40467a01cd405beb2ec47ee7468b13df14018c22d9322ea0adfdbc724bd7316，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1974807}，eligible=44824，reloaded=True。

<!-- MM09 0000723-0000863 -->
### 22:32:33 · 回执 0000723-0000863

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 ccb90c3831a376c55298f650f58d51553076d2cf。各线新结算 {'L1': 70, 'L4': 5, 'L6': 21, 'L5': 3, 'L2': 38, 'L3': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000723-0000863/receipts.jsonl)。
- 物理回合与后缀共 116 次，分组 contact/push15 4、dagger/pull15 11、dagger/pull25 11、dagger/push15 10、dagger/push25 11、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 2、hybrid/push25 1、old/pull15 7、old/pull25 7、old/push15 7、old/push25 7、student/pull15 8、student/pull25 8、student/push15 9、student/push25 9、vision/push25 2。首败 {'operation_station_drift': 66, 'door_contact_outside_manipulation': 2, 'timeout:reach_handle': 9, 'unexpected_contact:finger_non_grasp_handle': 11, 'unexpected_contact:other_robot_handle': 5, 'unexpected_contact:gripper_base_handle': 2, 'arm_joint_limit:piper_joint5': 1, 'timeout:settle': 1, 'unexpected_contact:robot_self': 9, 'unexpected_contact:robot_frame': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 516675（预留 77520），L2 165353（预留 1052），L3 33276（预留 7752），L4 178742（预留 29106），L5 45772（预留 1952），L6 12836（预留 0），student 82432（预留 49152），vision 30000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.596871473368857 核，GPU 46%，显存 14253 MiB，剩余盘 369.6 GiB。
- 新权重 ['pilot-V3-Bcmd-c0-r0', 'visionfit-05']，影片 ['film-fork-B-local-1803-handoff-0128-t4', 'film-fork-B-local-1803-teacher-0128-t4', 'film-fork-B-local-1803-teacher-0128-t334', 'film-fork-B-local-1803-servo-0128-t334', 'film-fork-B-local-1803-servo-0128-t4', 'film-fork-B-local-1803-teacher-0239', 'film-fork-B-local-1803-teacher-0195', 'film-fork-B-local-1803-teacher-0147', 'film-fork-B-local-1802-handoff-0129-t4', 'film-fork-B-local-1802-handoff-0129-t798', 'film-fork-A-1803-raw-0135', 'film-fork-A-1803-raw-0159', 'film-fork-A-1803-raw-0132', 'film-pilot-V3-A-c0-r0-test-0010', 'film-pilot-V3-A-c0-r0-test-0011', 'film-pilot-V3-A-c0-r0-test-0001', 'film-pilot-V3-A-c0-r0-test-0006', 'film-pilot-V3-A-c0-r0-test-0013', 'film-pilot-V3-A-c0-r0-test-0008', 'film-pilot-V2-Bcmd-c0-r0-test-0015', 'film-pilot-V2-Bcmd-c0-r0-test-0000']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V3-Bcmd-c0-r0，22:29:54 至 22:31:49。实付 16384，actor_sha=924de867c118126017a7bcf542559fc2e184d4f9a779e04ebce9d00218c374bc，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1974807}，eligible=44824，reloaded=True。
- cal-1，22:32:04 至 22:32:04。实付 0，eligible=8。
- cal-2，22:32:16 至 22:32:16。实付 0，eligible=4。
- visionfit-05，22:30:57 至 22:32:23。实付 5000，actor_sha=4af31ec773e00c53367cf35a5d1641101d87711ff2009e7e42cbb7e2c89b726f，updates=30000，reloaded=True。

<!-- MM09 0000864-0000922 -->
### 22:33:17 · 回执 0000864-0000922

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 1a5f1f10ca0895c1828bfa2af523ffdba047bdd1。各线新结算 {'L6': 9, 'L5': 4, 'L2': 17, 'L4': 5, 'L1': 21, 'L3': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000864-0000922/receipts.jsonl)。
- 物理回合与后缀共 50 次，分组 contact/push15 3、dagger/pull15 4、dagger/pull25 4、dagger/push15 5、dagger/push25 4、dart/pull15 6、dart/pull25 5、dart/push15 5、dart/push25 5、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 2、vision/pull15 3、vision/push25 1。首败 {'door_contact_outside_manipulation': 1, 'unexpected_contact:robot_frame': 9, 'operation_station_drift': 8, 'timeout:approach_base': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 564682（预留 85272），L2 170252（预留 2104），L3 37867（预留 7752），L4 193036（预留 29106），L5 50555（预留 1952），L6 12836（预留 0），student 82432（预留 49152），vision 30000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.630919306717566 核，GPU 100%，显存 19393 MiB，剩余盘 369.6 GiB。
- 新权重 []，影片 ['film-pilot-V2-Bcmd-c0-r0-test-0012', 'film-pilot-V2-Bcmd-c0-r0-test-0001', 'film-pilot-V3-Bcmd-c0-r0-test-0012', 'film-pilot-V3-Bcmd-c0-r0-test-0004', 'film-pilot-V3-Bcmd-c0-r0-test-0009', 'film-pilot-V3-Bcmd-c0-r0-test-0006', 'film-pilot-V3-Bcmd-c0-r0-test-0007', 'film-pilot-V3-Bcmd-c0-r0-test-0015', 'film-pilot-V3-Bcmd-c0-r0-test-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0000923-0000971 -->
### 22:34:03 · 回执 0000923-0000971

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 b58f1aa84bf0c0bcf4d78237c14f856f1145660f。各线新结算 {'L4': 5, 'L5': 5, 'L3': 2, 'L1': 26, 'L2': 11}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000923-0000971/receipts.jsonl)。
- 物理回合与后缀共 48 次，分组 contact/pull25 2、dagger/pull15 3、dagger/pull25 3、dagger/push15 2、dagger/push25 3、dart/pull15 5、dart/pull25 6、dart/push15 6、dart/push25 5、hybrid/pull15 2、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、old/push15 2、old/push25 2、vision/pull15 2、vision/pull25 2。首败 {'operation_station_drift': 8, 'timeout:reach_handle': 4, 'unexpected_contact:robot_frame': 3, 'timeout:approach_base': 1, 'door_contact_outside_manipulation': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 614979（预留 44020），L2 175887（预留 2104），L3 41902（预留 15504），L4 206820（预留 29106），L5 54461（预留 1952），L6 12836（预留 0），student 82432（预留 49152），vision 35000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.267660031083246 核，GPU 97%，显存 19393 MiB，剩余盘 369.5 GiB。
- 新权重 ['visionfit-06']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-06，22:32:23 至 22:33:54。实付 5000，actor_sha=fba795b8d2e065e4da6c46bb146806d16166ce1400b6e96b7514cca5e80123cc，updates=35000，reloaded=True。

<!-- MM09 0000972-0001091 -->
### 22:34:49 · 回执 0000972-0001091

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 6a3a318bd835b074d7b16678daf364f717a8fd76。各线新结算 {'L1': 44, 'L3': 6, 'L2': 55, 'L4': 5, 'L5': 4, 'L6': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0000972-0001091/receipts.jsonl)。
- 物理回合与后缀共 111 次，分组 contact/pull25 6、dagger/pull15 1、dagger/pull25 1、dagger/push15 2、dagger/push25 2、dart/pull15 1、dart/pull25 1、dart/push15 1、dart/push25 2、hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 1、hybrid/push25 1、old/pull15 11、old/pull25 11、old/push15 9、old/push25 8、student/pull15 11、student/pull25 11、student/push15 12、student/push25 12、vision/pull25 3、vision/push15 1。首败 {'operation_station_drift': 46, 'timeout:reach_handle': 37, 'door_contact_outside_manipulation': 2, 'unexpected_contact:robot_frame': 6, 'timeout:approach_base': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 651557（预留 10520），L2 185451（预留 32060），L3 52138（预留 15504），L4 220834（预留 29106），L5 58658（预留 1952），L6 12836（预留 0），student 131584（预留 0），vision 35000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.011144071120654 核，GPU 21%，显存 16744 MiB，剩余盘 369.4 GiB。
- 新权重 ['pilot-V1-Bcmd-c0-r0', 'pilot-V0-Bcmd-c0-r0', 'pilot-V0-A-c0-r0']，影片 ['film-pilot-V1-Bcmd-c0-r0-test-0014', 'film-pilot-V1-Bcmd-c0-r0-test-0004', 'film-pilot-V1-Bcmd-c0-r0-test-0006', 'film-pilot-V0-Bcmd-c0-r0-test-0005', 'film-pilot-V0-Bcmd-c0-r0-test-0011', 'film-pilot-V0-Bcmd-c0-r0-test-0002']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-Bcmd-c0-r0，22:32:21 至 22:34:13。实付 16384，actor_sha=feb4a59e7a09e2c13b3f00adadb02a96c84100fce46adec134b361fc5bcdf4bb，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1974807}，eligible=44824，reloaded=True。
- pilot-V0-Bcmd-c0-r0，22:32:22 至 22:34:15。实付 16384，actor_sha=150670a5e3095cf650f7f482366e6b2a290afe05dbf2f47f256c08af8069b5ca，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1974807}，eligible=44824，reloaded=True。
- pilot-V0-A-c0-r0，22:32:21 至 22:34:17。实付 16384，actor_sha=4adb0f366863dfc8194ae2823e76147b731a11131769a65033b9b5281e1dc0eb，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1478949}，eligible=44824，reloaded=True。

<!-- MM09 0001092-0001208 -->
### 22:35:34 · 回执 0001092-0001208

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 ce9b6a757820c83aee9bb24a0e9cb3732f1b851d。各线新结算 {'L1': 50, 'L5': 5, 'L2': 44, 'L3': 5, 'L4': 5, 'L6': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001092-0001208/receipts.jsonl)。
- 物理回合与后缀共 108 次，分组 contact/pull25 4、contact/push25 1、dagger/pull15 11、dagger/pull25 11、dagger/push15 10、dagger/push25 10、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 2、hybrid/push25 1、old/pull15 12、old/pull25 12、old/push15 13、old/push25 13、student/pull15 1、student/pull25 1、vision/push15 4。首败 {'timeout:reach_handle': 31, 'operation_station_drift': 29, 'timeout:approach_base': 2, 'unexpected_contact:other_robot_handle': 1, 'unexpected_contact:robot_self': 4, 'unexpected_contact:gripper_base_handle': 1, 'unexpected_contact:finger_non_grasp_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 685743（预留 10520），L2 199613（预留 4208），L3 58747（预留 15504），L4 234676（预留 29106），L5 62925（预留 1952），L6 12836（预留 0），student 131584（预留 16384），vision 40000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.921551731207945 核，GPU 13%，显存 17630 MiB，剩余盘 369.3 GiB。
- 新权重 ['visionfit-07']，影片 ['film-pilot-V0-A-c0-r0-test-0014', 'film-pilot-V0-A-c0-r0-test-0012', 'film-pilot-V0-A-c0-r0-test-0013', 'film-pilot-V0-A-c0-r0-test-0010', 'film-pilot-V0-A-c0-r0-test-0015', 'film-pilot-V0-A-c0-r0-test-0002', 'film-pilot-V0-A-c0-r0-test-0004', 'film-pilot-V0-A-c0-r0-test-0008']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-07，22:33:54 至 22:35:21。实付 5000，actor_sha=086d0a1ce63c5a879fbba97270f6a13de591f05021299b4cc75fdc5755e989a9，updates=40000，reloaded=True。

<!-- MM09 0001209-0001320 -->
### 22:36:18 · 回执 0001209-0001320

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 6687363b117a6253174e3856998ae415a102c525。各线新结算 {'L2': 50, 'L1': 43, 'L3': 6, 'L4': 5, 'L5': 4, 'L6': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001209-0001320/receipts.jsonl)。
- 物理回合与后缀共 108 次，分组 contact/push25 6、dagger/pull15 11、dagger/pull25 11、dagger/push15 12、dagger/push25 12、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 2、old/pull15 11、old/pull25 11、old/push15 11、old/push25 10、student/pull15 4、vision/push25 4。首败 {'operation_station_drift': 39, 'timeout:reach_handle': 47, 'door_contact_outside_manipulation': 2, 'unexpected_contact:robot_frame': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 718543（预留 10520），L2 208897（预留 2104），L3 69585（预留 15504），L4 248989（预留 29106），L5 66164（预留 1952），L6 12836（预留 0），student 131584（预留 32768），vision 40000（预留 5000），rl 8（预留 0），warp 11200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.267217202027872 核，GPU 89%，显存 18058 MiB，剩余盘 369.3 GiB。
- 新权重 []，影片 ['film-fork-B-local-1802-raw-0195', 'film-fork-B-local-1802-raw-0147', 'film-fork-B-local-1802-raw-0131', 'film-fork-B-local-1802-raw-0143']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0001321-0001404 -->
### 22:37:04 · 回执 0001321-0001404

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 ae53a6bd4c9c8488d1c588a3b3f25074b84e3735。各线新结算 {'L1': 44, 'L5': 6, 'L6': 4, 'L2': 16, 'L4': 5, 'L3': 9}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001321-0001404/receipts.jsonl)。
- 物理回合与后缀共 74 次，分组 contact/push25 5、hybrid/pull15 2、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、old/pull15 11、old/pull25 11、old/push15 11、old/push25 11、student/pull15 3、student/pull25 4、student/push15 4、student/push25 4、vision/pull15 4、vision/push25 1。首败 {'timeout:reach_handle': 47, 'door_contact_outside_manipulation': 3, 'operation_station_drift': 2, 'unexpected_contact:robot_frame': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 756143（预留 11572），L2 215025（预留 16556），L3 75330（预留 0），L4 262850（预留 29106），L5 70535（预留 1952），L6 12836（预留 0），student 147968（预留 32768），vision 45000（预留 5000），rl 24（预留 4），warp 49600（预留 25600）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.543992876670064 核，GPU 76%，显存 21004 MiB，剩余盘 369.2 GiB。
- 新权重 ['visionfit-08', 'ppo-pull-3-256', 'ppo-push-3-256', 'ppo-pull-3-512', 'pilot-V0-A-c1-r0', 'ppo-push-3-512']，影片 ['film-fork-B-local-1802-raw-0137', 'film-fork-B-local-1802-vx-0147', 'film-fork-B-local-1802-vx-0140', 'film-fork-B-local-1802-vx-0137']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-08，22:35:22 至 22:36:49。实付 5000，actor_sha=1a3085249954a0d291ab0de063ebeda989d05ca2cc094a1243a2eac05704e529，updates=45000，reloaded=True。
- ppo-pull-3-256，22:36:49 至 22:36:56。实付 6400，actor_sha=530eb61528430c257047b5bde483a3b21a83d145f995bc4133e210b3715515db，wins=0，denominator=256，reloaded=True。
- ppo-push-3-256，22:36:56 至 22:36:58。实付 6400，actor_sha=0faa70d9313705502e48e6d50e1959283affdc4e3f2efe0fd618bd2cda9fb9c3，wins=0，denominator=256，reloaded=True。
- ppo-pull-3-512，22:36:59 至 22:37:00。实付 12800，actor_sha=871724bf7b502beafd436ae0181695a15b11175b6e8597a4c70a65d975a57058，wins=0，denominator=512，reloaded=True。
- pilot-V0-A-c1-r0，22:35:12 至 22:37:01。实付 16384，actor_sha=cee673560b77f587179c72ca1e54db32762e8837cc2ba4a0e9bdea94bf72217d，cohort=2a8d502e27b1364d9ee7242d4145ee203bdfbc7d50ceec1c83f786ed64f53c41，updates=16384，sampled={'clean': 3872336, 'DART': 0, 'DAgger': 321968, 'specialist': 0, 'change': 1585112}，eligible=48331，reloaded=True。
- ppo-push-3-512，22:37:01 至 22:37:02。实付 12800，actor_sha=9bcd12c22d07d563255ac980cc63eb108b327cfc0d074f897ca86f1ad6bc452d，wins=0，denominator=512，reloaded=True。

<!-- MM09 0001405-0001498 -->
### 22:37:49 · 回执 0001405-0001498

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 964651eb9e190d6bbc5e789f77a9d599115efcea。各线新结算 {'L3': 1, 'L1': 54, 'L2': 19, 'L4': 5, 'L5': 6, 'L6': 9}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001405-0001498/receipts.jsonl)。
- 物理回合与后缀共 84 次，分组 hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 1、hybrid/push25 1、old/pull15 14、old/pull25 13、old/push15 13、old/push25 14、student/pull15 5、student/pull25 6、student/push15 4、student/push25 4、vision/pull15 1、vision/pull25 5。首败 {'timeout:reach_handle': 35, 'operation_station_drift': 8, 'door_contact_outside_manipulation': 1, 'unexpected_contact:finger_non_grasp_handle': 4, 'timeout:settle': 1, 'grip_base_handle_or_load_limit': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 791243（预留 3156），L2 223127（预留 0），L3 75330（预留 0），L4 274957（预留 29106），L5 74227（预留 1952），L6 12836（预留 0），student 147968（预留 32768），vision 45000（预留 5000），rl 28（预留 388），warp 75200（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.388027824496664 核，GPU 100%，显存 23004 MiB，剩余盘 369.2 GiB。
- 新权重 ['ppo-pull-3-1024']，影片 ['film-fork-B-local-1802-wz-0134', 'film-fork-B-local-1802-wz-0156', 'film-fork-B-local-1802-wz-0137', 'film-fork-B-local-1802-hold-0135', 'film-fork-B-local-1802-hold-0140', 'film-fork-B-local-1802-hold-0137', 'film-pilot-V0-A-c1-r0-test-0009', 'film-pilot-V0-A-c1-r0-test-0001', 'film-pilot-V0-A-c1-r0-test-0005']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- ppo-pull-3-1024，22:37:03 至 22:37:05。实付 25600，actor_sha=af6c25410c76d089e3a0111380a26ece216d643d4c56f6e9c99997508442524d，wins=0，denominator=1024，reloaded=True。

<!-- MM09 0001499-0001594 -->
### 22:38:36 · 回执 0001499-0001594

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 30f1a20d630e7f6f696af1ff124795e938b171d0。各线新结算 {'L6': 8, 'L1': 44, 'L2': 33, 'L4': 6, 'L5': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001499-0001594/receipts.jsonl)。
- 物理回合与后缀共 85 次，分组 dagger/pull15 4、dagger/pull25 3、dagger/push15 3、dagger/push25 3、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 2、hybrid/push25 2、old/pull15 11、old/pull25 11、old/push15 11、old/push25 11、student/pull15 5、student/pull25 5、student/push15 4、student/push25 4、vision/push15 4。首败 {'operation_station_drift': 25, 'unexpected_contact:finger_non_grasp_handle': 4, 'timeout:reach_handle': 43, 'door_contact_outside_manipulation': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 819625（预留 10520），L2 230444（预留 38760），L3 75330（预留 0），L4 288634（预留 29106），L5 78168（预留 1952），L6 12836（预留 0），student 180736（预留 0），vision 50000（预留 5000），rl 28（预留 388），warp 75200（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.9186332512225 核，GPU 61%，显存 21337 MiB，剩余盘 369.1 GiB。
- 新权重 ['pilot-V0-Bcmd-c1-r0', 'visionfit-09', 'pilot-V1-A-c1-r0']，影片 ['film-pilot-V0-A-c1-r0-test-0007', 'film-pilot-V0-A-c1-r0-test-0002', 'film-pilot-V0-A-c1-r0-test-0015', 'film-pilot-V0-A-c1-r0-test-0011', 'film-pilot-V0-A-c1-r0-test-0003', 'film-fork-B-local-1802-base-0135', 'film-fork-B-local-1802-base-0140', 'film-fork-B-local-1802-base-0137']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-Bcmd-c1-r0，22:36:14 至 22:38:13。实付 16384，actor_sha=540d68b66de8cac1890e2460bba96b20bf78c2e31f98262d11c440f3035683b7，cohort=2a8d502e27b1364d9ee7242d4145ee203bdfbc7d50ceec1c83f786ed64f53c41，updates=16384，sampled={'clean': 3872336, 'DART': 0, 'DAgger': 321968, 'specialist': 0, 'change': 2061449}，eligible=48331，reloaded=True。
- visionfit-09，22:36:50 至 22:38:17。实付 5000，actor_sha=b971b2318dacb3fe11ef15699d8058127a9c36a40cae6380b23a17a2ab3168ba，updates=50000，reloaded=True。
- pilot-V1-A-c1-r0，22:36:26 至 22:38:20。实付 16384，actor_sha=945e3e05a4409d6a4cb39781fb1d25a3b38492c7199ef1c5bc57d2cc4badc71c，cohort=2a8d502e27b1364d9ee7242d4145ee203bdfbc7d50ceec1c83f786ed64f53c41，updates=16384，sampled={'clean': 3872336, 'DART': 0, 'DAgger': 321968, 'specialist': 0, 'change': 1585112}，eligible=48331，reloaded=True。

<!-- MM09 0001595-0001699 -->
### 22:39:23 · 回执 0001595-0001699

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 7590b167e335d0e3313fcc7cffcde49933974baa。各线新结算 {'L2': 38, 'L6': 14, 'L1': 44, 'L5': 6, 'L4': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001595-0001699/receipts.jsonl)。
- 物理回合与后缀共 91 次，分组 dagger/pull15 6、dagger/pull25 7、dagger/push15 6、dagger/push25 5、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、old/pull15 11、old/pull25 12、old/push15 11、old/push25 10、student/pull15 3、student/pull25 3、student/push15 4、student/push25 4、vision/push15 1、vision/push25 5。首败 {'operation_station_drift': 30, 'timeout:reach_handle': 43, 'unexpected_contact:gripper_base_handle': 6, 'door_contact_outside_manipulation': 1, 'unexpected_contact:finger_non_grasp_handle': 1, 'unexpected_contact:robot_frame': 4, 'unexpected_contact:other_robot_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 859455（预留 10520），L2 244189（预留 4208），L3 75330（预留 0），L4 299958（预留 29106），L5 81881（预留 1952），L6 12836（预留 0），student 180736（预留 0），vision 50000（预留 5000），rl 28（预留 388），warp 75200（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.140199344496374 核，GPU 80%，显存 20913 MiB，剩余盘 369.1 GiB。
- 新权重 []，影片 ['film-pilot-V0-Bcmd-c1-r0-test-0010', 'film-pilot-V0-Bcmd-c1-r0-test-0000', 'film-pilot-V0-Bcmd-c1-r0-test-0004', 'film-fork-B-local-1803-raw-0146', 'film-fork-B-local-1803-raw-0147', 'film-fork-B-local-1803-raw-0195', 'film-fork-B-local-1803-raw-0137', 'film-pilot-V1-A-c1-r0-test-0013', 'film-fork-B-local-1803-raw-0150', 'film-pilot-V1-A-c1-r0-test-0005', 'film-pilot-V1-A-c1-r0-test-0001', 'film-pilot-V1-A-c1-r0-test-0002', 'film-pilot-V1-A-c1-r0-test-0011', 'film-pilot-V1-A-c1-r0-test-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0001700-0001804 -->
### 22:40:10 · 回执 0001700-0001804

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 6304829c2d98769639d4874417205ffdf3b94972。各线新结算 {'L6': 13, 'L4': 6, 'L1': 47, 'L2': 30, 'L5': 6, 'L3': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001700-0001804/receipts.jsonl)。
- 物理回合与后缀共 89 次，分组 clean/pull15 1、dagger/pull15 2、dagger/pull25 2、dagger/push15 3、dagger/push25 4、hybrid/pull15 2、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 2、old/pull15 12、old/pull25 11、old/push15 12、old/push25 12、student/pull15 4、student/pull25 5、student/push15 6、student/push25 4、vision/pull15 5。首败 {'timeout:reach_handle': 47, 'operation_station_drift': 7, 'door_contact_outside_manipulation': 3, 'unexpected_contact:finger_non_grasp_handle': 1, 'unexpected_contact:gripper_base_handle': 4, 'unexpected_contact:other_robot_handle': 4, 'unexpected_contact:robot_frame': 10}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 894744（预留 10520），L2 257429（预留 5260），L3 76386（预留 3002），L4 316874（预留 29106），L5 86330（预留 1952），L6 12836（预留 0），student 180736（预留 0），vision 55000（预留 5000），rl 420（预留 388），warp 2584000（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.543239501640233 核，GPU 33%，显存 20845 MiB，剩余盘 369.0 GiB。
- 新权重 ['special-pull', 'ppo-push-3-1024', 'visionfit-10']，影片 ['film-pilot-V1-A-c1-r0-test-0006', 'film-fork-B-local-1803-vx-0134', 'film-pilot-V1-A-c1-r0-test-0003', 'film-fork-B-local-1803-vx-0133', 'film-fork-B-local-1803-vx-0137', 'film-fork-B-local-1803-vx-0150', 'film-fork-B-local-1803-vx-0143', 'film-fork-B-local-1803-wz-0143', 'film-fork-B-local-1803-wz-0149', 'film-fork-B-local-1803-wz-0137', 'film-fork-B-local-1803-wz-0154', 'film-fork-B-local-1803-wz-0147', 'film-fork-B-local-1803-wz-0150']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- special-pull，22:37:05 至 22:39:34。实付 2483200，actor_sha=004638c96ad27efd42ca954e2b98f361e047a11630bd21e307b5d4bec4ebcc75，wins=0，denominator=1024，reloaded=True。
- ppo-push-3-1024，22:39:35 至 22:39:37。实付 25600，actor_sha=945201456378e9354b23b7fe90985b5d371f0231727d54cf3df6e7c45804a1cf，wins=0，denominator=1024，reloaded=True。
- visionfit-10，22:38:18 至 22:39:42。实付 5000，actor_sha=ee69ec2bcec7cb5a8d1040e39f3837b59afa77db7580e6c5b84c4c4b39dfd893，updates=55000，reloaded=True。

<!-- MM09 0001805-0001914 -->
### 22:40:56 · 回执 0001805-0001914

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 175ef7735a743fa31d6eec2d3b8d2e670cecb414。各线新结算 {'L2': 29, 'L1': 53, 'L3': 3, 'L5': 5, 'L4': 6, 'L6': 14}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001805-0001914/receipts.jsonl)。
- 物理回合与后缀共 95 次，分组 clean/pull15 1、clean/pull25 2、hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 2、hybrid/push25 1、old/pull15 13、old/pull25 14、old/push15 13、old/push25 13、student/pull15 8、student/pull25 6、student/push15 6、student/push25 8、vision/pull25 5。首败 {'unexpected_contact:robot_frame': 10, 'unexpected_contact:other_robot_handle': 2, 'timeout:reach_handle': 30, 'timeout:settle': 3, 'operation_station_drift': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 929112（预留 8416），L2 271210（预留 3156），L3 79343（预留 0），L4 330957（预留 29106），L5 89568（预留 1952），L6 12836（预留 0），student 180736（预留 16384），vision 55000（预留 5000），rl 420（预留 388），warp 2584000（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.450926387701475 核，GPU 87%，显存 22044 MiB，剩余盘 368.9 GiB。
- 新权重 []，影片 ['film-fork-B-local-1803-hold-0157', 'film-fork-B-local-1803-hold-0137', 'film-fork-B-local-1803-hold-0146', 'film-fork-B-local-1803-hold-0154', 'film-pilot-V1-A-c0-r0-hold-0005', 'film-pilot-V1-A-c0-r0-hold-0008', 'film-pilot-V1-A-c0-r0-hold-0015', 'film-pilot-V1-A-c0-r0-hold-0002', 'film-pilot-V1-A-c0-r0-hold-0009', 'film-pilot-V1-A-c0-r0-hold-0003', 'film-pilot-V1-A-c0-r0-base-0005', 'film-pilot-V1-A-c0-r0-base-0008', 'film-pilot-V1-A-c0-r0-base-0015', 'film-pilot-V1-A-c0-r0-base-0002']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-A-c0-r0-diagnose，22:40:40 至 22:40:40。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0001915-0002091 -->
### 22:41:45 · 回执 0001915-0002091

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 82894b2929ad6ec9d60c8cfda7fcdf1e08741dd2。各线新结算 {'L2': 23, 'L6': 14, 'L1': 130, 'L5': 5, 'L4': 4, 'L3': 1}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0001915-0002091/receipts.jsonl)。
- 物理回合与后缀共 162 次，分组 clean/pull15 1、dagger/pull15 31、dagger/pull25 28、dagger/push15 31、dagger/push25 30、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、old/pull15 2、old/pull25 2、old/push15 3、old/push25 3、student/pull15 4、student/pull25 7、student/push15 8、student/push25 4、vision/push15 4。首败 {'timeout:reach_handle': 14, 'unexpected_contact:robot_frame': 15, 'operation_station_drift': 35, 'door_contact_outside_manipulation': 15, 'unexpected_contact:other_robot_handle': 1, 'unexpected_contact:gripper_base_handle': 6, 'unexpected_contact:robot_panel': 11, 'grip_base_handle_or_load_limit': 33, 'unexpected_contact:finger_non_grasp_handle': 13, 'timeout:approach_base': 1, 'timeout:post_release_hold': 1, 'timeout:stow': 4, 'timeout:retreat_base': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 946848（预留 77520），L2 280983（预留 4208），L3 80360（预留 3002），L4 344744（预留 19404），L5 93323（预留 1952），L6 12836（预留 0），student 180736（预留 16384），vision 60000（预留 5000），rl 420（预留 388），warp 2584000（预留 2483200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.661107023314532 核，GPU 84%，显存 10494 MiB，剩余盘 368.9 GiB。
- 新权重 ['visionfit-11']，影片 ['film-pilot-V1-A-c0-r0-base-0009', 'film-pilot-V1-A-c0-r0-base-0003', 'film-pilot-V1-A-c0-r0-handoff-0000', 'film-pilot-V1-A-c0-r0-handoff-0004', 'film-pilot-V1-A-c0-r0-handoff-0011', 'film-pilot-V1-A-c0-r0-handoff-0006', 'film-pilot-V1-A-c0-r0-handoff-0003', 'film-pilot-V1-A-c0-r0-arm-0003', 'film-pilot-V1-A-c0-r0-arm-0015', 'film-pilot-V1-A-c0-r0-arm-0002', 'film-fork-B-local-1803-base-0137', 'film-fork-B-local-1803-base-0157', 'film-fork-B-local-1803-base-0154', 'film-fork-B-local-1803-base-0146']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-11，22:39:42 至 22:41:12。实付 5000，actor_sha=c7d5f9a573100e43002d5631c3496ca0fdbb3adb61ebae3617a8d758750bd397，updates=60000，reloaded=True。

<!-- MM09 0002092-0002250 -->
### 22:42:30 · 回执 0002092-0002250

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 298b7bca41cfec4385fb1294274e203119b988bf。各线新结算 {'L5': 5, 'L1': 113, 'L2': 28, 'L3': 8, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002092-0002250/receipts.jsonl)。
- 物理回合与后缀共 157 次，分组 clean/pull15 3、clean/pull25 4、dagger/pull15 27、dagger/pull25 30、dagger/push15 27、dagger/push25 29、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 2、student/pull15 8、student/pull25 5、student/push15 5、student/push25 9、vision/push15 1、vision/push25 4。首败 {'door_contact_outside_manipulation': 6, 'timeout:retreat_base': 12, 'unexpected_contact:robot_frame': 15, 'timeout:final': 20, 'timeout:reach_handle': 6, 'operation_station_drift': 23, 'grip_base_handle_or_load_limit': 42, 'unexpected_contact:finger_non_grasp_handle': 7, 'unexpected_contact:gripper_base_handle': 3, 'unexpected_contact:robot_panel': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 991688（预留 77520），L2 296045（预留 38760），L3 86295（预留 6004），L4 358930（预留 29106），L5 97595（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 60000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.926436973689487 核，GPU 21%，显存 11760 MiB，剩余盘 368.8 GiB。
- 新权重 ['special-push', 'pilot-V1-A-c0-r1']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- special-push，22:39:37 至 22:41:57。实付 2483200，actor_sha=a27fe757bd5e173d936569acd527671b654750ff14d312b8a44898494abd68c6，wins=0，denominator=1024，reloaded=True。
- pilot-V1-A-c0-r1，22:40:41 至 22:42:18。实付 16384，actor_sha=e091c8465e014a362432dc820a1d55814848ab56385aafc4f18d9c7971d0f2ec，cohort=4a96a3fa0d52e5c96938b7606f0ce318118b01a55bebe0b65da597c0d343873e，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2919495}，eligible=121279，reloaded=True。

<!-- MM09 0002251-0002424 -->
### 22:43:17 · 回执 0002251-0002424

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 6010c5611b661457b22aafd5ae4245924c88ec0d。各线新结算 {'L3': 8, 'L1': 107, 'L2': 32, 'L5': 5, 'L4': 5, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002251-0002424/receipts.jsonl)。
- 物理回合与后缀共 155 次，分组 clean/pull15 4、clean/pull25 4、dagger/pull15 27、dagger/pull25 27、dagger/push15 27、dagger/push25 26、hybrid/pull15 2、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、student/pull15 8、student/pull25 9、student/push15 7、student/push25 7、vision/pull15 3、vision/push25 1。首败 {'operation_station_drift': 42, 'grip_base_handle_or_load_limit': 5, 'unexpected_contact:finger_non_grasp_handle': 13, 'unexpected_contact:gripper_base_handle': 2, 'arm_joint_limit:piper_joint3': 15, 'door_contact_outside_manipulation': 7, 'unexpected_contact:robot_self': 18, 'timeout:reach_handle': 7, 'timeout:release': 1, 'unexpected_contact:robot_frame': 6, 'timeout:settle': 2, 'timeout:stow': 19}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1025799（预留 77520），L2 310481（预留 4208），L3 94223（预留 3002），L4 372525（预留 29106），L5 102302（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 65000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.961906393531063 核，GPU 15%，显存 11973 MiB，剩余盘 368.7 GiB。
- 新权重 ['visionfit-12']，影片 ['film-pilot-V1-A-c0-r1-test-0004', 'film-pilot-V1-A-c0-r1-test-0001', 'film-pilot-V1-A-c0-r1-test-0015', 'film-pilot-V1-A-c0-r1-test-0010', 'film-pilot-V1-A-c0-r1-test-0011', 'film-pilot-V1-A-c0-r1-test-0014', 'film-pilot-V1-A-c0-r1-test-0007', 'film-pilot-V2-A-c0-r0-hold-0009', 'film-pilot-V2-A-c0-r0-hold-0000', 'film-pilot-V2-A-c0-r0-hold-0007', 'film-pilot-V2-A-c0-r0-hold-0002', 'film-pilot-V2-A-c0-r0-hold-0003', 'film-pilot-V2-A-c0-r0-handoff-0005', 'film-pilot-V2-A-c0-r0-handoff-0000', 'film-pilot-V2-A-c0-r0-handoff-0013', 'film-pilot-V2-A-c0-r0-handoff-0003', 'film-pilot-V2-A-c0-r0-handoff-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-12，22:41:13 至 22:42:48。实付 5000，actor_sha=a4ec96c189f214c6b87068d519e35c52025500e807eb2dead93479e2b15c6586，updates=65000，reloaded=True。
- pilot-V2-A-c0-r0-diagnose，22:43:01 至 22:43:02。实付 0，next=relabel and re-check train16 once。

### 22:42:58 · 六线推进、纠偏训练和复测

- 断线验收、运行环境与首份统计已在 [D54 启动报告](../reports/MM09_D54_LAUNCH_20261210.md) 发布，提交 6d9f592a。补充 [22:42:58 核对快照](../results/multimodal/mm09_20261210/launch/snapshot-224258.json)和[纠偏、配对及 Warp 实证](../results/multimodal/mm09_20261210/launch/correction.json)。21 项测试重跑通过，新增双池回滚、空命令行、整组确认预算、一次封存、分任务门槛和内存压力检查。原 6 个隔离节点在修复后均完成，未回退原始扣款。
- 核过 2,360 份尝试、2,323 个完成节点和 197 部解码影片。已完成原生工作共 1,628,051 次决策和 16,271,355 子步。学生 197,120 次更新，视觉 65,000 次，Warp 5,063,600 次环境决策，强化学习 808 次优化。异常上界另计。22:43:00 抽样 CPU 20.02 核，GPU 16%，显存 12,187 MiB，显存采样峰值 24,578 MiB，磁盘剩余约 368.7 GiB。实际同时在执行的重作业曾达到 5 个。
- L1 新干净示范 64 条，DAgger 后缀 431 条，DART 48 条，其中 32 条实际扰动。L2 V1-A 初次 0/16 后自动执行保持、教师替换、交还、重标与按父轨迹留一的标签冲突检查。在 1,179 个近邻样本上，对比 111 维和 121 维，下一拍标签距离中位数约从 0.063 变为 0.054。此诊断不等同于闭环改善。
- 22:42:18，pilot-V1-A-c0-r1 完成 16,384 次优化并回载，权重 e091c8465e014a362432dc820a1d55814848ab56385aafc4f18d9c7971d0f2ec。实际抽取干净目标 2,188,563 个、DART 1,823,049 个、当前学生 DAgger 182,692 个，共 4,194,304 个。22:42:42 复测 0/16，站位漂移 8、夹指非抓取部位接触 5、夹爪基座碰把手 3。该配方停止，接续已有 V2，未开独立确认。
- L3 拉推专项均完成 128、256、512、1,024 世界试验，随后各完成 2,483,200 次环境决策和 388 次优化。两侧训练末窗口达到局部代理条件的世界数均为零。原生接触控制 48 个条件试验完成。尚未通过 103/128 独立开发与 23/32 原生转移两道门，专项标签未进入主学生。
- L4 特权交接从头 101/103，估计工程 1/8。固定传感输入的高层置乱检查共 11,176 拍，命令与游标差异为 0。L5 已运行腕视、前视、雷达及偏航恢复诊断。前 16 个同入口的 E0-wide、真 xy、真 yaw、两者真值对照分列于证据文件。L6 独立发布持续补队列，运行和未确认产物留 D54。旧迁移现场 144/542，GitHub main 的最新记录为 140/542，两个新 stage 在科学锁等待，未中断原批回读。未合并 main。真实运动 0。

<!-- MM09 0002425-0002551 -->
### 22:44:06 · 回执 0002425-0002551

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 f11f7a53aae34ccd3af8ce3f8d39a07ffe381f4c。各线新结算 {'L4': 6, 'L6': 8, 'L5': 6, 'L2': 24, 'L1': 76, 'L3': 7}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002425-0002551/receipts.jsonl)。
- 物理回合与后缀共 118 次，分组 clean/pull15 4、clean/pull25 3、dagger/pull15 18、dagger/pull25 18、dagger/push15 20、dagger/push25 19、hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 2、hybrid/push25 1、student/pull15 4、student/pull25 6、student/push15 8、student/push25 6、vision/pull15 2、vision/pull25 4。首败 {'timeout:reach_handle': 16, 'operation_station_drift': 2, 'timeout:final': 24, 'unexpected_contact:robot_frame': 4, 'timeout:retreat_base': 13, 'door_contact_outside_manipulation': 1, 'timeout:settle': 2, 'timeout:grasp': 16, 'grip_base_handle_or_load_limit': 15}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1069959（预留 69768），L2 327396（预留 5260），L3 102172（预留 6004），L4 389515（预留 29106），L5 106816（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 65000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.35274404146928 核，GPU 18%，显存 14376 MiB，剩余盘 368.6 GiB。
- 新权重 []，影片 ['film-pilot-V2-A-c0-r0-handoff-0007', 'film-pilot-V2-A-c0-r0-base-0000', 'film-pilot-V2-A-c0-r0-base-0009', 'film-pilot-V2-A-c0-r0-base-0002', 'film-pilot-V2-A-c0-r0-base-0006', 'film-pilot-V2-A-c0-r0-base-0003', 'film-pilot-V2-A-c0-r0-arm-0004', 'film-pilot-V2-A-c0-r0-arm-0002']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- cal-3，22:44:04 至 22:44:04。实付 0，eligible=8。

<!-- MM09 0002552-0002721 -->
### 22:44:51 · 回执 0002552-0002721

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 978d6a905cc0d7a8bb65237eff98c9ad0c704aea。各线新结算 {'L1': 127, 'L2': 24, 'L3': 9, 'L5': 6, 'L4': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002552-0002721/receipts.jsonl)。
- 物理回合与后缀共 163 次，分组 clean/pull15 4、clean/pull25 5、dagger/pull15 31、dagger/pull25 31、dagger/push15 29、dagger/push25 30、hybrid/pull15 1、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 1、student/pull15 8、student/pull25 6、student/push15 4、student/push25 6、vision/pull25 1、vision/push15 4。首败 {'grip_base_handle_or_load_limit': 13, 'timeout:reach_handle': 15, 'lost_grip': 10, 'unexpected_contact:finger_non_grasp_handle': 36, 'timeout:release': 8, 'timeout:settle': 1, 'operation_station_drift': 35, 'door_contact_outside_manipulation': 2, 'timeout:stow': 22}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1098276（预留 69768），L2 344037（预留 5260），L3 111333（预留 6004），L4 400552（预留 29106），L5 110522（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 70000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.795263750457682 核，GPU 1%，显存 14376 MiB，剩余盘 368.5 GiB。
- 新权重 ['visionfit-13']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- cal-4，22:44:14 至 22:44:14。实付 0，eligible=5。
- cal-5，22:44:18 至 22:44:18。实付 0，eligible=15。
- visionfit-13，22:42:49 至 22:44:19。实付 5000，actor_sha=b628503b93920dceb284e41ae49132ea23550a42a99736ff272631247633c0e8，updates=70000，reloaded=True。
- cal-6，22:44:27 至 22:44:27。实付 0，eligible=11。
- cal-7，22:44:29 至 22:44:30。实付 0，eligible=7。
- cal-8，22:44:43 至 22:44:43。实付 0，eligible=8。
- cal-9，22:44:51 至 22:44:51。实付 0，eligible=4。

<!-- MM09 0002722-0002843 -->
### 22:45:39 · 回执 0002722-0002843

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 c8e456ec46c35745b9de831fbed853ac23776095。各线新结算 {'L2': 31, 'L4': 6, 'L5': 6, 'L1': 60, 'L3': 6, 'L6': 13}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002722-0002843/receipts.jsonl)。
- 物理回合与后缀共 106 次，分组 clean/pull15 3、clean/pull25 3、dagger/pull15 10、dagger/pull25 10、dagger/push15 10、dagger/push25 10、hybrid/pull15 2、hybrid/pull25 1、hybrid/push15 1、hybrid/push25 2、student/pull15 13、student/pull25 12、student/push15 12、student/push25 11、vision/push15 1、vision/push25 5。首败 {'timeout:reach_handle': 14, 'operation_station_drift': 18, 'door_contact_outside_manipulation': 1, 'arm_joint_limit:piper_joint2': 6, 'timeout:final': 30, 'timeout:settle': 3, 'arm_joint_limit:piper_joint5': 1, 'timeout:retreat_base': 1, 'unexpected_contact:robot_self': 2, 'unexpected_contact:robot_frame': 4}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1140020（预留 10520），L2 358722（预留 5260），L3 117270（预留 6004），L4 417219（预留 29106），L5 114568（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 70000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.113171606837742 核，GPU 32%，显存 17243 MiB，剩余盘 368.4 GiB。
- 新权重 []，影片 ['film-pilot-V3-A-c0-r0-arm-0009', 'film-pilot-V3-A-c0-r0-arm-0008', 'film-pilot-V3-A-c0-r0-arm-0002', 'film-pilot-V3-A-c0-r0-hold-0010', 'film-pilot-V3-A-c0-r0-hold-0008', 'film-pilot-V3-A-c0-r0-hold-0006', 'film-pilot-V3-A-c0-r0-base-0006', 'film-pilot-V3-A-c0-r0-base-0008', 'film-pilot-V3-A-c0-r0-handoff-0014', 'film-pilot-V3-A-c0-r0-handoff-0006', 'film-pilot-V3-A-c0-r0-handoff-0009', 'film-pilot-V3-A-c0-r0-handoff-0008', 'film-pilot-V3-A-c0-r0-handoff-0004']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V3-A-c0-r0-diagnose，22:45:11 至 22:45:11。实付 0，next=relabel and re-check train16 once。
- cal-10，22:45:26 至 22:45:27。实付 0，eligible=7。
- cal-11，22:45:29 至 22:45:29。实付 0，eligible=4。

<!-- MM09 0002844-0002976 -->
### 22:46:28 · 回执 0002844-0002976

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 af27b61278669c967043ee6d42c28810955dfdb1。各线新结算 {'L1': 78, 'L3': 8, 'L2': 36, 'L5': 6, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002844-0002976/receipts.jsonl)。
- 物理回合与后缀共 132 次，分组 clean/pull15 4、clean/pull25 4、hybrid/pull15 1、hybrid/pull25 2、hybrid/push15 1、hybrid/push25 1、student/pull15 29、student/pull25 29、student/push15 29、student/push25 27、vision/pull15 5。首败 {'timeout:reach_handle': 17, 'unexpected_contact:robot_frame': 5, 'operation_station_drift': 45, 'door_contact_outside_manipulation': 3, 'unexpected_contact:robot_self': 4, 'arm_joint_limit:piper_joint2': 2, 'unexpected_contact:other_robot_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1175104（预留 10520），L2 376918（预留 5260），L3 125272（预留 6004），L4 431391（预留 29106），L5 119335（预留 1952），L6 12836（预留 0），student 197120（预留 0），vision 75000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.544725068953323 核，GPU 1%，显存 17029 MiB，剩余盘 368.3 GiB。
- 新权重 ['visionfit-14']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-14，22:44:19 至 22:45:50。实付 5000，actor_sha=38ed21e0e946619090cdb024c7406b23c014404977f0ad6a87b5af10f562d872，updates=75000，reloaded=True。

<!-- MM09 0002977-0003064 -->
### 22:47:12 · 回执 0002977-0003064

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 cd32a6e667b6f5fd75684e18197231939c648dd5。各线新结算 {'L1': 35, 'L2': 22, 'L3': 5, 'L4': 4, 'L6': 16, 'L5': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0002977-0003064/receipts.jsonl)。
- 物理回合与后缀共 70 次，分组 clean/pull15 3、clean/pull25 2、dart/pull15 2、dart/push15 1、hybrid/push15 1、hybrid/push25 1、student/pull15 10、student/pull25 13、student/push15 15、student/push25 15、visible/pull15 1、visible/pull25 1、vision/pull25 5。首败 {'timeout:reach_handle': 3, 'operation_station_drift': 3, 'unexpected_contact:gripper_base_handle': 2, 'unexpected_contact:robot_self': 14, 'unexpected_contact:finger_non_grasp_handle,other_robot_handle': 1, 'door_contact_outside_manipulation': 3, 'unexpected_contact:robot_panel': 1, 'arm_joint_limit:piper_joint2': 4, 'arm_joint_limit:piper_joint6': 4, 'unexpected_contact:other_robot_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1194128（预留 77520），L2 386740（预留 3156），L3 130459（预留 3002），L4 442465（预留 29106），L5 123586（预留 1952），L6 12836（预留 0），student 197120（预留 16384），vision 80000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.84031825882954 核，GPU 87%，显存 18128 MiB，剩余盘 368.3 GiB。
- 新权重 ['visionfit-15']，影片 ['film-pilot-V2-Bcmd-c0-r0-arm-0014', 'film-pilot-V2-Bcmd-c0-r0-arm-0004', 'film-pilot-V2-Bcmd-c0-r0-arm-0015', 'film-pilot-V2-Bcmd-c0-r0-hold-0012', 'film-pilot-V2-Bcmd-c0-r0-hold-0009', 'film-pilot-V2-Bcmd-c0-r0-hold-0006', 'film-pilot-V2-Bcmd-c0-r0-hold-0015', 'film-pilot-V2-Bcmd-c0-r0-handoff-0009', 'film-pilot-V2-Bcmd-c0-r0-hold-0007', 'film-pilot-V2-Bcmd-c0-r0-handoff-0007', 'film-pilot-V2-Bcmd-c0-r0-handoff-0006', 'film-pilot-V2-Bcmd-c0-r0-base-0012', 'film-pilot-V2-Bcmd-c0-r0-base-0009', 'film-pilot-V2-Bcmd-c0-r0-base-0015', 'film-pilot-V2-Bcmd-c0-r0-base-0006', 'film-pilot-V2-Bcmd-c0-r0-base-0007']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V2-Bcmd-c0-r0-diagnose，22:46:39 至 22:46:40。实付 0，next=relabel and re-check train16 once。
- visionfit-15，22:45:51 至 22:47:08。实付 5000，actor_sha=9f02bae55b9a641950f978034cfad8d42da3a0790c279f42b541c40fd73c21d7，updates=80000，reloaded=True。

<!-- MM09 0003065-0003131 -->
### 22:47:58 · 回执 0003065-0003131

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 3d55552c862aa4dbf79198517a80dd2ac02cbd41。各线新结算 {'L1': 19, 'L2': 26, 'L4': 7, 'L6': 5, 'L3': 6, 'L5': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003065-0003131/receipts.jsonl)。
- 物理回合与后缀共 62 次，分组 clean/pull15 3、clean/pull25 3、dart/pull15 4、dart/pull25 5、dart/push15 5、dart/push25 5、student/pull15 8、student/pull25 7、student/push15 4、student/push25 7、visible/pull15 2、visible/pull25 1、visible/push15 2、visible/push25 2、vision/push15 4。首败 {'unexpected_contact:robot_self': 4, 'unexpected_contact:gripper_base_handle': 1, 'arm_joint_limit:piper_joint6': 8, 'arm_joint_limit:piper_joint2': 3, 'timeout:approach_base': 2, 'unexpected_contact:other_robot_handle': 2, 'unexpected_contact:finger_non_grasp_handle': 1, 'grip_base_handle_or_load_limit': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1241326（预留 77520），L2 398111（预留 4208），L3 136505（预留 6004），L4 460402（预留 29106），L5 127742（预留 1952），L6 12836（预留 0），student 197120（预留 16384），vision 80000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.21695423886748 核，GPU 83%，显存 17914 MiB，剩余盘 368.2 GiB。
- 新权重 []，影片 ['film-hybrid-0107', 'film-hybrid-0087', 'film-hybrid-0069', 'film-hybrid-0104', 'film-hybrid-0016']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0003132-0003226 -->
### 22:48:47 · 回执 0003132-0003226

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 f4dbcbbfd890ded77d665a1abfe689db0e1deb04。各线新结算 {'L2': 45, 'L3': 8, 'L1': 20, 'L5': 7, 'L4': 3, 'L6': 12}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003132-0003226/receipts.jsonl)。
- 物理回合与后缀共 81 次，分组 clean/pull15 4、clean/pull25 4、dagger/pull15 1、dagger/pull25 1、dagger/push15 1、dagger/push25 1、dart/pull15 5、dart/pull25 5、dart/push15 5、dart/push25 5、student/pull15 8、student/pull25 9、student/push15 12、student/push25 11、visible/pull25 1、visible/push15 1、visible/push25 1、vision/push15 1、vision/push25 5。首败 {'arm_joint_limit:piper_joint2': 1, 'unexpected_contact:robot_self': 4, 'unexpected_contact:finger_non_grasp_handle': 5, 'unexpected_contact:other_robot_handle': 2, 'unexpected_contact:robot_panel': 2, 'arm_joint_limit:piper_joint6': 4, 'timeout:approach_base': 1, 'unexpected_contact:robot_frame': 3, 'operation_station_drift': 17, 'arm_joint_limit:piper_joint5': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1286289（预留 77520），L2 409698（预留 3156），L3 144336（预留 3002），L4 469092（预留 29106），L5 131622（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 85000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.23029556413485 核，GPU 11%，显存 17243 MiB，剩余盘 368.1 GiB。
- 新权重 ['visionfit-16', 'pilot-V1-Bcmd-c1-r0']，影片 ['film-pilot-V3-Bcmd-c0-r0-hold-0013', 'film-pilot-V3-Bcmd-c0-r0-hold-0012', 'film-pilot-V3-Bcmd-c0-r0-hold-0005', 'film-pilot-V3-Bcmd-c0-r0-hold-0002', 'film-pilot-V3-Bcmd-c0-r0-hold-0010', 'film-pilot-V3-Bcmd-c0-r0-hold-0007', 'film-pilot-V3-Bcmd-c0-r0-hold-0011', 'film-pilot-V3-Bcmd-c0-r0-hold-0006', 'film-pilot-V3-Bcmd-c0-r0-hold-0015', 'film-pilot-V3-Bcmd-c0-r0-hold-0014', 'film-pilot-V3-Bcmd-c0-r0-arm-0011', 'film-pilot-V3-Bcmd-c0-r0-arm-0004']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-16，22:47:09 至 22:48:25。实付 5000，actor_sha=956275bfee53069a5dac31f685d82083d7472c5ada0854f186f07f986f223681，updates=85000，reloaded=True。
- pilot-V1-Bcmd-c1-r0，22:46:34 至 22:48:28。实付 16384，actor_sha=7e51b12142bf7bb8acebd0c1f71a5db07c2f54a4fb4b3495f5ba3e604c21bdd7，cohort=2a8d502e27b1364d9ee7242d4145ee203bdfbc7d50ceec1c83f786ed64f53c41，updates=16384，sampled={'clean': 3872336, 'DART': 0, 'DAgger': 321968, 'specialist': 0, 'change': 2061449}，eligible=48331，reloaded=True。

<!-- MM09 0003227-0003325 -->
### 22:49:32 · 回执 0003227-0003325

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 07f9b1db14c1e081c71dc1528aa55c9faf79f1d3。各线新结算 {'L2': 35, 'L4': 6, 'L1': 24, 'L6': 26, 'L3': 4, 'L5': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003227-0003325/receipts.jsonl)。
- 物理回合与后缀共 72 次，分组 clean/pull15 2、clean/pull25 2、dagger/pull15 3、dagger/pull25 3、dagger/push15 3、dagger/push25 3、dart/pull15 6、dart/pull25 6、dart/push15 6、dart/push25 6、student/pull15 8、student/pull25 5、student/push15 4、student/push25 5、visible/pull15 2、visible/pull25 2、visible/push15 1、visible/push25 1、vision/pull15 4。首败 {'operation_station_drift': 19, 'arm_joint_limit:piper_joint5': 1, 'door_contact_outside_manipulation': 2, 'unexpected_contact:robot_panel': 1, 'timeout:reach_handle': 7, 'arm_joint_limit:piper_joint3': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1332574（预留 77520），L2 420040（预留 4208），L3 148436（预留 3002），L4 485853（预留 29106），L5 135343（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 85000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.72886479992115 核，GPU 38%，显存 19934 MiB，剩余盘 368.0 GiB。
- 新权重 []，影片 ['film-pilot-V1-Bcmd-c1-r0-test-0002', 'film-pilot-V3-Bcmd-c0-r0-arm-0002', 'film-pilot-V1-Bcmd-c1-r0-test-0014', 'film-pilot-V1-Bcmd-c1-r0-test-0005', 'film-pilot-V1-Bcmd-c1-r0-test-0000', 'film-pilot-V1-Bcmd-c1-r0-test-0004', 'film-pilot-V3-Bcmd-c0-r0-base-0012', 'film-pilot-V3-Bcmd-c0-r0-base-0013', 'film-pilot-V3-Bcmd-c0-r0-base-0005', 'film-pilot-V3-Bcmd-c0-r0-base-0002', 'film-pilot-V3-Bcmd-c0-r0-base-0007', 'film-pilot-V3-Bcmd-c0-r0-base-0006', 'film-pilot-V3-Bcmd-c0-r0-base-0010', 'film-pilot-V3-Bcmd-c0-r0-base-0015', 'film-pilot-V3-Bcmd-c0-r0-base-0011', 'film-pilot-V3-Bcmd-c0-r0-base-0014', 'film-pilot-V3-Bcmd-c0-r0-handoff-0000', 'film-pilot-V3-Bcmd-c0-r0-handoff-0004', 'film-pilot-V3-Bcmd-c0-r0-handoff-0009', 'film-pilot-V3-Bcmd-c0-r0-handoff-0002', 'film-pilot-V3-Bcmd-c0-r0-handoff-0012', 'film-pilot-V3-Bcmd-c0-r0-handoff-0013', 'film-pilot-V3-Bcmd-c0-r0-handoff-0010', 'film-pilot-V3-Bcmd-c0-r0-handoff-0006', 'film-pilot-V3-Bcmd-c0-r0-handoff-0011', 'film-pilot-V3-Bcmd-c0-r0-handoff-0015']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V3-Bcmd-c0-r0-diagnose，22:49:00 至 22:49:00。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0003326-0003403 -->
### 22:50:16 · 回执 0003326-0003403

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 182ff5c002c4f2c58bd6b045d489ff94cdd9cee8。各线新结算 {'L2': 33, 'L1': 26, 'L6': 1, 'L3': 9, 'L5': 4, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003326-0003403/receipts.jsonl)。
- 物理回合与后缀共 76 次，分组 clean/pull15 4、clean/pull25 5、dart/pull15 7、dart/pull25 7、dart/push15 6、dart/push25 6、student/pull15 8、student/pull25 8、student/push15 9、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 2、visible/push25 1、vision/pull15 1、vision/pull25 2。首败 {'operation_station_drift': 10, 'timeout:reach_handle': 10, 'arm_joint_limit:piper_joint3': 11, 'door_contact_outside_manipulation': 1, 'arm_joint_limit:piper_joint6': 2, 'timeout:approach_base': 1, 'grip_base_handle_or_load_limit': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1383007（预留 77520），L2 436579（预留 5260），L3 157434（预留 6004），L4 499782（预留 29106），L5 139068（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 90000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.083148151159484 核，GPU 1%，显存 19720 MiB，剩余盘 367.9 GiB。
- 新权重 ['visionfit-17']，影片 ['film-pilot-V3-Bcmd-c0-r0-handoff-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-17，22:48:26 至 22:49:52。实付 5000，actor_sha=b7c7f9263252d1a7478e83b188272eb43b662a8b55bd879f4ba2ef418d223b3c，updates=90000，reloaded=True。

<!-- MM09 0003404-0003520 -->
### 22:51:01 · 回执 0003404-0003520

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 37defa86aa1828fbb5a40244cdfb45336698032d。各线新结算 {'L1': 56, 'L2': 31, 'L4': 4, 'L3': 5, 'L5': 4, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003404-0003520/receipts.jsonl)。
- 物理回合与后缀共 99 次，分组 clean/pull15 3、clean/pull25 2、dart/pull15 14、dart/pull25 13、dart/push15 14、dart/push25 15、student/pull15 7、student/pull25 8、student/push15 7、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1、vision/pull25 3、vision/push15 1。首败 {'grip_base_handle_or_load_limit': 35, 'timeout:reach_handle': 6, 'arm_joint_limit:piper_joint3': 6, 'timeout:approach_base': 2, 'operation_station_drift': 10, 'arm_joint_limit:piper_joint5': 3, 'arm_joint_limit:piper_joint4': 2, 'unexpected_contact:robot_panel': 2, 'unexpected_contact:gripper_base_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1421090（预留 77520），L2 449147（预留 5260），L3 162521（预留 3002），L4 510834（预留 29106），L5 143670（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 90000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.10923205544593 核，GPU 26%，显存 19720 MiB，剩余盘 367.8 GiB。
- 新权重 []，影片 ['film-pilot-V1-Bcmd-c0-r0-arm-0014', 'film-pilot-V1-Bcmd-c0-r0-arm-0004', 'film-pilot-V1-Bcmd-c0-r0-arm-0006', 'film-pilot-V1-Bcmd-c0-r0-hold-0000', 'film-pilot-V1-Bcmd-c0-r0-hold-0004', 'film-pilot-V1-Bcmd-c0-r0-hold-0003', 'film-pilot-V1-Bcmd-c0-r0-hold-0007', 'film-pilot-V1-Bcmd-c0-r0-base-0000', 'film-pilot-V1-Bcmd-c0-r0-base-0004', 'film-pilot-V1-Bcmd-c0-r0-base-0003', 'film-pilot-V1-Bcmd-c0-r0-base-0007', 'film-pilot-V1-Bcmd-c0-r0-handoff-0006', 'film-pilot-V1-Bcmd-c0-r0-handoff-0004', 'film-pilot-V1-Bcmd-c0-r0-handoff-0005', 'film-pilot-V1-Bcmd-c0-r0-handoff-0012', 'film-pilot-V1-Bcmd-c0-r0-handoff-0009', 'film-pilot-V1-Bcmd-c0-r0-handoff-0007']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-Bcmd-c0-r0-diagnose，22:50:32 至 22:50:33。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0003521-0003638 -->
### 22:51:45 · 回执 0003521-0003638

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 73a0249f1a32ee693b95a5fa1e458b82748ab1c0。各线新结算 {'L1': 62, 'L6': 1, 'L2': 35, 'L5': 7, 'L3': 7, 'L4': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003521-0003638/receipts.jsonl)。
- 物理回合与后缀共 116 次，分组 clean/pull15 3、clean/pull25 4、dart/pull15 15、dart/pull25 17、dart/push15 15、dart/push25 15、student/pull15 9、student/pull25 10、student/push15 8、student/push25 8、visible/pull15 2、visible/pull25 1、visible/push15 1、visible/push25 2、vision/push15 4、vision/push25 2。首败 {'arm_joint_limit:piper_joint2': 2, 'arm_joint_limit:piper_joint5': 7, 'grip_base_handle_or_load_limit': 12, 'operation_station_drift': 14, 'arm_joint_limit:piper_joint4': 3, 'unexpected_contact:finger_non_grasp_handle': 1, 'arm_joint_limit:piper_joint1': 4, 'timeout:reach_handle': 3, 'unexpected_contact:gripper_base_handle': 1, 'timeout:release': 14, 'door_contact_outside_manipulation': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1468896（预留 77520），L2 464889（预留 5260），L3 169554（预留 6004），L4 527775（预留 29106），L5 147570（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 95000（预留 5000），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.685336274525262 核，GPU 0%，显存 19506 MiB，剩余盘 367.7 GiB。
- 新权重 ['visionfit-18']，影片 ['film-pilot-V1-Bcmd-c0-r0-handoff-0011']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- visionfit-18，22:49:52 至 22:51:10。实付 5000，actor_sha=b067d4313fb26e0b5d0e6ba96c6d7bcc6f29cb7e15d18f9a96e72d3f15c80e88，updates=95000，reloaded=True。

<!-- MM09 0003639-0003750 -->
### 22:52:29 · 回执 0003639-0003750

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 8ec1b6b0e1e99c6a4204bc04a7a55c2ff57a3b4f。各线新结算 {'L3': 7, 'L2': 27, 'L4': 5, 'L1': 50, 'L5': 6, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003639-0003750/receipts.jsonl)。
- 物理回合与后缀共 93 次，分组 clean/pull15 4、clean/pull25 3、dart/pull15 12、dart/pull25 12、dart/push15 13、dart/push25 13、student/pull15 5、student/pull25 5、student/push15 8、student/push25 8、visible/pull15 1、visible/pull25 2、visible/push15 1、visible/push25 1、vision/pull15 2、vision/push25 3。首败 {'arm_joint_limit:piper_joint4': 1, 'grip_base_handle_or_load_limit': 1, 'timeout:release': 18, 'operation_station_drift': 5, 'timeout:reach_handle': 8, 'door_contact_outside_manipulation': 3, 'unexpected_contact:robot_frame': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1509856（预留 77520），L2 478887（预留 4208），L3 175637（预留 3002），L4 537017（预留 29106），L5 150882（预留 1952），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.245727252873188 核，GPU 50%，显存 19721 MiB，剩余盘 367.6 GiB。
- 新权重 ['visionfit-19']，影片 ['film-pilot-V0-Bcmd-c0-r0-arm-0007', 'film-pilot-V0-Bcmd-c0-r0-arm-0013', 'film-pilot-V0-Bcmd-c0-r0-arm-0000', 'film-pilot-V0-Bcmd-c0-r0-handoff-0014', 'film-pilot-V0-Bcmd-c0-r0-handoff-0004', 'film-pilot-V0-Bcmd-c0-r0-handoff-0012', 'film-pilot-V0-Bcmd-c0-r0-arm-0003', 'film-pilot-V0-Bcmd-c0-r0-arm-0011', 'film-pilot-V0-Bcmd-c0-r0-handoff-0011', 'film-pilot-V0-Bcmd-c0-r0-handoff-0003', 'film-pilot-V0-Bcmd-c0-r0-hold-0011', 'film-pilot-V0-Bcmd-c0-r0-hold-0012', 'film-pilot-V0-Bcmd-c0-r0-hold-0005', 'film-pilot-V0-Bcmd-c0-r0-hold-0013', 'film-pilot-V0-Bcmd-c0-r0-hold-0015', 'film-pilot-V0-Bcmd-c0-r0-hold-0002', 'film-pilot-V0-Bcmd-c0-r0-hold-0009']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-Bcmd-c0-r0-diagnose，22:51:59 至 22:51:59。实付 0，next=relabel and re-check train16 once。
- visionfit-19，22:51:11 至 22:52:27。实付 5000，actor_sha=36197dbb1c4f3baabe4337b2a043d46bd2e76ff550da3144c8742cb4ad7efb6b，updates=100000，reloaded=True。

<!-- MM09 0003751-0003868 -->
### 22:53:13 · 回执 0003751-0003868

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 facd2ad461e6b3365fa91f2a67727bf6a8e77330。各线新结算 {'L1': 57, 'L6': 11, 'L2': 32, 'L5': 8, 'L4': 5, 'L3': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003751-0003868/receipts.jsonl)。
- 物理回合与后缀共 107 次，分组 clean/pull15 2、clean/pull25 3、dart/pull15 14、dart/pull25 15、dart/push15 15、dart/push25 13、student/pull15 8、student/pull25 8、student/push15 8、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 2、visible/push25 1、vision/pull15 3、vision/pull25 5。首败 {'timeout:reach_handle': 8, 'door_contact_outside_manipulation': 6, 'unexpected_contact:robot_frame': 11, 'operation_station_drift': 5, 'unexpected_contact:robot_panel': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1555854（预留 77520），L2 492003（预留 5260），L3 181528（预留 6004），L4 553712（预留 29106），L5 157337（预留 3904），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.115285424375397 核，GPU 1%，显存 441 MiB，剩余盘 367.5 GiB。
- 新权重 []，影片 ['film-pilot-V0-Bcmd-c0-r0-hold-0007', 'film-pilot-V0-Bcmd-c0-r0-base-0011', 'film-pilot-V0-Bcmd-c0-r0-hold-0010', 'film-pilot-V0-Bcmd-c0-r0-base-0005', 'film-pilot-V0-Bcmd-c0-r0-base-0012', 'film-pilot-V0-Bcmd-c0-r0-base-0015', 'film-pilot-V0-Bcmd-c0-r0-base-0013', 'film-pilot-V0-Bcmd-c0-r0-base-0002', 'film-pilot-V0-Bcmd-c0-r0-base-0009', 'film-pilot-V0-Bcmd-c0-r0-base-0007', 'film-pilot-V0-Bcmd-c0-r0-base-0010']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0003869-0004002 -->
### 22:54:00 · 回执 0003869-0004002

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 414e2a147682bda067f38beb5578c116f0e72a58。各线新结算 {'L2': 28, 'L1': 69, 'L3': 7, 'L5': 9, 'L4': 4, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0003869-0004002/receipts.jsonl)。
- 物理回合与后缀共 116 次，分组 clean/pull15 4、clean/pull25 3、dart/pull15 18、dart/pull25 16、dart/push15 17、dart/push25 18、student/pull15 7、student/pull25 8、student/push15 8、student/push25 4、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1、vision/push15 5、vision/push25 4。首败 {'door_contact_outside_manipulation': 4, 'timeout:reach_handle': 10, 'timeout:approach_base': 3, 'unexpected_contact:robot_frame': 5, 'unexpected_contact:robot_panel': 2, 'operation_station_drift': 5, 'unexpected_contact:finger_non_grasp_handle': 3, 'unexpected_contact:gripper_base_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1604598（预留 77520），L2 506793（预留 4208），L3 188702（预留 3002），L4 564877（预留 29106），L5 166919（预留 4704），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.96677982664462 核，GPU 13%，显存 869 MiB，剩余盘 367.4 GiB。
- 新权重 []，影片 ['film-pilot-V0-A-c0-r0-hold-0000', 'film-pilot-V0-A-c0-r0-hold-0005', 'film-pilot-V0-A-c0-r0-hold-0014', 'film-pilot-V0-A-c0-r0-hold-0009', 'film-pilot-V0-A-c0-r0-hold-0007', 'film-pilot-V0-A-c0-r0-hold-0011', 'film-pilot-V0-A-c0-r0-base-0005', 'film-pilot-V0-A-c0-r0-base-0000', 'film-pilot-V0-A-c0-r0-base-0014', 'film-pilot-V0-A-c0-r0-base-0009', 'film-pilot-V0-A-c0-r0-base-0007', 'film-pilot-V0-A-c0-r0-base-0011', 'film-pilot-V0-A-c0-r0-handoff-0014', 'film-pilot-V0-A-c0-r0-handoff-0009', 'film-pilot-V0-A-c0-r0-handoff-0001', 'film-pilot-V0-A-c0-r0-handoff-0002', 'film-pilot-V0-A-c0-r0-handoff-0011']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-A-c0-r0-diagnose，22:53:35 至 22:53:35。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0004003-0004166 -->
### 22:54:45 · 回执 0004003-0004166

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 2b63c46927af9e94a468eacfaa235db60b40b916。各线新结算 {'L2': 20, 'L1': 112, 'L4': 5, 'L6': 15, 'L5': 8, 'L3': 4}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004003-0004166/receipts.jsonl)。
- 物理回合与后缀共 149 次，分组 clean/pull15 2、clean/pull25 2、dart/pull15 19、dart/pull25 20、dart/push15 19、dart/push25 20、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 1、old/pull15 10、old/pull25 8、old/push15 8、old/push25 8、student/pull15 4、student/pull25 4、student/push15 4、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 2、vision/push25 1。首败 {'timeout:reach_handle': 12, 'unexpected_contact:gripper_base_handle': 1, 'operation_station_drift': 36, 'unexpected_contact:robot_self': 3, 'unexpected_contact:finger_non_grasp_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1634642（预留 2104），L2 519420（预留 1052），L3 192849（预留 3002），L4 579189（预留 19404），L5 174306（预留 0），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.311569063997503 核，GPU 19%，显存 869 MiB，剩余盘 367.4 GiB。
- 新权重 []，影片 ['film-pilot-V0-A-c0-r0-handoff-0015', 'film-pilot-V0-A-c0-r0-arm-0010', 'film-pilot-V0-A-c0-r0-arm-0005', 'film-pilot-V0-A-c0-r0-arm-0002', 'film-E0-none-0019', 'film-E0-none-0000', 'film-E0-none-0021', 'film-E0-none-0027', 'film-E0-none-0028', 'film-E0-none-0011', 'film-E0-none-0002', 'film-E0-none-0023', 'film-E0-none-0022', 'film-E0-none-0004', 'film-E0-none-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0004167-0004366 -->
### 22:55:29 · 回执 0004167-0004366

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 69609ed8970971d164e9abc74c70c2e9662906e2。各线新结算 {'L1': 145, 'L4': 5, 'L2': 21, 'L6': 17, 'L3': 4, 'L5': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004167-0004366/receipts.jsonl)。
- 物理回合与后缀共 183 次，分组 clean/pull15 2、clean/pull25 2、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 36、old/pull25 37、old/push15 36、old/push25 36、student/pull15 8、student/pull25 5、student/push15 4、student/push25 4、visible/pull15 2、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'operation_station_drift': 149, 'timeout:reach_handle': 9, 'unexpected_contact:finger_non_grasp_handle': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1655716（预留 9468），L2 531689（预留 4208），L3 196842（预留 3002），L4 593049（预留 29106），L5 181626（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.00719354811655 核，GPU 7%，显存 650 MiB，剩余盘 367.3 GiB。
- 新权重 []，影片 ['film-E0-none-0031', 'film-E0-none-0026', 'film-E0-xy-0031', 'film-E0-xy-0011', 'film-E0-xy-0000', 'film-E0-xy-0017', 'film-E0-xy-0016', 'film-E0-yaw-0009', 'film-E0-yaw-0013', 'film-E0-yaw-0017', 'film-E0-yaw-0011', 'film-E0-yaw-0002', 'film-E0-yaw-0023', 'film-E0-yaw-0004', 'film-E0-yaw-0030', 'film-E0-yaw-0008', 'film-E0-yaw-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0004367-0004476 -->
### 22:56:14 · 回执 0004367-0004476

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 125bc7d4426505516170b02928fb7c82950e5a00。各线新结算 {'L1': 59, 'L3': 5, 'L2': 21, 'L6': 14, 'L5': 6, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004367-0004476/receipts.jsonl)。
- 物理回合与后缀共 95 次，分组 clean/pull15 2、clean/pull25 3、measure/pull15 2、measure/pull25 1、measure/push15 1、measure/push25 2、old/pull15 12、old/pull25 13、old/push15 17、old/push25 17、student/pull15 4、student/pull25 7、student/push15 5、student/push25 4、visible/pull15 1、visible/pull25 2、visible/push15 1、visible/push25 1。首败 {'operation_station_drift': 50, 'timeout:reach_handle': 17, 'unexpected_contact:finger_non_grasp_handle': 4, 'arm_joint_limit:piper_joint5': 2, 'grip_base_handle_or_load_limit': 1, 'arm_joint_limit:piper_joint1': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1676248（预留 10520），L2 543146（预留 4208），L3 201920（预留 3002），L4 605139（预留 29106），L5 187217（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5067200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.090076941836717 核，GPU 7%，显存 434 MiB，剩余盘 367.2 GiB。
- 新权重 []，影片 ['film-E0-yaw-0018', 'film-E0-yaw-0027', 'film-E0-yaw-0019', 'film-E0-yaw-0016', 'film-E0-yaw-0026', 'film-E0-yaw-0031', 'film-E0-both-0011', 'film-E0-both-0016', 'film-E0-both-0001', 'film-E0-handle-0019', 'film-E0-handle-0017', 'film-E0-handle-0027', 'film-E0-handle-0007', 'film-E0-handle-0011']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-A-c1-r0-diagnose，22:55:55 至 22:55:56。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0004477-0004600 -->
### 22:56:58 · 回执 0004477-0004600

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 be0916fb2739138a09e09e192ba36dbdbdcdb861。各线新结算 {'L6': 19, 'L2': 27, 'L1': 61, 'L5': 8, 'L3': 4, 'L4': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004477-0004600/receipts.jsonl)。
- 物理回合与后缀共 104 次，分组 clean/pull15 1、clean/pull25 1、clean/push15 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 17、old/pull25 17、old/push15 14、old/push25 13、student/pull15 8、student/pull25 4、student/push15 7、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 2、visible/push25 1。首败 {'arm_joint_limit:piper_joint1': 5, 'timeout:reach_handle': 35, 'operation_station_drift': 37, 'arm_joint_limit:piper_joint5': 2, 'arm_joint_limit:piper_joint2': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1705806（预留 9468），L2 555404（预留 4208），L3 205032（预留 3002），L4 618881（预留 29106），L5 194891（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.577456265630968 核，GPU 17%，显存 862 MiB，剩余盘 367.2 GiB。
- 新权重 ['warp-dev-pull']，影片 ['film-E0-handle-0028', 'film-E0-handle-0002', 'film-E0-handle-0023', 'film-E0-handle-0022', 'film-E0-handle-0004', 'film-E0-handle-0031', 'film-E0-handle-0003', 'film-fork-A-1803-vx-0254', 'film-E0-handle-0026', 'film-fork-A-1803-vx-0205', 'film-fork-A-1803-vx-0189', 'film-pilot-V0-A-c1-r0-arm-0001', 'film-pilot-V0-A-c1-r0-arm-0002', 'film-pilot-V0-A-c1-r0-hold-0006', 'film-pilot-V0-A-c1-r0-hold-0012', 'film-pilot-V0-A-c1-r0-hold-0010', 'film-pilot-V0-A-c1-r0-hold-0014', 'film-pilot-V0-A-c1-r0-base-0006', 'film-pilot-V0-A-c1-r0-base-0001']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- warp-dev-pull，22:56:32 至 22:56:39。实付 3200，actor_sha=004638c96ad27efd42ca954e2b98f361e047a11630bd21e307b5d4bec4ebcc75，wins=0，denominator=128，reloaded=True。

<!-- MM09 0004601-0004708 -->
### 22:57:46 · 回执 0004601-0004708

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 1f1981e421842cb9c2a8a80f24eaaf2e1a8fc50b。各线新结算 {'L1': 46, 'L3': 6, 'L5': 8, 'L2': 27, 'L4': 4, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004601-0004708/receipts.jsonl)。
- 物理回合与后缀共 91 次，分组 clean/push15 3、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 12、old/pull25 11、old/push15 11、old/push25 12、student/pull15 4、student/pull25 8、student/push15 8、student/push25 7、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'timeout:reach_handle': 53, 'operation_station_drift': 3, 'arm_joint_limit:piper_joint5': 6, 'arm_joint_limit:piper_joint1': 2, 'unexpected_contact:robot_panel': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1742606（预留 9468），L2 570142（预留 4208），L3 210993（预留 6004），L4 630192（预留 29106），L5 202436（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.968351151453245 核，GPU 1%，显存 436 MiB，剩余盘 367.1 GiB。
- 新权重 []，影片 ['film-pilot-V0-A-c1-r0-base-0010', 'film-pilot-V0-A-c1-r0-base-0014', 'film-pilot-V0-A-c1-r0-handoff-0001', 'film-pilot-V0-A-c1-r0-handoff-0009', 'film-pilot-V0-A-c1-r0-handoff-0000', 'film-pilot-V0-A-c1-r0-handoff-0007', 'film-pilot-V0-A-c1-r0-handoff-0002', 'film-pilot-V0-A-c1-r0-handoff-0006', 'film-pilot-V0-A-c1-r0-handoff-0014', 'film-fork-A-1803-wz-0187', 'film-fork-A-1803-wz-0254', 'film-fork-A-1803-wz-0155', 'film-fork-A-1803-wz-0253', 'film-fork-A-1803-wz-0169', 'film-fork-A-1803-wz-0237', 'film-pilot-V0-Bcmd-c1-r0-hold-0011', 'film-pilot-V0-Bcmd-c1-r0-hold-0015']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0004709-0004817 -->
### 22:58:29 · 回执 0004709-0004817

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 8cdd83cb86f7b97a7509ab2438c80a576b408db6。各线新结算 {'L1': 43, 'L2': 26, 'L3': 5, 'L5': 8, 'L6': 21, 'L4': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004709-0004817/receipts.jsonl)。
- 物理回合与后缀共 87 次，分组 clean/push15 2、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 10、old/pull25 11、old/push15 11、old/push25 11、student/pull15 8、student/pull25 8、student/push15 4、student/push25 5、visible/pull15 2、visible/pull25 1、visible/push15 1、visible/push25 2。首败 {'timeout:reach_handle': 42, 'operation_station_drift': 10, 'unexpected_contact:robot_panel': 1, 'unexpected_contact:gripper_base_handle': 5}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1777390（预留 10520），L2 583178（预留 4208），L3 216097（预留 3002），L4 647107（预留 29106），L5 209957（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.026779379977498 核，GPU 5%，显存 437 MiB，剩余盘 367.0 GiB。
- 新权重 []，影片 ['film-pilot-V0-Bcmd-c1-r0-hold-0003', 'film-pilot-V0-Bcmd-c1-r0-arm-0010', 'film-pilot-V0-Bcmd-c1-r0-arm-0013', 'film-pilot-V0-Bcmd-c1-r0-arm-0002', 'film-pilot-V0-Bcmd-c1-r0-hold-0012', 'film-pilot-V0-Bcmd-c1-r0-hold-0013', 'film-pilot-V0-Bcmd-c1-r0-hold-0010', 'film-pilot-V0-Bcmd-c1-r0-hold-0004', 'film-pilot-V0-Bcmd-c1-r0-hold-0002', 'film-pilot-V0-Bcmd-c1-r0-hold-0006', 'film-pilot-V0-Bcmd-c1-r0-base-0011', 'film-pilot-V0-Bcmd-c1-r0-base-0015', 'film-pilot-V0-Bcmd-c1-r0-base-0003', 'film-pilot-V0-Bcmd-c1-r0-base-0012', 'film-pilot-V0-Bcmd-c1-r0-base-0013', 'film-pilot-V0-Bcmd-c1-r0-base-0004', 'film-pilot-V0-Bcmd-c1-r0-base-0010', 'film-pilot-V0-Bcmd-c1-r0-base-0002', 'film-pilot-V0-Bcmd-c1-r0-base-0006', 'film-pilot-V0-Bcmd-c1-r0-handoff-0009', 'film-pilot-V0-Bcmd-c1-r0-handoff-0004']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-Bcmd-c1-r0-diagnose，22:57:50 至 22:57:50。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0004818-0004945 -->
### 22:59:20 · 回执 0004818-0004945

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 4251238335e0f3bd7e47b90c1dd5cac3b111d77e。各线新结算 {'L6': 7, 'L1': 72, 'L3': 8, 'L5': 10, 'L2': 25, 'L4': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004818-0004945/receipts.jsonl)。
- 物理回合与后缀共 121 次，分组 clean/push15 4、clean/push25 4、measure/pull15 2、measure/pull25 3、measure/push15 3、measure/push25 2、old/pull15 18、old/pull25 18、old/push15 18、old/push25 18、student/pull15 6、student/pull25 4、student/push15 8、student/push25 7、visible/pull15 1、visible/pull25 2、visible/push15 2、visible/push25 1。首败 {'timeout:reach_handle': 4, 'unexpected_contact:gripper_base_handle': 6, 'unexpected_contact:finger_non_grasp_handle': 1, 'operation_station_drift': 5, 'unexpected_contact:other_robot_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1812086（预留 10520），L2 598139（预留 5260），L3 222983（预留 3002），L4 663813（预留 29106），L5 219246（预留 5504），L6 12836（预留 0），student 213504（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.73160448818454 核，GPU 1%，显存 437 MiB，剩余盘 367.0 GiB。
- 新权重 []，影片 ['film-pilot-V0-Bcmd-c1-r0-handoff-0012', 'film-pilot-V0-Bcmd-c1-r0-handoff-0011', 'film-pilot-V0-Bcmd-c1-r0-handoff-0010', 'film-pilot-V0-Bcmd-c1-r0-handoff-0006', 'film-fork-A-1803-hold-0254', 'film-fork-A-1803-hold-0253', 'film-fork-A-1803-hold-0137']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0004946-0005050 -->
### 23:00:05 · 回执 0004946-0005050

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 bfb532fc8cc78b367015a03510ed98291561c0da。各线新结算 {'L1': 49, 'L2': 25, 'L5': 8, 'L3': 6, 'L6': 14, 'L4': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0004946-0005050/receipts.jsonl)。
- 物理回合与后缀共 90 次，分组 clean/push15 3、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 13、old/pull25 12、old/push15 12、old/push25 12、student/pull15 6、student/pull25 8、student/push15 5、student/push25 5、visible/pull15 1、visible/pull25 1、visible/push25 1。首败 {'operation_station_drift': 3, 'timeout:reach_handle': 33, 'unexpected_contact:gripper_base_handle': 4, 'unexpected_contact:robot_panel': 1, 'arm_joint_limit:piper_joint5': 5, 'unexpected_contact:finger_non_grasp_handle': 1, 'arm_joint_limit:piper_joint3': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1842988（预留 10520），L2 610772（预留 3156），L3 228971（预留 3002），L4 672266（预留 29106），L5 224864（预留 5504），L6 12836（预留 0），student 213504（预留 16384），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.149968954272964 核，GPU 43%，显存 1931 MiB，剩余盘 366.9 GiB。
- 新权重 []，影片 ['film-fork-A-1803-arm-0234', 'film-fork-A-1803-arm-0244', 'film-fork-A-1803-arm-0130', 'film-pilot-V1-A-c1-r0-arm-0006', 'film-pilot-V1-A-c1-r0-arm-0011', 'film-pilot-V1-A-c1-r0-arm-0002', 'film-pilot-V1-A-c1-r0-hold-0004', 'film-pilot-V1-A-c1-r0-hold-0000', 'film-pilot-V1-A-c1-r0-hold-0012', 'film-pilot-V1-A-c1-r0-hold-0006', 'film-pilot-V1-A-c1-r0-hold-0009', 'film-pilot-V1-A-c1-r0-hold-0002', 'film-pilot-V1-A-c1-r0-hold-0014', 'film-pilot-V1-A-c1-r0-base-0008']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-A-c1-r0-diagnose，22:59:46 至 22:59:46。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0005051-0005143 -->
### 23:00:50 · 回执 0005051-0005143

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 fb8363056bad8a430663a1f8d3c6a8f7ce55d0d2。各线新结算 {'L6': 13, 'L1': 41, 'L4': 6, 'L2': 20, 'L3': 5, 'L5': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005051-0005143/receipts.jsonl)。
- 物理回合与后缀共 80 次，分组 clean/push15 3、clean/push25 2、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 10、old/pull25 11、old/push15 10、old/push25 10、student/pull15 4、student/pull25 4、student/push15 7、student/push25 5、visible/pull15 1、visible/pull25 1、visible/push15 2、visible/push25 2。首败 {'timeout:reach_handle': 42, 'arm_joint_limit:piper_joint5': 8, 'arm_joint_limit:piper_joint4': 3, 'unexpected_contact:finger_non_grasp_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1878188（预留 5260），L2 621394（预留 1052），L3 235052（预留 3002），L4 689172（预留 29106），L5 234185（预留 2752），L6 12836（预留 0），student 213504（预留 16384），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.214439689780214 核，GPU 19%，显存 1719 MiB，剩余盘 366.8 GiB。
- 新权重 []，影片 ['film-pilot-V1-A-c1-r0-base-0012', 'film-pilot-V1-A-c1-r0-base-0000', 'film-pilot-V1-A-c1-r0-base-0001', 'film-pilot-V1-A-c1-r0-base-0015', 'film-pilot-V1-A-c1-r0-base-0002', 'film-pilot-V1-A-c1-r0-base-0006', 'film-pilot-V1-A-c1-r0-handoff-0012', 'film-pilot-V1-A-c1-r0-base-0014', 'film-pilot-V1-A-c1-r0-handoff-0005', 'film-pilot-V1-A-c1-r0-handoff-0010', 'film-pilot-V1-A-c1-r0-handoff-0002', 'film-pilot-V1-A-c1-r0-handoff-0011', 'film-pilot-V1-A-c1-r0-handoff-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0005144-0005233 -->
### 23:01:38 · 回执 0005144-0005233

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 31718c00ee1baf96175e1e31aa602c3475a3884b。各线新结算 {'L2': 24, 'L1': 42, 'L3': 8, 'L5': 8, 'L4': 5, 'L6': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005144-0005233/receipts.jsonl)。
- 物理回合与后缀共 87 次，分组 clean/push15 4、clean/push25 4、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 11、old/pull25 11、old/push15 10、old/push25 10、student/pull15 8、student/pull25 5、student/push15 4、student/push25 7、visible/pull15 2、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'timeout:reach_handle': 32, 'arm_joint_limit:piper_joint4': 3, 'unexpected_contact:other_robot_handle': 1, 'arm_joint_limit:piper_joint5': 7, 'unexpected_contact:finger_non_grasp_handle': 2, 'unexpected_contact:robot_self': 2, 'arm_joint_limit:piper_joint3': 1, 'operation_station_drift': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1908553（预留 10520），L2 631667（预留 4208），L3 242390（预留 6004），L4 702766（预留 29106），L5 240641（预留 5504），L6 12836（预留 0），student 213504（预留 16384），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.60869341332117 核，GPU 34%，显存 2147 MiB，剩余盘 366.7 GiB。
- 新权重 []，影片 ['film-fork-A-1803-base-0254', 'film-fork-A-1803-base-0253', 'film-fork-A-1803-base-0137']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0005234-0005350 -->
### 23:02:23 · 回执 0005234-0005350

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 5df241d6ac0e73601df9ada1b98d7f11ddebd9df。各线新结算 {'L2': 30, 'L1': 53, 'L4': 4, 'L5': 8, 'L3': 6, 'L6': 16}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005234-0005350/receipts.jsonl)。
- 物理回合与后缀共 99 次，分组 clean/push15 3、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 14、old/pull25 13、old/push15 12、old/push25 14、student/pull15 5、student/pull25 7、student/push15 8、student/push25 8、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'arm_joint_limit:piper_joint5': 4, 'timeout:reach_handle': 31, 'arm_joint_limit:piper_joint3': 1, 'arm_joint_limit:piper_joint1': 2, 'operation_station_drift': 9, 'unexpected_contact:robot_panel': 2, 'unexpected_contact:robot_frame': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1942431（预留 10520），L2 645477（预留 2104），L3 249430（预留 3002），L4 714172（预留 29106），L5 249046（预留 5504），L6 12836（预留 0），student 229888（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.081675145656135 核，GPU 24%，显存 2282 MiB，剩余盘 366.7 GiB。
- 新权重 ['pilot-V2-Bcmd-c0-r1']，影片 ['film-pilot-V1-Bcmd-c1-r0-hold-0000', 'film-pilot-V1-Bcmd-c1-r0-hold-0008', 'film-pilot-V1-Bcmd-c1-r0-hold-0015', 'film-pilot-V1-Bcmd-c1-r0-hold-0007', 'film-pilot-V1-Bcmd-c1-r0-hold-0003', 'film-pilot-V1-Bcmd-c1-r0-hold-0011', 'film-pilot-V1-Bcmd-c1-r0-base-0000', 'film-pilot-V1-Bcmd-c1-r0-base-0008', 'film-pilot-V1-Bcmd-c1-r0-base-0015', 'film-pilot-V1-Bcmd-c1-r0-base-0007', 'film-pilot-V1-Bcmd-c1-r0-base-0003', 'film-pilot-V1-Bcmd-c1-r0-base-0011', 'film-pilot-V1-Bcmd-c1-r0-arm-0006', 'film-pilot-V1-Bcmd-c1-r0-arm-0002', 'film-pilot-V1-Bcmd-c1-r0-handoff-0008', 'film-pilot-V1-Bcmd-c1-r0-handoff-0000']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V2-Bcmd-c0-r1，22:59:38 至 23:01:45。实付 16384，actor_sha=07fdf53a845de12ecb00fb7fb11022081d93d6cb10137a26d8e82bcde5e662ed，cohort=394dd6a4b2dbb5d28d2fbcbbaf2a05ad39e152306d8cad33aa301c37e73db5d5，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3142309}，eligible=119542，reloaded=True。
- pilot-V1-Bcmd-c1-r0-diagnose，23:02:18 至 23:02:18。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0005351-0005460 -->
### 23:03:08 · 回执 0005351-0005460

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 c573486c3dc1f2f0a8ef07915823266082ec8c6b。各线新结算 {'L1': 50, 'L3': 6, 'L2': 17, 'L6': 23, 'L4': 6, 'L5': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005351-0005460/receipts.jsonl)。
- 物理回合与后缀共 87 次，分组 clean/push15 3、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 12、old/pull25 13、old/push15 13、old/push25 12、student/pull15 4、student/pull25 5、student/push15 4、student/push25 4、visible/pull15 1、visible/pull25 2、visible/push15 2、visible/push25 1。首败 {'timeout:reach_handle': 24, 'unexpected_contact:robot_frame': 8, 'operation_station_drift': 10}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 1974233（预留 10520），L2 650821（预留 2104），L3 254491（预留 3002），L4 730792（预留 29106），L5 255685（预留 5504），L6 12836（预留 0），student 229888（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.332107618449 核，GPU 88%，显存 2294 MiB，剩余盘 366.6 GiB。
- 新权重 []，影片 ['film-pilot-V1-Bcmd-c1-r0-handoff-0004', 'film-pilot-V1-Bcmd-c1-r0-handoff-0001', 'film-pilot-V1-Bcmd-c1-r0-handoff-0009', 'film-pilot-V1-Bcmd-c1-r0-handoff-0005', 'film-pilot-V1-Bcmd-c1-r0-handoff-0010', 'film-pilot-V1-Bcmd-c1-r0-handoff-0015', 'film-pilot-V1-Bcmd-c1-r0-handoff-0011', 'film-pilot-V1-Bcmd-c1-r0-handoff-0014', 'film-pilot-V2-Bcmd-c0-r1-test-0015', 'film-pilot-V2-Bcmd-c0-r1-test-0000', 'film-pilot-V2-Bcmd-c0-r1-test-0008', 'film-pilot-V2-Bcmd-c0-r1-test-0014', 'film-pilot-V2-Bcmd-c0-r1-test-0001', 'film-pilot-V2-Bcmd-c0-r1-test-0010', 'film-pilot-V2-Bcmd-c0-r1-test-0009', 'film-pilot-V2-Bcmd-c0-r1-test-0002', 'film-pilot-V2-Bcmd-c0-r1-test-0003', 'film-pilot-V2-Bcmd-c0-r1-test-0006', 'film-pilot-V2-A-c0-r0-warm50-0005', 'film-pilot-V2-A-c0-r0-warm50-0004', 'film-pilot-V2-A-c0-r0-warm50-0003', 'film-pilot-V2-A-c0-r0-warm50-0010', 'film-pilot-V2-A-c0-r0-warm50-0002']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0005461-0005560 -->
### 23:03:53 · 回执 0005461-0005560

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 a31f527fe869966ca32bbdc5a0e956db450e99e7。各线新结算 {'L1': 50, 'L2': 24, 'L5': 8, 'L3': 7, 'L4': 5, 'L6': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005461-0005560/receipts.jsonl)。
- 物理回合与后缀共 93 次，分组 clean/push15 3、clean/push25 4、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 13、old/pull25 12、old/push15 13、old/push25 12、student/pull15 5、student/pull25 5、student/push15 7、student/push25 6、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 2。首败 {'timeout:reach_handle': 23, 'operation_station_drift': 12, 'unexpected_contact:robot_frame': 7, 'unexpected_contact:finger_non_grasp_handle': 3, 'arm_joint_limit:piper_joint5': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2004705（预留 10520），L2 658630（预留 31008），L3 261488（预留 6004），L4 741931（预留 29106），L5 262315（预留 5504），L6 12836（预留 0），student 246272（预留 16384），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.726100816682326 核，GPU 32%，显存 1591 MiB，剩余盘 366.5 GiB。
- 新权重 ['pilot-V1-Bcmd-c0-r1']，影片 ['film-pilot-V2-A-c0-r0-warm100-0002', 'film-pilot-V2-A-c0-r0-warm100-0001', 'film-pilot-V2-A-c0-r0-warm100-0000', 'film-pilot-V2-A-c0-r0-warm100-0010', 'film-pilot-V2-A-c0-r0-warm100-0006', 'film-pilot-V2-A-c0-r0-warm100-0011']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-Bcmd-c0-r1，23:02:16 至 23:03:41。实付 16384，actor_sha=a83a477ac6dda4cdb89d4621c2953c6d3db35f879457474cd120b993f93a0473，cohort=797db9b7607a6595e4b6205f861b173098b26b6792a034aef699732eb0ca17d9，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3171011}，eligible=118261，reloaded=True。

<!-- MM09 0005561-0005688 -->
### 23:04:41 · 回执 0005561-0005688

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 8b5d3439c4eca318ecaec8a933bf9ba1609eb29b。各线新结算 {'L1': 55, 'L2': 39, 'L4': 4, 'L3': 7, 'L5': 8, 'L6': 15}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005561-0005688/receipts.jsonl)。
- 物理回合与后缀共 112 次，分组 clean/push15 4、clean/push25 3、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 14、old/pull25 15、old/push15 12、old/push25 14、student/pull15 9、student/pull25 10、student/push15 9、student/push25 10、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'timeout:reach_handle': 26, 'unexpected_contact:finger_non_grasp_handle': 5, 'arm_joint_limit:piper_joint5': 8, 'operation_station_drift': 12, 'unexpected_contact:robot_panel': 6, 'arm_joint_limit:piper_joint2': 7, 'unexpected_contact:robot_self': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2042181（预留 10520），L2 667747（预留 2104），L3 269355（预留 3002），L4 755987（预留 29106），L5 271610（预留 5504），L6 12836（预留 0），student 262656（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.92727512548849 核，GPU 84%，显存 2658 MiB，剩余盘 366.5 GiB。
- 新权重 ['pilot-V3-Bcmd-c0-r1']，影片 ['film-fork-B-local-1802-arm-0231', 'film-fork-B-local-1802-arm-0242', 'film-fork-B-local-1802-arm-0130', 'film-pilot-V1-Bcmd-c0-r1-test-0004', 'film-pilot-V1-Bcmd-c0-r1-test-0007', 'film-pilot-V1-Bcmd-c0-r1-test-0013', 'film-pilot-V1-Bcmd-c0-r1-test-0011', 'film-pilot-V1-Bcmd-c0-r1-test-0003', 'film-pilot-V3-Bcmd-c0-r1-test-0013', 'film-pilot-V3-Bcmd-c0-r1-test-0012', 'film-pilot-V3-Bcmd-c0-r1-test-0003', 'film-pilot-V3-Bcmd-c0-r1-test-0005', 'film-pilot-V3-Bcmd-c0-r1-test-0002', 'film-pilot-V3-Bcmd-c0-r1-test-0006', 'film-pilot-V3-Bcmd-c0-r1-test-0015']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V3-Bcmd-c0-r1，23:02:13 至 23:04:08。实付 16384，actor_sha=85ace5f859c0fa817edb33e582e34c70f376037a1942d8da36386e55d8fe1cc6，cohort=dbcc50933ce2e6ef647ec35cdcbe13b0f2968bc61fc0e3dcc034f1ffd5efc90b，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3155746}，eligible=122419，reloaded=True。

<!-- MM09 0005689-0005773 -->
### 23:05:26 · 回执 0005689-0005773

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 0ab46d26c0548419638282a6382de09a6e6f7dcd。各线新结算 {'L1': 42, 'L6': 3, 'L4': 9, 'L2': 18, 'L3': 5, 'L5': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005689-0005773/receipts.jsonl)。
- 物理回合与后缀共 82 次，分组 clean/push15 2、clean/push25 3、engine/pull15 2、engine/pull25 1、engine/push15 1、engine/push25 1、entry/push25 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、old/pull15 11、old/pull25 10、old/push15 11、old/push25 10、student/pull15 5、student/pull25 4、student/push15 4、student/push25 4、visible/pull15 1、visible/pull25 1、visible/push15 1、visible/push25 1。首败 {'timeout:reach_handle': 23, 'operation_station_drift': 16, 'door_contact_outside_manipulation': 3, 'unexpected_contact:gripper_base_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2068873（预留 8416），L2 671911（预留 5504），L3 274436（预留 3002），L4 772640（预留 19404），L5 279125（预留 5504），L6 12836（预留 0），student 262656（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 19.856871617869423 核，GPU 95%，显存 3087 MiB，剩余盘 366.4 GiB。
- 新权重 []，影片 ['film-pilot-V3-Bcmd-c0-r1-test-0011', 'film-pilot-V2-Bcmd-c0-r0-warm50-0015', 'film-pilot-V2-Bcmd-c0-r0-warm50-0000']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0005774-0005850 -->
### 23:06:13 · 回执 0005774-0005850

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 51d7de1176ced893948ef369cfca484c6f65850d。各线新结算 {'L6': 9, 'L2': 15, 'L1': 36, 'L3': 5, 'L5': 6, 'L4': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005774-0005850/receipts.jsonl)。
- 物理回合与后缀共 66 次，分组 clean/push15 3、clean/push25 2、engine/pull15 1、engine/pull25 2、engine/push15 1、engine/push25 2、entry/pull15 1、entry/pull25 1、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 1、measure/push15 1、measure/push25 2、old/pull15 9、old/pull25 10、old/push15 9、old/push25 8、student/pull15 3、student/pull25 2、student/push15 2、student/push25 2。首败 {'operation_station_drift': 8, 'timeout:reach_handle': 17, 'door_contact_outside_manipulation': 2, 'unexpected_contact:finger_non_grasp_handle': 2, 'timeout:approach_base': 2, 'unexpected_contact:gripper_base_handle': 1, 'unexpected_contact:robot_frame': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2091499（预留 10520），L2 680845（预留 38760），L3 279520（预留 6004），L4 779742（预留 29106），L5 284743（预留 5504），L6 12836（预留 0），student 295424（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.387384171176187 核，GPU 14%，显存 2014 MiB，剩余盘 366.4 GiB。
- 新权重 ['pilot-V2-A-c0-r1', 'pilot-V3-A-c0-r1']，影片 ['film-visible-0101', 'film-visible-0007', 'film-visible-0069', 'film-visible-0104', 'film-visible-0016', 'film-pilot-V2-Bcmd-c0-r0-warm100-0015', 'film-pilot-V2-Bcmd-c0-r0-warm100-0000', 'film-pilot-V2-Bcmd-c0-r0-warm100-0012', 'film-pilot-V2-Bcmd-c0-r0-warm100-0001']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V2-A-c0-r1，23:04:06 至 23:05:48。实付 16384，actor_sha=f65eea7ab9f13aac391b4834f46bf6d7f3dc8c9cf9dd0d43f03bb6e41d3c530d，cohort=6383f6c4f0207954c05336b566de7cd599cdd9f15e3366dbe6201080c6b33ab6，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2906321}，eligible=123104，reloaded=True。
- pilot-V3-A-c0-r1，23:04:27 至 23:06:02。实付 16384，actor_sha=770285ea07a526514ff373cb341e591a2b2800eec3ddba56cfb841e330591e20，cohort=f60d576b58586932bc7d14ffc43eb051647a5d8bedb1c057b29c60fdb7eafbac，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2908990}，eligible=125077，reloaded=True。

<!-- MM09 0005851-0005975 -->
### 23:07:00 · 回执 0005851-0005975

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 aef8173cab9d24342399124eabc8dd7730752b5f。各线新结算 {'L5': 10, 'L1': 55, 'L2': 27, 'L3': 6, 'L4': 12, 'L6': 15}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005851-0005975/receipts.jsonl)。
- 物理回合与后缀共 110 次，分组 clean/push15 3、clean/push25 3、engine/pull15 3、engine/pull25 3、engine/push15 4、engine/push25 2、entry/pull15 1、entry/pull25 1、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 3、measure/push15 3、measure/push25 2、old/pull15 14、old/pull25 13、old/push15 15、old/push25 13、student/pull15 5、student/pull25 6、student/push15 6、student/push25 6。首败 {'operation_station_drift': 15, 'timeout:reach_handle': 25, 'unexpected_contact:finger_non_grasp_handle': 8, 'door_contact_outside_manipulation': 9, 'unexpected_contact:gripper_base_handle': 2, 'unexpected_contact:robot_frame': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2126345（预留 10520），L2 692498（预留 5504），L3 285373（预留 6004），L4 793987（预留 29106），L5 293129（预留 8256），L6 12836（预留 0），student 295424（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.305666828888423 核，GPU 85%，显存 3323 MiB，剩余盘 366.3 GiB。
- 新权重 []，影片 ['film-pilot-V2-A-c0-r1-test-0001', 'film-pilot-V2-A-c0-r1-test-0000', 'film-pilot-V2-A-c0-r1-test-0004', 'film-pilot-V2-A-c0-r1-test-0010', 'film-pilot-V2-A-c0-r1-test-0002', 'film-pilot-V2-A-c0-r1-test-0007', 'film-pilot-V2-A-c0-r1-test-0003', 'film-pilot-V2-A-c0-r1-test-0014', 'film-pilot-V3-A-c0-r1-test-0012', 'film-pilot-V2-A-c0-r1-test-0006', 'film-pilot-V3-A-c0-r1-test-0013', 'film-pilot-V3-A-c0-r1-test-0004', 'film-pilot-V3-A-c0-r1-test-0003', 'film-pilot-V3-A-c0-r1-test-0014', 'film-pilot-V3-A-c0-r1-test-0010']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0005976-0006047 -->
### 23:07:46 · 回执 0005976-0006047

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 eafda675e663920de6c245b1fa5064dd38830b80。各线新结算 {'L1': 28, 'L3': 9, 'L2': 9, 'L4': 11, 'L5': 12, 'L6': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0005976-0006047/receipts.jsonl)。
- 物理回合与后缀共 69 次，分组 clean/pull15 3、clean/pull25 2、clean/push15 6、clean/push25 7、engine/pull15 3、engine/pull25 3、engine/push15 2、engine/push25 3、entry/pull15 3、entry/pull25 2、entry/push15 2、entry/push25 2、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3、old/pull15 4、old/pull25 5、old/push15 4、old/push25 6。首败 {'timeout:reach_handle': 9, 'door_contact_outside_manipulation': 6, 'operation_station_drift': 1, 'grip_base_handle_or_load_limit': 1, 'unexpected_contact:robot_frame': 2, 'timeout:approach_base': 1, 'unexpected_contact:gripper_base_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2163179（预留 48510），L2 700740（预留 2752），L3 294350（预留 0），L4 804889（预留 9702），L5 304091（预留 2752），L6 12836（预留 0），student 295424（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.238681034897255 核，GPU 78%，显存 2685 MiB，剩余盘 366.2 GiB。
- 新权重 []，影片 ['film-fork-B-local-1803-arm-0177', 'film-fork-B-local-1803-arm-0140', 'film-fork-B-local-1803-arm-0130']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006048-0006123 -->
### 23:08:32 · 回执 0006048-0006123

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 71a0d9763ef6db5a87e9262c7e40e8e28eb9a3fe。各线新结算 {'L2': 32, 'L4': 10, 'L1': 14, 'L3': 6, 'L5': 8, 'L6': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006048-0006123/receipts.jsonl)。
- 物理回合与后缀共 68 次，分组 clean/pull15 3、clean/pull25 4、clean/push15 7、clean/push25 6、dagger/pull15 3、dagger/pull25 2、dagger/push15 2、dagger/push25 2、engine/pull15 2、engine/pull25 2、engine/push15 3、engine/push25 3、entry/pull15 1、entry/pull25 2、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、student/pull15 4、student/pull25 4、student/push15 4、student/push25 4。首败 {'door_contact_outside_manipulation': 4, 'unexpected_contact:finger_non_grasp_handle': 1, 'unexpected_contact:robot_frame': 14, 'arm_joint_limit:piper_joint1': 13, 'unexpected_contact:gripper_base_handle': 1, 'timeout:approach_base': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2199466（预留 97020），L2 708013（预留 38760），L3 300280（预留 6004），L4 815497（预留 29106），L5 312610（预留 5504），L6 12836（预留 0），student 328192（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.712939535122857 核，GPU 2%，显存 864 MiB，剩余盘 366.1 GiB。
- 新权重 ['pilot-Servo-Bcmd-c0-r0', 'pilot-V0-A-c0-r1']，影片 ['film-pilot-Servo-Bcmd-c0-r0-test-0004', 'film-pilot-Servo-Bcmd-c0-r0-test-0000', 'film-pilot-Servo-Bcmd-c0-r0-test-0001', 'film-pilot-Servo-Bcmd-c0-r0-test-0014', 'film-pilot-Servo-Bcmd-c0-r0-test-0006', 'film-pilot-Servo-Bcmd-c0-r0-test-0015']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-Servo-Bcmd-c0-r0，23:06:36 至 23:08:07。实付 16384，actor_sha=2bf198e96eea2ca0c6ff02563f4b93545ed7844fada9a863cf50a00851d97c20，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 2232743}，eligible=43240，reloaded=True。
- pilot-V0-A-c0-r1，23:06:36 至 23:08:26。实付 16384，actor_sha=b6ba4b4b91174d501cf0aa043a0df0cb09af3cb854a0f825e042d6c85ec072ed，cohort=8fbf3d1b6d552c495978850b639aeeee39d75b3a5c7e3f580121143cfe9f2dc0，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2909976}，eligible=121661，reloaded=True。

<!-- MM09 0006124-0006214 -->
### 23:09:17 · 回执 0006124-0006214

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 54f9d1f6a1e462c1bd629ec8d17d36feeea5dd6f。各线新结算 {'L2': 45, 'L3': 7, 'L1': 15, 'L5': 8, 'L4': 10, 'L6': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006124-0006214/receipts.jsonl)。
- 物理回合与后缀共 85 次，分组 clean/pull15 4、clean/pull25 3、clean/push15 8、clean/push25 7、dagger/pull15 1、dagger/pull25 2、dagger/push15 2、dagger/push25 2、engine/pull15 3、engine/pull25 3、engine/push15 2、engine/push25 2、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、student/pull15 12、student/pull25 10、student/push15 8、student/push25 8。首败 {'operation_station_drift': 8, 'timeout:reach_handle': 7, 'timeout:approach_base': 2, 'unexpected_contact:finger_non_grasp_handle': 3, 'unexpected_contact:robot_panel': 1, 'arm_joint_limit:piper_joint1': 11, 'unexpected_contact:robot_frame': 9, 'door_contact_outside_manipulation': 4, 'arm_joint_limit:piper_joint2': 1, 'arm_joint_limit:piper_joint5': 2, 'unexpected_contact:gripper_base_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2238632（预留 97020），L2 722438（预留 5260），L3 307299（预留 6004），L4 827750（预留 29106），L5 320326（预留 5504），L6 12836（预留 0），student 328192（预留 0），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.33050190443201 核，GPU 20%，显存 1507 MiB，剩余盘 366.0 GiB。
- 新权重 []，影片 ['film-pilot-V0-A-c0-r1-test-0005', 'film-pilot-V0-A-c0-r1-test-0012', 'film-pilot-V0-A-c0-r1-test-0004', 'film-pilot-V0-A-c0-r1-test-0009', 'film-pilot-V0-A-c0-r1-test-0006', 'film-pilot-V0-A-c0-r1-test-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006215-0006314 -->
### 23:10:03 · 回执 0006215-0006314

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 7310ea0c8706b595e02521a0c0fb34c531f09caa。各线新结算 {'L2': 45, 'L1': 15, 'L3': 7, 'L4': 9, 'L5': 8, 'L6': 16}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006215-0006314/receipts.jsonl)。
- 物理回合与后缀共 83 次，分组 clean/pull15 4、clean/pull25 4、clean/push15 6、clean/push25 8、engine/pull15 2、engine/pull25 2、engine/push15 3、engine/push25 2、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、student/pull15 8、student/pull25 10、student/push15 12、student/push25 12。首败 {'arm_joint_limit:piper_joint5': 5, 'unexpected_contact:robot_frame': 13, 'unexpected_contact:gripper_base_handle': 6, 'arm_joint_limit:piper_joint1': 8, 'timeout:grasp': 3, 'timeout:approach_base': 1, 'door_contact_outside_manipulation': 4}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2286273（预留 97020），L2 733923（预留 5504），L3 314344（预留 3002），L4 837957（预留 29106），L5 327843（预留 5504），L6 12836（预留 0），student 328192（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.053105392444603 核，GPU 85%，显存 3110 MiB，剩余盘 365.9 GiB。
- 新权重 []，影片 ['film-pilot-Servo-Bcmd-c0-r0-hold-0000', 'film-pilot-Servo-Bcmd-c0-r0-hold-0004', 'film-pilot-Servo-Bcmd-c0-r0-hold-0002', 'film-pilot-Servo-Bcmd-c0-r0-hold-0011', 'film-pilot-Servo-Bcmd-c0-r0-hold-0015', 'film-pilot-Servo-Bcmd-c0-r0-base-0004', 'film-pilot-Servo-Bcmd-c0-r0-base-0000', 'film-pilot-Servo-Bcmd-c0-r0-base-0011', 'film-pilot-Servo-Bcmd-c0-r0-base-0015', 'film-pilot-Servo-Bcmd-c0-r0-base-0002', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0004', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0009', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0015', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0013', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0002', 'film-pilot-Servo-Bcmd-c0-r0-handoff-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-Servo-Bcmd-c0-r0-diagnose，23:09:50 至 23:09:50。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0006315-0006367 -->
### 23:10:47 · 回执 0006315-0006367

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 3fb0175f461f85a3d8b54d2166f9b3de5336acac。各线新结算 {'L1': 18, 'L4': 9, 'L3': 7, 'L2': 7, 'L6': 3, 'L5': 9}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006315-0006367/receipts.jsonl)。
- 物理回合与后缀共 50 次，分组 clean/pull15 4、clean/pull25 5、clean/push15 9、clean/push25 7、engine/pull15 3、engine/pull25 2、engine/push15 2、engine/push25 2、entry/pull15 2、entry/pull25 2、entry/push15 2、entry/push25 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 3。首败 {'door_contact_outside_manipulation': 6, 'timeout:settle': 1, 'unexpected_contact:robot_frame': 1, 'unexpected_contact:finger_non_grasp_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2336612（预留 97020），L2 739445（预留 5504），L3 320511（预留 6004），L4 846476（预留 29106），L5 333410（预留 8256），L6 12836（预留 0），student 328192（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 13.49257923001548 核，GPU 80%，显存 1822 MiB，剩余盘 365.8 GiB。
- 新权重 []，影片 ['film-pilot-Servo-Bcmd-c0-r0-arm-0009', 'film-pilot-Servo-Bcmd-c0-r0-arm-0005', 'film-pilot-Servo-Bcmd-c0-r0-arm-0002']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006368-0006414 -->
### 23:11:30 · 回执 0006368-0006414

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 5c9a5102905290a1251106d668430dba72f10e2f。各线新结算 {'L4': 10, 'L3': 8, 'L2': 8, 'L5': 9, 'L1': 12}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006368-0006414/receipts.jsonl)。
- 物理回合与后缀共 47 次，分组 clean/pull15 3、clean/pull25 3、clean/push15 7、clean/push25 7、engine/pull15 2、engine/pull25 3、engine/push15 2、engine/push25 3、entry/pull15 2、entry/pull25 2、entry/push15 2、entry/push25 2、measure/pull15 3、measure/pull25 2、measure/push15 2、measure/push25 2。首败 {'door_contact_outside_manipulation': 7, 'timeout:approach_base': 2, 'unexpected_contact:gripper_base_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2367399（预留 87318），L2 747807（预留 5504），L3 329436（预留 3002），L4 859449（预留 29106），L5 344622（预留 8256），L6 12836（预留 0），student 328192（预留 32768），vision 100000（预留 0），rl 808（预留 0），warp 5070400（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.335332792499383 核，GPU 76%，显存 2895 MiB，剩余盘 365.7 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006415-0006503 -->
### 23:12:14 · 回执 0006415-0006503

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 505219eccf80eb54a8226a8e714b48f3c3e9d8e7。各线新结算 {'L5': 11, 'L1': 18, 'L4': 10, 'L2': 28, 'L3': 14, 'L6': 8}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006415-0006503/receipts.jsonl)。
- 物理回合与后缀共 68 次，分组 clean/pull15 5、clean/pull25 4、clean/push15 5、clean/push25 7、engine/pull15 2、engine/pull25 2、engine/push15 3、engine/push25 3、entry/pull15 1、entry/pull25 1、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 3、measure/push15 3、measure/push25 3、student/pull15 6、student/pull25 5、student/push15 6、student/push25 5。首败 {'unexpected_contact:finger_non_grasp_handle': 1, 'door_contact_outside_manipulation': 9, 'operation_station_drift': 7, 'unexpected_contact:robot_panel': 8, 'arm_joint_limit:piper_joint5': 2, 'arm_joint_limit:piper_joint3': 1, 'timeout:reach_handle': 4}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2420605（预留 97020），L2 757837（预留 38760），L3 332405（预留 0），L4 870938（预留 29106），L5 354913（预留 8256），L6 12836（预留 0），student 360960（预留 0），vision 100000（预留 0），rl 848（预留 0），warp 5179200（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.472145565479156 核，GPU 57%，显存 5233 MiB，剩余盘 365.6 GiB。
- 新权重 ['pilot-V0-Bcmd-c0-r1', 'pilot-Servo-A-c0-r0', 'ppo-pull-2-128', 'warp-dev-push', 'ppo-pull-2-256', 'ppo-pull-2-512', 'ppo-pull-2-1024', 'ppo-push-2-128', 'ppo-push-2-256', 'ppo-push-2-512', 'ppo-push-2-1024', 'ppo-pull-4-128', 'ppo-pull-4-256']，影片 ['film-pilot-V0-Bcmd-c0-r1-test-0008', 'film-pilot-V0-Bcmd-c0-r1-test-0004', 'film-pilot-V0-Bcmd-c0-r1-test-0012', 'film-pilot-V0-Bcmd-c0-r1-test-0013', 'film-pilot-V0-Bcmd-c0-r1-test-0001', 'film-pilot-V0-Bcmd-c0-r1-test-0006', 'film-pilot-V0-Bcmd-c0-r1-test-0014', 'film-pilot-V0-Bcmd-c0-r1-test-0010']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V0-Bcmd-c0-r1，23:09:46 至 23:11:37。实付 16384，actor_sha=4e8c2211ca519e5d36ee9a18486e8f587d3fbdbbf57f58f03889f1304df488e4，cohort=7a65a6ad9883065fc8db1b23e1a4bbbc58d3d41f1d4cfcbc5271a0f67c2787ed，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3139972}，eligible=119121，reloaded=True。
- pilot-Servo-A-c0-r0，23:09:45 至 23:11:40。实付 16384，actor_sha=5177c1f23f2af60b19261103e0a9d160e20b8a7a907a87c916dadfdf6b53e11a，cohort=9539c9980e22ef1e4716232c0b818a6f7b48040f992b907e8007600a8ab0dce8，updates=16384，sampled={'clean': 4194304, 'DART': 0, 'DAgger': 0, 'specialist': 0, 'change': 1458932}，eligible=43240，reloaded=True。
- ppo-pull-2-128，23:11:43 至 23:11:50。实付 3200，actor_sha=0bb327fa08a37a1ae59321bac1ed33959bee7c656bff672abca805f3e22bdec9，wins=8，denominator=128，reloaded=True。
- warp-dev-push，23:11:51 至 23:11:52。实付 3200，actor_sha=a27fe757bd5e173d936569acd527671b654750ff14d312b8a44898494abd68c6，wins=0，denominator=128，reloaded=True。
- ppo-pull-2-256，23:11:53 至 23:11:54。实付 6400，actor_sha=efd105bd145022a88eb023781e78bd0a97533b9b1e80c5500ae4af8b21971f0b，wins=16，denominator=256，reloaded=True。
- ppo-pull-2-512，23:11:55 至 23:11:56。实付 12800，actor_sha=daec1ad1905dd14a924348cbcdc94df61ead5e75d6335af749d787c018db3b3f，wins=33，denominator=512，reloaded=True。
- ppo-pull-2-1024，23:11:57 至 23:11:59。实付 25600，actor_sha=90715769b5626b1e8930555012e88cdd1dc3aa069631b4dba2a9ed1a6dab9a18，wins=69，denominator=1024，reloaded=True。
- ppo-push-2-128，23:12:00 至 23:12:01。实付 3200，actor_sha=021cf2914bbbe0f5ed31ba8a082ba082ac6aa0312e6ba8a4ece78582a66737f8，wins=8，denominator=128，reloaded=True。
- ppo-push-2-256，23:12:02 至 23:12:03。实付 6400，actor_sha=9b6f5f421f5dc465c8a86c5106a3ca8b3ab16379bad7f38ec8aaa82be6bbe573，wins=16，denominator=256，reloaded=True。
- ppo-push-2-512，23:12:04 至 23:12:05。实付 12800，actor_sha=428e78c0f5d93f27b75ce540648e0500997599496088d69d4c148f17343526d0，wins=33，denominator=512，reloaded=True。
- ppo-push-2-1024，23:12:06 至 23:12:08。实付 25600，actor_sha=1d4d763184d6b2f8ace7e6dc176a55b463a20d47cb9f64f7c57e1d1e0b22659b，wins=69，denominator=1024，reloaded=True。
- ppo-pull-4-128，23:12:09 至 23:12:10。实付 3200，actor_sha=63b1235272b4fe7d28bcdac6013175f266f1a6249ffd5ad575d8c5061e2ec6b8，wins=128，denominator=128，reloaded=True。
- ppo-pull-4-256，23:12:10 至 23:12:11。实付 6400，actor_sha=2393eb20a46811b635c32352f7474148ba44f1c2557557a0f5e7413134bb6a8e，wins=256，denominator=256，reloaded=True。

<!-- MM09 0006504-0006556 -->
### 23:12:57 · 回执 0006504-0006556

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 a528f506c1ec449a142848b620e1ad888b551132。各线新结算 {'L2': 12, 'L4': 9, 'L5': 8, 'L3': 7, 'L1': 14, 'L6': 3}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006504-0006556/receipts.jsonl)。
- 物理回合与后缀共 43 次，分组 clean/pull15 3、clean/pull25 4、clean/push15 4、clean/push25 3、dagger/pull15 1、engine/pull15 3、engine/pull25 2、engine/push15 2、engine/push25 2、entry/push25 1、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 2、student/pull15 2、student/pull25 3、student/push15 2、student/push25 3。首败 {'timeout:reach_handle': 6, 'door_contact_outside_manipulation': 5, 'operation_station_drift': 5, 'timeout:settle': 2, 'timeout:approach_base': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2451471（预留 97020），L2 768487（预留 3156），L3 332405（预留 0），L4 881033（预留 29106），L5 362151（预留 5504），L6 12836（预留 0），student 360960（预留 16384），vision 100000（预留 0），rl 872（预留 4），warp 5265600（预留 3200）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 11.414571885155555 核，GPU 11%，显存 941 MiB，剩余盘 365.5 GiB。
- 新权重 ['ppo-pull-4-512', 'ppo-pull-4-1024', 'ppo-push-4-128', 'ppo-push-4-256', 'ppo-push-4-512', 'ppo-push-4-1024', 'ppo-pull-5-128']，影片 ['film-pilot-Servo-A-c0-r0-test-0004', 'film-pilot-Servo-A-c0-r0-test-0000', 'film-pilot-Servo-A-c0-r0-test-0009']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- ppo-pull-4-512，23:12:12 至 23:12:19。实付 12800，actor_sha=7ddca5bee5d6f6527c98dc80e845a99202479478cfcc36333416a6342c3160aa，wins=512，denominator=512，reloaded=True。
- ppo-pull-4-1024，23:12:20 至 23:12:21。实付 25600，actor_sha=801f8f8b7ef37d897e6a0a18ab67521db5fc1317c7e146d794aa197de75dc8cd，wins=1024，denominator=1024，reloaded=True。
- ppo-push-4-128，23:12:22 至 23:12:23。实付 3200，actor_sha=8d8361ecdf1d14b0a53d8a2819e90993e6691d8a4b0f82a1229409e41d42f8ea，wins=128，denominator=128，reloaded=True。
- ppo-push-4-256，23:12:24 至 23:12:32。实付 6400，actor_sha=16aa8ea24702d65625dc27274ce31c4c70030fdbafdd6f660a0708945b943d14，wins=256，denominator=256，reloaded=True。
- ppo-push-4-512，23:12:32 至 23:12:33。实付 12800，actor_sha=bdf647cda2b5108af3f9d4f8d1cd3a70b824f4a6c256eac1f70d957903f032d2，wins=512，denominator=512，reloaded=True。
- ppo-push-4-1024，23:12:34 至 23:12:36。实付 25600，actor_sha=875ba12447f2a22d215eff50a29883ca9f2c16eaa0d8861eb773095fc0bb1301，wins=1024，denominator=1024，reloaded=True。
- ppo-pull-5-128，23:12:48 至 23:12:56。实付 3200，actor_sha=3dd0f54447d5a6c5c903a0a31f0d46ef960ba37c1ebbf22d20dc84e308c6e0aa，wins=128，denominator=128，reloaded=True。

<!-- MM09 0006557-0006629 -->
### 23:13:40 · 回执 0006557-0006629

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 627a95d5d4a8f9d2beda101398dbda836f0766de。各线新结算 {'L1': 12, 'L3': 19, 'L2': 16, 'L6': 3, 'L4': 12, 'L5': 11}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006557-0006629/receipts.jsonl)。
- 物理回合与后缀共 51 次，分组 clean/pull15 3、clean/pull25 3、clean/push15 3、clean/push25 3、dagger/pull15 3、dagger/pull25 4、dagger/push15 4、dagger/push25 4、engine/pull15 3、engine/pull25 3、engine/push15 3、engine/push25 3、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 2、student/pull15 1。首败 {'operation_station_drift': 8, 'unexpected_contact:finger_non_grasp_handle': 1, 'door_contact_outside_manipulation': 8, 'timeout:reach_handle': 8, 'timeout:settle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2493239（预留 97020），L2 779601（预留 4208），L3 332405（预留 0），L4 891128（预留 19404），L5 370749（预留 8256），L6 12836（预留 0），student 360960（预留 16384），vision 100000（预留 0），rl 948（预留 4），warp 5480000（预留 25600）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.87558151340378 核，GPU 13%，显存 6639 MiB，剩余盘 365.4 GiB。
- 新权重 ['ppo-pull-5-256', 'ppo-pull-5-512', 'ppo-pull-5-1024', 'ppo-push-5-128', 'ppo-push-5-256', 'ppo-push-5-512', 'ppo-push-5-1024', 'ppo-pull-6-128', 'ppo-pull-6-256', 'ppo-pull-6-512', 'ppo-pull-6-1024', 'ppo-push-6-128', 'ppo-push-6-256', 'ppo-push-6-512', 'ppo-push-6-1024', 'ppo-pull-7-128', 'ppo-pull-7-256', 'ppo-pull-7-512', 'ppo-pull-7-1024']，影片 ['film-pilot-Servo-A-c0-r0-test-0006', 'film-pilot-Servo-A-c0-r0-test-0014', 'film-pilot-Servo-A-c0-r0-test-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- ppo-pull-5-256，23:12:57 至 23:12:58。实付 6400，actor_sha=7740e42e54f249f8f65ce42426b3135146bcfc6e489d3bc8c905f818b14788b8，wins=256，denominator=256，reloaded=True。
- ppo-pull-5-512，23:12:59 至 23:13:01。实付 12800，actor_sha=59e73f1d022c5fb52e63c5d9700fc8228fa044ed9cc686222c79183bd18624da，wins=512，denominator=512，reloaded=True。
- ppo-pull-5-1024，23:13:01 至 23:13:03。实付 25600，actor_sha=172334c81f69640d59786c9cac6d398307939f2bac1ac2bf40e4a1e056f9233c，wins=1024，denominator=1024，reloaded=True。
- ppo-push-5-128，23:13:04 至 23:13:05。实付 3200，actor_sha=0ea3ef6737deadf0ab66e4c165d4d8bfbd40a6622193913712f161b2e9f37e1d，wins=128，denominator=128，reloaded=True。
- ppo-push-5-256，23:13:06 至 23:13:07。实付 6400，actor_sha=9beacc9ef060078d365443ae3ac5b4d600388c4c77b731f1c46319b49b42e6b3，wins=256，denominator=256，reloaded=True。
- ppo-push-5-512，23:13:08 至 23:13:10。实付 12800，actor_sha=22e0a00f967ea7cc35f479e4445ce3f965e06acc189704494d746fb779574600，wins=512，denominator=512，reloaded=True。
- ppo-push-5-1024，23:13:10 至 23:13:12。实付 25600，actor_sha=940035f4a8bf1dad50172aafe8c3cf08d72bc82803dd25ac07b06c015f37115f，wins=1024，denominator=1024，reloaded=True。
- ppo-pull-6-128，23:13:12 至 23:13:14。实付 3200，actor_sha=bf0540ad3951ff36788924169d977ce451c8dd08a86e586a986a2952d324a416，wins=128，denominator=128，reloaded=True。
- ppo-pull-6-256，23:13:15 至 23:13:16。实付 6400，actor_sha=c5f05345eacfd5effb4a6d3376588b69c8b35170bb528d0819923de69a096ec6，wins=256，denominator=256，reloaded=True。
- ppo-pull-6-512，23:13:17 至 23:13:18。实付 12800，actor_sha=c05665fc981a6f54e1e8a858db6bc2c7a6c1d12ad63914eea4e104d5080b7b4c，wins=512，denominator=512，reloaded=True。
- ppo-pull-6-1024，23:13:19 至 23:13:21。实付 25600，actor_sha=df967717fa09b8b132aa50af4568fb7160c399514f120a96985cc9b32effdc0a，wins=1024，denominator=1024，reloaded=True。
- ppo-push-6-128，23:13:21 至 23:13:22。实付 3200，actor_sha=d5637bfe7f20343097890e0030ecc7f86d32a0ee51d65b8d627f545a4e6e9ecc，wins=128，denominator=128，reloaded=True。
- ppo-push-6-256，23:13:23 至 23:13:25。实付 6400，actor_sha=044aeff08f2a89646dbd35fe22b870f4c6a918bf46c42dadc77c4afb3bd1b6eb，wins=256，denominator=256，reloaded=True。
- ppo-push-6-512，23:13:26 至 23:13:27。实付 12800，actor_sha=39c97102c130d8a29f9a298db351a698cf4c65b8b4316c04a4627a7657f41850，wins=512，denominator=512，reloaded=True。
- ppo-push-6-1024，23:13:28 至 23:13:30。实付 25600，actor_sha=8ef73007a1dddf23d350dec20b91ae7d2e286f59e7f00d7cbd8c0da88196bae4，wins=1024，denominator=1024，reloaded=True。
- ppo-pull-7-128，23:13:30 至 23:13:31。实付 3200，actor_sha=89be9ad22cc26763fb780ae2e4f74dca71873af3470c1c70c2318b8ca26890e5，wins=0，denominator=128，reloaded=True。
- ppo-pull-7-256，23:13:32 至 23:13:34。实付 6400，actor_sha=719b433d1f0f784e92d11d4e57e673ec24145f9a7f4a145d3e71d4373fb67b58，wins=0，denominator=256，reloaded=True。
- ppo-pull-7-512，23:13:35 至 23:13:36。实付 12800，actor_sha=0560f9f004c6b420d50c0b73b63a2970ee60c5be8fb62344255323b3c0b19bf8，wins=0，denominator=512，reloaded=True。
- ppo-pull-7-1024，23:13:37 至 23:13:38。实付 25600，actor_sha=5977fb4a5c1bd450f0c8f90e35348e479556a8c5d6d8514bf46d1df5f2b1a5b6，wins=0，denominator=1024，reloaded=True。

<!-- MM09 0006630-0006694 -->
### 23:14:24 · 回执 0006630-0006694

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 f70f7e793162c75bd5baabfc00595057f4d7f9d0。各线新结算 {'L2': 25, 'L3': 4, 'L1': 20, 'L5': 9, 'L4': 7}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006630-0006694/receipts.jsonl)。
- 物理回合与后缀共 60 次，分组 clean/pull15 5、clean/pull25 5、clean/push15 5、clean/push25 5、engine/pull15 1、engine/pull25 2、engine/push15 2、engine/push25 2、measure/pull15 3、measure/pull25 2、measure/push15 2、measure/push25 2、student/pull15 7、student/pull25 8、student/push15 6、student/push25 3。首败 {'timeout:reach_handle': 14, 'unexpected_contact:robot_frame': 1, 'door_contact_outside_manipulation': 3, 'operation_station_drift': 8, 'timeout:settle': 1, 'unexpected_contact:finger_non_grasp_handle': 1, 'timeout:retreat_base': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2549135（预留 126126），L2 793580（预留 18660），L3 332405（预留 0），L4 900026（预留 9702），L5 380205（预留 8256），L6 12836（预留 0），student 377344（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.339312997477283 核，GPU 2%，显存 650 MiB，剩余盘 365.4 GiB。
- 新权重 ['ppo-push-7-128', 'ppo-push-7-256', 'ppo-push-7-512', 'ppo-push-7-1024', 'pilot-V0-A-c1-r1']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- ppo-push-7-128，23:13:39 至 23:13:40。实付 3200，actor_sha=c120496cbd56308329b61e85a73256682679e5b9b12296d359fddfe8c9e0a3bc，wins=0，denominator=128，reloaded=True。
- ppo-push-7-256，23:13:41 至 23:13:43。实付 6400，actor_sha=ce075e3abd3ab427047913aacc073222548be9ff6777525637079273ad65e2bd，wins=0，denominator=256，reloaded=True。
- ppo-push-7-512，23:13:43 至 23:13:45。实付 12800，actor_sha=68efb0bcfe3e1403c997dd2f7320500a8bdc3874978541db04786eb45916210e，wins=0，denominator=512，reloaded=True。
- ppo-push-7-1024，23:13:46 至 23:13:47。实付 25600，actor_sha=2129ac4eb84a38edb52c0b9996856fd490fa931942845f1d0a840cb2aa4f0d0c，wins=0，denominator=1024，reloaded=True。
- pilot-V0-A-c1-r1，23:12:26 至 23:13:57。实付 16384，actor_sha=f95078d674e7945fb30fb505e8dd9d7fb10ffc3ea61958e2847c5fe51d8500d4，cohort=76a012f6effe5ba00705bec1d43c38d6794c49bb5a65e10b1f861f13bdcc5b46，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2893380}，eligible=126284，reloaded=True。

<!-- MM09 0006695-0006752 -->
### 23:15:07 · 回执 0006695-0006752

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 85d72dc6212a91f1cca4f1cd4c1e616d975e34d7。各线新结算 {'L5': 10, 'L2': 24, 'L6': 10, 'L1': 14}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006695-0006752/receipts.jsonl)。
- 物理回合与后缀共 48 次，分组 clean/pull15 4、clean/pull25 3、clean/push15 3、clean/push25 4、measure/pull15 2、measure/pull25 3、measure/push15 2、measure/push25 3、student/pull15 5、student/pull25 4、student/push15 6、student/push25 9。首败 {'unexpected_contact:finger_non_grasp_handle': 1, 'operation_station_drift': 4, 'timeout:reach_handle': 13}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2588280（预留 116424），L2 809886（预留 5260），L3 332405（预留 0），L4 904344（预留 0），L5 390468（预留 8256），L6 12836（预留 0），student 377344（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 22.255446289949656 核，GPU 16%，显存 1077 MiB，剩余盘 365.3 GiB。
- 新权重 []，影片 ['film-estimated-0016', 'film-estimated-0028', 'film-estimated-0080', 'film-estimated-0001', 'film-estimated-0032', 'film-estimated-0078', 'film-estimated-0002', 'film-estimated-0110', 'film-estimated-0017', 'film-estimated-0018']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006753-0006825 -->
### 23:15:52 · 回执 0006753-0006825

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 c773dacedde0c12e77e0eeabb1fc89bd2f2137b3。各线新结算 {'L1': 23, 'L5': 11, 'L2': 22, 'L6': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006753-0006825/receipts.jsonl)。
- 物理回合与后缀共 56 次，分组 clean/pull15 5、clean/pull25 6、clean/push15 6、clean/push25 6、measure/pull15 3、measure/pull25 2、measure/push15 3、measure/push25 3、student/pull15 7、student/pull25 7、student/push15 4、student/push25 4。首败 {'timeout:reach_handle': 15, 'operation_station_drift': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2652441（预留 106722），L2 824826（预留 5260），L3 332405（预留 0），L4 904344（预留 0），L5 400841（预留 8256），L6 12836（预留 0），student 377344（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.796238767813495 核，GPU 9%，显存 864 MiB，剩余盘 365.2 GiB。
- 新权重 []，影片 ['film-estimated-0013', 'film-estimated-0004', 'film-estimated-0058', 'film-estimated-0010', 'film-estimated-0083', 'film-estimated-0075', 'film-estimated-0047', 'film-estimated-0063', 'film-estimated-0046', 'film-estimated-0070', 'film-estimated-0065', 'film-estimated-0127', 'film-estimated-0073', 'film-pilot-V0-A-c1-r1-test-0008', 'film-estimated-0107', 'film-pilot-V0-A-c1-r1-test-0000', 'film-pilot-V0-A-c1-r1-test-0012']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006826-0006881 -->
### 23:16:38 · 回执 0006826-0006881

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 0272d0f938e00bcbd5cfd04f7a44116f201deefb。各线新结算 {'L5': 9, 'L2': 14, 'L1': 20, 'L6': 13}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006826-0006881/receipts.jsonl)。
- 物理回合与后缀共 42 次，分组 clean/pull15 6、clean/pull25 5、clean/push15 5、clean/push25 4、entry/pull15 1、entry/pull25 1、entry/push15 1、entry/push25 1、measure/pull15 2、measure/pull25 3、measure/push15 2、measure/push25 2、student/pull25 1、student/push15 4、student/push25 4。首败 {'timeout:reach_handle': 5, 'operation_station_drift': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2702263（预留 116424），L2 835547（预留 8256），L3 332405（预留 0），L4 904344（预留 0），L5 409174（预留 8256），L6 12836（预留 0），student 377344（预留 32768），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 15.120168530085238 核，GPU 78%，显存 1880 MiB，剩余盘 365.0 GiB。
- 新权重 []，影片 ['film-pilot-V0-A-c1-r1-test-0015', 'film-pilot-V0-A-c1-r1-test-0006', 'film-pilot-V0-A-c1-r1-test-0014', 'film-pilot-V0-A-c1-r1-test-0011', 'film-pilot-Servo-A-c0-r0-arm-0004', 'film-pilot-Servo-A-c0-r0-arm-0005', 'film-pilot-Servo-A-c0-r0-arm-0002', 'film-pilot-Servo-A-c0-r0-hold-0014', 'film-pilot-Servo-A-c0-r0-hold-0000', 'film-pilot-Servo-A-c0-r0-hold-0006', 'film-pilot-Servo-A-c0-r0-base-0014', 'film-pilot-Servo-A-c0-r0-base-0000', 'film-pilot-Servo-A-c0-r0-base-0006']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-Servo-A-c0-r0-diagnose，23:16:09 至 23:16:09。实付 0，next=relabel and re-check train16 once。

<!-- MM09 0006882-0006933 -->
### 23:17:21 · 回执 0006882-0006933

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 0ddda3b1be669e50270698f2a6e49512c5cf8025。各线新结算 {'L2': 18, 'L1': 16, 'L6': 6, 'L5': 12}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006882-0006933/receipts.jsonl)。
- 物理回合与后缀共 46 次，分组 clean/pull15 3、clean/pull25 4、clean/push15 4、clean/push25 5、entry/pull15 5、entry/pull25 5、entry/push15 4、entry/push25 4、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3。首败 {}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2752380（预留 126126），L2 850481（预留 11008），L3 332405（预留 0），L4 904344（预留 0），L5 420278（预留 8256），L6 12836（预留 0），student 377344（预留 32768），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.490411032274178 核，GPU 65%，显存 2525 MiB，剩余盘 364.9 GiB。
- 新权重 []，影片 ['film-pilot-Servo-A-c0-r0-handoff-0008', 'film-pilot-Servo-A-c0-r0-handoff-0004', 'film-pilot-Servo-A-c0-r0-handoff-0014', 'film-pilot-Servo-A-c0-r0-handoff-0009', 'film-pilot-Servo-A-c0-r0-handoff-0006', 'film-pilot-Servo-A-c0-r0-handoff-0003']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0006934-0006984 -->
### 23:18:05 · 回执 0006934-0006984

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 8f80820c181b714855af1b91a1694f61dce4f0f2。各线新结算 {'L1': 17, 'L2': 25, 'L5': 9}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006934-0006984/receipts.jsonl)。
- 物理回合与后缀共 49 次，分组 clean/pull15 5、clean/pull25 4、clean/push15 4、clean/push25 4、entry/pull15 1、entry/pull25 1、entry/push15 2、entry/push25 2、measure/pull15 2、measure/pull25 2、measure/push15 3、measure/push25 2、student/pull15 5、student/pull25 4、student/push15 4、student/push25 4。首败 {'unexpected_contact:other_robot_handle': 8, 'operation_station_drift': 9}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2799945（预留 126126），L2 863711（预留 46512），L3 332405（预留 0），L4 904344（预留 0），L5 428683（预留 8256），L6 12836（预留 0），student 410112（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.359343279778 核，GPU 2%，显存 647 MiB，剩余盘 364.8 GiB。
- 新权重 ['pilot-V1-A-c1-r1', 'pilot-V0-Bcmd-c1-r1']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-A-c1-r1，23:16:03 至 23:17:38。实付 16384，actor_sha=2f1e3bdb59b6cde112e203b854422f8c91fe3aa8445caa57ded69c60ebd350fb，cohort=19e52470e8c281b1baa195de31eb7bd370e3759a44ff0b7eb4e2c4d7e3872b66，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2897230}，eligible=127512，reloaded=True。
- pilot-V0-Bcmd-c1-r1，23:16:02 至 23:17:42。实付 16384，actor_sha=2d5ceb24fab9337611e6754cd9641a6f6eea21effe8c3d006883c7c8ad2e5f24，cohort=48c768e0df55da5c177c141504f03258bd115e42edeaea6d57b0fe62ae9a4317，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3147930}，eligible=124353，reloaded=True。

<!-- MM09 0006985-0007055 -->
### 23:18:48 · 回执 0006985-0007055

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 b0db58128bb00bc52792d0386ca53e5d02080111。各线新结算 {'L2': 25, 'L5': 12, 'L6': 10, 'L1': 24}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0006985-0007055/receipts.jsonl)。
- 物理回合与后缀共 61 次，分组 clean/pull15 6、clean/pull25 6、clean/push15 6、clean/push25 6、entry/pull15 3、entry/pull25 3、entry/push15 2、entry/push25 2、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3、student/pull15 3、student/pull25 4、student/push15 4、student/push25 4。首败 {'operation_station_drift': 13, 'timeout:reach_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2863832（预留 126126），L2 877662（预留 11008），L3 332405（预留 0），L4 904344（预留 0），L5 440084（预留 8256），L6 12836（预留 0），student 410112（预留 32768），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.1965102282585 核，GPU 79%，显存 2302 MiB，剩余盘 364.7 GiB。
- 新权重 []，影片 ['film-pilot-V1-A-c1-r1-test-0009', 'film-pilot-V1-A-c1-r1-test-0008', 'film-pilot-V1-A-c1-r1-test-0001', 'film-pilot-V1-A-c1-r1-test-0014', 'film-pilot-V1-A-c1-r1-test-0010', 'film-pilot-V0-Bcmd-c1-r1-test-0010', 'film-pilot-V0-Bcmd-c1-r1-test-0015', 'film-pilot-V0-Bcmd-c1-r1-test-0006', 'film-pilot-V0-Bcmd-c1-r1-test-0004', 'film-pilot-V0-Bcmd-c1-r1-test-0005']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007056-0007101 -->
### 23:19:32 · 回执 0007056-0007101

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 26d28fbe06b65b91247cf8eda9546f427de8c3f9。各线新结算 {'L1': 17, 'L5': 12, 'L2': 17}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007056-0007101/receipts.jsonl)。
- 物理回合与后缀共 46 次，分组 clean/pull15 4、clean/pull25 4、clean/push15 5、clean/push25 4、entry/pull15 4、entry/pull25 4、entry/push15 5、entry/push25 4、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3。首败 {}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2914036（预留 126126），L2 895916（预留 11008），L3 332405（预留 0），L4 904344（预留 0），L5 451247（预留 8256），L6 12836（预留 0），student 410112（预留 32768），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.356774703702293 核，GPU 69%，显存 2303 MiB，剩余盘 364.6 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007102-0007150 -->
### 23:20:14 · 回执 0007102-0007150

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 0feef3e105008541d2efab1ed8d7df9e2cb90192。各线新结算 {'L1': 22, 'L2': 18, 'L5': 9}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007102-0007150/receipts.jsonl)。
- 物理回合与后缀共 47 次，分组 clean/pull15 5、clean/pull25 6、clean/push15 5、clean/push25 6、entry/pull15 2、entry/pull25 2、entry/push15 2、entry/push25 2、measure/pull15 2、measure/pull25 2、measure/push15 2、measure/push25 3、student/pull15 2、student/pull25 2、student/push15 2、student/push25 2。首败 {'unexpected_contact:robot_panel': 3, 'unexpected_contact:robot_self': 1, 'operation_station_drift': 1, 'arm_joint_limit:piper_joint4': 2, 'timeout:reach_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 2975591（预留 126126），L2 908943（预留 46512），L3 332405（预留 0），L4 904344（预留 0），L5 459792（预留 8256），L6 12836（预留 0），student 442880（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 20.973930582699218 核，GPU 1%，显存 434 MiB，剩余盘 364.5 GiB。
- 新权重 ['pilot-V1-Bcmd-c1-r1', 'pilot-Servo-Bcmd-c0-r1']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-V1-Bcmd-c1-r1，23:18:16 至 23:19:54。实付 16384，actor_sha=9e37ba40fa79b08936f03148a338a6b04ecdb6a00d675dfbe6912873620d94e3，cohort=344bd7bce4110d77bcf2a8f513294652ad72512d9e5676910d80ba63c184d39a，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3155520}，eligible=123432，reloaded=True。
- pilot-Servo-Bcmd-c0-r1，23:18:18 至 23:19:59。实付 16384，actor_sha=367649cc0502c574cd470ee85f06cf011e13738a3c21597cd17bd75f143b019c，cohort=21483fe6f6efc3e49db0aa7b1058911074f2c9ee9deb3e1fb42a0406beda9858，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 3305709}，eligible=115282，reloaded=True。

<!-- MM09 0007151-0007227 -->
### 23:20:57 · 回执 0007151-0007227

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 57c27cc31d53a31d75f76263e84d67035e80cfea。各线新结算 {'L2': 35, 'L5': 12, 'L1': 17, 'L6': 13}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007151-0007227/receipts.jsonl)。
- 物理回合与后缀共 64 次，分组 clean/pull15 5、clean/pull25 4、clean/push15 4、clean/push25 4、entry/pull15 3、entry/pull25 2、entry/push15 3、entry/push25 3、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3、student/pull15 6、student/pull25 6、student/push15 6、student/push25 6。首败 {'arm_joint_limit:piper_joint4': 1, 'arm_joint_limit:piper_joint5': 4, 'unexpected_contact:robot_self': 2, 'timeout:reach_handle': 1, 'arm_joint_limit:piper_joint6': 3, 'arm_joint_limit:piper_joint2': 5, 'unexpected_contact:robot_frame': 2, 'unexpected_contact:other_robot_handle': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3017431（预留 116424），L2 923458（预留 11008），L3 332405（预留 0），L4 904344（预留 0），L5 469053（预留 8256），L6 12836（预留 0），student 442880（预留 16384），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.940042403561602 核，GPU 22%，显存 1805 MiB，剩余盘 364.4 GiB。
- 新权重 []，影片 ['film-pilot-V1-Bcmd-c1-r1-test-0010', 'film-pilot-V1-Bcmd-c1-r1-test-0000', 'film-pilot-V1-Bcmd-c1-r1-test-0001', 'film-pilot-V1-Bcmd-c1-r1-test-0013', 'film-pilot-V1-Bcmd-c1-r1-test-0002', 'film-pilot-V1-Bcmd-c1-r1-test-0006', 'film-pilot-V1-Bcmd-c1-r1-test-0008', 'film-pilot-V1-Bcmd-c1-r1-test-0004', 'film-pilot-V1-Bcmd-c1-r1-test-0015', 'film-pilot-V1-Bcmd-c1-r1-test-0012', 'film-pilot-Servo-Bcmd-c0-r1-test-0000', 'film-pilot-V1-Bcmd-c1-r1-test-0014', 'film-pilot-Servo-Bcmd-c0-r1-test-0008']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007228-0007273 -->
### 23:21:40 · 回执 0007228-0007273

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 a8b6ecf56762fbe1c2bd651d758e65c3a5f825d9。各线新结算 {'L1': 25, 'L6': 8, 'L2': 2, 'L5': 11}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007228-0007273/receipts.jsonl)。
- 物理回合与后缀共 38 次，分组 clean/pull15 6、clean/pull25 7、clean/push15 6、clean/push25 6、entry/pull25 1、entry/push25 1、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 2。首败 {}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3092886（预留 164934），L2 928107（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 481021（预留 11008），L6 12836（预留 0），student 442880（预留 16384），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.194757798543836 核，GPU 12%，显存 1376 MiB，剩余盘 364.3 GiB。
- 新权重 []，影片 ['film-pilot-Servo-Bcmd-c0-r1-test-0012', 'film-pilot-Servo-Bcmd-c0-r1-test-0005', 'film-pilot-Servo-Bcmd-c0-r1-test-0013', 'film-pilot-Servo-Bcmd-c0-r1-test-0009', 'film-pilot-Servo-Bcmd-c0-r1-test-0002', 'film-pilot-Servo-Bcmd-c0-r1-test-0006', 'film-pilot-Servo-Bcmd-c0-r1-test-0003', 'film-pilot-Servo-Bcmd-c0-r1-test-0014']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007274-0007319 -->
### 23:22:23 · 回执 0007274-0007319

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 24d358adcffd8c0639df1728ef3438115252da3e。各线新结算 {'L5': 13, 'L1': 27, 'L2': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007274-0007319/receipts.jsonl)。
- 物理回合与后缀共 45 次，分组 clean/pull15 7、clean/pull25 6、clean/push15 8、clean/push25 6、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 4、student/pull15 1、student/pull25 1、student/push15 1、student/push25 2。首败 {'timeout:reach_handle': 2, 'unexpected_contact:finger_non_grasp_handle': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3162078（预留 126126），L2 930754（预留 46512），L3 332405（预留 0），L4 904344（预留 0），L5 493246（预留 8256），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.525286482792065 核，GPU 1%，显存 438 MiB，剩余盘 364.2 GiB。
- 新权重 ['pilot-Servo-A-c0-r1']，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。
- pilot-Servo-A-c0-r1，23:20:28 至 23:22:04。实付 16384，actor_sha=47c305a40f6f2f99d03b59c78ae98eff6528053fce3a77940e6af13a5f97e166，cohort=c8321f54f677256ae9692cdcc4a903837afc631a631152d7bfd9081a8cac02a4，updates=16384，sampled={'clean': 2188563, 'DART': 1823049, 'DAgger': 182692, 'specialist': 0, 'change': 2870523}，eligible=120801，reloaded=True。

<!-- MM09 0007320-0007369 -->
### 23:23:05 · 回执 0007320-0007369

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 66f428565cab013bb64af240c3a1a547e805e6bb。各线新结算 {'L5': 13, 'L1': 20, 'L2': 11, 'L6': 6}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007320-0007369/receipts.jsonl)。
- 物理回合与后缀共 44 次，分组 clean/pull15 5、clean/pull25 5、clean/push15 4、clean/push25 6、measure/pull15 4、measure/pull25 3、measure/push15 3、measure/push25 3、student/pull15 3、student/pull25 3、student/push15 3、student/push25 2。首败 {'timeout:reach_handle': 9, 'unexpected_contact:finger_non_grasp_handle': 2}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3223740（预留 174636），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 505583（预留 11008），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.504230341602796 核，GPU 4%，显存 653 MiB，剩余盘 364.1 GiB。
- 新权重 []，影片 ['film-pilot-Servo-A-c0-r1-test-0011', 'film-pilot-Servo-A-c0-r1-test-0009', 'film-pilot-Servo-A-c0-r1-test-0005', 'film-pilot-Servo-A-c0-r1-test-0006', 'film-pilot-Servo-A-c0-r1-test-0007', 'film-pilot-Servo-A-c0-r1-test-0008']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007370-0007411 -->
### 23:23:49 · 回执 0007370-0007411

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 5d1dfdc0e5878882350d2231270adb370833ad9e。各线新结算 {'L1': 30, 'L5': 12}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007370-0007411/receipts.jsonl)。
- 物理回合与后缀共 42 次，分组 clean/pull15 8、clean/pull25 7、clean/push15 8、clean/push25 7、measure/pull15 3、measure/pull25 3、measure/push15 3、measure/push25 3。首败 {}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3301679（预留 174636），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 516866（预留 11008），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 17.679330155962457 核，GPU 0%，显存 9 MiB，剩余盘 364.0 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007412-0007451 -->
### 23:24:31 · 回执 0007412-0007451

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 f51d4717284c9306cb6eac285631d3df2163201e。各线新结算 {'L1': 28, 'L5': 12}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007412-0007451/receipts.jsonl)。
- 物理回合与后缀共 40 次，分组 clean/pull15 5、clean/pull25 7、clean/push15 5、clean/push25 6、dagger/pull15 2、dagger/pull25 1、dagger/push15 1、dagger/push25 1、measure/pull15 2、measure/pull25 3、measure/push15 3、measure/push25 3、vision/pull15 1。首败 {'timeout:approach_base': 6}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3379441（预留 164934），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 528735（预留 7808），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.624960735024217 核，GPU 3%，显存 867 MiB，剩余盘 363.9 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007452-0007564 -->
### 23:26:04 · 回执 0007452-0007564

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 fc7dcb63cf730c7882073e00c87c6f8becbedf0a。各线新结算 {'L1': 90, 'L5': 23}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007452-0007564/receipts.jsonl)。
- 物理回合与后缀共 113 次，分组 clean/pull15 1、clean/pull25 1、clean/push15 2、clean/push25 2、dagger/pull15 22、dagger/pull25 21、dagger/push15 21、dagger/push25 20、vision/pull15 5、vision/pull25 6、vision/push15 6、vision/push25 6。首败 {'timeout:approach_base': 104, 'unexpected_contact:robot_frame': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3530473（预留 174636），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 561114（预留 7808），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 6.905747078567466 核，GPU 0%，显存 3 MiB，剩余盘 363.7 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007565-0007663 -->
### 23:27:12 · 回执 0007565-0007663

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 986f0c8f1216b802f9e2502cedb4f57d4136e8e0。各线新结算 {'L5': 14, 'L1': 85}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007565-0007663/receipts.jsonl)。
- 物理回合与后缀共 99 次，分组 dagger/pull15 19、dagger/pull25 21、dagger/push15 21、dagger/push25 24、vision/pull15 4、vision/pull25 4、vision/push15 3、vision/push25 3。首败 {'unexpected_contact:robot_frame': 12, 'timeout:approach_base': 48, 'arm_joint_limit:piper_joint2': 28, 'arm_joint_limit:piper_joint3': 7, 'timeout:settle': 3, 'operation_station_drift': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3629770（预留 174636），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 582139（预留 7808），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 11.224700334694585 核，GPU 1%，显存 430 MiB，剩余盘 363.6 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007664-0007763 -->
### 23:28:20 · 回执 0007664-0007763

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 e22a5a459496b8eb5723c770f793a4dfafa1918d。各线新结算 {'L1': 87, 'L5': 13}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007664-0007763/receipts.jsonl)。
- 物理回合与后缀共 100 次，分组 dagger/pull15 22、dagger/pull25 21、dagger/push15 23、dagger/push25 21、vision/pull15 3、vision/pull25 3、vision/push15 4、vision/push25 3。首败 {'arm_joint_limit:piper_joint2': 15, 'unexpected_contact:robot_frame': 12, 'timeout:approach_base': 62, 'operation_station_drift': 1, 'arm_joint_limit:piper_joint3': 4, 'arm_joint_limit:piper_joint6': 1, 'timeout:settle': 4, 'unexpected_contact:finger_non_grasp_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3729571（预留 174636），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 601339（预留 7808），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 21.581176450241514 核，GPU 3%，显存 858 MiB，剩余盘 363.5 GiB。
- 新权重 []，影片 []。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007764-0007867 -->
### 23:29:52 · 回执 0007764-0007867

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 6f8a265df00a6aeaccd010cea677b107f9e17c52。各线新结算 {'L1': 59, 'L5': 40, 'L6': 5}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007764-0007867/receipts.jsonl)。
- 物理回合与后缀共 99 次，分组 dagger/pull15 15、dagger/pull25 16、dagger/push15 14、dagger/push25 14、vision/pull15 10、vision/pull25 9、vision/push15 10、vision/push25 11。首败 {'timeout:approach_base': 56, 'operation_station_drift': 2, 'timeout:settle': 8, 'arm_joint_limit:piper_joint2': 4, 'door_contact_outside_manipulation': 15, 'unexpected_contact:finger_non_grasp_handle': 2, 'timeout:reach_handle': 1, 'unexpected_contact:robot_frame': 7, 'unexpected_contact:gripper_base_handle': 3}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3835843（预留 0），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 650763（预留 42944），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 14.915755690793668 核，GPU 5%，显存 3255 MiB，剩余盘 363.3 GiB。
- 新权重 []，影片 ['film-reacquire-0039', 'film-reacquire-0056', 'film-reacquire-0000', 'film-reacquire-0002', 'film-reacquire-0035']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 dispatch，未解决 []。

<!-- MM09 0007868-0007946 -->
### 23:32:41 · 回执 0007868-0007946

- autodl-container-pe4r4w4xj0-8b3376f6，dog-arm-mm09-20261210。运行入口 bash scripts/mm09/session.sh start-or-resume。代码 e86f0b761055，登记 c4e75e6cc40f，前序提交 9c5a8dd735fb36549f379ee6905041a3baac5ab4。各线新结算 {'L5': 49, 'L6': 30}。[逐案、输入和产物 SHA](../results/multimodal/mm09_20261210/batches/0007868-0007946/receipts.jsonl)。
- 物理回合与后缀共 49 次，分组 vision/pull15 12、vision/pull25 13、vision/push15 12、vision/push25 12。首败 {'timeout:approach_base': 13, 'door_contact_outside_manipulation': 25, 'unexpected_contact:gripper_base_handle': 6, 'unexpected_contact:robot_frame': 2, 'unexpected_contact:robot_panel': 1, 'unexpected_contact:finger_non_grasp_handle': 1}。各任务按 draw 分母独立统计，接管及继承事件单列。真实命令 0。
- 累计实付 L1 3835843（预留 0），L2 939403（预留 0），L3 332405（预留 0），L4 904344（预留 0），L5 712615（预留 0），L6 12836（预留 0），student 459264（预留 0），vision 100000（预留 0），rl 968（预留 0），warp 5553600（预留 0）。原生按决策、Warp 按环境决策、学生/感知/RL 按优化器更新计。容器抽样 0.5894763695886265 核，GPU 0%，显存 7 MiB，剩余盘 363.1 GiB。
- 新权重 []，影片 ['film-fusion-filter-0005', 'film-fusion-filter-0021', 'film-fusion-filter-0006', 'film-fusion-filter-0001', 'film-fusion-filter-0011', 'film-fusion-filter-0017', 'film-fusion-filter-0013', 'film-fusion-lidar-0016', 'film-fusion-lidar-0000', 'film-fusion-lidar-0025', 'film-fusion-lidar-0030', 'film-fusion-lidar-0001', 'film-fusion-lidar-0015', 'film-fusion-lidar-0011', 'film-fusion-lidar-0006', 'film-fusion-lidar-0013', 'film-fusion-lidar-0009', 'film-fusion-lidar-0004', 'film-fusion-lidar-0010', 'film-fusion-lidar-0018', 'film-fusion-lidar-0022', 'film-fusion-front-0001', 'film-fusion-front-0005', 'film-fusion-front-0000', 'film-fusion-front-0007', 'film-fusion-front-0027', 'film-fusion-front-0022', 'film-fusion-front-0023', 'film-fusion-front-0031', 'film-fusion-front-0006']。大文件留 D54 的 jobs/对应节点目录。失败与重试 []。队列 science_closed_publish_pending，未解决 []。
