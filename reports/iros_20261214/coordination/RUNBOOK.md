# D54 COORD 运行说明与数据字典

本次运行根为 `/root/autodl-tmp/iros-coord-20261214-2026`。这是一轮仅仿真开发，工作站只负责编辑、传输与 Git。自动执行不依赖在线对话，未给整批任务设置超时。不要再次签发已有运行。

## 进度和回执

| D54 tmux 会话 | 负责内容 | 主要回执 |
|---|---|---|
| `dog-arm-iros-coord-1214` | 主仿真，最多六个原生工作进程 | `status.json`、`logs/pipeline.log`、`delivery/complete.json` |
| `dog-arm-iros-coord-1214-audit` | 检查压缩轨迹，区分触发与未触发，计算配对差异 | `logs/summary54.log`、`delivery/exposure_*.json` |
| `dog-arm-iros-coord-1214-git` | 独立上传、失败重试、远端回读，使用 AutoDL 官方加速 | `logs/publish54.log`、`publish-state.json`、`publish-pending.json` |

完成信号分别判断。主任务的 `delivery/complete.json` 表示 684 条全部结算，不意味着全部通过。发布状态需检查 `finished`、远端头与回执计数。累计目标为 736 条，其中另有 4 条复演、24 条采集、24 条开发预检。训练的 6 个模型和单元测试单列。若主任务发生程序异常，会记录 `delivery/failure.json`。仿真判为失败的单个回合正常入账，后续继续。

可从本项目根只读查看：

```bash
cd /root/autodl-tmp/iros-coord-20261214-2026
tmux list-sessions
cat status.json
tail -n 12 logs/pipeline.log
tail -n 5 logs/summary54.log
tail -n 8 logs/publish54.log
```

`complete` 在 status 中只表示**当前阶段**已完成。跨阶段应把已完成的阶段表加上当前阶段去重后的回执。暂未开始的阶段没有得分。资源检查读取容器 CPU 用量与配额、匿名内存、CPU/内存/IO 压力及可用盘。CPU 空闲调度类配合最低磁盘优先级、单线程 BLAS 和空 CUDA 列表。资源紧张或运行根下存在 `HOLD` 文件时暂停新派发，已发回合自然完成。原有其他工作优先。

## 恢复时如何避免重发

1. 先核对运行根、tmux 会话、活跃进程及其实际工作目录、`writer.lock` 与各项回执。检查同名任务是否另有未退出的进程。文件存在不代表锁仍持有。不要对正在执行的工作再次发令。
2. 只在原调度器与子工作进程均已退出且确有未结算项目时，核实 `delivery/matrix.json` 里的文件摘要与 `weights`。输入不一致要单开研究版本，不得直接覆盖原计划。保留事故记录。若有 `failure.json`，先查实原因与原始回执，同步恢复报告消费者，不要让旧故障标记被误当作本轮新故障。
3. 在同一 D54 根中，主程序的原入口为 `/root/autodl-tmp/.mm04-py312/bin/python -B src/boot.py pipeline`。它取得独占写锁，检查旧结果的版本、场景和 NPZ 存在性，跳过有效回执。程序死亡前仅写了临时文件时，该样本不计为已结算，保留遗留文件供检查。单个回合从头重跑，不能从摘要中间续算。审核与发布在独立 tmux 中以同一 boot 入口分别传入 `summary54` 和 `publish54`，只在对应会话确已退出且有未完成任务时恢复。Git 进程须在子 shell 先加载 `/etc/network_turbo`。
4. 主分支存源码、模型权重、阶段复核与研究日报。执行分支 [codex/iros-coord-20261214](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-coord-20261214) 从 [a8a4e197](https://github.com/kaiwen123-yang/dog-and-arm/commit/a8a4e197176df95488ab37b2cf68f4db41e2b2af) 派生，维护自己的逐案日报，避免改写主线。已有执行分支与 pending 文件不能重建、重置或强推。若网络断开，发布器保留待发提交后重试。若远端已被别的提交推进则拒绝覆盖。
5. D54 局部 Git 库只有目录与本轮所需对象。首次建库曾因按需下载旧主线和缺少旧 .gitignore 失败。已给执行分支建立与待发提交相同的父节点，并按增量推送。读取索引仍可能打印旧 config/b0 对象未在本地的提示。核验看 `verified` 提交、GitHub API 与文件对象号。不能只凭日志最后一行判断。详见[完整性记录](run/verification.json)。

## 数据及重建依据

[运行脚本](engine.py)调用上一轮 [pilot.py](../load_response/pilot.py)、[feedback.py](../load_response/feedback.py)、[scenarios.py](../load_response/scenarios.py)。D54 将这三份文件和 [trials.json](../load_response/trials.json) 放在 parent 目录。P6 源校验见 [p6-sources.txt](../load_response/p6-sources.txt)。shadow 目录是只包含必要脚本与配置的小型副本，使用原有 converted 网格。具体文件来源和原环境见[上一轮执行说明](../load_response/reproduce.md)。首次执行顺序为输入复演及采集、训练、初版预检、修订复核、矩阵。各阶段都只在 D54 运行。生产模块由矩阵的文件哈希锁定。复核辅助代码和图表另存 main。

单案键为组、任务、根号、随机化条件、外载、控制器。在[执行分支](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-coord-20261214/reports/iros_20261214/coordination)的 `receipts` 找新增矩阵回执，在 `traces` 以同名 NPZ 查时序。前置轨迹用 `run/legacy.json`、`fitdata.json`、`preflight.json`、`sensorcheck.json`、`recheck.json` 和 `recheck2.json` 查逐案回执。`code` 指继承的旧 P6 驱动摘要，`build` 为本次整套来源。`trace_sha` 为原始 x、door 数组字节顺序拼接后的 SHA-256。用 `numpy.load(..., allow_pickle=False)` 读取。

| NPZ 数组区间，左闭右开 | 含义 |
|---|---|
| x[:,0] | 20 ms 决策对应的物理步号。x 仅含 open、hold |
| x[:,1:49] | 8 × 6 的腿、机身、臂、两种估力与手端夹口数据。按实际输入龄期读入 |
| x[:,49:52] | 估力输出，G 版为候选控制器的滤波值。回退可能实际使用旧臂分支 |
| x[:,52:55]、x[:,55:58] | 手端附加位移和机身升降、俯仰、横滚请求。不是实际关节输出 |
| x[:,58:65] | 平滑门弧速度、切向力、风险、附加推进、前推/回收/横向行程 |
| x[:,65:72] | 参考功余额、实测机身投影、在途估计、请求/已选切向修正、预测代价极差或 G 触发权重、预测变化 |
| x[:,72:75] | 上一完整采样周期接触力真值，监督与评分专用 |
| door[:,0:5] | 开启后物理步号、弧度、弧度每秒、门净力 N、夹偏 mm，保留开启和保持及外载分歧附近的 2 ms 记录 |

`marks` 和 `branch` 分别用于历史一致性与外载分歧点比较。使用相同初态和随机流做完整重放，并核对分叉点积分状态和控制历史的摘要。现有 NPZ 为观测轨迹，不能独立还原任意时刻的全部物理状态与控制器内存。`force_mae_vector_N` 为向量误差范数均值，与训练页中的 RMSE 分开。`feedback_p95_ms` 只覆盖额外控制器调用，不是传感到执行的整链时延。
