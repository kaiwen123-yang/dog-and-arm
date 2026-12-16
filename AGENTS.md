**[12 月 16 日晚 · 动态外载、腿臂分配与主动关门](reports/iros_20261216B/README.md) · [当前研究决定](CURRENT_RESEARCH.md)**

[自动更新的配对结果](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic/extra/overview.md) · [关门回放](reports/iros_20261216B/close/pull60_cycle.mp4) · [受载响应](reports/iros_20261216B/reversal/smoothing.md) · [松手对照](reports/iros_20261216B/release_results.md) · [前一轮 1,069 条](reports/iros_20261216/README.md) · [日报](logs/daily/2026-12-16.md)

D54 1,394 次新物理执行已全部核验。先查独立运行根和 [自动核验流程](reports/iros_20261216B/running.md)，已做和在途工作不重发。训练暂停，无实机动作。下方为历史入口。

<!-- Dec15End -->

# dog-and-arm 项目指令

**COORD-02 · D54 已进入开发仿真**　[七模块与实测曲线](reports/iros_20261214/coordination/README.md) · [后台队列和数据字典](reports/iros_20261214/coordination/RUNBOOK.md) · [追加中的执行记录](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-coord-20261214/reports/iros_20261214/coordination/run) · [执行日报](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-coord-20261214/logs/daily/2026-12-14.md)

2026-12-14 已获授权并启动 D54 独立工作根 /root/autodl-tmp/iros-coord-20261214-2026。先查 tmux dog-arm-iros-coord-1214、同根回执与实际 PID，避免重复发令。配对、消融、域随机化和回归按矩阵自动结算。保留已有任务与原始失败。主线保存源码与复核，执行分支持续追加实际记录。下方早期只做设计的状态按历史阅读。

项目中每完成一个小任务就立即提交并推送到本仓库，回读核实。不按价值筛选。理论推导、文献核查、阶段性结果、失败、纠错与复核也逐项记录。北京时间日报与对应工作一起推送，写明输入、变化、公式或方法依据、过程、错误与修复、验证结果、限制和后续。研究任务只做理论时不由发布流程启动仿真或训练。

## 2026-12-14 · IROS 80% 与长期 SMV 20%

[研究方向与工作分配](reports/iros_20261214/load_response/README.md) · [七项算法和联合控制](reports/iros_20261214/load_response/algorithms.md) · [域随机化](reports/iros_20261214/load_response/protocol.md) · [当日日志](logs/daily/2026-12-14.md)

用户已确定研究优先级。研究仿真、训练和测试放在 D54，优先保留 D54 已有任务，不在用户电脑启动实验。使用 AutoDL 官方学术加速访问 GitHub。采用可恢复的 tmux 自动队列，不设整批墙钟截止。先核对真实运行根和已有回执。每轮应包含域随机化对照。P6-DR01 是工程诊断，不能合并到 D006、正式 D007 或 MM11 的成功率。下方旧研究提案按各自时点阅读。

## 2026-12-14 · IROS 开门复核与 D007 设计

[研究结论](reports/iros_20261214/README.md) · [逐案失效与视频](reports/iros_20261214/diagnosis.md) · [下一轮设计](reports/iros_20261214/D007.md) · [资产恢复](reports/iros_20261214/evidence.md) · [日报](logs/daily/2026-12-14.md)

D004–D006 已结束，按各自回执为 252、410、296 项。D007 尚为设计，未绑定真实任务或派发。先查现有任务和在用资源，不干扰 D54 上的既有任务。IROS 仿真开发与 MM11 单独计分。旧迁移以 542 组完整回执和两个预发布索引为准，勿重复归档。

## D006 · 估力、机身姿态和高阻长行程开门

以[第七版研究决策](reports/iros_d006_review/研究决策.md)、[执行复核](reports/iros_d006_review/README.md)、[工作日志](logs/daily/2026-12-12.md)和 D54 的实时记录为准。运行根 /root/autodl-tmp/iros-d006-20261212。执行端维护独立结果分支，规划端只读审核并维护 main 日志。检查已有任务、来源和冻结身份，禁止重复发令。仅仿真，保留旧记录。

## D005 · 受力反馈与联合执行

以[研究报告](reports/iros_d005_review/README.md)、[日报](logs/daily/2026-12-12.md)和 D54 工作根 /root/autodl-tmp/iros-d005-20261212 的实时回执为准。仿真执行端维护独立结果分支，规划端只读审核并维护 main 日志。检查已有任务、来源和冻结身份，禁止重复发令。未授权真实硬件或盲测。

## 2026-12-12 晚 · IROS-D004 本批已结算

[研究决策](reports/iros_d004_review/研究决策.md)与[最新工作记录](logs/daily/2026-12-12.md)更新了旧 D003 暂停状态。执行端维护 D54 已有运行根与独立结果分支。先只读核对真实回执和活动进程，避免重复开跑。规划端不并行派发同一科学任务。旧 MM11 联合验收仍单列。仅仿真。

## dog-and-arm 逐日工程记录

按北京时间在实际工作时维护 [日报](logs/DAILY_PROGRESS.md)。首次写当日记录时新建 logs/daily/YYYY-MM-DD.md，在总表和根日志补链接。每次重要改动、报错、修复、复测、实验结算、交接或暂停后补记并随工作推送至本仓库。跨日按新发生的事件记，累计快照不重复计量。没有定时任务。保留原始口径和历史失败，纠错追加原值、修订值及原因。

日报应包含目标、输入版本和数据、改动路径和函数、命令、参数、错误和证据、排查步骤、修复前后同条件结果、失败分母、未解决项、资源、发布回执和下一步。禁止记录凭据。工作分支和历史快照使用可定位的提交链接。日志更新不触发训练、硬件或清理。IROS 开发与 MM11 验收分列。

## 2026-12-11 · MM11 修订版，优先于后面的旧记录

**面向接触丰富移动操作的多模态状态感知与世界模型引导腿臂联合控制**

固定执行提交 [e517d0116c](https://github.com/kaiwen123-yang/dog-and-arm/tree/e517d0116ca7bbf00f53403e071e64f7b50564b7)。 计划分支 mm11-joint-20261211，运行分支 mm11-run。先看 [当前入口](CURRENT_MM11.md)、[启动词](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/prompts/MM11_START.txt)、[任务图](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/config/mm11_dag.yaml) 与 [计分板](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/results/mm11/SCOREBOARD.md)。从计划提交建立独立工作树。检查已有运行、账本和恢复项再启动，禁止覆盖现场或重复运行。停用旧 J0–J4 和 15 包首发。S1 确认接触片段的模型梯度及整程监督能力，J1/J2/J3 确认即进 S2，完整 S1 另验收。机身增强 O+ 和原腕部 O-full 分列。仅仿真，无实机动作。当前没有新的 D54 训练、回收或学生达标证明。

## 2026-12-11 · 当前MM10扩展入口已发布

下一轮采用 [MM10完整执行计划](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/docs/MM10_REPLAN_20261211.md) 与 [现场启动词](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/prompts/MM10_REPLAN_START.txt)，提交 99d7444b33567108ce54552d18cc5a2fe892a7e6，分支 mm10-stable-baseline-20261211。请在该分支的独立工作树继续。main继续保留最新旧资产迁移回执；这次仅更新入口，没有合并实验代码或覆盖迁移数据。

最新复核为特权混合126/128、几何交接125/128、估计工程链2/128，学生448条停稳后原样后缀无新增到达。新增六线计划和恢复、自动后继、发布、精确清理仍待现场实现验收，当前规划会话没有D54连接，新训练和服务器清理均为零。用户已授权现场仿真、补传和核验后无用文件删除，无后台墙钟截止，不重复归档。

[评估和原始波形](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/reports/mm10_replan_20261211/README.md) · [论文方法](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/docs/MM10_REPLAN_RESEARCH.md) · [运行和清理](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/docs/MM10_REPLAN_OPERATIONS.md) · [每日记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/99d7444b33567108ce54552d18cc5a2fe892a7e6/logs/DAILY_PROGRESS.md) · [main入口说明](CURRENT_MM10.md)。以下较早入口按历史时点阅读。


## 2026-12-10 · MM08 已按平台规则结束，历史权重继续迁移

20:24:17，A、B-local、T-IK 各三个种子在 u131072 均触发平台期。末档 1,152 案到达和新增抓持均为 0，未进入 u262144。G2 已通过，G3、G4、G5 未通过。确认与终测未开启。5,000 条感知训练轨迹全部通过核验。保留原始工具、模型、恢复和轨迹。只继续已授权的资产回读和发布，不重启已结束的实验，不执行实机运动，不在 H 盘或本机回档。

[正式收束记录](reports/MM08_CLOSEOUT_20261210.md) · [逐分支复算](results/multimodal/mm08_20261210/advance/closeout.json) · [最新迁移回执](results/multimodal/mm08_20261210/storage/release-receipts.json)。下方按历史节点阅读。

## 2026-12-10 · MM08 已过 G2，正式学生仍待抓持突破

[进度与故障复查](reports/MM08_PROGRESS_20261210.md) · [晋级与训练回执](results/multimodal/mm08_20261210/advance/latest.json) · [当前存储迁移](results/multimodal/mm08_20261210/storage/release-receipts.json)。两组 G2 分别 256/256 与 96/96。三表示、三种子 u4096 每包 0/32 新增抓持，u16384 已重载并进入条件复评。原生队列、独立筛选和感知训练的最新进展分别看 D54 的 queue/live.json、advance/eval-status.json、L5/E0-wide-v1/worker.json。下方状态是历史节点。

MM07 清理前索引保留。中间模型的最新实物位置按 release-groups.json 和 release-receipts.json 确认，不能由历史资产清单推断本地仍在。H 盘不新增归档。保护冻结、训练、恢复及在用文件，真实硬件运动为零。

## 2026-12-10 · MM08 已在 D54 启动

当前运行目录 `/root/autodl-tmp/mm08-20261210`，tmux `dog-arm-mm08-20261210`，代码在 `scripts/mm08/`。先核对 `queue/live.json`、`ledger/budget.json`、进程启动标识和逐案结果。旧 MM07 及下方计划均为历史节点。原生 MuJoCo 3.3.0 和原裁判未改，真实运动 0。只使用已开放的训练、开发、诊断和教师资格场景。禁止本机或 H 盘回档。

[A/C 冻结与本轮执行](docs/MM08_EXECUTION_20261210.md) · [逐日记录](logs/DAILY_PROGRESS.md) · [现场 H 盘回执](results/multimodal/mm08_20261210/storage/h-receipt.json)

首批四个诊断起点，冻结 A1702/u524288 导航交接 3 mm 前视 P6-v2 为 4/4 完成。教师操作使用特权状态，不能计作纯学生或正式终测。四任务 44 格已回读 1,440 个训练快照。A、B-local、T-IK 在相同 22,313 行旧教师标签上各完成 16,384 次拟合，条件评测另计。

## 2026-12-10 · MM07 已结案，下一阶段 MM08 已登记，尚未在 D54 启动

本节与 [MM08 计划](docs/MM08_EXECUTION_20261210.md) 为当前入口，以下旧阶段状态均按历史时点阅读。以 [77a5b9d3](https://github.com/kaiwen123-yang/dog-and-arm/tree/77a5b9d3ff68c0b93a5355285a4df1eeca489d07) 复核 9,200 条案例。S1 采用驶近加停稳，特权 A 和 C 三包各 300/300 停稳，共用 100 个终测起点，A 仅 6 次到把手，抓住和完整均为 0。保留 A1702/u65536 与六个 A/C 导航终测包。未证明机载、自主步态或完整操作稳定。

用户批准另建 P6-v2 接近逻辑、Oracle 改把手坐标系几何、Warp/mjlab 仅开发、B-local 真有界增量。先做同状态干预，接近、抓持、受力和退回并行。原生 3.3.0 与原 12 事件正式裁判不改。25 CPU / 96 GiB GPU 按实测动态并行，先查共享主存准入。无后台完成时间和定时强杀，不中断在跑任务，实机运动 0。只清理本项目经验证无用的文件，未执行现场盘点不得报已释放。禁止 H 盘回档或其他电脑重复归档。

[结案复核](reports/MM07_FINAL_REVIEW_20261210.md) · [论文](docs/MM08_RESEARCH_20261210.md) · [机器登记](results/planning/mm08_20261210/registration.json) · [现场存储处置](docs/MM08_STORAGE_20261210.md) · [逐日详记](logs/DAILY_PROGRESS.md) · [完整启动词](prompts/MM08_START.txt)


<!-- mm07-live-start -->
## MM07 精确控制实验已结案

北京时间 2026-12-10T16:14:11+08:00。固定登记提交 346df36db0dd，实际原生控制周期 20 ms，MuJoCo 3.3.0 每 2 ms 执行原 12 事件裁判。硬件运动命令为 0。

| 策略和面板 | 案例 | 驶近 | 停稳 | 从头完整 |
|---|---:|---:|---:|---:|
| panels/A/1701/u131072/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1701/u131072/fast | 32 | 32 | 32 | 0 |
| panels/A/1701/u16384/dev128 | 128 | 126 | 124 | 0 |
| panels/A/1701/u16384/fast | 32 | 32 | 31 | 0 |
| panels/A/1701/u262144/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1701/u262144/fast | 32 | 32 | 32 | 0 |
| panels/A/1701/u4096/dev128 | 128 | 76 | 67 | 0 |
| panels/A/1701/u4096/fast | 32 | 15 | 15 | 0 |
| panels/A/1701/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1701/u524288/fast | 32 | 32 | 32 | 0 |
| panels/A/1701/u524288/final | 100 | 100 | 100 | 0 |
| panels/A/1701/u65536/dev128 | 128 | 103 | 103 | 0 |
| panels/A/1701/u65536/fast | 32 | 25 | 25 | 0 |
| panels/A/1702/u131072/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1702/u131072/fast | 32 | 32 | 32 | 0 |
| panels/A/1702/u16384/dev128 | 128 | 124 | 124 | 0 |
| panels/A/1702/u16384/fast | 32 | 32 | 32 | 0 |
| panels/A/1702/u262144/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1702/u262144/fast | 32 | 32 | 32 | 0 |
| panels/A/1702/u4096/dev128 | 128 | 83 | 81 | 0 |
| panels/A/1702/u4096/fast | 32 | 24 | 24 | 0 |
| panels/A/1702/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1702/u524288/fast | 32 | 32 | 32 | 0 |
| panels/A/1702/u524288/final | 100 | 100 | 100 | 0 |
| panels/A/1702/u65536/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1702/u65536/fast | 32 | 32 | 32 | 0 |
| panels/A/1703/u131072/dev128 | 128 | 127 | 127 | 0 |
| panels/A/1703/u131072/fast | 32 | 31 | 31 | 0 |
| panels/A/1703/u16384/dev128 | 128 | 78 | 78 | 0 |
| panels/A/1703/u16384/fast | 32 | 21 | 21 | 0 |
| panels/A/1703/u262144/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1703/u262144/fast | 32 | 32 | 32 | 0 |
| panels/A/1703/u4096/dev128 | 128 | 97 | 94 | 0 |
| panels/A/1703/u4096/fast | 32 | 24 | 23 | 0 |
| panels/A/1703/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1703/u524288/fast | 32 | 32 | 32 | 0 |
| panels/A/1703/u524288/final | 100 | 100 | 100 | 0 |
| panels/A/1703/u65536/dev128 | 128 | 128 | 128 | 0 |
| panels/A/1703/u65536/fast | 32 | 32 | 32 | 0 |
| panels/B/1701/u131072/fast | 32 | 0 | 0 | 0 |
| panels/B/1701/u16384/fast | 32 | 0 | 0 | 0 |
| panels/B/1701/u262144/fast | 32 | 6 | 4 | 0 |
| panels/B/1701/u262144/final | 100 | 21 | 12 | 0 |
| panels/B/1701/u4096/fast | 32 | 0 | 0 | 0 |
| panels/B/1701/u524288/fast | 32 | 4 | 1 | 0 |
| panels/B/1701/u65536/fast | 32 | 0 | 0 | 0 |
| panels/B/1702/u131072/fast | 32 | 0 | 0 | 0 |
| panels/B/1702/u16384/fast | 32 | 0 | 0 | 0 |
| panels/B/1702/u262144/fast | 32 | 0 | 0 | 0 |
| panels/B/1702/u262144/final | 100 | 0 | 0 | 0 |
| panels/B/1702/u4096/fast | 32 | 0 | 0 | 0 |
| panels/B/1702/u65536/fast | 32 | 0 | 0 | 0 |
| panels/B/1703/u131072/fast | 32 | 2 | 1 | 0 |
| panels/B/1703/u16384/fast | 32 | 0 | 0 | 0 |
| panels/B/1703/u262144/fast | 32 | 8 | 5 | 0 |
| panels/B/1703/u262144/final | 100 | 13 | 11 | 0 |
| panels/B/1703/u4096/fast | 32 | 0 | 0 | 0 |
| panels/B/1703/u524288/fast | 32 | 6 | 1 | 0 |
| panels/B/1703/u65536/fast | 32 | 0 | 0 | 0 |
| panels/C/1701/u131072/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1701/u131072/fast | 32 | 32 | 32 | 0 |
| panels/C/1701/u131072/final | 100 | 100 | 100 | 0 |
| panels/C/1701/u16384/dev128 | 128 | 73 | 71 | 0 |
| panels/C/1701/u16384/fast | 32 | 21 | 20 | 0 |
| panels/C/1701/u262144/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1701/u262144/fast | 32 | 32 | 32 | 0 |
| panels/C/1701/u4096/fast | 32 | 21 | 0 | 0 |
| panels/C/1701/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1701/u524288/fast | 32 | 32 | 32 | 0 |
| panels/C/1701/u65536/dev128 | 128 | 113 | 113 | 0 |
| panels/C/1701/u65536/fast | 32 | 32 | 32 | 0 |
| panels/C/1702/u131072/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1702/u131072/fast | 32 | 32 | 32 | 0 |
| panels/C/1702/u131072/final | 100 | 100 | 100 | 0 |
| panels/C/1702/u16384/fast | 32 | 6 | 5 | 0 |
| panels/C/1702/u262144/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1702/u262144/fast | 32 | 31 | 31 | 0 |
| panels/C/1702/u4096/fast | 32 | 4 | 4 | 0 |
| panels/C/1702/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1702/u524288/fast | 32 | 32 | 32 | 0 |
| panels/C/1702/u65536/dev128 | 128 | 84 | 82 | 0 |
| panels/C/1702/u65536/fast | 32 | 23 | 22 | 0 |
| panels/C/1703/u131072/dev128 | 128 | 127 | 127 | 0 |
| panels/C/1703/u131072/fast | 32 | 32 | 32 | 0 |
| panels/C/1703/u16384/dev128 | 128 | 62 | 62 | 0 |
| panels/C/1703/u16384/fast | 32 | 15 | 15 | 0 |
| panels/C/1703/u262144/dev128 | 128 | 128 | 127 | 0 |
| panels/C/1703/u262144/fast | 32 | 32 | 32 | 0 |
| panels/C/1703/u4096/fast | 32 | 8 | 6 | 0 |
| panels/C/1703/u524288/dev128 | 128 | 128 | 128 | 0 |
| panels/C/1703/u524288/fast | 32 | 32 | 32 | 0 |
| panels/C/1703/u524288/final | 100 | 100 | 100 | 0 |
| panels/C/1703/u65536/dev128 | 128 | 27 | 27 | 0 |
| panels/C/1703/u65536/fast | 32 | 9 | 9 | 0 |

[MM07 实测报告](reports/MM07_PRECISION_RESULTS_20261203.md) · [后台、冻结组件和检查点](results/multimodal/mm07_20261203/manifest.json)
<!-- mm07-live-end -->

<!-- mm07-precision-plan-20261203-start -->
## 2026-12-03 · MM06-OBS已冻结，下一轮为MM07精确控制与持续流水线

**当前入口以本节为准；下方旧“正在运行/下一轮/尚未启动”按其历史时点阅读。** 固定`a4fb1037`：连续±4cm/±4°起点、独立外观、名义力学下，同接口P6高层+解析低层教师512/512，工程特权正式120/120。Oracle真实冻结包1701/r3、1702/r2、1703/r4，新测163/300驶近、12/300停稳、抓持/完整0/300；条件抓持0/198=192教师入口+6学生入口。V-ANA/RL/WM未运行，记NA。

独立复核已重新统计3590逐案、训练成员/后段DAgger/预算，四部影片完整解码并看46个代表时刻，核读12篇研究及官方接口。Oracle还存在臂模式差异、零命令语义与后段恢复分布空洞；感知只用首32教师。不能简化成神经网络不能毫米控制或只需多训。现有早段GRU/空间特征/分层采样和跨seed并行已存在，下一轮改其具体缺口。

MM07七包共用18native槽/25CPU，GPU按吞吐与峰值内存最多5重任务：L0配对诊断、L1恢复数据、L2绝对/有界增量/短序列Oracle、L3扩感知与融合、L4可部署工程基线、L5功能判据/接触、L6异步流水线与OBS全任务Warp校准。用户已批准新增物理开发判据、前视RGB/雷达与Warp；原正式judge不变。按同家族多seed技能门自动接视觉，再条件释放受BC锚定残差RL/WM。首批10485760角色物理决策，后续按登记证据与有限额度原子释放，不默认烧满。

[本轮独立梳理](reports/MM06_OBS_FINAL_REVIEW_20261203.md) · [MM07执行计划](docs/MULTIMODAL_MM07_EXECUTION_20261203.md) · [物理开发判据](docs/MM07_PHYSICAL_DEVELOPMENT_CRITERIA_20261203.md) · [研究依据](docs/MM07_RESEARCH_BASIS_20261203.md) · [机器登记](results/planning/multimodal_mm07_20261203/registration.json) · [启动词](prompts/MM07_START.txt)

本次审查只完成计划与发布，新增仿真/优化/真实硬件运动均0，未启动MM07、未改变现场任务。执行前先核现场owner/run-id/队列/publisher，保护在途事务与NX，不热改活动源码或重复启动。独立MM07身份保留旧结果/注册；后台无完成时刻/墙钟kill，保留物理回合时限、预算/平台/故障边界和可恢复检查点。GitHub推送读回后大资产留AutoDL，不在用户电脑/桌面/H盘额外归档。
<!-- mm07-precision-plan-20261203-end -->

<!-- mm06-plan-20261203-start -->
> 历史启动前登记：MM06现已运行；后续准入与路线以同页“MM06已在运行”接续修订及 [新计划](docs/MM06_OBSERVABILITY_REDIRECT_20261203.md) 为准。下文“尚未启动”是当时状态。

## 2026-12-03 · MM05已结案，下一执行轮为MM06

**固定结果来源74f8af71：公开15冻结包0/300，16条件新保留集未开启（NA）。** old-H9与M05-BC各9/60完成停稳，RL/CUR/MEM均0/60；BC有少量夹持，仍没有稳定完成原12事件的纯学生。MM05已消费35,389,440有效学生决策，低层12,582,912、完整任务16,515,072、GPU低层6,291,456；不能把旧实现问题继续当作未修复，也不再默认续跑相同配方。

本次读取项目目标、源码和用户梳理，复算51块/15包摘要，核对19部原片的身份与完整解码并逐部查看代表时刻。未连接AutoDL读取354GB原始大数组，不宣称逐字节读完全部资产。发现需要合并推进的机制：有效观察/时钟捷径、最终动作制动与参考约束、长程奖励/净力信号、每次Actor更新的BC保护、同历史Q及真实学生交接；WM需从当前父包先采接触再拟合。

MM06六包并行，三主方法为同一新H06父包的BC、联合BC约束RL、相同RL加后向课程。主段low用A1已确认old-low并冻结，初始3方法×3seed×2块共9,437,184学生决策，按预登记进展/控制保留最多18,874,368；WM条件增强最多另3,145,728，总主学生上限22,020,096，辅助成本单列。H8项与Q/BC同一次Actor更新，不能另加裸模型步。

25CPU资源以18native为主，任一时刻最多3个主学习器、各5–6环境，seed按8,192决策量子轮转；其余工作按就绪状态及GPU/RAM实际余量并行，2–3重GPU任务，不强填显存。WM加入后仍保持三槽，CUR/WM同seed配对。默认不再复制629万GPU低层支线，先补回现有native回评小回执。

[详细审查](reports/MULTIMODAL_MM05_REVIEW_20261203.md) · [MM06执行计划](docs/MULTIMODAL_MM06_EXECUTION_20261203.md) · [13篇研究依据](docs/MM06_RESEARCH_BASIS_20261203.md) · [机器登记](results/planning/multimodal_mm06_20261203/registration.json) · [启动词](prompts/MM06_START.txt)

**本次仅完成审查、研究、计划/启动词与发布；MM06新增训练/物理/真实硬件运动均0，尚未启动。** 下一执行轮需实际实现、采集、学习和评测，不能只交审计或benchmark。原native3.3.0/2ms/12事件全部判据不变，首次frame0完整成功立即交原速视频和独立重载。后台不设置完成时刻、deadline速率控制或墙钟强杀；原回合物理时限保留。GitHub普通推送并读回，完整大资产留AutoDL，不做用户电脑/桌面/H盘额外归档。NX与其他作业独立保护；不恢复MM03 r105，不重启MM04/MM05。

下方所有旧“当前/下一轮/尚未启动”仅代表其历史日期，当前入口以本节、MM06计划和机器登记为准。
<!-- mm06-plan-20261203-end -->

<!-- mm06-observability-redirect-20261203-start -->
## 2026-12-03 · MM06已在运行：后续转向有效观察与连续起点

**本接续修订覆盖原MM06启动词及后续预算执行顺序；自动实况段只报告旧run事实。** 已发布13:51快照确认48教师、3个H06共同父、299,776保留主学生决策，尚无完整主块。当前聊天未取得AutoDL现场交接回执，不能写旧任务已停或新版已启动。

复核发现当前采样仍是三训练场景的十二种固定开局，J5短脉冲没有建立驶近/停稳持续视野。优先并行三线：真实抬头与可观测性、连续±4cm/±4°起点及外观解绑、同9D实际解析低层上的特权BC/DAgger；随后接视觉学习高层（V-ANA），与旧学习低层纯学生分开。保留H06去钟/GRU和旧检查点，RL/WM放到可复验视觉成功之后。

给**当前执行中的Codex会话**发送接续词：先读取现场队列，合并旧主方法admission hold，让已准入量子正常保存。method-hold不挡world/IQL等辅助，不能假称全局暂停；不强杀、不热改活跃训练源码、不盲目启动第二份旧任务。原登记字节不变，新路线用独立工作树、输出和ABI，所有旧已付/未知成本保留。

[在途执行修订](docs/MM06_OBSERVABILITY_REDIRECT_20261203.md) · [源码/图像/统计复核](reports/MM06_OBSERVABILITY_REVIEW_20261203.md) · [独立机器登记](results/planning/multimodal_mm06_observability_20261203/registration.json) · [当前会话接续词](prompts/MM06_RUNNING_REDIRECT.txt)

25CPU共享18个原生worker、2–3重GPU任务按就绪与实际余量并行；首批512、最多2,048完整教师尝试，Oracle/Visual各3seed做有限BC/DAgger，详细额度见登记。本阶段新增RL/Q/IQL/WM为0。原物理与十二事件全部判据不变，真实硬件运动0；不设后台完成时刻或墙钟强杀，GitHub发布后不在用户电脑额外归档，NX与其他作业独立保护。
<!-- mm06-observability-redirect-20261203-end -->


<!-- mm05-execution-live -->
## MM05 原生腿臂实训（已结案）

原判公开正式完整成功 0/300。 新保留集NA，未开启。 截至 2026-12-03T01:41:12+08:00，原生低层已支付 12,582,912 个学生决策，完整任务已支付 16,515,072 个，隔离 GPU 低层已支付 6,291,456 个。

72 案父点交叉选择了 H9-old，另做三次独立重载。原生学生依照 12 事件裁判执行，时间步为 2 ms。

[实测报告](reports/MULTIMODAL_MM05_RESULTS.md) · [命令和恢复位置](results/multimodal/mm05_20261202/manifest.json)
<!-- /mm05-execution-live -->
<!-- mm05-plan-20261202-start -->
## 2026-12-02 · MM04已审查，下一执行轮为MM05

> 历史启动前登记；MM05现已结案，下文“尚未启动”等是当时状态，当前按顶部MM06执行。

**最新MM04正式0/540；新增M-BC/M-RL各0/108且均未完成驶近。** 本次完整复算34,330条逐案记录、核对540正式案并查看5部视频的代表时刻。原r59的10事件轨迹真实，但固定推理复演只有1–2事件。源码反例证实不足10子步的真实失败会被replay入口丢弃；主任务还绑定B暖启，未接入后训练低层。不能把这些结果直接当作对正确PPO/TD3或记忆的否定。

MM05六包并行：A纠正转移/动作/版本接口；B保留技能的低层BC/PPO；C增量几何与因果记忆；D同有效学生预算的BC、frame0 RL、合法起点课程RL；E接触支撑WM；F每学习器多环境、共享固定推理、隔离GPU低层实训及原判交付。A0→B首块→A1→D主段明确合流，C/E可从保存的CUR块2父点异步分叉。主训练全上限44,826,624有效学生决策，按阶段/进展条件执行，并非已付成本。

[MM04详细审查](reports/MULTIMODAL_MM04_REVIEW_20261202.md) · [MM05执行计划](docs/MULTIMODAL_MM05_EXECUTION_20261202.md) · [论文依据](docs/MM05_RESEARCH_BASIS_20261202.md) · [机器登记](results/planning/multimodal_mm05_20261202/registration.json) · [启动词](prompts/MM05_START.txt)

保持native3.3.0和原12事件；新保留集只在公开完整成功达到2/3独立重载保持后开启，未执行记NA。后台不设固定完成时刻/墙钟强杀，原回合物理时限保留；GitHub推送后不在用户电脑额外归档。NX和其他作业独立保护，真实硬件由用户择时。

**本次只完成审查、论文研究、计划/提示词和发布，新增训练、物理积分、硬件动作均0。MM05尚未启动，实际launcher/start/resume命令由执行轮实现并写回。** 下方旧“当前/下一轮”按其历史日期阅读，以本节为当前入口。
<!-- mm05-plan-20261202-end -->

<!-- mm04-closeout-20261202 -->
## 2026-12-02 · MM04 已完成正式评测

15 个冻结候选共 0/540 完整成功。D 的 M-BC 和 M-RL 在第 3 块按连续两块无新纪录收束，保留集已开启。阅读[最终报告](reports/MULTIMODAL_MM04_RESULTS.md)、[原计划与实际执行对照](reports/MM04_PLAN_EXECUTION_CHECK_20261202.md)及[恢复清单](results/multimodal/mm04_20261201/manifest.json)。下文为历史登记。
<!-- /mm04-closeout-20261202 -->

<!-- mm04-plan-20261201-start -->
## 2026-12-01 · MM03 r104已暂停审查，下一执行轮为MM04

**MM03正式评测尚未执行（原计划324案）；r104开发0/72、公开回归0/180。** 已全量复算35,613条记录：主段frame0纯学生0/23,400次执行（重复条件，不是独立盲测），H9/1702/r59曾完成10/12并卡在撤底盘；九份best最晚来自r66，随后38轮未刷新登记选包分数。A局部教师30/96与B完整任务教师96/96分开，B始终用各seed的block0低层；不能继续把MM03 r105当默认入口。

下一轮为MM04六包：A视频/可重复评测；B固定home锚低层BC/PPO；C因果belief/任务相对几何；D残差TD3/技能保持；E当前支撑接触分布WM/H8/CF32；F集成和交付。首段/条件续段有明确工作量与历史最好保持依据，六包共享25CPU/96GB资源，同时2–3重任务。原物理/12事件裁判保持；后台无墙钟强杀，GitHub推送后不在用户电脑做额外归档，真实硬件由用户择时。

[104轮详细审查](reports/MULTIMODAL_MM03_REVIEW_20261201.md) · [MM04执行计划](docs/MULTIMODAL_MM04_EXECUTION_20261201.md) · [论文依据](docs/MM04_RESEARCH_BASIS_20261201.md) · [机器登记](results/planning/multimodal_mm04_20261201/registration.json) · [启动词](prompts/MM04_START.txt)

本次只完成分析、论文调研、计划/提示词与发布；新增训练、物理积分、硬件动作均0。MM04 launcher尚待执行轮实际实现并写回命令，未在本聊天启动AutoDL。下方旧“当前/下一轮”均按历史日期阅读，不能覆盖本节。
<!-- mm04-plan-20261201-end -->

## 历史MM03运行位置（已暂停）

代码 `/root/autodl-tmp/dog-and-arm-mm03`，完整结果 `/root/autodl-tmp/mm03-20261126`。保留恢复清单用于读取best/latest与原始轨迹，不默认执行旧session/resume恢复r105。当前入口为本页顶部MM04登记。

<!-- mm03-plan-20261126-start -->
## 2026-11-26 · MM02 已审查，下一执行轮为 MM03 三路并行

MM02 最终监督/H32 各 0/20，停稳与触门均 0；36 个支撑/倾斜首败的记录倾角均不足 1°，可限定为持续未满足四轮支撑条件，具体失载机制仍须逐轮日志。新纠正池 98.64% 标签在驶近/停稳；旧完整示范仍占每批一半。R2 曾出现的停稳未保留到 R6。仓库没有 MM02 视频，本次实际审查了 MM01 教师/失败及旧混合双侧影片，身份分开。

用户要求扩大并行推进：A 做44案通道救回、失败视频与带臂学习轮腿层；B 补全阶段数据并训练 D23/H9；C 同父比较 BC、H8/H32、梯度受控H32和真实物理前向/模型反向，再接 H9-WM。初始8轮，三个微调种子，按4轮工作块接续；具体预算、候选规则与新盲测在登记中。三路同步开工，不等待旧B0或桌面实机。保存验证最好包与latest。

[详细审查](reports/MULTIMODAL_MM02_REVIEW_20261126.md) · [MM03执行计划](docs/MULTIMODAL_MM03_EXECUTION_20261126.md) · [论文依据](docs/MM03_RESEARCH_BASIS_20261126.md) · [机器登记](results/planning/multimodal_mm03_20261126/registration.json) · [启动词](prompts/MM03_START.txt)

按25核CPU/96GB显存建立有界共享队列并据实际吞吐调整。后台不设墙钟强杀/固定完成时间；原回合仿真时限保留。普通推送GitHub，完整大资产保留AutoDL并登记恢复位置，推送后不在用户电脑做额外归档。真实硬件由用户择时。

**本次仅完成审查、论文调研、计划/启动词与发布；新增Actor/低层/WM/bridge/Critic更新、物理步和硬件动作均0，MM03尚未启动。** 下方历史“当前/下一轮”按原时间阅读，以本节及MM03登记为当前入口。
<!-- mm03-plan-20261126-end -->

<!-- mm02-frozen-20261125-start -->
## 2026-11-26 00:10 北京时间 · MM-02 已结束

第 6 轮固定末点，监督纯学生 0/20，模型式 H32 纯学生 0/20。同初态完整成功率之差为 +0 个百分点。 正式 40 案中，首个两支均未达成的顺序事件为「停稳」。

实验从 2026-11-25 跨至 2026-11-26。正式两支各 20 案，新盲测共 16 案；教师适配 4 案、隔离教师可行性 8 案另列。桌面 Piper 由用户择时。

[MM-02 实测报告](reports/MULTIMODAL_MM02_RESULTS.md) · [冻结权重与恢复清单](results/multimodal/mm02_20261125/manifest.json) · [接续入口](prompts/NEXT_RUN.txt)
<!-- mm02-frozen-20261125-end -->

## 2026-11-25 23:47 北京时间 · MM-02 在 AutoDL 的 tmux 中运行

第 1、2 轮已完成，含短配对累计保留 Actor 11,264 次、WM 2,000 次、bridge 1,200 次。32 个轮末纯学生开发案完整成功 0。第 2 轮模型支名义背推 15° 在 4.742 s 到站、11.186 s 完成停稳，随后偏离操作站位。第 3 轮已重新从初态采集，终末盲测待冻结后执行。

AutoDL 会话为 `dog-arm-mm02-20261125`，运行目录为 `/root/autodl-tmp/mm02-20261125`。调度按登记完成训练、延长判断、末点评测、归档位置登记和普通推送。现场 Piper 由用户择时。 [后台交接](results/multimodal/mm02_20261125/tmux_handoff.json) · [MM-02 报告](reports/MULTIMODAL_MM02_RESULTS.md)

## 2026-11-25 22:32 北京时间 · MM-01已审查，下一执行轮为MM-02

MM-01正式监督/H32各0/12，24案无门接触；首次失败合计自碰12、J2越限5、J5越限7。六臂旧状态补训另0/8，不能把当前瓶颈归为单一J2错误。多模态采集/策略/WM/H32已实际实现，完整学生任务尚未成功。

[当前审查](reports/MULTIMODAL_MM01_REVIEW_20261125.md) · [MM-02集中计划](docs/MULTIMODAL_MM02_EXECUTION_20261125.md) · [机器登记](results/planning/multimodal_mm02_20261125/registration.json) · [启动词](prompts/MULTIMODAL_START.txt)

下一轮提取状态化P6全身纠正教师，分开专家标签与实际动作；一次短fixed/adaptive直连配对后，完成四轮新学生在轨数据聚合。监督与模型两支共享全部合格新数据、匹配BC预算，模型支额外使用学生真实起点的教师32拍物理恢复目标做H32优化。主段192训练回合，末点两支40正式案，其中16新盲测；条件延长两轮已登记。首次纯学生完整成功立即交1080p同回合原速视频。

本次只完成审查、计划/启动词和发布准备，新增优化/物理/硬件均0，尚未启动MM-02。桌面固定Piper由用户择时，当前算法仿真不等待桌面实机；原standard-v1与RefXY2封存。下方历史“当前/下一轮”按原时间阅读，以本节及MM-02登记为当前执行入口。

## 2026-11-25 21:56 北京时间 · MM-01 已完成训练与全机物理评测

监督基线 0/12，加入可微 H32 优化 0/12。24 案均无门接触。模型式支的一案完成底盘驶近，随后在停车阶段自碰。独立六臂纠偏补训在训练/验证开发场景 0/8。第二平台已加载从 GitHub 发布的监督权重，复现名义前拉驶近时 J2 越限。学生完整成功视频 0，已交同回合学生失败与 P6 教师完整成功的 1080p 原速视频。

[MM-01 实测报告](reports/MULTIMODAL_MM01_RESULTS.md) · [运行清单与权重](results/multimodal/mm01_20261125/manifest.json) · [逐案结果](results/multimodal/mm01_20261125/physics/physics_cases.json) · [接续启动词](prompts/NEXT_RUN.txt)

现有 MM-01 数据、两支发布权重、世界模型、单独补训和场景分母按报告接续。下一算法轮优先处理学生自己的驶近、驻臂及停车状态，比较全身纠正示范和当前本体直连。固定桌面 Piper 部署由用户另行安排，当前算法运行使用仿真。此前各段按其登记时点阅读。

## 2026-11-25 21:08｜当前主线：完整多模态算法；桌面部署由用户择时

用户最新明确：固定桌面Piper部署由用户根据自己的时间安排，当前直接推进完整多模态算法。桌面实机、手眼、硬件在线和桌面成功均不是当前研发前置；不把改变顺序写成桌面已经通过。

当前执行MM-01：在自由底盘M1＋Piper＋腕相机环境，贯通RGB-D/语言/本体数据、监督策略、世界模型、可微短时优化和完整物理评测。环境/数据、策略、WM三包并行，依赖就绪后同轮集成。当前源码有相机几何和状态学习链，尚无训练用RGB-D/文本流水线及真正的多模态Actor，这些必须实际实现与训练。

[当前集中计划](docs/MULTIMODAL_MM01_EXECUTION_20261125.md) · [完整算法路线](docs/MULTIMODAL_ALGORITHM_PLAN_20261125.md) · [MM-01登记](results/planning/multimodal_mm01_20261125/registration.json) · [启动词](prompts/MULTIMODAL_START.txt)

桌面[Piper计划](docs/DESKTOP_PIPER_TRANSFER_PLAN_20261125.md)与专用启动词保留，用户择时执行；日后实测数据作为增量接入，不阻塞本轮。当前不发送真实Piper/M1运动命令。NEXT_RUN、MULTIMODAL_START、B0_START同文；PIPER_DESKTOP_START独立。旧两期串行登记和下方历史“先桌面/先标准通过”的调度语句均由本节覆盖。

本次实际完成源码接口审查、当前计划/提示词/状态调整与发布，新增Actor/WM/Critic=0/0/0、物理步=0、硬件动作=0；未在AutoDL启动MM-01训练。原standard-v1/u10000、RefXY2/+200按原成绩封存；旧546混合u1完整成功及1080p视频保留为教师/能力来源，不冒充新多模态结果。

## 2026-11-25｜RefXY2 已执行结案，默认入口为查看已有视频

两支各保留 +200 Actor / +2,000 WM / +4,000 Critic，配对实付 400 / 4,000 / 8,000，回滚为零。主段 252 案，延长复测 12 案。native/pull 的处理支最小 P95 为 10.255 mm，超过 shared_0 最大 P95 9.910 mm，差 0.345 mm。登记的 native 非退化条件未满足。本轮于 +200 结案，RefXY2 完整成功 0/12，V0=0，合格双侧回报 NA。

本聊天显式启动的配对与视频收束工作并行。登记提交为 2bbb9fec，交付基于含视频说明的 de0a4d6c。项目默认继续查看已有 546 维混合策略的双侧视频，后续研究等待另行指定。原 standard-v1 封存于 u10000。

[独立配对实测](reports/B0_REFXY2_TRANSFER_RESULTS_20261125.md) · [逐案与视频清单](results/b0/refxy2_pair_20261125/assessment/physics_manifest.json) · [已有双侧成功视频](reports/SUCCESS_VIDEOS_AND_SCOPE_20261125.md)

## 2026-11-25 18:21｜视频交付范围：已有完整成功视频，停止自动推进标准迁移

用户现在以“能查看比较完整的成功流程仿真视频”为当前收束依据。已核对同一个546维混合策略u1的native双侧原视频：前拉74.28s、背推54.44s，均从frame0连续完成13阶段，原判passed=true。方法含参考前馈、累计15000动作BC及解析补偿；原官方标准链仍未完成，不能混写身份。

[立即查看视频与说明](reports/SUCCESS_VIDEOS_AND_SCOPE_20261125.md) · [视频核验清单](results/b0/success_video_review_20261125/manifest.json) · [当前入口](prompts/NEXT_RUN.txt)

**停止继续自动安排SuperMimic标准迁移；RefXY2计划保留但不启动，原u10000封存。** 原B0-04/null/NA/标准V0=0作为未完成结论保留，不再为本次视频交付追加训练或D/C/seed/H。当前先交付并查看已有成果，后续研究待用户另行指定。本次新增训练/仿真0，没有检查或终止远端未知作业。下方旧“下一轮执行”属于历史，不能覆盖本节。

## 2026-11-25｜当前入口：RefXY2 独立配对已登记，尚未执行

787d5e38 的 A–D 已完成并复核。原平台四案位置合格 0 拍、ready 0/75，最近 7.933–13.826 mm；不存在已证明可直接修复的同契约反例，但原 H32 同一 WM 的 9 组 AD–割线反号仍未闭合。原 standard-v1/u10000 保持 B0-04、候选 null、合格双侧回报 NA、V0=0，Warp/native 接触各 0/10、full 0/4、free 0/60。

[当前审查](reports/B0_PREGRASP_ROUND_REVIEW_20261125.md) · [下一配对计划](docs/B0_REFXY2_TRANSFER_PLAN_20261125.md) · [机器登记](results/b0/pregrasp_review_20261125/next_registration.json) · [目标差距](docs/GOAL_GAP_20261125.md) · [启动词](prompts/NEXT_RUN.txt)

下一执行轮为独立 `SuperMimic-M1Piper-RefXY2-v1` 与等宽恒零控制：完整恢复同一 u10000，仅 Actor 增当前参考根相对自身的 XY2；保留 `execution_recipe=official_flow_s0_v1` 与原 WM/Critic/损失/Ratio/H32/物理/裁判。各 +200，双侧原物理证据支持时同轮同步 +1000。主段实际优化上限 420/4200/8400，延长总上限 2020/20200/40400；全轮共享回滚20/200/400。主段三套原评分252案，完整延长440案，条件资格另列。一次冻结FP64模型内复核并行，不作WM门。

本次只完成审查和计划发布，没有新增训练或仿真。新两维改变Actor信息，结果独立标识，不能改写原标准成功；先迁移冻结，再开发算法/VLA。首个原判完整成功立即交同回合原速V0。以下旧“当前/下一轮/待决定”均按历史日期及当时提交阅读，A–D和原u15000不重复启动；当前执行范围以本节、新计划及启动词为准。

## 2026-11-25｜预抓兼容性轮已执行

读取[独立结果](reports/B0_PREGRASP_COMPATIBILITY_RESULTS_20261125.md)、[机制决定](results/b0/standard_pregrasp_compatibility_20261125/mechanism_decision.json)和[当前启动词](prompts/NEXT_RUN.txt)。2f75c349 登记的 A–D 已完成，历史条目中的“下一轮”指本次已执行诊断。standard-v1 仍为 B0-04、候选 null、合格双侧回报 NA、V0=0。u10000 原 Warp/native 接触各 0/10、full 0/4、free 0/60。新增优化 Actor/WM/Critic 为 0/0/0。原主链封存于 u10000。 独立适配提案 SuperMimic-M1Piper-RefXY2-v1 只增加当前参考根相对机体的两维水平偏移，以等宽恒零输入作对照；提案仍待单独决定。 完整成功首次出现仍立即保存并交付同一回合连续原速 V0，完成独立标准迁移后再开展算法/VLA。

## 2026-11-25｜u10000 审查后当前执行入口

先读 reports/B0_U10000_REVIEW_20261125.md、docs/B0_PREGRASP_COMPATIBILITY_PLAN_20261125.md、results/b0/official_u10000_review_20261125/next_registration.json、PROJECT_STATE.md顶部和prompts/NEXT_RUN.txt。

79fd3cf的official_flow_s0_v1已在u10000结案，不延长15000。原Warp/native接触各0/10，末点双侧双后端full0/4、free0/60；B0-04、候选null、合格双侧回报NA、V0=0。前拉近抓入口362ms接触和接近3s的片段保持是真实局部改善，背推父包两项资格丢失。旧决定不回填修改。

下一轮围绕原预抓平台，同一轮完成12条旧轨迹离线分解、冻结输入别名/原目标核对、最多4+2条从头诊断及4条恢复/76条响应短分支。默认新增优化0；只有具体单位/时刻/字段/样本映射错误经反例证明后，做一个最小修复和control/fix各200原H32，整对保留400/4000/8000，另一次回滚20/200/400，实付上限420/4200/8400。原u15000及旧剩余额度不自动移入。

当前不是重新设置WM误差门。两类时钟、两类固定窗、当前参考跟踪误差与冻结端点误差必须分清。没有实现错误时交付有依据的兼容性结论和独立适配提案，不把缺信息/严格判据自动改名为bug，不直接切robot58/contact75、加30维、改reward或暂停参考后冒充旧标准成功。

先完成固定官方SuperMimic标准迁移并冻结独立结果，再开发算法/VLA。原物理成功首次出现立即交V0，原D/C/native/free/seed/H与回报目标保持；诊断尾段不算成功。用户既有上传/可逆修复授权保持。旧轮下一预算和暂停/重启记录均按历史读取，不覆盖本节。

## 2026-11-25 03:35 封存状态（旧段预算记录）

u3000 主段完成后依据同钟双侧物理改善继续。u4000 Warp 原接触首次通过背推 `open_5` 和 `stable_grip`；u4991 同包 Warp 与 native MuJoCo 3.3.0 都为 2/10，同样两项通过。五节点完整从头 0/20、free 0/300。B0-04，最终候选空，合格完整双侧回报 NA，完整成功视频 0。保留主链累计 4,991 Actor / 49,910 WM / 99,820 Critic，51,124,715 有效转移。本轮实际支出含中断为 3,997 / 40,000 / 79,940，原 WM 上限已用尽。剩余到 u5000 的 9 次更新待额外预算授权。[实训报告](reports/B0_OFFICIAL_FLOW_CONTINUATION_20261124.md) · [独立 manifest](results/b0/standard_official_flow_continuation_20261124/baseline_manifest.json) · [预算决定](results/b0/standard_official_flow_continuation_20261124/budget_decision.json) · [下一入口](prompts/NEXT_RUN.txt)

当前入口为 reports/B0_OFFICIAL_FLOW_ROUND_REVIEW_20261124.md、docs/B0_OFFICIAL_FLOW_CONTINUATION_PLAN_20261124.md、results/b0/official_flow_review_20261124/continuation_registration.json、PROJECT_STATE.md 顶部和 prompts/NEXT_RUN.txt。51a0133 的 official_flow_s0_v1 已真实完成 u1000：1000 H32/10000 H7 WM/20000 Critic，10255490有效转移。B0-04、候选null、合格完整双侧回报NA、V0为0。110接触案0通过/0接触事件；24 full案0成功但有15驶近/11停车事件。新Actor free0/240均完成7s，未达精度，不继承旧B0-03资格。

下一轮完整恢复同一u1000，先累计u3000，有真实物理依据至u5000；本轮新增上限4000Actor/40000WM/80000Critic，历史1000不重复计。保留proprio/history10和官方在线统计/Ratio/10H7/H32，不新Actor、不冷WM、不切rep_state、不再加WM误差前置。只补NODES/原子保存、独立输出与显式父恢复、≤500物理tick轻量覆盖留档；保持学习cfg严格相同。两项有限诊断并行，不要求先发现bug才续训。当前任务仍为标准迁移，完整成功立即交连续视频，再继续原双侧和多seed资格。

695f3d7 的官方纠偏计划已在51a0133实际执行。65c121b的无新H32、旧25%双块/50mm门和更早H1混合等属于历史，不恢复为当前训练前置。固定官方来源和必要平台映射按 docs/B0_OFFICIAL_FLOW_ALIGNMENT_20261124.md；最新事实与下一预算以本页顶部和续训计划为准。

## 2026-11-24 计划提交 b5831d7 的接续状态（历史）

先完成标准迁移并冻结独立结果，再开发算法。当时最新实验753f1bc的首动作响应/WM数据贯通/新seed0 u200已结束并审查，六节点各0/10，完整回报NA、无候选，仍在B0-04。当时入口为 reports/B0_RESPONSE_ROUND_REVIEW_20261124.md、docs/B0_TEMPORAL_COMPATIBILITY_PLAN_20261124.md、PROJECT_STATE.md顶部与prompts/B0_START.txt/NEXT_RUN.txt。用户要求一次性多推进：并行定位、集中修复、实际训练与评测，u200不作默认终点；同包过十项后当轮接D、完整双侧/native，条件具备继续独立seed和冻结H。历史轮分别记账。

## 当前目标与授权

- 项目仓库：https://github.com/kaiwen123-yang/dog-and-arm 。用户已授权将本项目代码、配置、阶段结果和下一步计划提交并推送到这里。保留已有修改，普通提交，不强推；不创建本机压缩归档。
- 硬件：智身铜锤 M1 四轮轮足（ZGWS）＋松灵 Piper H＋官方平行夹爪＋官方腕部支架＋Orbbec DaBai DC1。
- 保留 MuJoCo 物理体系与原生模型，不安装智身 UE/GENISOM 仿真。B0 允许在独立环境使用官方 mjlab_research／MuJoCo-Warp 训练后端；原 native MuJoCo 3.3.0 工程保留为物理与任务基准。P0–P3 模型回合不操作真实机器人；用户新增授权的 H0 单独进行 Piper H＋DC1 实机联调，允许复用现有 SDK 的状态读取和现场启动的有限低速已验证动作。H0 不运动 M1。
- 用户于2026-11-26要求根据MM02完整结果、日志/视频和新论文推进三路并行实验，下一轮按docs/MULTIMODAL_MM03_EXECUTION_20261126.md及机器登记实现、采集、训练和全机评测。MM01/MM02已结案；不等待桌面实机或原B0资格，不自动执行硬件。后台不设墙钟完成时间，推送GitHub后不做用户电脑归档。旧方法分数与身份保留。
- P1–P6工程和B0-03 seed0无接触学习已通过。11月23日的历史标准接触轮结束于638fddc：五条seed0配置链，gain32-u200自身345,268有效转移、Warp/native正式十项均0/10，另四组u50 Warp均0/10；415条nominal/55run全部失败，D、完整任务、seed1/2、H本轮未执行。旧r3 u1000两端0/10保留。23c9068恢复轮的540/546包继承15,000动作BC与参考前馈，546另有解析补偿，u1三端双侧nominal及Warp C各9/20属于有效混合对照，不能填入标准成绩。
- 最终目标仍是腕部 RGB-D＋语言＋本体历史的多模态/VLA 与世界模型、可微动力学联合，实现腿臂协同并上实机验证；当前直接推进该算法主线，桌面Piper验证由用户自行择时且不阻塞。当前先单扇普通被动铰链门；双门是后续扩展，不是 B0 前置。门无闭门器、初版无锁舌，使用固定 U 形把手。
- 用户明确将手眼标定、标定板采购、相机/支架净重和惯量测量后置。这些不是当前开工条件，不要因此暂停或反复提问。

## 工作顺序

- 新会话先读 PROJECT_STATE.md、prompts/NEXT_RUN.txt、DAILY_WORK_LOG.md 最近日期和当前阶段涉及的文档；首次搭建再读 docs/BUILD_PLAN.md、docs/MODEL_INTEGRATION.md。无需每次小改动都重读整个仓库。
- 模型首轮完成 P0–P3：工作目录、隔离依赖、官方资产、单体模型、组合 URDF/MJCF及装配图。不要只列计划或只创建文件夹。
- 用户要求看到实时调试过程。进入本机模型回合，先按 docs/LIVE_DEBUGGING.md 打开 MuJoCo 桌面窗口，按 M1 单体、Piper 单体、整机顺序展示；调整安装参数后重建并在窗口重载，说明改了哪里。不能只做后台数值检查后宣布可视化已完成。
- 本机无 DISPLAY/可用桌面时，说明实际问题并处理显示入口；离线图片和视频可供审阅，但不能替代用户实时观看。当前 live_assembly.py 是 KINEMATIC_PREVIEW，直接 qpos + mj_forward；不得称为动力学站稳、规划或开门控制。
- 用户已完成机械臂本体验机。新增 H0 是机械臂与腕部相机的联调，按 docs/HARDWARE_INTEGRATION.md 和 prompts/HARDWARE_INTEGRATION.txt 执行；P0 后即可进行，可与 P1/P2 交错，结果供 P3 使用。设备不可用时保持 H0 pending，继续模型工作，不将其设为名义仿真的硬门槛。
- P4 固定基座接触、P5 自由基座移动与 P6 单门已完成。当前直接推进R0–R6多模态算法与仿真，R7/R8和桌面Piper实机按用户时间安排；B0与RefXY2封存，P7双门保留到扩展任务阶段。不得按历史提示重复已完成的 P6 批次；为 B0 补采缺失训练字段须另开目录并说明用途。各阶段完成后记录事实和下一步。
- 独立源模型审阅可以并行；组合文件、统一名称映射和 PROJECT_STATE.md 由主任务集成。无需为了占满 GPU 启动无关训练。

## 实现约定

- 官方资产在 vendor/，派生模型在 description/、sim/、assets/converted/。不修改官方源文件；记录上游版本即可，不做文件哈希测试。
- M1 使用官方 model/zgws/zgws.xml。当前这个目录没有 M1 URDF；如需要则从该树衍生并标注来源，不拿 ZSL/xgw 小狗替代。
- Piper 使用 piper_h_with_gripper_description.xacro，处理自带 world 和固定根连接；它不是 parent/prefix 宏，不再重复附加夹爪。
- 名称加前缀；所有转换网格的 basename 也唯一。保留 DAE 场景变换、惯性坐标和单位。不要通过删除网格或默认 balanceinertia 修复来掩盖问题。
- 当前 Piper 第一版采用官方 collision STL 同时作为简化 visual，不解析/转换原 DAE；这是记录在案的外观简化，不改变官方质量和惯量。后续如切换 DAE 精细外观，再完整保留其场景变换。M1 原生 MJCF 保留物理数值，衍生 URDF 以等价完整张量表达惯量。
- MuJoCo 3.3.0 下显式处理夹爪 mimic；保留两真实夹指并用一个耦合约束、一个控制输入。整机只有一个自由基座。
- config/assembly.yaml 为名义安装参数入口。依据官方网格和已有四张照片完成初始装配；有据可依的名义参数可直接确定并注明，不等待实测。
- 2026-11-20用户确定后续连接件采用双导轨跨接转接板、板下避让M1机盖，见 docs/MOUNT_RAIL_BRIDGE.md 和 config/mount_interface_reference.json。Piper H官方手册已确认70×70mm四孔/M5螺钉；附图为4×Ø5.4通孔，与正文孔型措辞的差别应保留。当前生成器使用 rail_bridge_front60_v2：板、两支座和臂沿机身 +X 同步前移 60mm，整体导轨基准与安装高度不变。新位置的 Linux 桌面检查和完整推拉已完成；冻结控制 86ade86 的有效配置清单为前拉 20/20、背推 20/20，当前背推名义航向 95°，见 reports/P6_FREE_BASE_DOOR.md。prompts/MOUNT_FORWARD_PUSH_PULL.txt 与 rail_bridge_v1 结果保留为历史，不作为默认下一轮入口；按安装/控制版本分别记录与统计。
- accessory_payload_mode=omitted：首版不计相机/支架额外载荷，附件几何显式零质量/零密度以免默认密度隐式加重，仍保留外形、碰撞和相机视角。
- 相机先用 synthetic_aligned_rgbd：同一虚拟相机输出 RGB 和深度。它不是实物 DC1 标定结果。

## H0 实机联调约定

- 复用已有 OSCBF-learn / pyAgxArm 的已验机环境、连接和状态读取，不重新安装旧 piper_sdk 或默认升级固件。历史接口/USB 身份先与本机实际情况对照，不自动归零或重跑旧完整动作。
- 相机只选一套与实际 DC1 匹配的驱动，核对实际 USB PID、话题、QoS、流模式和深度单位。分别保存 RGB 与深度 CameraInfo；原始分辨率不同不算故障。
- 先静止联合采集，再由现场操作者用既有控制入口启动少量低速小幅动作与夹爪开合；一次只有一个运动命令发送端。采集器只接收，图像处理/存盘不进入控制循环。开始动作需要现场安装与空间可用，不反复索取已经授予的项目授权。
- 保留原始时间戳及同一主机的单调接收时间。接收时间关联不等于硬件同步，CameraInfo 可读取不等于新标定。未知手眼外参不伪装为已标定 TF。
- H0 保存真实样帧、原始深度、状态/时间数据、短视频和报告，不能用历史验机或仿真数据冒充本轮完成。相机参数与仿真理想 RGB-D 配置分别记录。

## 环境与验证

- Ubuntu 22.04/ROS2 Humble 是用户已有环境参考。先检查本机，不重装已有 ROS、CUDA、驱动，不写 Conda base 或 shell 启动文件。
- 既有 native MuJoCo Python 依赖装在项目 .venv，使用 scripts/project_env.sh 隔离 Python/Conda 变量并保留显示和代理所需变量。B0 官方训练使用独立 .venv-b0 或等效隔离环境与对应启动入口，不能覆盖原依赖或误用指向旧环境的脚本。ROS/Xacro 在单独 ROS 环境处理。
- H0 复用已验证机械臂环境；相机 ROS 命令可经 scripts/hardware_env.sh 加载已有 ROS/overlay。该脚本不使用仿真 .venv、不安装软件、不自动启动硬件。新增相机 workspace 与 vendor 一样可重建，不提交其依赖和编译产物。
- 不建立防御性框架、哈希验证或冒烟测试套件。只做服务当前结果的检查：资源完整性、几组 FK 对照、开合与碰撞、真实动力学步进和任务数据。
- mj_forward/直接设置 qpos 只用于静态、运动学调试；不得把它们记成动力学或开门成功。门没有执行器，不能直接改门角度/焊接把手来冒充真实接触完成。
- 不对后台长任务设置强制墙钟终止时间。任务本身的仿真时长、实机采样区间可以作为明确实验参数。
- 命令失败时处理实际报错，不能隐瞒失败继续标成完成。只有确实缺少必要权限/资料时才问用户，先完成不受阻的部分。

## B0 研究实施约定（封存方法的历史契约）

本节用于解释和复现原B0结果。其禁止改变观测/方法和“标准通过后才开发”的调度限制不适用于用户新授权的桌面适配与第二期自研；原方法身份与结果不可改写。

- 固定已验证 O1 来源：SuperMimic abc124c1bd5976341034668af3d12c087f2f1f55 与 mjlab_research dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd；实际接口以固定源码为准。用户 Supermimic 仓库的 G1 复现已关闭，不重跑旧实验，不恢复全部归档。
- “原样”指保留固定官方主要网络组织、GenCoord、参考条件、原 tracking/软终止、H32 可微 rollout 和 Actor/Critic 更新机制。机器人/门状态、23 路混合动作、伺服单位、参考时刻、数据与环境接口等必要平台映射逐项登记并对照官方语义；不要求把人形机器人的维度、批量或单位机械照搬。不静默混入 O7、最新 main、自研任务奖励、风险终止头、解析控制器或新的任务协议。
- 参考运动、教师交互与当前策略 replay 分开；Actor、WM、Critic 的可见信息分开。学习策略评测禁止教师接管、状态重置或门驱动；固定物理伺服与独立评估器可以保留。
- B0 默认先状态/参考条件学习，腕相机资产继续保留；视觉语言训练、RoboMIND 支线与实机适配按后续阶段推进。当前名义手眼/载荷假设不冒充实测，但不阻塞 B0 仿真。
- 数据与模型细节按 docs/B0_DATA_MODEL_CONTRACT.md 落实。真实学习/物理评测没有执行时明确写未执行；不以计算图接通、预测误差下降或片段成功替代完整任务通过。
- 用户要求唯一详细北京时间日志、审查结果/下一计划/启动词/目标差距、完整任务仿真视频和按比例比较参数，并要求加快。官方主链已在79fd3cf实训至u10000并结案；当前按本页顶部的预抓兼容性集中登记执行，不自动续到u15000。视频是同一标准主线的新增交付；WM误差、两引擎逐值一致或必须先发现一个bug均不是Actor前置。
- official-flow seed0的初次初始化已在51a0133执行：+850仅载WM/normalizers，Actor/Critic、优化器、online replay新建；context由登记环境构造核验。当前冻结父包为u10000，必要时完整恢复已训练Actor/Critic、全部优化器/统计/replay/RNG/solver等；不再次从+850重开。保留2e-4和原配置；WM祖先14850批、主链0–1000、1001–4991、4992–10000和以后新段分列，声明warm-start谱系，不称from-scratch或同机器人论文复现。
- 成绩分别标明参考姿态前馈、分阶段 BC 继承、实际 H32 更新、解析反馈、参考协议、训练/评测后端。540/546 全程包的 BC 链为接触→前拉→背推→native 双侧→Warp 双侧，各 3,000 次；最新 H32 更新中 BC loss=0 不会抹去此前 15,000 次监督。包内存在 WM、原 tracking 更新或同包三端通过，都不能替代标准迁移验收。
- 标准候选继承既定门槛：主后端十项接触 nominal 与每项 D01–D20≥18/20、同一候选双侧完整 C 各≥18/20、同包原 native 3.3.0 双侧 nominal 实际通过及真实 H32 学习链证据。CPU3.16 按需要诊断/回归，结果或未执行明确，不增加为正式出口门槛。达到后再按原协议训练独立 seed1/2；新链各自通过 B0-03，三 seed 配方/选模/候选全部冻结后再开 H，每 seed/侧目标≥40/50。 V0开发full_from_start nominal可提前尝试并交付，不以十项/D/C/seed/H完成作为录完整视频前置，正式成绩独立记账。
- 本轮保留已冻结的完整任务规则、参考版本、物理阈值、时限及 C/H 身份；片段已登记的 hold-margin v2 继续按原身份使用。任务定义或参考存在具体冲突时先保存证据并报告对标准迁移的限制，不能自动改成对象相对新任务、追加自研任务奖励/风险头或解析反馈后换一个通过结论；标准迁移未完成则如实报告未完成，不自动进入多模态/VLA。
- 同 phase、P6 教师自身成功、动作 MSE 下降都不是完整学习任务通过的充分证据。保留真实失败、当前事件头未达门槛和 phase-TD 的实际限制，作为诊断资产；不因此自动启用额外方法。实际阶段与参考 clock 分开，真实和想象的时间/单位/状态映射保持一致，不读取真实未来接触、门角或裁判答案。

## 论文指标与独立标准结果（原方法封存口径）

以下资格与数值用于原standard-v1结果，不成为桌面任务或二期启动条件。

- 方法ID为SuperMimic-M1Piper-standard-v1；当前已完成实验manifest为results/b0/standard_official_flow_continuation_20261125/baseline_manifest.json，最新审查/下一登记在results/b0/official_u10000_review_20261125/。仍B0-04、候选null、完整回报NA。V0完整视频是新增交付，0.90参照/0.88接近带和独立标准基线要求不变；一侧视频不替代完整双侧及多seed证据。
- 对照论文v3与固定官方源，分别记原论文G1 benchmark、迁移场景的完整归一化tracking/WM误差/训练成本、原物理成功门槛。回报目标0.90、接近数值带0.88（本项目预登记0.02容差），每最终seed/侧/split分别报告且须过物理门槛；0.90是论文SONIC参照线，不是SuperMimic最佳值。缺完整轨迹记NA，不用Policy/reward、单步tracking或失败后诊断积分冒充。
- 已完成并实训：固定基础effort动作率/reset哨兵、ReturnSampler、实际Ratio、逐clip夹末帧和逐样本lane/age。gain32的优化参数化不改变固定正则单位；固定统计、H1/H7混合和离线WM数据是登记平台配方，不是官方默认。standard_lanes_v1 已在终止后按 lane 复位，运行真实 200ms 前缀，跨记录块保留独立 history/clock 和 episode。进程恢复显式截断未完成物理片段并重建前缀。旧同步 collector 保留作冻结采集对照。首次物理失败的完整数值有效20ms已可进入H1/Actor，不预设Actor初态池过滤错误。
- 数据贯通、solver连续bias、细步和伺服力映射已有实证。接触训练.25ms/servo2ms/policy20ms/c=.50625及原2msWarp/native3.3正式评分按必要物理映射保留。动作单位、参考时间、lane资格属于必须落实的平台接口；H1混合/teacher配额/冻结统计/gain32属于项目训练配方，需按官方流程逐项处理。T2封存，不重复已关闭的J2/jaw边界扫描，不增加独立覆盖预训练阶段、BC、参考直通、解析Actor、新loss或网络。
- 固定官方8storedframes实际7scoredtransitions，不盲改H7为H8；官方Muon＋Adam和论文表中的Adam分开记录；fixed mjlab约0.2s全局timeline bins与论文1s分开。论文0.007–0.011不能与TCP毫米误差直接比较。
- 迁移成功并冻结独立结果前，不添加Actor动作BC、参考动作直通、解析补偿、新任务奖励/风险头/phase-TD、自研课程、新网络或对象相对新任务；后续多模态/VLA和算法开发统一后置。有据的数据/接口/采集/数值适配及原损失WM预热属于当前迁移，必须实际训练和物理评分，不只反复审计。
- 独立基线最终保存唯一候选/seed、代码与任务版本、全部继承预算、数据资格和测试身份、逐案分母/失败与必要视频。后续方法同seed/case配对，额外视觉/数据/BC/解析控制及成本单列。未达当前目标不自动切到多模态或新方法。

## 每日详细工作记录

- logs/DAILY_PROGRESS.md 为本轮起唯一持续维护的详细逐日日志，根目录 DAILY_WORK_LOG.md 保留旧记录并追加节点索引，按北京时间（Asia/Shanghai）自然日追加；同一天可多次补充，跨日长任务记录每一天实际进展，不为写日志停止任务。
- 每个有意义的实现、实验、问题处理、交接和提交节点更新当日日志。至少记录目标、执行环境、代码/配置与初始化来源、实际命令/run/产物路径、完成内容、关键指标及分母、失败/中断/未执行、问题现象与证据、原因是已证实还是假设、修复与复测、未解决项、决定与下一步。
- 历史回填写明来源和时间精度，提交时刻不冒充实验起止；没有证据的日期不虚构工作。成功、失败、计划和只读分析分开。更正旧结论注明更正日期与依据，保留有用失败记录。
- PROJECT_STATE.md 保存当前结论，阶段报告保存完整实验论证，logs/DAILY_PROGRESS.md 保存每天的工作和解决问题过程，彼此用路径关联；不能只写“完成训练”“已修复”而无证据。
- 日志记录已确认的提交/推送。当前文档自身提交可写“随本次提交保存”并在下一次补提交号，不为嵌入自己的 commit 制造反复提交。

## 每轮交付

更新 PROJECT_STATE.md、DAILY_WORK_LOG.md、当前阶段报告及 prompts/NEXT_RUN.txt：实际执行命令、生成文件、关键结果、未完成项、下一步。保留有用图片、短视频和时序数据；避免重复归档。
推送代码、配置、小规模必要结果和下一轮提示词到用户指定仓库；大资产按源清单恢复，不把 .venv、下载的第三方仓库或密钥推上去。
按有意义节点及时普通提交并推送：例如单体可见、名义装配修正、联合检查完成。说明提交内容和 commit；不每帧提交、不强推、不把别人的修改或整目录大录制盲目 stage。用户已授权，无需重复申请上传权限。
用中文解释变化、验证到哪一层、剩余问题及下一条可以执行的命令。没有执行的动作不得写成完成。
