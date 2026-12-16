**[12 月 16 日晚 · 动态外载、腿臂分配与主动关门](reports/iros_20261216B/README.md) · [当前研究决定](CURRENT_RESEARCH.md)**

[自动更新的配对结果](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic/extra/overview.md) · [关门回放](reports/iros_20261216B/close/pull60_cycle.mp4) · [受载响应](reports/iros_20261216B/reversal/smoothing.md) · [松手对照](reports/iros_20261216B/release_results.md) · [前一轮 1,069 条](reports/iros_20261216/README.md) · [日报](logs/daily/2026-12-16.md)

D54 1,394 次新物理执行已全部核验。先查独立运行根和 [自动核验流程](reports/iros_20261216B/running.md)，已做和在途工作不重发。训练暂停，无实机动作。下方为历史入口。

<!-- Dec15End -->

# dog-and-arm：M1＋Piper H 腿臂协同控制

**COORD-02 · D54 已进入开发仿真**　[七模块与实测曲线](reports/iros_20261214/coordination/README.md) · [后台队列和数据字典](reports/iros_20261214/coordination/RUNBOOK.md) · [追加中的执行记录](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-coord-20261214/reports/iros_20261214/coordination/run) · [执行日报](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-coord-20261214/logs/daily/2026-12-14.md)

**12 月 14 日 · 当前研究重点**　[优先改进哪些推门动作](reports/iros_20261214/theory/priorities.md) · [论文横向比较与下一轮工作单](reports/iros_20261214/theory/comparisons.md) · [七项技术附录](reports/iros_20261214/theory/README.md)

## 2026-12-14 · IROS 80% 与长期 SMV 20%

[研究方向与工作分配](reports/iros_20261214/load_response/README.md) · [七项算法和联合控制](reports/iros_20261214/load_response/algorithms.md) · [域随机化](reports/iros_20261214/load_response/protocol.md) · [D54 实测结果及图表](reports/iros_20261214/load_response/results.md) · [当日日志](logs/daily/2026-12-14.md)

IROS 主任务改为未知门扇惯量、门轴阻力、对侧助力或反向施力及突卸载下，机器人依据力觉自主调整机身与机械臂位姿完成推门。拉门保留回归。同步推进多模态状态感知与世界模型引导腿臂联合控制，保持 MM11 独立验收。研究方向已定，算法创新与效果仍需验证。

## 2026-12-14 · IROS 开门复核与 D007 设计

**后续研究讨论**　[机械臂与腿臂联合控制、交互注意力和 PPO 的结构改造](reports/iros_20261214/mechanism/README.md)。先验证哪些动作必须联合求解，原 D007 矩阵保留为设计备选。尚未签发。

[研究结论](reports/iros_20261214/README.md) · [逐案失效与视频](reports/iros_20261214/diagnosis.md) · [下一轮设计](reports/iros_20261214/D007.md) · [资产恢复](reports/iros_20261214/evidence.md) · [日报](logs/daily/2026-12-14.md)

D005 Refined 仍作保守基线。D006 主组清洁整程 21/24，交叉组 14/24 同时出现 8 次救回和 6 次退化。新复算发现受力信号有更早区分轻载的可能，下一轮优先验证抓持初值和分阶段姿态反馈。现有证据限仿真，D007 未启动。长期 [MM11](CURRENT_MM11.md) 另行验收。

## 2026-12-12 · D006 力觉 Transformer 与机身姿态

[实验、代码和复核](reports/iros_d006_review/README.md) · [每日工作记录](logs/daily/2026-12-12.md)

开发起点拉 25° 从 4/6 到 6/6。冻结新组从 20/24 到 21/24。门参数与携臂交叉试验从 12/24 到 14/24，但丢了 6 条原有成功，保留旧基线。含七段视频、可交互曲线和[离线估力前端](reports/iros_d006_review/inference/README.md)。仅仿真。

## 2026-12-12 · D005 受力反馈与轮腿臂联合开门

[研究结果与视频](reports/iros_d005_review/README.md) · [原生试验与实现](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-d005-20261212/reports/iros_d005) · [每日工作记录](logs/daily/2026-12-12.md)

冻结的 D004 估力器已接入仿真控制。按条件比较原 K、时钟、解析估力、仅臂、去腿姿、去轮速与联合控制。旧条件、新起点和修正后回归单列，仍未进行实机或正式盲测。

## 2026-12-12 晚 · IROS-D004 本批仿真与训练已完成

[研究审核和首批结果](reports/iros_d004_review/README.md) · [D54 执行分支](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-d004-20261212/reports/iros_d004) · [逐日工作日志](logs/daily/2026-12-12.md)

D004 于北京时间 20:21:10 自然结束。210 次原生执行，43,008 次更新，84 份模型重载核验。多种门阻力和携臂动作改善了部分模型的估力，七种拉门控制组合均未新增整程成功。留出组合的结果见独立审核。下方暂停为 D003 的历史状态。

## 2026-12-12 · 单门推拉与带载腿臂协同

[IROS 研究结论、图与视频](reports/iros_20261212/README.md) · [每日工作日志](logs/DAILY_PROGRESS.md) · [12 月 12 日详细记录](logs/daily/2026-12-12.md) · [IROS 数据卷与恢复索引](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/iros-dev-20261212)

当前分开报告工程控制、学习策略和感知开发结果。已完成 D001、D002、D003 恢复组及只读复算。待解决的重点是拉门 25° 在中高阻下的跟踪和保持，同时验证机身运动对手端估力的干扰。下一批仿真保持暂停。下方旧阶段说明反映当时状态。

- [历史与联合算法验收](reports/iros_20261212/review/01-工程与实验沿革.md) · [MM11 长期规划](CURRENT_MM11.md)
- [接触时序复算](reports/iros_20261212/review/02-带载失效复算.md) · [视频与腕部图像](reports/iros_20261212/review/03-视频与时序.md)
- [近期文献](reports/iros_20261212/review/04-文献与创新边界.md) · [执行器与力感知](reports/iros_20261212/review/05-NeuralActuator与轮足协同.md)
- [并行与域随机化设计](reports/iros_20261212/review/06-随机化与并行实验.md) · [开发条件表](reports/iros_20261212/review/domain_design.csv)

## 2026-12-10 · MM07 已结案，下一阶段 MM08 已登记，尚未在 D54 启动

本节与 [MM08 计划](docs/MM08_EXECUTION_20261210.md) 为当前入口，以下旧阶段状态均按历史时点阅读。以 [77a5b9d3](https://github.com/kaiwen123-yang/dog-and-arm/tree/77a5b9d3ff68c0b93a5355285a4df1eeca489d07) 复核 9,200 条案例。S1 采用驶近加停稳，特权 A 和 C 三包各 300/300 停稳，共用 100 个终测起点，A 仅 6 次到把手，抓住和完整均为 0。保留 A1702/u65536 与六个 A/C 导航终测包。未证明机载、自主步态或完整操作稳定。

用户批准另建 P6-v2 接近逻辑、Oracle 改把手坐标系几何、Warp/mjlab 仅开发、B-local 真有界增量。先做同状态干预，接近、抓持、受力和退回并行。原生 3.3.0 与原 12 事件正式裁判不改。25 CPU / 96 GiB GPU 按实测动态并行，先查共享主存准入。无后台完成时间和定时强杀，不中断在跑任务，实机运动 0。只清理本项目经验证无用的文件，未执行现场盘点不得报已释放。禁止 H 盘回档或其他电脑重复归档。

[结案复核](reports/MM07_FINAL_REVIEW_20261210.md) · [论文](docs/MM08_RESEARCH_20261210.md) · [机器登记](results/planning/mm08_20261210/registration.json) · [现场存储处置](docs/MM08_STORAGE_20261210.md) · [逐日详记](logs/DAILY_PROGRESS.md) · [完整启动词](prompts/MM08_START.txt)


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

<!-- mm04-plan-20261201-start -->
## 2026-12-01 · MM03 r104已暂停审查，下一执行轮为MM04

**MM03正式评测尚未执行（原计划324案）；r104开发0/72、公开回归0/180。** 已全量复算35,613条记录：主段frame0纯学生0/23,400次执行（重复条件，不是独立盲测），H9/1702/r59曾完成10/12并卡在撤底盘；九份best最晚来自r66，随后38轮未刷新登记选包分数。A局部教师30/96与B完整任务教师96/96分开，B始终用各seed的block0低层；不能继续把MM03 r105当默认入口。

下一轮为MM04六包：A视频/可重复评测；B固定home锚低层BC/PPO；C因果belief/任务相对几何；D残差TD3/技能保持；E当前支撑接触分布WM/H8/CF32；F集成和交付。首段/条件续段有明确工作量与历史最好保持依据，六包共享25CPU/96GB资源，同时2–3重任务。原物理/12事件裁判保持；后台无墙钟强杀，GitHub推送后不在用户电脑做额外归档，真实硬件由用户择时。

[104轮详细审查](reports/MULTIMODAL_MM03_REVIEW_20261201.md) · [MM04执行计划](docs/MULTIMODAL_MM04_EXECUTION_20261201.md) · [论文依据](docs/MM04_RESEARCH_BASIS_20261201.md) · [机器登记](results/planning/multimodal_mm04_20261201/registration.json) · [启动词](prompts/MM04_START.txt)

本次只完成分析、论文调研、计划/提示词与发布；新增训练、物理积分、硬件动作均0。MM04 launcher尚待执行轮实际实现并写回命令，未在本聊天启动AutoDL。下方旧“当前/下一轮”均按历史日期阅读，不能覆盖本节。
<!-- mm04-plan-20261201-end -->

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

本轮的数据、监督策略、世界模型、H32 策略更新和从初态开始的全程评测均已执行。旧混合 u1 的双侧成功保留为教师能力来源。桌面 Piper 部署继续由用户择时启动。[完整算法路线](docs/MULTIMODAL_ALGORITHM_PLAN_20261125.md) · [桌面专用入口](prompts/PIPER_DESKTOP_START.txt) · [每日日志](DAILY_WORK_LOG.md)

## 已有完整仿真视频（1080p）

- [前拉完整视频，74.28秒](results/b0/success_video_hd_20261125/pull_full_1080p.mp4)
- [背推完整视频，54.44秒](results/b0/success_video_hd_20261125/push_full_1080p.mp4)
- [方法来源、原判定与视频范围](reports/SUCCESS_VIDEOS_AND_SCOPE_20261125.md)

这两部是旧546维混合策略同一权重的原成功回合高清重渲，尚不是桌面Piper或实机结果。

## 已有工程与硬件基础

**基础联合模型已生成：官方 M1 ZGWS＋Piper H＋双指夹爪＋名义腕部支架／相机。**提供可重建的组合 URDF/MJCF、桌面实时关节调试入口和被动单门组合场景。装配查看器仍是 **KINEMATIC_PREVIEW**；另有独立 P4 入口，固定底盘已从前侧拉门至 **59.963°**，从背侧推门至 **25.076°**。

**P6 自由底盘单门。** 安装板、两侧支座和 Piper H 沿机身前移 60 mm。采用 `rail_bridge_front60_v2` 和冻结控制 `86ade86`，本机 Linux 桌面复测前拉 60°、背推 25° 各 20/20 通过。初版背推 C20 驶近时左后轮碰柱，调整背侧航向后重跑整侧。旧版成绩和失败保存在分版本报告中。[完整结果](reports/P6_FREE_BASE_DOOR.md) · [逐案数值](results/p6/rail_bridge_front60_v2_20261120T133724Z/conditions.csv) · [桌面装配](docs/MOUNT_RAIL_BRIDGE.md)

自由底盘可用 `bash scripts/project_env.sh python scripts/p5_free_base.py --config config/p5_heading.yaml --live --video --hold-final` 查看站立、慢行、按 12° 航向转弯、伸臂行走和停车。 [P5 报告](reports/P5_FREE_BASE.md)

本机桌面装配检查已完成，并已显示 P4 固定基座动力学运行。结果和边界见 [P4 接触报告](reports/P4_FIXED_BASE_CONTACT.md)、[26 秒视频](results/p4/pull_20deg/contact.mp4) 和 [时序图](results/p4/pull_20deg/contact_timeseries.png)。实时装配说明见 [LIVE_DEBUGGING.md](docs/LIVE_DEBUGGING.md)。

![基础联合模型运动学预览](results/assembly/overview.png)

生成过程、数值检查和限制见 [装配报告](reports/assembly_report.md)。

**2026-11-16 已完成 H0：Piper H＋DaBai DC1 实机联调。**已保存真实 RGB、原始深度、两路 CameraInfo、静止/慢动作/停止/夹爪联合记录，并验证相机正常重启。最终 240 s 静止记录约 30 Hz 图像、200 Hz 关节反馈；成功动作实测 J6 范围 1.962°。首次失败及后续 QoS/DDS 修正、RGB 畸变参数限制均见 [H0 报告](reports/H0_HARDWARE_REPORT.md) 和 [动作短片](results/hardware/h0/20261116_2051/evidence/motion_success/clip.mp4)。手眼与附件称重仍后置。

## 从创建文件夹开始

在 Linux 终端执行：

    mkdir -p "$HOME/robotics"
    cd "$HOME/robotics"
    git clone https://github.com/kaiwen123-yang/dog-and-arm.git
    cd dog-and-arm
    env -u PYTHONPATH -u PYTHONHOME /usr/bin/python3 scripts/init_workspace.py

接着在本目录打开 Codex，先读 **PROJECT_STATE.md** 和 **prompts/NEXT_RUN.txt**。当前两期接续见 **docs/DESKTOP_PIPER_TRANSFER_PLAN_20261125.md** 与 **docs/MULTIMODAL_ALGORITHM_PLAN_20261125.md**，工程教师基准见 **reports/P6_FREE_BASE_DOOR.md**；H0 操作流程保留在 **docs/H0_RUNBOOK.md**。已有 Codex CLI 时可运行：

    codex

也可在 VS Code 打开此文件夹并使用已有 Codex 扩展。无需更换现有 Codex 配置。AGENTS.md 会提供项目规则，PROJECT_STATE.md 负责保存实际进度；后者是项目约定文件，需要按提示词读取。

如果本地已经有这个仓库，进入已有目录，查看 git status 后正常拉取和接着工作；不要再次 clone 到同名目录，也不要覆盖已有修改。

## 用户现在需要做什么

在开发平台保留已有修改并正常同步最新main，将 [MM05_START.txt](prompts/MM05_START.txt) 交给Codex执行。按 [MM05集中计划](docs/MULTIMODAL_MM05_EXECUTION_20261202.md) 实施修正后的真实PPO/TD3、多环境采样与并行支线，完成原判评测及GitHub发布；NEXT_RUN、MULTIMODAL_START、B0_START为同文入口。

MM04完整资产按 [原manifest](results/multimodal/mm04_20261201/manifest.json) 只读恢复，MM05使用独立工作树和输出。当前计划已发布，训练尚未启动。首次纯学生完整成功立即交原速视频，代表失败也如实发布；后台无固定完成时刻，推送后无用户电脑归档。[桌面Piper专用入口](prompts/PIPER_DESKTOP_START.txt) 与NX部署由用户另行安排。

## H0：相机和机械臂联合运行

详细方案见 [HARDWARE_INTEGRATION.md](docs/HARDWARE_INTEGRATION.md)，启动提示词见 [HARDWARE_INTEGRATION.txt](prompts/HARDWARE_INTEGRATION.txt)。本轮按“复用原有环境→相机取流→静止联合采集→已有控制方式的小幅慢动作/夹爪变化→重启采集与报告”完成。

相机/状态采集与运动控制分开运行，保持唯一命令发送端；复用已有 pyAgxArm 接口，不重验机械臂、不自动运行旧完整抓放或 CPV demo。记录 RGB、原始深度、两路 CameraInfo、关节/夹爪反馈及时间信息。软件时间关联、手眼标定和视觉闭环分别记录。

H0 的实际接口已填入 `config/hardware_session.yaml`，结果位于 `results/hardware/h0/20261116_2051/evidence/`。成功动作记录含修正前的 RGB 成批到达，最终 DDS 配置只完成静止复核；不宣称硬件同步或新标定。复跑入口、进程分离及完整本地大录制的范围见 [H0_RUNBOOK](docs/H0_RUNBOOK.md)。

## Codex 模型首轮要完成什么

1. 检查实际 Linux/Python/ROS 环境，在项目 .venv 安装 MuJoCo 依赖。
2. 获取固定来源的 M1 ZGWS 和 Piper H 官方模型，生成源模型清单。
3. 处理 mesh 路径、M1 衍生 URDF 和 Piper 夹爪结构。首版 Piper visual 明确复用官方 collision STL，未转换 DAE 材质外观。
4. 根据官方几何与四张照片完成名义装配，生成组合 URDF 和 MJCF。
5. 交付整机正面、侧面、腕部局部与虚拟相机图；给出模型查看命令。

阶段说明见 docs/BUILD_PLAN.md，转换细节见 docs/MODEL_INTEGRATION.md，已核对的官方来源见 docs/SOURCES.md。

## 已有脚本与运行顺序

以下命令通常由 Codex 执行并处理真实报错；也可以在读完说明后手动运行：

    bash scripts/setup_env.sh
    bash scripts/project_env.sh .venv/bin/python scripts/fetch_sources.py
    bash scripts/project_env.sh .venv/bin/python scripts/inspect_sources.py
    bash scripts/project_env.sh .venv/bin/python scripts/build_assembly.py --stage all
    bash scripts/project_env.sh .venv/bin/python scripts/check_assembly.py
    bash scripts/project_env.sh .venv/bin/python scripts/live_assembly.py --watch

在 MuJoCo 窗口中：左右方向键选择关节，上下方向键微调；空格开合夹爪；F6 检查视角；F8 腕部/自由视角；F9 外观/碰撞专用凸包视图；F10 重载；F11 回到仿真 home；F12 退出。终端显示当前选择和数值。`--watch` 在 XML 成功重新生成后重开查看器；XML 修改失败会保留旧模型。

`config/assembly.yaml` 是安装关系入口。在另一终端修改参数后运行 `build_assembly.py --stage combined`；运行中的查看器会更新。只改 YAML 而不重建 XML 不会改变画面。

单体实时查看分别加 `--model sim/scenes/m1_preview.xml` 或 `--model sim/scenes/piper_preview.xml`；带静止被动单门的整机场景为 `sim/scenes/assembly_with_door.xml`。完整逐阶段流程见实时调试文档。

可选的运动学演示和离线证据：

    bash scripts/project_env.sh .venv/bin/python scripts/live_assembly.py --scripted-demo
    MUJOCO_GL=egl bash scripts/project_env.sh .venv/bin/python scripts/capture_assembly.py --video

二者都不调用 `mj_step`。离线图片／视频不能替代用户本机的实时开窗检查。

P4 固定基座接触复跑（仅仿真，默认保存到新的时间目录）：

    bash scripts/project_env.sh python scripts/p4_fixed_door.py --live --video

结果目录中的 `timeseries.csv` 可由 `scripts/plot_p4.py <结果目录>` 绘图。P4 场景使用独立固定根和专用把手高度；不代表 M1 具有站立控制。

原有被动门入口仍保留：

    bash scripts/project_env.sh .venv/bin/python scripts/build_doors.py
    bash scripts/project_env.sh .venv/bin/python scripts/view_model.py sim/scenes/door_single.xml

查看双门：

    bash scripts/project_env.sh .venv/bin/python scripts/view_model.py sim/scenes/door_double.xml

view_model.py 默认只做静态显示和 mj_forward，不运行无控制的整机动力学。显式添加 --simulate 才进行 mj_step。场景中的门是被动铰链，初始静止；门不会自行打开。

已用 MuJoCo 3.3.0 编译单门/双门，并分别从静止步进 2 s。下面是双门静态渲染，完整验证边界见 [准备验证记录](reports/KICKOFF_VALIDATION.md)。

![双扇被动铰链门静态预览](results/doors/double_closed.png)

无桌面环境时，可尝试显式选择本机可用的 EGL 渲染：

    MUJOCO_GL=egl bash scripts/project_env.sh .venv/bin/python scripts/view_model.py sim/scenes/door_double.xml --snapshot results/doors/double_closed.png

该截图命令不运行动力学。若本机 EGL 不可用，根据实际驱动报错处理，或使用桌面查看器；不要为此重装已有 CUDA/ROS。

## 目录用途

| 目录/文件 | 内容 |
| --- | --- |
| AGENTS.md | Codex 项目规则与用户偏好 |
| PROJECT_STATE.md | 当前完成情况、验证范围及下一步 |
| DAILY_WORK_LOG.md | 北京时间逐日详细工作、问题处理、实验结果与交接记录 |
| docs/B0_DYNAMICS_TRAINING_PLAN_20261124.md | 当前集中计划：物理步长、C20统计适配、有限H32与原完整验收 |
| reports/B0_DYNAMICS_ROUND_REVIEW_20261124.md | 870796a审查：联合WM漂移、真实接触覆盖、物理饱和与结果更正 |
| docs/B0_JOINT_CONTACT_PLAN_20261124.md | 下一轮联合分布预适配、原H32单链与完整验收 |
| reports/B0_TEMPORAL_ROUND_REVIEW_20261124.md | ff2d1e8审查：C20原损失折中、T2失稳、数据/物理资格与执行出口 |
| results/b0/temporal_review_20261124/audit_summary.json | 当前十案/预算/抽样复算、代数与计划边界 |
| docs/B0_TEMPORAL_COMPATIBILITY_PLAN_20261124.md | 已执行C20/T2时间配对计划及封存回执 |
| reports/B0_RESPONSE_ROUND_REVIEW_20261124.md | 753f1bc轮审查：数据已贯通、q/v兼容、solver疑点和梯度解释边界 |
| results/b0/response_review_20261124/audit_summary.json | 历史753f1bc独立60案、预算/抽样复算与证据范围 |
| docs/B0_CONTACT_RESPONSE_PLAN_20261124.md | 已执行：训练首动作响应、WM数据持续保留、原目标诊断与真实联合训练 |
| reports/B0_LANES_ROUND_REVIEW_20261124.md | 27284e2轮逐案/预算复算、数据断点、首响应与判定身份审查 |
| docs/B0_STANDARD_TRANSFER_PLAN_20261124.md | 已执行逐lane轮的历史计划与回执 |
| reports/B0_STANDARD_ROUND_REVIEW_20261124.md | 7180672轮历史审查 |
| docs/GOAL_GAP_20261124.md | 最新B0、论文参考指标与长期目标的逐项差距 |
| results/b0/standard_review_20261124/audit_summary.json | 历史7180672轮230案、15训练过程去重预算与覆盖复核；不含新仿真 |
| docs/B0_RECOVERY_PLAN_20261123.md、reports/B0_REVIEW_20261123.md | 前一恢复计划与审查，作为历史保留 |
| docs/B0_CONTACT_EXECUTION_PLAN.md | 已执行轮的历史计划与继续继承的任务/冻结门槛 |
| prompts/ | 首轮、续接、后续动力学阶段提示词 |
| docs/HARDWARE_INTEGRATION.md | H0 实机联调步骤、验收依据和接口核查 |
| config/hardware_session.yaml | H0 实测设备/驱动/流/时间域配置 |
| config/ | 来源版本、名义安装、门、观测配置 |
| materials/photos/ | 用户提供的四张腕部安装照片 |
| assets/accessories/ | 已提取的官方支架候选几何、来源与预览 |
| assets/converted/ | 按固定源重建的唯一命名网格，不提交重复大资产 |
| vendor/ | 脚本下载的上游源模型，默认不提交 |
| description/ | 衍生 M1、Piper H、组合 URDF 和名称映射 |
| sim/components/ | 被动门组件和后续机器人组件 |
| sim/robots/ | 组合机器人原生 MJCF |
| sim/scenes/ | 单体、整机、整机＋被动单门、单／双门场景 |
| controllers/ | 后续仿真控制器 |
| hardware/ | 本机相机 workspace/依赖；下载和编译目录不提交 |
| scripts/ | 可执行入口 |
| reports/、results/ | 阶段报告和必要实验结果 |

## 已决定的简化

- 原生 MuJoCo 为唯一仿真环境；只从智身官方仓库取资产。
- M1 背部安装参数先用明确的名义值，按网格碰撞关系调整。
- 相机/支架暂不贡献额外载荷，但保留视觉和碰撞；真实重量以后补。
- 腕部第一版输出理想对齐 RGB-D；真实 DC1 内参、双光心、噪声及手眼标定以后接入。
- 门无闭门器、无锁舌、无门电机；初期采用固定 U 形把手。
- 先单扇、后双扇；先固定基座验证接触，再释放 M1 基座完成移动操作。

## 仓库存储

本仓库是项目代码与阶段记录的保存位置。按有意义的可见调试节点提交并及时推送代码、配置、报告及必要小规模结果。无需另外制作本机压缩归档。vendor/、assets/converted/ 和 .venv 可按脚本重建，默认不提交；新拉取模型后先执行 fetch_sources.py 和 build_assembly.py，才能解析所引用的本地网格。四张实物照片已在仓库，无需重新下载或补拍。

源码引用和第三方资产许可见 THIRD_PARTY_NOTICES.md。
