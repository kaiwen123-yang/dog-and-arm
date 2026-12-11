# 发布资产、模型载荷和清理回执复核

2026 年 12 月 11 日，北京时间。固定 [main 5566e066](https://github.com/kaiwen123-yang/dog-and-arm/commit/5566e066495f33ab9072c515ec61f0df1e4ef456) 的 17:05:36 存储账、[恢复分支 f96d1b7f](https://github.com/kaiwen123-yang/dog-and-arm/commit/f96d1b7fc39d205a13db71624af88fa7901c72d5) 和 [运行分支 377938e5](https://github.com/kaiwen123-yang/dog-and-arm/commit/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d) 的 17:04:32 状态。以下数字只覆盖这三个快照和本次查询可见的 GitHub 资产。清理回执记录的是此前 D54 上的作业，本次只做远端内容复核。

## 1 发布了什么

[GitHub Releases](https://github.com/kaiwen123-yang/dog-and-arm/releases) 的分页清单有一个可见版本 [mm08-recovery-20261210](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210)，ID 为 476503110。发布页列出 **192 个完成上传的 ZIP，合计 17,165,212,119 字节**。其中 190 个是旧 MM07 分组，另两个是 B0 接触仿真恢复卷。本次逐件对照状态、名称、ID、大小与 SHA-256，所有完成项均与相应的项目记录相符，独特 ZIP 摘要为 192 个。B0 的记录只比对卷号、大小与 SHA-256，不推断源文件删除状态。

另外，[单独查询第 193 项](https://api.github.com/repos/kaiwen123-yang/dog-and-arm/releases/assets/864571628) 时，E2 的 u0027648 卷处于 `starter` 状态，没有摘要。该项随时间可能变化。API 给出的预期大小 90,313,029 字节不能计入已传总量。现场接手时先复核这一项的状态和本地暂存卷，避免重传、重复计算或误删。逐项 ID、时间、摘要、来源类别、旧回执与本次实际解压范围见 [release_assets.csv](release_assets.csv)。其中 actual_uploaded_bytes 只填完成项。

| 分组 | 完成卷数 / 计划 | 完成 ZIP 字节 | 完成源成员数 | 尚待核验源成员 / 字节 |
|---|---:|---:|---:|---:|
| MM07 L2 A | 13 / 13 | 989,076,417 | 1,518 | 0 |
| MM07 L2 B | 10 / 10 | 822,926,979 | 1,263 | 0 |
| MM07 L2 C | 12 / 12 | 1,038,429,342 | 1,518 | 0 |
| MM07 L3 E0 | 4 / 4 | 320,753,048 | 252 | 0 |
| MM07 L3 E1 | 126 / 126 | 11,446,833,258 | 252 | 0 |
| MM07 L3 E2 | 25 / 252 | 2,257,825,725 | 25 | 227 / 20,500,933,641 |
| MM07 L3 E3 | 0 / 125 | 0 | 0 | 125 / 11,291,492,375 |
| **MM07 合计** | **190 / 542** | **16,875,844,769** | **4,828** | **352 / 31,792,426,016** |
| B0 0010 | 1 / 1 | 137,485,364 | 1,599 | 另按 B0 恢复索引核验 |
| B0 0011 | 1 / 1 | 151,881,986 | 303 | 同上 |

MM07 数量来自 [542 组原始文件和路径清单](https://github.com/kaiwen123-yang/dog-and-arm/blob/5566e066495f33ab9072c515ec61f0df1e4ef456/results/multimodal/mm08_20261210/storage/release-groups.json) 与 [190 组回执](https://github.com/kaiwen123-yang/dog-and-arm/blob/5566e066495f33ab9072c515ec61f0df1e4ef456/results/multimodal/mm08_20261210/storage/release-receipts.json)。它们是用于指定更新档复验的部署权重，Release 说明没有包含优化器。训练恢复仍须同时保留运行配置、优化器、数据划分、随机状态和依赖。不能拿某档部署包已发布来证明完整训练可恢复。

## 2 实际打开的 ZIP 和卷内证据

本次从 GitHub 下载并在内存解压 **8 个不同 ZIP，计 770,642,264 字节**。逐个核对 ZIP 的 SHA-256、文件目录、实际成员长度与成员 SHA-256。未解压的其余 184 个卷采用 GitHub 元数据与项目回执核对，不能声称全部卷都重新下载。

- MM07 选取每个已经有载荷的类别各一卷，零基组号为 0、13、23、35、164、189。六份 ZIP 各有 manifest.json，合计核对 383 个部署权重，均匹配原清单。未运行这些旧模型。
- B0 0010 和 0011 全量打开。两卷对应 2,992 和 434 个逻辑路径，实际分别为 1,599 和 303 个独立卷内成员。合并后有 3,426 个逻辑条目、1,902 个物理成员。逐个校验通过。主要内容包括关节位置、速度、原始及限幅动作、物理步和 2 ms 事件。多路径别名不能重复解释为不同试验。
- [B0 卷内路径和摘要表](https://github.com/kaiwen123-yang/dog-and-arm/blob/5566e066495f33ab9072c515ec61f0df1e4ef456/results/multimodal/mm08_20261210/storage/b0-restore-map.json) 与 [项目早期恢复检查](https://github.com/kaiwen123-yang/dog-and-arm/blob/5566e066495f33ab9072c515ec61f0df1e4ef456/results/multimodal/mm08_20261210/storage/b0-restore-check.json) 另记了 174 与 59 对数组，各用 17 帧做运动学检查。本次检查覆盖文件本体与摘要，未执行动作、物理步进或新的开门评测。

## 3 本轮成果与上轮待补媒体去了哪里

MM10 训练回执和部署包位于 [运行分支结果目录](https://github.com/kaiwen123-yang/dog-and-arm/tree/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211)。本次实读 [77 个部署文件](https://github.com/kaiwen123-yang/dog-and-arm/tree/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/models)，按路径合计 35,401,785 字节。Git blob 身份与内部 ZIP CRC 均匹配。静态读取序列化字段，未执行模型。共 **69 个独特 SHA-256**。

| 类别 | 文件数 | 解释 |
|---|---:|---|
| 验收 | 1 | 用于小链路验证 |
| 原训练与接口配对 | 8 + 8 | 八对权重逐字节完全相同 |
| 主学生 GRU | 33 | 含不同动作表示、种子、数据代次和更新档 |
| 局部 RL | 12 | 两窗口、两法、三种子，各到 262144 档 |
| 感知 | 12 | 两法、两种子、三个更新档 |
| 定向再采集拟合 | 3 | 面向重采集误差的局部调整 |

[learning10.py 的 matched](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/learning10.py) 显式保持训练与采样不变，只在配对评测中改变推理状态恢复。八对完全相同控制了训练差异，不增加独立策略数量。局部 RL 包的静态字段包括 actor、window、method、seed、paid_to 和 amplitudes，无法仅凭它们证明世界模型及优化器等训练状态已打包。当前 [publisher.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/publisher.py) 对非基准任务的 deploy.pt 设有小于 40 MiB 的发布条件。

上一轮待查的 MM09 影片和波形已经补传到 [独立 Git 恢复目录](https://github.com/kaiwen123-yang/dog-and-arm/tree/f96d1b7fc39d205a13db71624af88fa7901c72d5/results/recovery/mm10/mm09)。将 [上轮逐项待查表](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/reports/mm09_20261211/unpublished.csv) 与此次发布逐行对照。19 份 [路径别名表](https://github.com/kaiwen123-yang/dog-and-arm/tree/f96d1b7fc39d205a13db71624af88fa7901c72d5/results/recovery/mm10) 将 944 条源路径映射到 894 个内容对象。路径、Git blob、文件大小、文件名携带的 SHA-256 与别名记录全部对应，未发现映射缺口。496 部独特 MP4 合计 144,559,396 字节，398 份独特 NPZ 合计 31,854,390 字节，共 176,413,786 字节。[媒体回执](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/storage/media-proof.json) 标明 removed=0，仍作为复演输入保留。文件名中的哈希对应的是 MM09 内容，不能把这批补传记为 MM10 新的视频成果。

本次从固定恢复提交重新读取了全部 894 个媒体载荷，逐件计算 Git blob 摘要、SHA-256 和字节数，894 / 894 全部匹配，合计 176,413,786 字节。398 个 NPZ 另通过内部 CRC 检查，496 个 MP4 均有预期的容器文件标识。这项检查只证明内容和索引匹配。动作、接触与轨迹结论需要另以具体影片和相应物理记录核查。

例如 [estimated-0018 的推门原片](https://github.com/kaiwen123-yang/dog-and-arm/blob/f96d1b7fc39d205a13db71624af88fa7901c72d5/results/recovery/mm10/mm09/a42147b6f257b33441eb585cb31f3de61264d3504c64b4a8475e9f43fa955220.mp4) 和 [相应波形](https://github.com/kaiwen123-yang/dog-and-arm/blob/f96d1b7fc39d205a13db71624af88fa7901c72d5/results/recovery/mm10/mm09/71e00423666773604a8ae2465d3ec692229c1cd18f468dfb286bffaa8371ba02.npz) 现可按哈希访问。MM10 运行目录的本轮发布内容主要为回执、模型、记录、封存与审计文件。验收联合策略时需要补齐同一策略从初始状态到终止的实际录像、动作来源与 2 ms 事件映射。

## 4 D54 已执行和仍需执行的清理

截至上述快照，MM07 的 **190 / 542 组、4,828 / 5,180 件源权重**已经登记删除。累计源逻辑字节为 16,874,496,909，删除窗口的可用盘变化合计 16,695,721,984 字节。后者同时受训练写盘影响。两者都不等于当前可用空间，也不能按删除字节推算空闲显存。

| 证据 | 批次 | 权重 | 已删除源逻辑字节 | 项目记录的核验方式 |
|---|---:|---:|---:|---|
| 上一轮 | 144 | 4,761 | 12,708,896,196 | 远端文件回读 SHA-256 |
| 本轮新增 | 46 | 67 | 4,165,600,713 | GitHub 返回的 SHA-256 |
| 合计 | 190 | 4,828 | 16,874,496,909 | 保留两类证明的实际身份 |

本轮 [46 个迁移事务](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/migration.json) 与恢复分支 map-0144 至 [map-0189](https://github.com/kaiwen123-yang/dog-and-arm/blob/f96d1b7fc39d205a13db71624af88fa7901c72d5/results/recovery/mm10/map-0189.json) 的源路径、大小、成员 SHA 和卷摘要均相符。46 个已核卷总长 4,165,631,268 字节，44 个标为本轮新传，另 2 个复用已有远端本体，故新传字节仅 3,985,005,210。运行分支 [main 确认副本](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/storage/latest-main-ack.json) 曾记录 188 组，较最新 [main 的 190 组记录](https://github.com/kaiwen123-yang/dog-and-arm/blob/5566e066495f33ab9072c515ec61f0df1e4ef456/results/multimodal/mm08_20261210/storage/release-receipts.json) 滞后。恢复工作应按已提交的单件证据协调，避免倒退。

本次也按 [项目分组签名定义](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm08/io8.py) 重新计算了每组路径、大小和成员摘要构成的规范 JSON 签名，190 组全相符。发现一处只读检查器兼容问题。[storage_check.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/storage_check.py) 的 check_receipts 仍直接读取 readback_sha256。从零基 144 组开始，46 份记录使用 github_digest，调用这个旧检查器会遇到缺字段。运行路径中的 refresh 与 publisher 已区分两种证明，迁移记录本身仍然有效。后续复用检查器时应分别验证两种字段、完整资产摘要和来源，任一证明缺失或冲突即保留源件。

剩余清单仅含 E2 和 E3 的 352 件。索引中的 31,792,426,016 字节是待核源的逻辑总量。现场再次检查时可能已有新进展。不能由此认定这些字节随时可删，或整个项目只剩这些未发布文件。当前 [transport.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/scripts/mm10/transport.py) 只允许旧登记中的权重被删除，另保留 MM09 媒体。已核实的自动清理范围不覆盖所有 MM10 缓存、中间训练包及临时文件。

现场按以下次序续接。

1. 查询最新 main、运行和恢复分支、实际队列、分组事务与 Release。优先核对第 190 组（零基）的在途卷。保留现有分组和唯一发布写者。远端已上传且摘要匹配的卷直接复用。
2. 查 D54 的发布认证或现有授权转发是否可用。缺少这两项时，现有发布代码会转入 `release_auth_pending`，tmux 存在本身不能保证 Release 可写。实验和待发布队列应各自保持进度。
3. 扫描本项目尚未归档的 MM10 联合运行数据，保护正在使用、恢复训练和冻结后重演需要的对象。把推理权重、训练恢复包、原始日志、录像和波形分别按摘要登记。已有内容仅补路径映射。发布映射后，在隔离目录回读并重载联合候选，验证能复现同一回合。
4. 确认远端大小、摘要、可恢复映射及本地实际文件身份，在依赖锁内重新检查打开文件、映射、模型和后继任务引用。仅对满足条件的源件做精确路径删除。再记删除回执、前后磁盘空间和仍受保护的原因。传输暂存文件随已完成事务清理，不在其他电脑重复归档。

本次没有 D54 现场连接。这里的新增补传和删除均指仓库已有回执，本次复核实际对服务器上传和删除均为零。
