# D54 犬臂项目存储复核

2026 年 12 月 15 日，只读快照。范围为 /root/autodl-tmp 的犬臂项目，排除其他项目。不修改服务器，不清理、不补传。文件系统当时 1.4 TiB，已用 1,014 GiB，可用约 337 GiB。这是共享文件系统，不能把用量全部归在犬臂名下。

## 容量集中在哪里

下表整目录及子目录按 du 的 GiB 近似值统计。按文件名汇总时可能重复计入硬链接，不能直接按文件数推算可释放量。

| 项目运行目录 | 约 GiB | 主要内容与用途 |
|---|---:|---|
| mm05-20261202 | 335 | D 约 302，含 main、MEM 和 starter。主要是训练转移、RGB-D、行为策略权重、待恢复状态及序列化样本，另有低层与 GPU 对照。retained 存在硬链接 |
| mm07-20261203 | 301 | runs 约 246，含 panels、L1、L4。L3 约 49。共存深度、RGB、有效掩码、前视画面、执行量和权重。Release 的 542 份 MM07 恢复卷仅覆盖相应恢复对象，不能推断覆盖所有原始轨迹 |
| mm06-obs-20261203 | 173 | C 约 61，F 约 55，B 约 42，A 约 17。主要是 O-ANA、教师与学生的完整及条件试验、开发与正式评估、渲染帧和停稳状态。用于回查可观测性、动作、历史和交接 |
| mm08-20261210 | 55 | cases 约 54，多为 wrist.npz 和 motion.npz。后继感知与回归复用这批数据 |
| mm10-replan-20261211 | 15 | 主要为 jobs 下的原始试验数据。outbox 和 storage 分别仅约 3.2、8.1 MiB，含回执、索引和恢复映射 |

## 远端能证明哪些结果

- MM09 和 MM10 最后发件回执分别到 [9cd6e559](https://github.com/kaiwen123-yang/dog-and-arm/tree/9cd6e559d0380c3669972cd0b83940a1f4270740) 的第 7,946 条及 [377938e5](https://github.com/kaiwen123-yang/dog-and-arm/tree/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d) 的第 19,931 条。原始训练数组与回执计量分列。
- [COORD-02 终态](https://github.com/kaiwen123-yang/dog-and-arm/tree/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination) 的发布状态为 736 条、finished 为真。D54 的 736 个 snapshots 共 415,032,427 字节，在执行分支全部匹配。21 份源码、6 份权重在主线或执行分支找到相同内容。736 个单独回执中 684 个逐文件匹配，另 52 个前置样本、delivery 中 5 份汇总未在两分支顶端找到逐文件相同内容。5 份为 ablation.json、additional.json、dr.json、long_load.json、transfer.json。可能以分项或汇总形式保存，尚未逐字段排除重叠，不直接判为数据丢失。新一轮 matched.py 仍引用原 COORD 工作根。
- [P6-DR01](https://github.com/kaiwen123-yang/dog-and-arm/tree/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/reports/iros_20261214/load_response) 的 delivery 21 件与源码 11 件均能匹配。rows 的 128 个逐案文件未逐文件匹配，另有汇总 trials.json。analysis/results/contrasts.json 和 geometry.json 也未见相同字节，尚未鉴别与正式汇总的字段差异。
- 有三项本地工作树差异不在起始 Git 对象清单中。dog-and-arm-mm08/scripts/mm08/ship_server.py 新增 7 行，仅限制新 stage 发起。dog-and-arm-mm10-replan 下 logs/DAILY_PROGRESS.md 与 results/multimodal/mm10_replan_20261211/days/2026-12-11.md 有自动日报变化。其对应 Git blob 依次为 7ac1b4219b3bf01fab0c5c00ddd5e4519ffb4d9c、a02d250985730a858afd0b8cc457db86dc01f658、684f585116281ddb89c01353e17853e682259d83。未发现据此应增加科学样本的证据。

## 传输暂存与依赖

- 除软件环境自带压缩包外，扫描项目 ZIP 只找到 mm08-20261210/storage/B0-hot/0010.zip 和 0011.zip。两者共 289,367,350 字节，实算 SHA-256 与 [远端恢复卷](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210) 一致。现有 [恢复校验脚本](https://github.com/kaiwen123-yang/dog-and-arm/blob/64b361e1cbba33ca01d2b7c44f51c94faa63efa9/scripts/mm08/b0_restore_test.py) 直接读取这个位置。
- .mm04-code-incoming 约 272 KiB，24 份早期脚本中 13 份合计 101,293 字节与远端历史对象完全相同，另 11 份没有相同对象。其总量不足以缓解空间问题。.mm06-obs-source/.git 是 dog-and-arm-mm06-obs 使用的公共对象库，dog-and-arm-mm07/.git 也被 MM08、MM09、MM10 工作树共享。
- 未发现有充分依据认定可直接回收的大型失效传输包。当前容量主要在原始视觉轨迹、控制和训练状态。目录大小与实际可回收量不能互换。以上仅是盘点，不构成删除清单。
## 逐字段复核和小文件补充

此节在以上只读盘点之后补写。COORD-02 的 12 个原始 stage 文件按 rows 逐项比较同名回执，共 736/736 全字段相同。前置 52 份见执行分支 run 内 legacy、fitdata、preflight、sensorcheck、recheck 和 recheck2，主矩阵 684 份见 receipts。重复的阶段合并不增加信息。P6-DR01 的 128 个 rows 全字段与 trials.json 对应行一致。contrasts.json 与 mechanism/contrasts.json 解析后相同。D54 的 [geometry.json 数值](geometry_d54.json) 比主线 arm_geometry.json 有 48 个数值末位不同，绝对差最大 1.67×10⁻¹¹，原始计算均没有推进物理。

- [MM08 工作树差异](mm08.patch) 基于 6de6b7da0b6ddc639dceb431a87df671fd444afc，只有对新 stage 的锁。
- [MM10 工作树日报差异](mm10-replan.patch) 基于 377938e5b0c9246d6e9b3c1adc3dd39856c56a2d，收录 11 日更新和 12 至 15 日的自动快照。相同计数在各天重复，属于历史回执。两份补丁都通过隔离索引 git apply --cached --check，未应用至现有工作树。MM10 仅见 transport release、daily 和 publisher，非新训练。
- [停止后的逐案索引](https://github.com/kaiwen123-yang/dog-and-arm/blob/ed4a53e1918b58ccc4fe9fba458c7bd4c01e7b70/reports/iros_20261215/stopped/index.json)按数组摘要复用。已完成观测保留，未运行部分没有结果。D54 源数据、早期暂存版本和未证实可删文件未动。没有另制压缩包，未声称 D54 全盘每一份中间文件都已上传。
