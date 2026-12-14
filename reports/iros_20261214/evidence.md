# 证据覆盖、复算与恢复

## 1. 说明阅读的边界

[固定参考和统计](repo.json)记录本次工作开始时的 14 条远端分支和两个标签，main 为 [7417fb90](https://github.com/kaiwen123-yang/dog-and-arm/tree/7417fb903d87932d278b4fcebb6bbcebd76fd21c)，最新恢复提交为 [a1c4c605](https://github.com/kaiwen123-yang/dog-and-arm/tree/a1c4c6059fa2e93f182b656ae8736c3e16b5c31c)。新增的复核提交不倒填到这组计数。首次提交 2026-11-15，最后历史恢复提交 2026-12-13。11 月 282 次提交，12 月 1,208 次。日志和状态文件改动最频繁，恢复分支独有 417 次提交，提交数无法衡量科学进展。

| 证据 | 覆盖和验法 |
|---|---|
| 全历史 Git 对象 | 1,490 个提交、21,500 棵树、26,762 个文件对象。合计 49,752 个，解包内容 12,138,900,215 字节。在本机和 D54 的现有仓库间互补，补取 2,111 个缺失对象后逐字节重算 Git 对象 ID 和内容 SHA-256。最终本机 31,134 个，D54 18,618 个，未读对象 0。完整克隆可使用 [verify_objects.py](verify_objects.py) 独立验证 |
| 各顶端的文件 | 按路径与对象组合去重 20,821 项，内容去重 20,022 项。含 1,064 项 Python、302 项 Markdown 和 14,896 项 JSON。重点语义核查交接、控制、裁判、模型、队列、恢复及回执。逐字节校验不等于人工逐行理解每个历史版本 |
| 视频 | 1,316 个不同 MP4 均有匹配的 SHA-256 和帧数记录，共 529,064 帧。前 1,300 个复用[原解码登记](../iros_20261212/review/video_history.json)，本轮完整解码 [16 段 IROS 视频](films.json)，17,070 帧，编码时长合计 782.88 s。抽看关键帧并用原始日志定时，未逐帧观看全部历史影片 |
| 旧 Release | 初始 544 + 23 项，逐项核对 ID、状态、长度、SHA-256 与来源。未重新下载所有历史权重。MM07 首尾各一次实取验证，不能称全部重新恢复 |
| D54 | 直接检查运行根和进程，D004–D006 三个 status、writer 日志、958 对签发与结果摘要、原始 seal 程序复跑。复核旧 MM10 回执、早期场景、分支、模型和训练依赖。未把整台机器的原始训练集上传到公开仓库 |

## 2. 各轮计数

| 轮次 | 单写者回执 | 原生 2 ms 子步 | 优化更新 | 内容 |
|---|---:|---:|---:|---|
| [D004](https://github.com/kaiwen123-yang/dog-and-arm/tree/f4b79f5507c9636a18528af0fda0c188befd23fb/reports/iros_d004) | 252 | 4,309,658 | 43,008 | 210 条有物理步的任务、84 个模型。额外 preflight 目录不计一次签发 |
| [D005](https://github.com/kaiwen123-yang/dog-and-arm/tree/686562f2a25ce3cb04f872b9d9ea509d5f6ab101/reports/iros_d005) | 410 | 10,980,923 | 0 | 原 seal 分列 366 次从初态、340 个后缀、32 个新前缀及 20 个无载。使用冻结权重 |
| [D006](https://github.com/kaiwen123-yang/dog-and-arm/tree/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006) | 296 | 8,558,876 | 3,072 | 30 波含卸力附录，369 次从初态、179 个后缀、4 个新前缀、28 个无载、6 个新权重 |
| 三轮总计 | 958 | 23,849,457 | 46,080 | 只作资源记账，不能当作 958 个独立整程 |

本次 [D54 核验简表](server-audit.json)和旧 [D006 关闭记录](../iros_d006_review/review/close.json)一致。D005 和 D006 的计划生成脚本曾保存在桌面侧，执行端主要发布已签发 JSON 和运行代码。新增只读 [D005 生成记录](D005-plans.md) 32 份和 [D006 生成记录](D006-plans.md) 25 份，方便追溯默认值、变量继承与消融开关。D004 本地结果脚本对比发布版只看到输出文档名为“开发结果.md”或“results.md”的差异，结算以固定提交为准。私有会话身份和提交器不用于复算。

## 3. 只读复算

```bash
cd reports/iros_20261214
python -B verify.py
python -B design.py --check
python -B restore_trace.py --check
```

前两条分别检查已保存的逐案结果、评价分母和设计矩阵。第三条检查 Release 索引拓扑和 6,321 条逻辑路径，需在包含 scripts/mm08 的仓库中执行。[plot.py](plot.py)用 matplotlib 与 NumPy 从复核表重画图，可用环境变量 CJK_FONT 指定字体。

- [audit_native.py](audit_native.py) 读取 D006 的 jobs 子目录、原始轨迹、结果与计划，逐个核文件摘要和初态，重算 E2 许可差、带载峰值、首次实发差和释放风险。输出 [native.json](native.json)。这是对原生裁判结果及不变量的审计，未从每个原始状态重新积分。
- [compare_prefix.py](compare_prefix.py) 按同一根和动作条件比较不同阻力的首次传感差异，输出 [prefix.json](prefix.json)。[probe.py](probe.py) 只用已记录的 5 拍估力计算单条轨迹的三拍得分，输出 [probe.json](probe.json)。这三个程序默认只读既有 D006 运行根，亦可传入同结构的恢复根作为首参数，需 NumPy。
- [observer_check.py](observer_check.py) 依赖 D006 既有环境、MM09 原模型和上游运动学函数。复算时在该环境执行 Python，仅调用运动学，未调用物理推进。输出 [observable.json](observable.json)。估计重建使用观测和控制器返回的位姿，真实关节与门角仅在离线评分侧读取。相对固定闭门位置的投影只适用于起动诊断，不能作为门已经转动后的实际抓偏。
- [native.json](native.json) 内 start4、end5、last、before_unload 和 tick 系列向量按顺序为物理秒、门角度、三维距离 mm、切向/径向/竖向 mm、净力 N、站位 mm、航向度、门铰速度 rad/s。tick 取该控制拍之前的最后物理样本。图 D 使用 [observable.json](observable.json) 的对应拍运动学，因此与前一子步读数略有不同。空字段表示未发生、未到达或不适用，不能填零。
- [逐案历史](../iros_20261212/review/history_audit.json)与 [MM11 原计分板](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/results/mm11/SCOREBOARD.md)继续分开。文献命中表 [search.json](search.json) 只存标题、编号和检索参数。

## 4. 两个预发布如何取回证据

**[MM07、B0 恢复](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210)** 共 544 项、48,957,830,327 字节。前 144 批具备原始回读 SHA-256，其余 398 批为 GitHub 返回的摘要证明。已对 [main 总账](../../results/multimodal/mm08_20261210/storage/release-receipts.json) 修正至 542 组，逐个成员恢复仍对实际下载的整个 ZIP、清单和成员作校验。[恢复测试](restore-check.json)列出首批、末批的抽样文件。另两个 B0 卷是数值恢复依赖。

**[IROS D001–D006](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/iros-dev-20261212)** 现有 120 项、10,834,490,198 字节。旧 [source-index.json](../iros_20261212/source-index.json) 对应前 22 个分卷。新增 [d004-d006-index.json](d004-d006-index.json) 对应 96 个分卷。6,321 个来源包括 1,548 条 NPZ 路径、90 个估力检查点和 4,683 条运行 JSON 路径。按 SHA-256 去重得到 5,742 份不同内容和 579 个别名。索引另存于 Release 供独立恢复。使用既有标签，标签本身仍指向公共仿真基线，执行代码请用表中固定提交。

从仓库根恢复一条结果示例。只取相应分卷，验证整包和成员，不解压到原树，也不覆盖文件。

```bash
python -B reports/iros_20261214/restore_trace.py iros-d006-20261212/jobs/panel45_hi/policy/result.json retrieved/45.json
```

此路径已从远端实际恢复，SHA-256 为 `7972fd0d437bc21c8f6bb31b653d2e71a95d1164d19c0f9c14e168b01314d45d`，事件数 5，最大 TCP 距离为 5.000706574642907 mm。下载使用 [分段回读](../../scripts/mm08/recover_release.py)。在 AutoDL 上访问 GitHub 时使用平台官方学术加速。新卷按本地生成内容和 GitHub 摘要逐个核对，未对每卷再做整包下载。

## 5. 清理及现场边界

D54 的旧 MM07 5,180 个源文件此前已按回执处理，本轮未重复删除。对已结算 MM03–MM08 的部分仿真数组，用 XFS 自带的相同数据块共享功能，3,218 对处理后两侧 SHA-256、文件身份、权限与修改时间保持一致。共享区间共 4,009,484,288 字节，不等于实时净空闲增量。删除两份 12 月 3 日中断的无效 Git 临时包，共 246,472,702 字节，删除前确认残缺、无索引、无在用句柄且 Git 识别为残片。未删除有效 Git 包、源代码或研究数据。

D004–D006 轨迹仍被审计和复训直接引用。运行时 36 个序列化状态、渲染缓存、MM09 回放输入、上游训练集、唯一恢复卷和受保护模型留在服务器。未在 H 盘或本机增建归档。D54 旧发布器的网络错误保留，未重启或终止会话。以后以 GitHub 总回执与逐项恢复结果判定完成，不能仅以旧服务的 progress 字符串判断。
