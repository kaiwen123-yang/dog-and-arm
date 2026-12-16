# D54 轮腿臂队列与复核入口

北京时间 2026-12-16。独立运行根 /root/autodl-tmp/iros-factor-20261216，执行分支 [codex/iros-factor-20261216](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-factor-20261216/reports/iros_20261216/factor)。旧 HOLD、MM10 与其他任务保留。基线程序用 P6 原生 MuJoCo 3.3.0 的 2 ms 积分，单进程单线程，CPU 空闲优先级。新实验禁止访问 GPU，独立几何计算和 EGL 渲染在 GPU 空闲时执行。没有学习器更新或实机命令。无整批截止。

| 执行部分 | 新物理次数 | 启动及核验 |
|---|---:|---|
| 主因子矩阵 | 174 | 6 次原样复演，23 + 145 次同手端干预，再复用见过的 56 条组成 224 格。16:22:28 结算 |
| 高阻手端 | 63 | 4 次回放、20 条单因素和组合干预、39 条其余已见条件。16:33:37 结算 |
| 中段助力 | 54 | 403 上 12 条开发选型，余 42 条回归。16:39:24 通过回归 |
| 载荷与机身决策 | 484 | 4 条逐步等价及 8×60 开发，涉及 3 个任务、24 个母起点、5 种方法和 4 种外载 |
| 新扰动迁移 | 192 | 独立 48 个母起点、2 种机身方案与 2 种手端方案。仅已知门型的无额外外载高阻拉门。首次启动因 JSON 将选中的参数元组读回列表，冻结哈希、逐件输入及序列化结果相同，未发任务。改由 execute_transfer.py 规范化元组后核验原登记并运行 |
| 动态手端干预 | 96 | 8 个原开发拉门起点 × 4 种外载 × 3 种手端。旧固定路径的已有 32 条另复用。手端沿基座固定计划移动。该组不参与原载荷主要比较 |
| 709 单例事后诊断 | 6 | 比较机身驻车与联动，以及关闭高阻支路、固定相同时刻触发、持续检查抓深三个分支。见[独立诊断](gate709.md) |
| 总执行预算 | 1,069 | 包含复演和调参，不能合并成一个成功率 |

## 成果和行为边界

[配对实测](analysis.md) · [手端诊断](middle.md) · [三段实测视频](movie/README.md) · [站位筛查](geometry.md)。[第一版组合及中段候选统计](matched_summary.json)只取旧 43 个拉门。初始报告漏掉文件名为 nominal 的 40 号，修正为从基准 ID 取完整后缀，已加 43 条计数断言。原手端整程 41/43，连续 39/43。抓深、重叠和末段辅助后均为 42/43。加入 mid04 后两项均 43/43。确认前全是开发证据。禁止将 mid04 的单门无外载成绩替换成五策略外载结果。

动态试验沿用冻结手端，专门比较机身控制。观察到持续后渐撤的部分前拉条件在约 10° 就因总夹偏超限中止，而静态手端的中段辅助尚未有机会生效。追加 [react.py](react.py)，三种手端为 mid04 原样、额外的早期抓深、抓深和有延迟的估力联合反馈。按已完成的 2 ms 位姿估计轴向滑出趋势，在约 18° 前逐渐加强参考，18°–28° 渐退，最多 2.7 mm。与回正脉冲错峰。估力为已完成的 20 ms 动力学窗口，世界 X 方向只适用于这里的门侧和前段。使用已知把手和工具姿态，尚非纯机载估计。额外试验在观察过首批受阻失败后设计，须独立统计撤力和反向是否新增退化。

## 自动接续和状态

- 主因子自动调用 analyze.py，随后用 load_dev.py 运行开发组。中段、手端和迁移的任务使用不同 ID、状态及写锁，迁移必须等手端和中段完整结算。不同任务池按 cgroup 实占、磁盘、内存和压力控制发令。不同池可能在切换时短暂重叠。不修改旧根。
- 运行根 status.json、hand-status.json、mid-status.json、transfer-status.json、react-status.json 是各自当前波次。重启前检查对应 tmux、PID、日志及回执，禁止根据局部计数重复发令。旧任务保持暂停。若需要暂停本轮，在新根设置 HOLD 即停止新发令，已发条目自然收尾。
- [自动分析](report.sh)针对新波次运行 load_audit.py、summary16.py、dashboard.py。闭合前要求所有计划、逐案 3 个数组、源码和计数相符。delivery/closed.json 生成后物理部分才算结清。[增量发布](publish_remote.py)在成功回读后更新 .publish/state.json。发布使用 /etc/network_turbo，核心数据按数组摘要去重，不重新打包旧资产。自动发布只更新执行分支，主线的文字说明是写作时快照。
- 读取[逐案索引](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-factor-20261216/reports/iros_20261216/factor/index.json)、[动态载荷报告](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-factor-20261216/reports/iros_20261216/factor/delivery/load_report.md)、[手端与迁移](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-factor-20261216/reports/iros_20261216/factor/followup.md)及[交互页](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-factor-20261216/reports/iros_20261216/factor/result.html)。报告按已核验组发布，未齐项不填 0，执行完成、离线审查、增量推送有先后。
