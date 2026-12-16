# D54 队列、证据和交接

D54 独立根目录 `/root/autodl-tmp/iros-dynamic-20261216`，关门积分来自 `/root/autodl-tmp/iros-close-20261216`。2026 年 12 月 16 日北京时间 18:25:51 开始执行。IROS 物理开发与长期研究分开。未启动模型训练、实机动作或旧的待办队列。沿用官方学术加速。旧根及 HOLD 保留。

[原始分支](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic) · [自动更新的研究结果](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic/extra/overview.md) · [同起点复核](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic/extra/mechanism.md) · [发布回执目录](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-dynamic-20261216/reports/iros_20261216B/dynamic/delivery) · [主线日报](../../logs/daily/2026-12-16.md)

**本轮已结算。** 18:25:51 开始，19:49:00 完成最后一项物理执行。核验覆盖全部 1,394 次和 37,739,277 个物理步。[数据提交](readback.json)与[最终发布确认](acknowledged.json)已回读。执行分支共 89 次增量提交，全部带日报。服务器中本轮的 tmux 会话均已正常结束。自动汇总页保留在最终读回之前生成的内容。

## 先区分三个计数

1. **已出回执**指物理调用完成且已落盘。包括提前失败、复演和同一母起点的多个后继。不含构造时报错、未接收的运行、回放渲染或只读后处理。
2. **已配对**要求比较组齐全并通过校验。六方法每批 72 条，三种任务各一个起点。只有完整批次写入主表。新样本仍属于开发分布。
3. **已发布并核验**要求远端引用、该提交的内容和数组摘要相符。发布程序先生成本地提交，推送后核对 GitHub 分支头。传输中的提交可能只存在于服务器。最终核验不依靠网页显示的文件数量。

| 计划 | 新物理执行 | 统计位置 |
|---|---:|---|
| 复演 6、已见 48 对延长监视 | 102 | monitor.done.json 与 replicate 验证 |
| 等价复演 10、新控制先导 6、补齐 92、六方法 576 | 684 | program.done.json。先导的四个前拉直接复用 |
| 第二代抓深、预紧和机身许可 | 96 | second.done.json |
| 主动关门及扰动前缀 | 178 | close.checked.json。含 20 条前缀和 158 条分支 |
| 关门换估力、外载、速度反馈 | 36 | shock.checked.json 和 soften.checked.json |
| 单向跟随及平面让位筛选 | 15 + 19 | surge、admittance_v2 |
| 新起点平面让位开关及单项消融 | 64 + 64 | xy_panel、components。两组基准复用 |
| 释放诊断及新晚到载荷 | 104 | handover。复用 920 的原 4 条 |
| 位置指令分步执行 | 32 | substep。复用平面让位的 64 条 |
| **总计划** | **1,394** | 主索引 882，关门 214，额外开门 298 |

上一轮的 [1,069 条](../iros_20261216/README.md) 与本轮分开。[几何研究](geometry/README.md)重算旧帧，[500 Hz 复核](brake/README.md)和曲线只读历史，不另加物理次数。

## 在 D54 只读查看

```bash
cd /root/autodl-tmp/iros-dynamic-20261216
date -Is
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command}' | grep 'dog-iros-16b' || true
cat status.json .publish/state.json
for folder in receipts extra/{surge,admittance_v2,xy_panel,components,handover,substep}/receipts
do
    printf '%s ' "$folder"
    find "$folder" -maxdepth 1 -name '*.json' -type f | wc -l
done
tail -n 3 logs/dispatch.log
tail -n 3 logs/rollup.log
tail -n 3 logs/publish.log
for file in delivery/closed.json extra/summary_done.json terminal.json acknowledged.json
do
    if test -s "$file"
    then
        cat "$file"
    fi
done
```

## 无人值守执行顺序

以下 tmux 名均带前缀 `dog-iros-16b-`。单项完成会正常退出。无整批时间截止。每次物理内的超力、夹偏、碰撞、失握和阶段超时判决仍然生效。

- [dispatch](dispatch.py) 以 [冻结输入](registry.json) 顺序推进。每批依据 CPU、内存压力、磁盘和 HOLD 调节并发，主池上限 16，空闲调度优先级。CPU 繁忙时缩为 1–4 路，若超出内存或 IO 保护条件或可用空间不足 60 GiB 则不再派发新任务。初版派发在共享 CPU 繁忙时曾降到零，确认在途任务完结后只更换调度层。已出具的回执重新核验，未重复运行。MuJoCo 使用单线程 CPU 进程。GPU 用于独立的几何候选分析，未占用其他项目的训练进程。
- monitor、second、xypanel、xyreport、components、handover、substep 和关门程序分别使用独立的工作目录或文件锁。计划冻结源码摘要。HOLD 作用于派发边界，已经开始的单项或小组可运行到边界。当前已完成的组不得再发。
- [audit](audit_cycle.py) 按完成批次刷新主对照、手端对照及离线交互页。关门原件用硬链接接入，先校验数组。最后逐项复核主索引，生成 delivery/closed.json，覆盖 882 条主索引和早期 178 条关门。额外分组由各自的 checked.json 结算。
- [reports](rollup.py) 负责额外分组和[同起点复核](mechanism.py)。产生 extra/summary_done.json 只意味着研究汇总具备，仍需核实 Git 发布。
- [publish](publish_loop.sh) 调用 [发布程序](publish_remote.py)，在执行分支按回执增量提交并附当日日志。上游基础为 [086a96a3](https://github.com/kaiwen123-yang/dog-and-arm/commit/086a96a3cd4d0972f5dccf1cbf05ffeec8ff9822)。index.json 的数组路径可指向已继承的历史条目，查找时以仓库根为准。执行分支继承的部分克隆仍提示旧 B0 配置对象在本地缺失，未改旧树，新增结果按提交和数组单独核验。
- [seal](seal.sh) 取得发布锁后补传并运行 [最终读回检查](check_publication.py)。逐项核对提交里的回执、数组、机身决定、来源、主表与额外分组数。仅全部通过才生成服务器 terminal.json。网络不通可重复尝试。
- [receipt](finish_publish.sh) 将 terminal.json 的原始内容以 delivery/published.json 提交。该回执引用前一份已核验的数据提交，下一份提交仅包含回执及相应日报。核实父提交、文件内容、两条变更路径和远端头后写 acknowledged.json，避免回执无限递归。完成后可在发布回执目录查看 published.json。

## 恢复边界

先核对当前工作目录、tmux、进程、日志、状态和回执文件。不重启存活任务。若整机重启，按登记文件、已有回执和缺口恢复各自脚本。派发入口为 bash run.sh dispatch，同名任务未退出时不再执行。分析与发布分别为 audit.sh、rollup.sh、publish_loop.sh、seal.sh 和 finish_publish.sh。源码或计划摘要不符应先停止该分组并保留差异。原始数组、父级工作根和 Git 对象共享依赖，核验与后续实验仍需使用。没有额外创建归档包。
