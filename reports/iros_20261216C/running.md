# D54 实验与发布流程

任务根为 `/root/autodl-tmp/iros-progress-20261216`。前次两批执行根及已有 HOLD 保留。本轮只在 D54 实施 MuJoCo 控制仿真，模型训练和实机动作均为零。CPU 按空闲优先级单线程多进程执行，受并行课题影响时每组自动降低并发。GPU 用于重绘已记录的运动画面。没有整批墙钟时限。每回合原有超力、夹偏、支撑、超时、退离等条件均保留。

[GitHub 执行目录](https://github.com/kaiwen123-yang/dog-and-arm/tree/codex/iros-progress-20261216/reports/iros_20261216C/progress) · [自动对照表](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-progress-20261216/reports/iros_20261216C/progress/analysis.md) · [执行日报](https://github.com/kaiwen123-yang/dog-and-arm/blob/codex/iros-progress-20261216/logs/daily/2026-12-16.md) · [主线日报](../../logs/daily/2026-12-16.md)

北京时间 19:58:56 启动首组，21:14:30 最后一批执行结束，21:16 完成物理结果复核。首次尝试发布总表时，物理回执与总表分处两次提交，核验拒绝签发。已在检查程序中增加总表文件哈希一致性判断，只有远端确认的版本包含同一份总表才会签发。未放宽数组校验。执行分支共 92 次更新且均有日报。[已核验的数据提交](https://github.com/kaiwen123-yang/dog-and-arm/commit/a08ab1ef8a0d3ad685f816e0adbb71cf699909b4)后仅追加[发布确认及日报](https://github.com/kaiwen123-yang/dog-and-arm/commit/4a19becffb97aec7f6004f0e824c11fdc51c6f8b)。[GitHub 独立核对记录](remote.json)覆盖数据提交的 7,240 个文件条目与 23 个重点对象。

## 统计分母

| 阶段 | 次数 | 范围 |
|---|---:|---|
| pin | 6 | 906、908 固定路径和旧联合的同轨复演 |
| grip | 84 | 牵引与抓深恢复开发 |
| body | 320 | 已见及新起点的五种机身分配 |
| clamp | 53 | 21 个全精度参考、21 个去腿姿、8 个单项与 3 个保留参考复核 |
| seat、entry | 54 + 54 | 首拍不连续诊断和独立修正 |
| rotate、align | 2 + 50 | 首次接近失败及修正字段后的条件筛选和回归 |
| drive、join、admit | 70 + 70 + 32 | 进度牵引、附加回正与门控 |
| buffer、resume、reopen | 84 + 3 + 70 | 缓冲、张口累加诊断与独立修正 |
| test | 128 | 新 1401–1408 起点四法迁移 |
| shear、rest、split | 21 + 18 + 11 | 908 开发与完整旧面板、动作归因 |
| extra | 96 | 1501–1508 新条件三法比较 |
| mix、noInterp | 358 + 38 | 推门整合与去掉插值的补充控制 |
| 随机关门、位置退让 | 164 + 54 | 包括 2 项旧复演和同一握持分叉上的 4 种后继控制 |
| **全部** | **1,840** | 开门索引 1,622 条，关门分支 218 条 |

所有计数均为有物理回执的实际执行，包括失败、复演、同一起点的消融与实现诊断。未到达可落盘状态的异常不计数。三条张口累加记录和 54 条首拍参考不连续诊断均不计入算法优劣比较。重复调用并非独立样本。补充组有 26 条零插值行为直接复用，不再计入执行数。旧轨迹复核和视频不增加物理次数。

## 自动执行与复核

- [执行器](lanes.py) 和 [物理进程池](factor.py) 在派发前登记输入与源码哈希。在途任务使用各自名称和文件锁。已经存在的回执必须匹配原控制、输入和摘要才会跳过。回执与报告采用原子替换。独立 tmux 会话采用 dog-iros-16c- 前缀。资源条件不满足就等待，恢复后自动派发。原总计划及单独追加的诊断承诺在 [前三阶段计划](phases.json)、[908 触发后的补充](expanded.json)和[最后登记](total.json)中保留。
- [监视器](monitor.sh) 调用 [分组汇总](report.py)，按整批统计开门、关门、定参考与新起点迁移。成对结果须有对应回执。后台 [发布循环](publish.sh) 与 [增量 Git 程序](publish_remote.py) 使用 AutoDL 官方学术加速从 68708d46 派生独立执行分支。每次提交带当日记录，定期回读远端引用。主线保留代码、图表和交接。
- 原始索引 index.json 列出每个开门条件对应的快照、运动、接触数组相对仓库根目录的路径，可能指向继承的旧对象。同一数组不重复归档。decisions 记录额外决定，关闭门扇的记录分别在 extra/closing 和 extra/relief。若退让与原柔顺完全同轨，退让记录仅存退让量，原始轨迹按 reference 指向上一次物理原件。
- [发布核验](seal.py) 读取 GitHub 确认的提交，验证计划、接触与运动数组、机身决定、关门分支及日报。最后的 delivery/published.json 引用数据提交，再核对仅有发布回执与日报这两个变更。服务器上的 acknowledged.json 保留最后的远端提交号。执行目录中的 analysis.md 在最终发布之前生成，发布状态以实际回执和这两个提交为准。
- 旧部分克隆对 B0 的 contact_calibrated.yaml 可能报告本地对象缺失。这是继承对象，本轮未更改。新增对象用所在提交独立核验。服务器只清理已逐字节核验且后续不需要的 908 视频副本。实验输入、结果和共享 Git 对象要保留作复算与恢复。

## 可在 D54 只读检查

```bash
cd /root/autodl-tmp/iros-progress-20261216
date -Is
tmux ls | grep dog-iros-16c || true
cat .publish/state.json
tail -n 5 logs/report.log
tail -n 5 logs/publish.log
for f in delivery/final.json delivery/published.json acknowledged.json
do
    if test -s "$f"
    then
        cat "$f"
    fi
done
```

执行中可经 `tmux attach -t dog-iros-16c-status` 查看只读面板，按 Ctrl-b 再按 d 离开。各组完成后会自行退出，最终回执确认后面板也会退出。已结束的任务无需重新派发。
