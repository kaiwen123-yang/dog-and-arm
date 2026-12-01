# MM04 · D54 运行报告

2026-12-02T03:36:59+08:00 北京时间。B 同父暖启 24,000 次，C 序列监督 72,000 次；D 训练账已结算 10,223,616 个控制区间。已保留 4 条历史原轨迹视频。

从已有 C/D 开发逐案记录读到 0/336 个完整成功，单案最多 0/12 个有序事件。
目标时间为北京时间 12 月 2 日 22:00。实际收束取决于登记的条件续段、独立确认、正式评测和发布。[按当前工作量估算](../results/multimodal/mm04_20261201/F/performance/eta-live.json) · [生产吞吐实测](../results/multimodal/mm04_20261201/F/performance/production-comparison.json)

[第二轮生产吞吐及资源实测](../results/multimodal/mm04_20261201/F/performance/round2-production-comparison.json) · [B 同权重轨迹对照](../results/multimodal/mm04_20261201/B/collector-performance-v2.json) · [优化更新数值复核](../results/multimodal/mm04_20261201/F/performance/optimizer-parity/production.json)

E 的有限配对已结束，H8 和 CF32 未达到已登记的接入条件。D 主矩阵继续 M-BC 与 M-RL，M-RL-WM 记为未执行。

[第三轮 D 原生采集实测](../results/multimodal/mm04_20261201/F/performance/round3-production-comparison.json) · [同一物理回合教师核对](../results/multimodal/mm04_20261201/F/performance/teacher-round3/live-receipt.json)

局部工程参考实测（检查实际位移与转角）：v2.0-train 0/40、v2.0-dev 0/40、v2.1-train 12/16。

在 D54 的 r59 原条件，固定宽度 1 和 8 的三次独立执行分别得到 [[2, 1], [2, 1], [2, 1]]。完整轨迹的视频来自 MM03 保存状态。 [首处分歧逐案表](../results/multimodal/mm04_20261201/A/repeatability.json)

MM03 保持 r104 暂停。历史 r59 H9/1702 在一次 pull25 达到 10/12，首败为撤底盘。硬件运动命令为 0。

## 结果和恢复

- [详细计数和最近调度状态](../results/multimodal/mm04_20261201/status.json)
- [已完成的逐案记录](../results/multimodal/mm04_20261201/cases.csv)
- [运行清单和启动命令](../results/multimodal/mm04_20261201/manifest.json)

D54 大资产根目录为 `/root/autodl-tmp/mm04-20261201`。每个回合的物理步、前缀身份和失败原因独立结算。状态文件另列优化器、模型、恢复分叉与在途任务，预留量不计入实付。
