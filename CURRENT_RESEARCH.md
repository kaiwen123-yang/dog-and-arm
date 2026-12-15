# 当前研究决定与交接

[长期研究与 IROS 的问题定义、归因与验收边界](reports/iros_20261215/research_questions.md)

2026-12-15，北京时间。有效范围为 dog-and-arm。后续以用户最新决定和 main 中对本页的更新为准。分支内的历史启动说明只表示该分支当时的状态。

## 用户已确定

1. 当前暂停训练、新仿真和旧队列续跑，先把问题梳理清楚。用户最关心的是抓稳把手后，机器狗和机械臂能否同时改变位姿，共同完成推门、拉门和主动关门。驶近、停住后伸臂和最后退车需与带载运动分开看。
2. 近期以 IROS 为先，同时保留面向长期多模态移动操作的研究。既有 80/20 是研究重心，不能当作设备占用指标。当前不做实机动作。
3. 每完成一件小任务就记录、提交、推送并回读，含理论、失败、反例与纠正。当日写入北京时间日报，标明依据、命令、版本、分母、限制和提交位置。切换方向时同步修改此页，写明变动理由和证据。没有新证据或用户新指示时，保留现有决定。
4. 若以后获准恢复实验，用可恢复的 tmux 队列，不设整批墙钟截止。D54 上先查已有任务与实际余量，不抢其他项目的显卡。GitHub 使用 AutoDL 官方学术加速。已核验且无依赖的冗余文件按项目规则处理，不在 PC 或 H 盘重复打包。

## 12 月 15 日补充 · 先把联动基线做稳

用户已确定先建立能按预期运动的稳定基线，再讨论模块创新。优先解决抓住把手后机身与机械臂如何同时改变位姿、何时必须动身体、怎样证明协同有用。具体算法与新验收协议仍是提案，当前不启动训练或新物理实验。下一次接续先读 [基线设计与验证顺序](reports/iros_20261215/baseline.md)。旧 117 项不作为下一步自动启动项。

## 16:34 更新 · 训练暂停，已发的原站对照自然结算

用户短暂授权物理测试与独立对照训练并行，随后再次暂停训练。新训练未启动，无新增模型或更新。新根 /root/autodl-tmp/iros-mobile-20261215 的 6 条旧 P6 参考测试已自然结束，原站 5/6，原三条重放完全复现。没有实测新的联动控制器。独立放手检查另计。新实验不自动续跑。当前仅用既有记录梳理研究顺序，优先建立看得见、测得准、可复现的联动基线。

## 能复查的状态

| 事实 | 证据 |
|---|---|
| 12 月 14 日矩阵 684 条，另 52 条前置，均已结算 | [执行终态 cfce7c62](https://github.com/kaiwen123-yang/dog-and-arm/blob/cfce7c62e5b7ada2cf53b0f2cc0b4a22f7a34ec1/reports/iros_20261214/coordination/run/complete.json) |
| 12 月 15 日 4 条基线一致性、6 条同摘要复演、27 条拉门，余 117 条未运行。11:29 复查 HOLD，活动进程为空 | [逐案索引 ed4a53e1](https://github.com/kaiwen123-yang/dog-and-arm/blob/ed4a53e1918b58ccc4fe9fba458c7bd4c01e7b70/reports/iros_20261215/stopped/index.json) |
| 原站姿态修正有局部收益。六条昨日 GE 复演中，开门采样 11,652 个时刻四轮目标速度都为零 | [运动与控制报告](reports/iros_20261215/coordination.md) · [数值](reports/iros_20261215/wheels.json) · [下载后离线看](reports/iros_20261215/motion.html) |
| 原站试验尚未证明主动移动协同。60° 拉门四种方法各 1/12，唯一成功为同一无外载起点。恒载 0/24 | [原始对照复核](reports/iros_20261215/mechanism.md) |
| MM10 纯学生从头完成 0/4,224，不能和特权教师或混合链路合并 | [历史全表](reports/iros_20261215/early.md) |

D54 的 /root/autodl-tmp/iros-causal-20261215/status.json 中 27/36 和 pending=9 只描述局部拉门阶段。持有 37 份回执，调度退出 143 属人工停止。禁止把剩余条目当作自动恢复依据。旧 MM10 的日报与发布进程不能视作在训练。

## 仍是提案

保留原站成绩。单列移动操作协议，把底盘前进与转向、腿部支撑姿态、机械臂、腕姿、夹持和门弧进度放在同一时序下。先回答什么情况下固定站位够不到，怎样让身体移动后手臂仍有双向纠偏空间，怎样从同起点对照证明收益。尚未确定最终控制器、奖励、移动走廊尺寸、关门标准或论文结论。[设计及反例](reports/iros_20261215/coordination.md) · [文献](reports/iros_20261215/papers.md)

## 本轮关键提交

[起始核验 9601c66e](https://github.com/kaiwen123-yang/dog-and-arm/commit/9601c66e99c60b96f6499e28da32cbe13bd1a2ed) · [历史重算 d6f5fb71](https://github.com/kaiwen123-yang/dog-and-arm/commit/d6f5fb71569ba74530f344c93df12364f5aebf17) · [暂停 9a2a8f1b](https://github.com/kaiwen123-yang/dog-and-arm/commit/9a2a8f1b1bd53de3f13e7ff94029d3efe895999d) · [逐轨迹分解 6053f78a](https://github.com/kaiwen123-yang/dog-and-arm/commit/6053f78a868b7cc14f561078c7e04892b2f62a4c) · [报告 e4a94ca3](https://github.com/kaiwen123-yang/dog-and-arm/commit/e4a94ca31370e448f2b478c1a4dabb4a062d1199) · [当日日报](logs/daily/2026-12-15.md)


