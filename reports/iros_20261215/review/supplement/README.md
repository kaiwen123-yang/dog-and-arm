# D54 小文件补交与去重索引

取自 12 月 15 日已结算的项目运行根和早期 MM04 传输暂存区。所有原有同内容 Git 对象不重复提交，快照只供追溯。这里的源码加 .txt，避免被误用为当前程序。不要运行其中的历史推送脚本。

- [MM04 早期暂存](mm04-staging) 中有 11 份同名脚本不在起始快照的全仓 Git 对象内，保留原字节，不替换正式 MM04 工作树。该目录原有 24 件，另 13 份已存在。
- 12 月 15 日的 anchor、causal、follow、mobile、pull90、high 等目录补入原始运行控制台、若干历史发布脚本、结束状态与辅助校验记录。含控制器来源不符时主动中止的 [原始错误](iros-causal-20261215/logs/source-error.log)。这些日志没有产生额外科学样本。
- [中间版 90 号视频](iros-pull90-20261215/pull90_final.mp4) 虽然文件名带 final，[当次日志](iros-pull90-20261215/logs/cnmovie.log) 说明使用的是 switch 版。正式视频与控制版本看 [90 号报告](../../pull90.md)。另有这一帧预览和两张名义推拉预览。
- [阶段对照](aggregates.json) 将 50 份阶段合并结果内的 464 行逐字段同 D54 原始单案回执比较，相同才替换为按原顺序列出的 ID，保留各自的阶段、时间、版本等元信息。回执按分支 [causal](https://github.com/kaiwen123-yang/dog-and-arm/tree/ed4a53e1918b58ccc4fe9fba458c7bd4c01e7b70/reports/iros_20261215)、[follow](https://github.com/kaiwen123-yang/dog-and-arm/tree/52a0abf07efcf6bd074435f91f734b1430bee116/reports/iros_20261215)、[pull90 及 high](https://github.com/kaiwen123-yang/dog-and-arm/tree/a5f0952e902685eb34f3a678d927ac465cc48936/reports/iros_20261215) 查找。相同物理数据沿用原索引的去重引用，不再制作压缩卷。
- 这份清单针对核查中发现的历史源码、视频与运行记录。大型视觉训练集、原始可恢复状态、缓存及其他项目数据不据此认定为已入库。
