# 12 月 15 日晚第二次全仓盘点

输入为 [main b2184fee](https://github.com/kaiwen123-yang/dog-and-arm/tree/b2184feeee2113142f57daafd4f4b5ef7a49301c) 与 [高阻原始树 a5f0952e](https://github.com/kaiwen123-yang/dog-and-arm/tree/a5f0952e902685eb34f3a678d927ac465cc48936)。核验时刻早于本次新增报告。所有数字固定在 [21 个引用](remote.tsv)，不随 main 后移。[可复核的计数和摘要](inventory.json) 按对象去重，不把不同分支相同内容多次累加。

| 范围 | 核验与边界 |
|---|---|
| 19 分支、2 标签 | 从 11 月 15 日 [2ce7916a](https://github.com/kaiwen123-yang/dog-and-arm/commit/2ce7916a) 开始，1,781 次提交、23,654 棵树、30,331 个文件对象。55,766 个 Git 对象共 13,195,739,764 字节。34,153 本地、21,613 D54，两侧从已有对象库解压，核 SHA-1 与内容 SHA-256，缺失 0 |
| 所有引用顶端 | 去重 23,196 个文件对象，1,327 个内容不同的 MP4。视频语义复核集中在关键对照。逐字节核验不代表人工理解了所有源码行、所有历史视频帧或模型参数 |
| [恢复预发布](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210) | [544 条](476503110.tsv)，48,957,830,327 字节。B0 两卷与 MM07 的 542 卷。恢复对象不能代替全部训练输入 |
| [IROS 预发布](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/iros-dev-20261212) | [120 条](479398782.tsv)，10,834,490,198 字节。父记录、RZ、transfer 共 11 卷，D001 至 D006 分别 2、7、2、11、47、38 卷，另有两个内容索引。Git 标签指向 377938e5，不是 D006 控制器版本 |

## 读法与复查

- [早期全表](../early.md) 与 [12 月 14 日算法复核](../mechanism.md) 分别覆盖 P0–P6、B0、MM01–11、D001–006、COORD。此前主线与执行分支指针差异按本次引用重查，COORD 目前指向 cfce7c62。相较上午新增 causal、follow、pull90、high 四条执行分支。不可只读 main 判断是否有原始数据。
- 对现有本地部分克隆执行 git ls-remote --heads --tags 和只取提交及树的 fetch。以 [scan.py](scan.py) 传入本地 Git 仓库路径，对缺少的 Git 对象通过 SSH 使用 D54 已有对象库，不新建历史镜像。再以 [inventory.py](inventory.py) 传同一路径，核对可达闭包与扫描结果集合相同。中间 coverage.json 可再生成，最终集合摘要见 inventory.json。脚本依赖对应机器已有的仓库与 SSH 配置。
- Release 从 GitHub API 逐页读取编号、文件名、字节数、服务器 SHA-256、上传状态。664 项均 uploaded，原始 TSV 行尾不同，逐条字段及规范排序摘要与上午相同。两份清单合计 59,792,320,525 字节，未重复下载解压全部 ZIP。未读取 GitHub 不可达的已删对象。
