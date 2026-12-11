# D54 补传和清理

本次核对 [main 的迁移回执](https://github.com/kaiwen123-yang/dog-and-arm/blob/6de6b7da0b6ddc639dceb431a87df671fd444afc/results/multimodal/mm08_20261210/storage/release-receipts.json)、[Release](https://github.com/kaiwen123-yang/dog-and-arm/releases/tag/mm08-recovery-20261210) 与运行分支的 [MM09 待核清单](../reports/mm09_20261211/unpublished.csv)。仓库公开，允许发布本项目可公开的仿真实验成果。排除连接信息、个人资料、受限制的原始材料、其他项目、环境和凭据。没有连接 D54，本次现场补传、删除和释放的新增量均为 0。以下是现场执行约定。

### 已核清的差额

| 项 | 当前已知 | 到现场做什么 |
|---|---|---|
| MM07 中间权重 | 542 批 5,180 个。144 批的 ID、状态、名称、字节数、组清单、历史回读 SHA 和 GitHub 当前 digest 一致。历史已删 4,761 个，逻辑 12,708,896,196 字节。另 2 个资产为历史 B0 恢复卷 | 剩 398 批、419 权重、35,958,026,729 字节。不要向运行分支中旧的已迁数回退。先查现场新进度和正在写的批 |
| MM09 影片与波形 | 744 条影片回执，248 对原件在 batches。其余按任务名缺 496 组，48 份波形有相同摘要；余下 448 个波形再去重后 398 个不同摘要 | 496 部影片和 398 份波形为候选。再查其他 branch、Git 对象与 Release。优先 estimated-0018、完整和异常案例。映射文件与资产一同发布 |
| 其他运行资产 | 附件估计 MM03 至 MM07 约 959.5 GB，是历史盘点口径 | 重新统计实际存在、硬链接、共享依赖、唯一摘要、已上传和缺失。不能把目录容量直接当可删容量。不要动 H 盘、其他机器和 NX |

### 只读复核入口

在有 git、gh 且能读 D54 的运行工作树执行。两份临时文件只是元数据。完整现场盘点用原 [mm08_inventory.py](../scripts/analysis/mm08_inventory.py) 与运行队列、训练输入、活跃句柄联合判断。

```bash
set -eu
umask 077
git fetch origin main
ledger_dir=$(mktemp -d)
git show origin/main:results/multimodal/mm08_20261210/storage/release-receipts.json > "$ledger_dir/receipts.json"
gh api --paginate --slurp 'repos/kaiwen123-yang/dog-and-arm/releases/476503110/assets?per_page=100' --jq 'add' > "$ledger_dir/assets.json"
python -m scripts.mm10.storage_check "$ledger_dir/receipts.json" "$ledger_dir/assets.json" --jobs /root/autodl-tmp/mm09-20261210/jobs
```

[脚本](../scripts/mm10/storage_check.py) 是只读的，检查旧组和当前远端的一致性，按需核对 D54 影片和波形。当前 [结果](../results/planning/mm10_20261211/storage.json) 中 scanned 为 false。若旧发布程序已换为仅摘要的新回执，先按新 schema 单独核对，不能改写历史的 readback_sha256。

### 执行顺序

1. 读 tmux、GPU PID、进程启动身份、读写句柄、mmap、磁盘、队列、日志、未结发布事务。显存、内存与磁盘分开。只允许用本项目确认闲置进程自己的退出机制释放显存。不得停止活动实验或清理系统缓存。旧迁移只允许一个写者，先完成已开始的事务。
2. 保护 MM06-OBS 的 F/frozen 和 B/full 四套模板、MM07 模型与归一化/优化器及恢复依赖、A1702 的 65536 与 524288、MM08 的最低保护 122 项、E0-wide、5,000 轨迹及路径/inode 校验、MM08 旧学生和代表样本。保护 MM09 的 split 和锁、原生模型、运动学、所有在用 deploy/resume、cohorts、clean/entry 快照和数据、DART、DAgger、sensors、motion、未核视频、逐案账本及恢复链。按实际运行扩展保护清单，解析软链接和跨版本引用。保护项中应补传的仍然上传，保留服务器依赖。
3. 按文件 SHA-256 和大小唯一化。对已在 Git 的文件核对固定提交实际 blob 内容，不能把分支名称、SHA-1、LFS 指针或结果表中的哈希当作文件本体。旧 MM07 未完成组复用既有组、确定性 ZIP 与事务日志，避免拆成第二套。优先释放已证实可删副本。新大文件单独采用适量分卷，每件低于 1.9 GiB，每个 Release 少于 1,000 件，按卷登记成员路径、字节数与摘要。只生成必要的传输件，不做本机镜像或二次归档。
4. 上传后查询 GitHub 对应仓库、Release、asset id、state、size、digest。比对资产 sha256 和本地封卷摘要，并验证卷内成员。无 digest 时才针对该对象下载一次校验。相同名称不同摘要保留并记录冲突。旧 [ship_client](../scripts/mm08/ship_client.py) 是 Windows 中继，使用 msvcrt，且每包回读；[ship_server](../scripts/mm08/ship_server.py) 按原回读凭据验证。若改为摘要路径，使用新凭据类型和双端验证，禁止伪造已有 readback_sha256，不能删掉旧安全检查或让同批两个进程同时推进。
5. 提交并回读资产映射后，在项目独占写入条件下复核未被引用、无打开句柄、非保护项、路径、设备、inode、修改时间、长度和摘要没有改变。通过的无用源件逐件立即删除，保留映射；不通过则记录原因并跳过。没有上传确认的原始数据即使可重建也保留。停止重复复制、H 盘回档、无事重压和复制到个人电脑。
6. 单路低优先级上传。实验因空间阻塞时优先处理已核验可删项。补传、已存在、保留、删除、失败、未读、文件实际逻辑字节、磁盘净变化分列。未达到可恢复条件的不能以释放空间为由删除。新实验发布不要依赖旧迁移全部完成。

[GitHub Release 限额](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) · [资产 API](https://docs.github.com/en/rest/releases/assets)
