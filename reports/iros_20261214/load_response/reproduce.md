# D54 复算与执行约定

本批试验的研究代码固定在 [0eee0e9c](https://github.com/kaiwen123-yang/dog-and-arm/tree/0eee0e9c9f58fb02145a6cdf0dfc5808adfc606d/reports/iros_20261214/load_response)。[运行清单](manifest.json)只包含仿真假设。完整结果见[实测](results.md)。近期试验只用 D54，当前工作机负责版本管理。没有新的后台定时任务。

## 只读检查

从含本目录的完整修订版在 D54 运行以下命令，或在本轮运行根的 delivery 目录执行。检查只读结果和协议，不发任何机器人动作，不进行物理积分。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/autodl-tmp/.mm04-py312/bin/python -B verify_delivery.py
/root/autodl-tmp/.mm04-py312/bin/python -B test_protocol.py
```

`verify_delivery.py` 检查源摘要、各组分母、事件、祖先状态与实发命令前缀、扰动积分、分组表、作用差与图。`test_protocol.py` 在 D54 检查 7 项不变量，包括控制开关、禁止提前看未来传感值和成对外载的撤去时刻。

## D54 原运行身份

- 运行根 `/root/autodl-tmp/iros-push-dr-20261214-1822`，tmux `dog-arm-push-dr-1214`。主队列 `src/dispatch.py` 只在该根内写入结果。`logs/dispatch.log` 记录每项结算。`complete.json` 由原生进程完成全部检查后生成。
- 上游 P6 取自 `/root/autodl-tmp/dog-and-arm-mm10-replan` 的 377938e5。对需要的每个源先以 Git 对象 ID 匹配，再把少量源和配置放在隔离目录 shadow。共用已有的 D54 `dog-and-arm-mm06-obs/assets/converted` 网格。控制器不修改既有源目录。对应文件摘要见 [P6 来源](p6-sources.txt) 和 [派发源](pilot-sources.txt)。
- 环境为 Python 3.12.3、MuJoCo 3.3.0、NumPy 2.5.5、SciPy 1.18.1 和 PyYAML 6.0.4。运行前检查 D54 原任务、磁盘、锁和进程身份。`launch.sh` 使用 SCHED_IDLE、ionice idle、单线程和空 GPU 列表。主队列最多 5 个原生 CPU 工作器。资源紧张或出现 HOLD 时等待，已签发项目自然结束。无整批墙钟截止。
- 运行目录中的 `check`、`rows` 是原子 JSON 回执，`tmp` 只用于短期 P6 自带 CSV。`baseline.json` 是原始名义控制器结果。`controls.json` 是安装测试接口后的名义对照和九项附加检查。`trials.json` 为单独的 128 次随机化组。带载轨迹完整内容未随摘要保留。`delivery` 内为复算所需的文件。
- 批次规模、命令和顺序由 [dispatch.py](dispatch.py) 控制。`src` 下的物理程序和清单自签发起冻结。`effects.py`、`interaction.py`、`plot_panel.py` 等只读分析不向控制器传递任何结果，全部在 D54 上执行。

## 避免重复发令

已完成的运行根不重新启动。若需要不同负载设计或新策略，建立独立研究版本和独立根，记录源、环境、权重和新的随机化状态。正式盲测不得复用这里的八个开发起点。恢复中断任务前先确认没有原进程或遗留活动子进程，核实 pending 文件及对应付账。运行脚本的文件锁和已结算摘要检查不代替现场进程核对。

来源链接采用固定提交，现行项目入口仍为 main。未更改四至六轮的原运行树、MM10 账本及其他项目的 tmux。
