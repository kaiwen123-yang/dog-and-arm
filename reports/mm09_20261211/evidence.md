# MM09 原片、物理波形和首个失败事件复核

2026-12-11 · 固定运行分支 [9cd6e559](https://github.com/kaiwen123-yang/dog-and-arm/tree/9cd6e559d0380c3669972cd0b83940a1f4270740)。MM08 对照取保存的仿真状态重放。这里的画面均为仿真结果，不能证明实机腕相机可见性或实际机械臂受力。

## 先看这四组对照

### 1　同一套估计与固定模板，成功、误交接和过早闭爪

![估计加模板三种结局](mm09-templates.jpg)

| 推送原片 | 画面和 2 ms 记录 | 可以得出的结论 |
|---|---|---|
| [estimated-0003](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0000262-0000301/film-estimated-0003-movie.mp4) | 推 25°。腕视由整段把手转为局部弯角，最后把手离开视野，整机退回。10.900 s 停稳，18.522 s 到达，20.794 s 抓持，34.852 s 开门，38.722 s 释放，59.670 s 完整结束。终角 25.064°，峰值 3.420 N | 在 engineering 面板从头走完 12 事件。另一例为 estimated-0018 推 15°，有回执但未在这批视频中。两案均为估计加模板、解析低层 |
| [estimated-0016](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006695-0006752/film-estimated-0016-movie.mp4) | 拉 15°。14 s 腕视还见整根把手，25.32 s 只剩把手顶端，夹爪从 90 mm 左右收至 24 mm，裁判一直为 0/12。全程真实站位误差最小 16.13 mm。TCP 在 25.306 s 最近仅 1.289 mm，27.602 s 一侧手指接触触发失败 | 能把夹爪伸到把手附近，同时会在站位尚未合格时贸然闭爪。单独优化最小 TCP 距离可能奖励错误时机 |
| [estimated-0058](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006753-0006825/film-estimated-0058-movie.mp4) | 推 15°。10.046 s 过停稳，17.666 s 最近 5.0812 mm。到 26.046 s 双指法向力为 2.75 和 2.57 N，门已转 8.522°，裁判仍在到达并超时 | 接触和部分开门都真实发生。全程没有进入 5 mm，更没有满足连续 60 ms，计 2/12。保留严判，另报双指时长与实际门角 |

128 个工程起点中，106 次控制器内部进入操作模板，94 次到终止仍未通过首个驶近事件。这 94 次的终止速度全部低于 5 mm/s，站位误差全部超过 10 mm，中位 34.785 mm。73 次属于操作段外碰门，14 次错碰手指或夹爪底座，7 次驶近超时。73 次中有 8 次 TCP 曾在 5 mm 内。终止时刻和首次切换时刻应分开，当前回执不能直接重建每次切换时的误差。

[控制器](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/scripts/mm09/vision.py) 在估计满足条件后置位 armed，未见回撤清零分支。虽然保存 station_handle，后续命令主要来自固定参考和关节跟踪滞后判定，把手估计没有直接驱动末端纠偏。[原生执行](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/scripts/mm09/native.py) 中记录的 switches 来自另一份 seq，不能据此推算 Observer.route 的真实切换时刻。下一轮应补记控制器的 route、armed、cursor、估计置信区间、把手相对 TCP 残差和首个回撤原因。真实站位与裁判只作旁路评价。

### 2　学生能移动，不能可靠地把手指放到正确位置

![同一起点替换臂控制与最近学生样本](mm09-paired.jpg)

- [原学生](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0001700-0001804/film-pilot-V1-A-c1-r0-test-0006-movie.mp4) 和 [教师臂加学生底盘](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0004946-0005050/film-pilot-V1-A-c1-r0-arm-0006-movie.mp4) 共享推 15° 的第 6 号训练起点，都从回合 8.62 s、已完成 2 个事件开始。17.10 s 画面中，原策略的腕视仍能看见把手弯折和门框，替换臂及夹爪后把手已经充满局部视野。原策略最近 18.223 mm，结束时退至 48.886 mm、夹爪仍张开约 90 mm。替换后 17.118 s 到达，18.520 s 抓持，评测止于第四事件。
- [最近的原始学生样本](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006985-0007055/film-pilot-V1-A-c1-r1-test-0014-movie.mp4) 在回合 18.002 s 最近 **5.0471 mm**。原片仅显示一位小数，看起来是 5.0 mm。168 ms 后腕视中把手迅速滑向画面边缘，18.170 s TCP 已距 33.986 mm，夹爪开度 89.68 mm，两指法向力均为零，其他部位碰把手，净门力 19.85 N。尚无停留和夹持证据。
- 在 pilot 干预子集，替换臂和夹爪后 181/224 新增抓持，替换底盘或强制保持各 0/224。该对照指向臂、夹爪和二者的时序。学生底盘仍按变化后的状态闭环反应，不能把回合后续的底盘轨迹视为完全相同。建议同起点再细分为只换臂、只换闭爪、换臂并保持原闭爪时刻，以及按相对几何误差触发闭爪。

### 3　拉门刚开始时，两类力峰要分别处理

![早期开门的力峰](mm09-contact.jpg)

- [hybrid-0069](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0003065-0003131/film-hybrid-0069-movie.mp4) 和 [visible-0069](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0005774-0005850/film-visible-0069-movie.mp4) 来自同一拉 25° 的工程起点。两者均在 17.236 s 到达、18.940 s 抓住，终止时仍为双指接触，门只转了 0.213° 和 0.223°。末两个 2 ms 样本分别从约 1.50 跳到 6.039 N、1.71 跳到 6.062 N。两种交接均复现，观察重点应放在启动拉动的末端运动和接触变化。最后一个样本刚过限，失败已终止，不能据此推断过载持续时间。
- [estimated-0001](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006695-0006752/film-estimated-0001-movie.mp4) 也是拉 25°，来自另一起点。24.412 s 抓持确认时已经 5.18 N，手指力约 5.84 和 0.78 N，26.082 s 达 6.027 N。这里应优先查预抓错位与接触偏载，和前两案的突然跃升分开做同状态回放。两指法向力相加并不等于净门力。
- hybrid 与 visible 合计 5 次失败集中于 3 个不同拉门起点，均已抓持且门角仅 0.21° 至 0.31°。建议先从启动前快照复放，记录每个接触对、接触点、法向和切向分量、夹爪开度、目标与实际 TCP 速度、铰链角速度。成对改变拉动加速度和预抓偏差，按原裁判比较峰值、越界、脱手和完整成功。任何额外延长只作诊断，不覆盖原始首败。

### 4　先验证站位估计，再讨论更复杂的感知融合

![平移真值干预和压力测试](mm09-navigation.jpg)

- 同一推 25° 起点的 [原估计](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0004167-0004366/film-E0-none-0031-movie.mp4) 在 18.840 s 站位仍差 62.22 mm，夹爪底座已碰把手。[仅换站位平移](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0004167-0004366/film-E0-xy-0031-movie.mp4) 9.030 s 停稳即结束。两者都没有评价后续开门。32 个配对起点原估计、只换平移、只换航向、两者都换，分别停稳 0、29、4、32 次。
- 只换把手真值得到 1/32。控制流未用这一量生成导航命令，但它与原估计的 16 个推门案例在 motion 和 sensors 文件上逐对摘要一致，16 个拉门案例逐对不同。第 9 号同代码的停稳结论也不同。原因仍需定位。先用同版本、同输入与同随机数重复对照，逐帧比较图像、网络输出、指令和物理状态的第一次分叉。不能据 0 到 1 的差异认定把手替换改善导航。
- [压力 0039](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0007764-0007867/film-reacquire-0039-movie.mp4) 的腕视到 32 s 仍能看见把手，站位误差 15.71 mm、航向 1.77°，未进入操作。64 次压力测试中 58 次驶近超时、6 次碰框，其中 2 次首个 2 ms 就碰框。保留总分母，另核初态几何及零动作对照。

## 证据覆盖与可复查性

- MM09 共 85 个回执目录、7,946 条尝试回执。744 条视频回执列出 223,394 帧，逐条关联原生回执、轨迹摘要、结果摘要、策略身份、情景、事件和失败原因。Git 中实际取到 **248 组 MP4 和 loads.npz**。逐文件重算 SHA-256、完整解码计得 79,578 帧，并逐案检查 1,586,421 个 2 ms 子步的波形长度、有限值、最近 TCP、5 mm 内累计时长和力峰。上面 12 段各抽看 3 个原片时刻，未逐帧人工观看全部影片。波形内累计时长不是连续时长，正式判据仍用 [judge.py](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/learning/multimodal/judge.py)。
- [发布程序](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/scripts/mm09/publish.py) 每批只取前四组且影片必须小于 20 MiB。其余 496 组、143,816 帧只有回执可查，不能据此认定原文件已上传或已丢失。运行目录另有一套 regression/0147，其两个文件分别和首批 film-replay-0147 完全相同，已去重。
- [未按任务名出现在批次树的 496 组](unpublished.csv) 的最后两列分别表示影片、波形是否与这 248 组中某一文件的 SHA-256 相同，1 表示有相同内容。496 份影片彼此不同，全部未命中。48 份波形可与远端复用，另外 448 份内部去重后还有 398 个不同摘要。合计 **894 个不同摘要** 要查其他远端对象及服务器。先核实同内容对象可恢复、补传真实缺失项、保留训练所需文件，再考虑删除。缩略图、回执和文件名均不能替代原文件。工程成功率和学生成功率应由物理回执统计，影片为按失败类型选出的样本，存在选择偏差。
- 原片由保存的仿真状态重渲染，25 fps，每帧间隔 40 ms。屏幕下方 TCP 为窗口内最小值，力为窗口内峰值，二者未必同一时刻。顶栏及事件计数使用决策前记录，最后一帧可能缺结束事件，文件尾以原生回执为准。渲染出的腕视也不代表策略实际使用了这帧图像。
- [MM08 三段对照](https://github.com/kaiwen123-yang/dog-and-arm/tree/6de6b7da0b6ddc639dceb431a87df671fd444afc/results/multimodal/mm08_20261210/videos) 在 main、登记和运行分支的文件对象一致。重新核对 MP4、motion.npz 与结果摘要，完整解码 2,927 帧并抽看 39 个时刻。拉 15° 和推 25° 的混合成功分别为 5.151 N、3.068 N 峰值，腕视在转入预抓时暂时失去把手，接触时只见局部。旧扰动片段继承 3 个事件，触发时一侧手指为零、净门力 11.175 N，整段峰值 19.506 N。其失效形态与本轮 0069 不同。

[复核脚本](verify_mm09_video.py) 仅执行读取、摘要和解码。安装 NumPy 和 FFprobe 后，在运行分支仓库根目录执行下式，脚本路径按保存位置调整。标准错误输出汇总，标准输出给出 496 组清单。改用 --csv 可列出全部 744 条回执的关联。

```bash
python "$(find . -name verify_mm09_video.py -print -quit)" --unpublished
```
