# MM09 四段回放复核 · 何时可以闭爪，何时需要撤回

在 MM09 固定运行版本 9cd6e559 的原始批次直接取得四段视频与四份同步波形。八份文件逐一对照影片回执的 SHA-256，全部匹配。完整解码 2,885 帧，按时间抽看其中 40 帧并另取对齐画面，核算 57,622 个 2 ms 子步。这里的四条都是已有评测的重放，不增加独立测试分母。

| 原片 | 500 Hz 数据 | 影片回执 | 帧数 |
|---|---|---|---:|
| [estimated-0016](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006695-0006752/film-estimated-0016-movie.mp4) | [逐步载荷](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006695-0006752/film-estimated-0016-loads.npz) | [第 8 行](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006695-0006752/receipts.jsonl#L8) | 691 |
| [estimated-0003](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0000262-0000301/film-estimated-0003-movie.mp4) | [逐步载荷](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0000262-0000301/film-estimated-0003-loads.npz) | [第 25 行](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0000262-0000301/receipts.jsonl#L25) | 1493 |
| [pilot-V1-A-c1-r1-test-0014](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006985-0007055/film-pilot-V1-A-c1-r1-test-0014-movie.mp4) | [逐步载荷](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006985-0007055/film-pilot-V1-A-c1-r1-test-0014-loads.npz) | [第 18 行](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0006985-0007055/receipts.jsonl#L18) | 197 |
| [hybrid-0069](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0003065-0003131/film-hybrid-0069-movie.mp4) | [逐步载荷](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0003065-0003131/film-hybrid-0069-loads.npz) | [第 23 行](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/results/multimodal/mm09_20261210/batches/0003065-0003131/receipts.jsonl#L23) | 504 |

## 0016 与 0003 的差别发生在闭爪前

![两条工程回放的闭爪条件与腕相机视角](grasp_alignment.jpg)

对齐方法为各自的 TCP 首次进入把手 5 mm 内之后，夹爪开度首次从上方降到 89 mm 以下的实测时刻。这个开度只用来比较两段录像，既不作为闭爪命令的精确时刻，也不增加新裁判门槛。两例的任务、门和初态有差异，以下数字不能估算干预的因果收益。

| 同一物理时刻读取的量 | 0016 拉 15° | 0003 推 25° |
|---|---:|---:|
| 开度对齐点 | 26.448 s | 19.400 s |
| TCP 到把手 | 11.379 mm | 2.273 mm |
| 站位平移误差 | 17.572 mm | 1.907 mm |
| 首次出现正手指力 | 27.602 s | 20.550 s |
| 原裁判完成事件 | 0/12 | 12/12 |

**0016。** 14.00 s 时腕部画面看得见整根把手，25.32 s 和 26.44 s 都只看得见相似的局部端头。根据波形，25.168 到 25.474 s 的 154 个连续样本满足 TCP 距离不超过 5 mm，按采样时长合计 308 ms。最近时刻为 25.306 s，TCP 仅 1.289 mm，但站位还差 17.566 mm，夹爪仍宽 90.050 mm。全程站位误差最小 16.125 mm，始终没通过驶近。随后 TCP 离开 5 mm 区间，过了约 0.97 秒才到开度对齐点。27.602 s 一侧手指出现 0.542 N，另一侧为零，门净力 0.578 N，触发操作阶段外碰门。该例说明即使把手曾经很近且持续足够久，站位、阶段和闭爪时机依然可能错开。

**0003。** 9.206 s 驶近，10.900 s 停稳，18.522 s 到达把手。由开度对齐点至首次正手指力，TCP 最大 2.274 mm，站位误差最大 1.908 mm。20.794 s 抓持，34.852 s 开门，38.722 s 释放，59.670 s 完成 12 事件，峰力 3.420 N。近场画面同样只剩把手弯角。两片支持在遮挡下检查几何估计、短时记忆与本体传播，不能仅凭仿真渲染推断实机相机最小量程或断定传感器确切故障。

**应当验证的动作条件。** 对从头闭环按时间记录站位估计与不确定度、把手相对位姿、双指对齐、图像时龄、命令和实际开度，分别算发令、开始收拢、首次接触三时刻的联合条件。原模板、可撤销条件、撤销后主动重测三个版本使用同父场景，记录避免的提前闭爪、误拒绝、恢复成功和最终成功。部署控制只能使用当前因果估计。评分时使用原生真值审计错判。旧开发片用于复现，不参与新盲测。

## 0014 与 0069 分别是什么失败

**0014 属于停稳后的学生操作。** 影片来自训练起点 MM09-train-000014，时间轴从 10.320 s 开始，继承两个事件。约 15.12 s 的画面显示距离约 98 mm，此后学生继续接近。18.002 s 最近 5.047 mm，原片一位小数会显示为 5.0 mm，全部 3,925 个子步都没进入 5 mm 内。168 ms 后距离增至 33.986 mm，夹爪开度 89.683 mm，两指力为零，其他部位撞把手，峰力 19.852 N。该片支持复查指尖朝向、相对接近速度和碰撞余量。无法从一次回放确定网络复制上拍指令或平滑参考起步过慢。直接检验需冻结其余变量，分别改变策略输入历史与解码约束。

**0069 属于有效抓持后的超载。** MM09 混合控制拉 25° 回放在 17.236 s 到达、18.940 s 抓持，20.122 s 首次失败。最后两个物理样本的净门力从 1.496 N 跳到 6.039 N，末拍手指载荷 1.833 和 4.172 N。将 [MM10 0069 原样回放](https://github.com/kaiwen123-yang/dog-and-arm/blob/377938e5b0c9246d6e9b3c1adc3dd39856c56a2d/results/multimodal/mm10_replan_20261211/force-0069/force-0-069-force.npz) 与 MM09 尾段同步，1,441 个子步的净门力、TCP 距离、站位误差、左右手指载荷共 7,205 个值转为相同 float32 精度后逐一相等。这给出了末段复现证据。统计独立失败时只计一次。MM10 的三栏是三种执行方式，MM09 的左右画面才是全机与腕部。插值在这个入口降低冲击的结论不能直接外推到其他学习包。

## 如何复算

按上表下载四个 NPZ，保留 Git 文件名。MM10 的 NPZ 使用上段给出的文件名。MM09 的 wave 八列定义可查 [渲染代码](https://github.com/kaiwen123-yang/dog-and-arm/blob/9cd6e559d0380c3669972cd0b83940a1f4270740/scripts/mm09/video.py)，物理样本索引从 0 开始，样本末时刻为 (i + 1) / 500 秒。0014 另加 10.320 秒。原片叠字的 TCP 取一个显示窗的最小值，精确对齐用波形。

```python
import numpy as np
def wave(name):
    with np.load(name) as f:
        return f["wave"]

for sample in ("0016", "0003"):
    w = wave("film-estimated-" + sample + "-loads.npz")
    near = w[:, 1] <= .005
    a = np.flatnonzero(near)[0]
    b = a + np.flatnonzero(w[a:, 2] < .089)[0]
    c = b + np.flatnonzero((w[b:, 4:6] > 0).any(axis=1))[0]
    print(sample, (b+1)/500, w[b, [1,6]]*1000, (c+1)/500)
    if sample == "0016":
        print(np.flatnonzero(np.diff(np.r_[False, near, False])))
old = wave("film-hybrid-0069-loads.npz")
new = wave("force-0-069-force.npz")
np.testing.assert_array_equal(old[-len(new):, [3,1,6,4,5]],
                              new[:, [0,1,2,6,7]].astype("float32"))
```
