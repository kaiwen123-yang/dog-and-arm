# 不连接 D54 复核 D006 的力觉前端

这个目录可以独立运行。使用 Python 3.12 与 NumPy，SciPy 可选。无需 MuJoCo、PyTorch、联网或 GPU。仅提供研究用的仿真反力估计与累计响应复算。整机执行仍由[运行端代码](https://github.com/kaiwen123-yang/dog-and-arm/tree/6632792dabb066dcccc782a9fba83dbbc93e6075/reports/iros_d006)完成。这里没有电机驱动、通信或实机接口。

## 复算

在本目录执行下面的命令。示例会检查文件摘要，按时间流过四条高阻记录，包含一条在保持阶段失败的记录。

```bash
python -B check.py
```

[本次输出](check.json)应有 977 个有效控制拍。代码从每条的前八拍预热，逐个核对 body5 和 tx9 的各三维力、当前累计、前拍累计及已经用于调节的系数。检查中还将输入截断到第 9、60、120 帧，验证之前的输出逐值不变。每回合必须清空历史。输入出现非有限值会重置并报错。最大允许数值差 0.00005。这个差值衡量两种实现之间的一致性，不能拿来代表估计与真实力之间的误差。

## 数据字段

- [history_weights.npz](history_weights.npz) 仅含 NumPy 权重与训练集归一化常量。body5、body9、tx5、tx9 各 3 个种子。原训练检查点和优化器保留在 D54。输入按冻结模型裁到归一化后正负 10。最终预测先按种子求平均。
- [observations.npz](observations.npz) 中 sensor 的前 52 列为本体信号。0–11 为腿关节位置，12–15 为轮角，16–21 为臂关节位置，22 为夹爪位置，23–45 为对应速度，46–48 为重力方向，49–51 为陀螺。后 23 列为上一拍真正发出的归一化目标。轮角没有作为神经网络的独立输入。interpolated 表示上一个 20 ms 区间的目标插值开关，cursor 为控制参考中的相对下标。负值表示尚未进入转动段。实际相位可能跳变，不能拿物理时间除以周期替代该下标。
- reference 单独存放已记录的 body5 反力三项、tx9 反力三项、轴向累计、前拍累计、响应系数和卸力参考。前八拍仅预热。网络不接收这些对照值。末列属于后续卸力控制，本脚本只比前九项。
- [lineage.json](lineage.json) 保留原始模型哈希、原始轨迹哈希及截取范围。[extract.py](extract.py) 在已加载 D006 环境的 D54 上只读提取。它以文本封装逐个写到标准输出，不创建任何定时任务或新作业。

## 单步使用

```python
from observer import Observer

model = Observer(fast="body5", accumulated="tx9")
for p, u_previous, interpolation_bit, cursor in observations:
    estimate = model.step(p, u_previous, interpolation_bit, None if cursor < 0 else int(cursor))
    if estimate is None:
        continue
    force = estimate["fast_force_N"]
    history_force = estimate["accumulated_force_N"]
    displacement = estimate["displacement_mm"]
    response = estimate["response"]
```

输入顺序严格为观察、上一拍已施加目标、上一周期插值状态、自有参考下标。输出为机身系内前一完整 20 ms 的平均反力估计。位移为沿工具 z 轴的有符号累计代理，不含抓偏。处理应用于门拉 25° 主版本。这里按冻结参数从第 91 拍起使用 42 拍渐变，取上拍的累计量计算本拍的响应。真实开门时的参考、受力选择、姿态分配、末段卸力与 2 ms 裁判详见[完整方法](../review/力觉与机身怎样配合.md)。
