# 固定 Piper H 单回合开门、脱手、重新抓取并关门

[播放同一回合完整原速双视角视频](../results/piper_desktop/cycle_20261202/attempt_01/simulated_open_close.mp4)

2026-12-02 在第二开发平台 `kaiwen-Legion-Y9000P-IAH7H` 的 CPU 上，以 MuJoCo 3.3.0 和冻结 u1 运行 1 次，全部 18 个事件通过。仿真仅在初态设置物理状态。7,134 个 20 ms 决策、71,340 个 2 ms 物理步共 **142.680 秒**。初始化、开门、脱手、关门和最终停稳共用同一个 MjData、被动门、Actor、本体历史和全局时钟。实机运动命令为 0。[运行记录](../results/piper_desktop/cycle_20261202/attempt_01/simulation.json)

## 从视频定位动作

| 经过时间 | 物理事件 |
|---:|---|
| 0.000 s | 门关闭，机械臂从无接触准备位开始。 |
| 9.920 s | 首次双指抓牢。 |
| 45.558 s | 门在约 60° 的位置持稳。 |
| 47.496 / 49.890 s | 松爪与门分离，随后撤臂。 |
| 58.906 / 62.104 s | 收臂到位，确认连续停稳满 3 s。 |
| 62.180 s | 在门开 60.03764°、夹爪脱离的状态切换到关门参考。 |
| 77.158 s | 再次双指抓牢，此时门仍开 59.942°。 |
| 117.996 / 119.842 s | 门进入闭合容差范围，随后在约 0° 处保持。 |
| 124.548 / 127.774 s | 确认松爪脱手，随后撤离把手。 |
| 138.660 / 141.824 s | 收臂到位，确认最终停稳，保持到 142.680 s 回合结束。 |

每个时间来自同一回合的物理接触与事件记录。视频在 dev2 以 1280×720、50 fps 渲染，包含全部 7,135 个状态。最后状态位于 142.680 s，计入末帧后媒体长 142.700 s。全片已逐帧核对时间戳并在 Windows 解码。全程双视角采用同一状态序列，画面中的阶段标签显示控制参考进度。开、关过程均保留已验证的独立参考和伺服补偿，本轮无新增训练或标定。[完整判定](../results/piper_desktop/cycle_20261202/attempt_01/judge.json) · [视频校验](../results/piper_desktop/cycle_20261202/attempt_01/open_close_video.json)

## 连续性和两次抓持

- 第 3,109 个决策边界更换参考、该段的局部进度以及伺服设置。切换前后 129 元素积分状态逐字节相同，关节位置和速度、本体历史、上一实际动作、七路目标与伺服偏置的哈希均匹配。首个关门输入保留了原历史的九行，再加入实际测到的一行。[切换记录](../results/piper_desktop/cycle_20261202/attempt_01/transition.json) · [积分状态](../results/piper_desktop/cycle_20261202/attempt_01/transition.npz)
- **46.800–76.680 s** 之间连续 **29.880 s** 所有门臂接触力模之和为零，左右指负载也均为零。此段门角为 59.829–60.038°，收臂停稳连续 3.098 s。关门时再次双指抓持自 76.958 s 持续到 123.650 s。最后一次脱离后，至回合结束的 18.994 s 无再次接触。末段连续 3.856 s 满足门关闭、安静、撤离和收臂停稳，终角按显示精度为 0.00°。全程意外接触和求解器告警均为零。[原始接触复核](../results/piper_desktop/cycle_20261202/attempt_01/independent.json)
- 对同一份 500 Hz 物理记录应用原开门和关门判据，两段各 9 项。关门段只在计算该段判据时使用相对时间，存储及视频使用全局时间。独立判定的 18 个事件窗口与正式判定一致。在所有 7,134 个决策边界，物理数据与轨迹中的六轴、速度、门角、夹口全宽逐项吻合。[时钟与事件复核](../results/piper_desktop/cycle_20261202/attempt_01/independent_verification.json) · [物理原始记录](../results/piper_desktop/cycle_20261202/attempt_01/physics.npz) · [轨迹](../results/piper_desktop/cycle_20261202/attempt_01/trajectory.npz) · [策略输出与实际目标](../results/piper_desktop/cycle_20261202/attempt_01/commands.npz)

## 在第二开发平台复现

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
p=results/piper_desktop
scene="$p/fixture_v1/fixture.xml"
op="$p/open_reference_20261202/reference.npz"
cl="$p/close_reference_20261202/reference.npz"
run="$p/cycle_20261202/repeat-$(date +%Y%m%d-%H%M%S)"
py=env-mj330-torch/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -m deployment.piper_desktop.simulate_open "$scene" "$op" assets/u1 "$run" --servo-calibration "$p/open_20261202/servo_z1/servo.npz" --then-close-reference "$cl" --then-close-calibration "$p/close_20261202/close_servo_z1/servo.npz"
"$py" -m deployment.piper_desktop.judge_cycle "$run" --manifest assets/u1/manifest.json --reference "$op"
MUJOCO_GL=egl "$py" -m deployment.piper_desktop.render_open "$scene" "$run"
```
