# 固定 Piper H 重新抓取并关门 · 第二开发平台

[播放 80.50 秒同回合原速视频，含整臂和夹爪近景](../results/piper_desktop/close_20261202/dev2_servo_02/simulated_close.mp4)

成功回合在第二开发平台 `kaiwen-Legion-Y9000P-IAH7H` 的 x86_64 CPU 上运行 MuJoCo 3.3.0 和 FP32 PyTorch，视频也在这台机器渲染。机械臂从上次开门结束的收臂、脱手状态开始，重新抓住前侧把手，把无锁舌的被动门关到约 0°，保持、松爪、撤臂并收臂停稳。未向真实 Piper 发送指令。[成功回合运行记录](../results/piper_desktop/close_20261202/dev2_servo_02/simulation.json)

## 如何从上次末态开始

原开门回合保存了每个决策点的 qpos 及全部施加目标。用原版本仿真器重建 MuJoCo 积分状态和此前十帧策略历史，逐一核对 3,110 个已存状态，qpos 最大绝对差为 0。关门首帧的 qpos、qvel 与此末态逐元素一致，仅将关门的经过时间从零计起。此时门角 60.037640°，夹口全宽 28.211 mm，夹指与门无接触。旧开门指令只用于恢复快照；关门决策每拍读取本回合的新物理反馈。[末态复原证据](../results/piper_desktop/close_20261202/start/recovery.json)

关门任务从打开的门上重新定位把手。独立生成张爪转向、预抓、接近、闭指、沿铰链圆弧关门和离场的参考，随新的进度计算速度与 Jacobian。冻结的 u1 按 20 ms 决策时钟运行，在关门仿真前一次实测回合上标定垂向伺服误差，补偿上限 4 mm、单轴 0.015 rad。两个相邻策略目标之间做十个因果伺服步插值。每个 2 ms 步都由 MuJoCo 求解接触；门轴没有执行器。Actor 训练更新 0，实际门力 NA。[新参考与几何](../results/piper_desktop/close_reference_20261202/geometry.json) · [补偿记录](../results/piper_desktop/close_20261202/close_servo_z1/calibration.json)

## 同回合实测

| 动作 | 确认时间 |
|---|---:|
| 接近把手 | 12.140 s |
| 双指重新抓牢，此时门角 59.942° | 14.978 s |
| 关入 0° ±2° 的目标范围 | 55.816 s |
| 关稳并持续抓持 | 57.662 s |
| 松爪并与门完全分离 | 62.368 s |
| 撤臂离开把手 | 65.594 s |
| 脱手后门保持关闭满 3 s | 68.594 s |
| 收臂到位 | 76.480 s |
| 收臂停稳满 3 s | 79.644 s |

在原始接触记录中，门关稳且双指仍接触的连续时间为 **4.308 s**。释放后至回合结束无再次触门。末端距把手 **699.4 mm**，门最终在数值精度内为 **0°**，铰链约束求解期间的最小角度为 **−0.00263°**。抓持操作期间峰值净门力 **4.687 N**，TCP 最大距离误差 **4.680 mm**。末段连续符合静止条件 **3.856 s**。全部 40,250 个物理步都经过检查。[逐事件判定](../results/piper_desktop/close_20261202/dev2_servo_02/judge.json) · [独立核验](../results/piper_desktop/close_20261202/dev2_servo_02/independent_close_check.json)

视频使用同一回合 4,026 个状态，按实测物理时间输出 2,014 帧 H.264，1280×720。最后物理状态为 80.50 s，末帧显示 40 ms，文件时长 80.54 s。视频中的阶段标签显示参考进度，门角和夹口显示实际模拟反馈。[视频校验](../results/piper_desktop/close_20261202/dev2_servo_02/close_video.json) · [实际轨迹](../results/piper_desktop/close_20261202/dev2_servo_02/trajectory.npz) · [逐拍输出](../results/piper_desktop/close_20261202/dev2_servo_02/commands.npz) · [原始物理与接触记录](../results/piper_desktop/close_20261202/dev2_servo_02/physics.npz)

## 尝试记录

| 平台 / 回合 | 结果 |
|---|---|
| NX，未插值基线 | 重新抓取并关到 0.134°。56.120 s 净门力达到 6.019 N，超过 6 N 判据。57 个超力步全部落在指令更新后的第一个 2 ms 步。 |
| NX，插值试验 | 用户指定改回第二开发平台，停止本次运行。无完整轨迹、判分或视频。 |
| 第二平台，dev2_ramp_01 | 插值消除上述超力；初始抓持精度不足，在 17.136 s 抓持确认超时，当时误差 5.037 mm。保留整回合诊断。 |
| 第二平台，dev2_servo_02 | 同一参考和判据，使用上一开发平台回合标定有界垂向补偿。九项全部通过。最终视频取自此回合。 |

[板端先期试验](../results/piper_desktop/close_20261202/attempt_01/judge.json) · [第二平台未通过的回合](../results/piper_desktop/close_20261202/dev2_ramp_01/judge.json) · [判据](../config/piper_desktop_close_judge.json)。四次运行中包含一次主动中止。结果覆盖登记的名义门具和初态，未测扰动成功率。

## 在第二开发平台复现

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
p=results/piper_desktop
d="$p/close_20261202"
s="$p/fixture_v1/fixture.xml"
ref="$p/close_reference_20261202/reference.npz"
run="$d/replay-$(date +%Y%m%d-%H%M%S)"
py=env-mj330-torch/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -m deployment.piper_desktop.simulate_open "$s" "$ref" assets/u1 "$run" --opening-terminal "$d/start/opening_terminal.npz" --servo-ramp --servo-calibration "$d/close_servo_z1/servo.npz"
"$py" -m deployment.piper_desktop.judge_close "$run/physics.npz" --output "$run/judge.json"
MUJOCO_GL=egl "$py" -m deployment.piper_desktop.render_open "$s" "$run"
```
