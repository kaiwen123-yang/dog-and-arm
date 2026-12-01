# 固定 Piper H 仿真前拉开门 · 2026-12-02

[播放完整原速视频（全景及夹爪近景）](../results/piper_desktop/open_20261202/attempt_05/simulated_open.mp4)

名义刚性台面、Piper H、官方双指平行夹爪、无锁舌被动铰链门。使用第二平台 CPU 和 MuJoCo 3.3.0，从一次初始化连续积分 62.18 s。冻结 u1 每 20 ms 查询物理后继，输出六轴与夹口目标，仿真伺服每 2 ms 更新。门没有执行器。本次未使用 NX 或实机运动接口，也未做关门试验。

## 成功回合

第 5 个开发回合首次满足同一套预登记的九项判据。门最终为 **60.03764°**，目标 60°、容差 ±2°。双指在开门和持门期间均持续压住指定把手，最大 TCP–把手中心偏差 3.945 mm，模拟净门力峰值 5.776 N。释放后未再次接触，最终 TCP 距把手 761.2 mm，六轴距 home 的最大误差 0.00588 rad。独立复算在 31,090 个 2 ms 物理步上复现了全部事件的起止时刻。模拟门力来自求解器，真实门力 NA。[原始判定](../results/piper_desktop/open_20261202/attempt_05/judge.json) · [独立逐项复核](../results/piper_desktop/open_20261202/attempt_05/independent_verification.json)

| 连续事件 | 首次确认时间（s） | 判定窗口（s） |
|---|---:|---:|
| 接近把手 | 8.156 | 0.060 |
| 双指抓持 | 9.920 | 0.200 |
| 拉开至目标范围 | 43.800 | 0.150 |
| 抓持并保持门角 | 45.558 | 0.500 |
| 张开夹爪、与门分离 | 47.496 | 0.150 |
| 撤离把手 | 49.890 | 0.150 |
| 脱手后门保持打开 | 52.890 | 3.000 |
| 收臂 | 58.906 | 0.150 |
| 收臂停稳、门保持打开 | 62.104 | 3.000 |

视频由成功回合的 3,110 个记录状态按物理时间采样。两个视角同步显示参考阶段、从实际铰链读出的门角、双指全宽和时间。最后物理状态为 62.18 s；末帧显示 40 ms，媒体总长 62.22 s。1,556 帧 H.264、1280×720，完整解码并逐帧核对时间戳。[视频校验](../results/piper_desktop/open_20261202/attempt_05/open_video.json) · [同回合六轴与门状态](../results/piper_desktop/open_20261202/attempt_05/trajectory.npz) · [控制输出](../results/piper_desktop/open_20261202/attempt_05/commands.npz) · [物理与接触记录](../results/piper_desktop/open_20261202/attempt_05/physics.npz)

## 改了什么

设备和被动门沿用上一轮的固定台面仿真几何。将源 pull 参考的 pregrasp 至 stow 重定位，剔除底盘阶段，补上 3 s 终末静止参考。初次离线逐帧 IK 在近奇异腕部产生约 1.5 rad 的单拍跳变；预抓非接触段加入腕部连续约束，脱手后沿源 P6 的关节空间收臂顺序回到 home。抓持至释放仍按源 TCP 位姿求解。正式参考的操作段最大位置误差 0.050 mm 以内。[场景、范围与参考数组](../results/piper_desktop/open_reference_20261202/geometry.json)

成功配置登记为 **PiperH-Desk-Hybrid-v1/servo-z1**，Actor 权重冻结，新训练更新 0。固定臂进入接触前已经出现垂向跟踪偏差。用第 1 次仿真测得的 TCP 相对参考高度误差，对每帧做 11 帧均值滤波，限制在 ±4 mm，以参考 Jacobian 映射到六轴，各轴补偿不超过 0.015 rad。补偿随参考时钟平滑进出，叠加在已映射的六轴目标上，历史记录最终施加的目标。夹口仍由 Actor 给出。标定使用 1 个 3.16.0 仿真回合，第 5 回合在历史成功包使用的 3.3.0 引擎验证，复用与第 4 回合完全相同的补偿数据和判据。名义治具与开门方向均固定，尚无扰动成功率。[标定与成本](../results/piper_desktop/open_20261202/servo_z1/calibration.json) · [通过前登记的判据](../config/piper_desktop_open_judge.json)

## 五次开发尝试

| 回合 | 引擎 / 参考速度 | 六轴补偿 | 最终门角 | 独立判定 |
|---|---|---|---:|---|
| 01 | 3.16.0 / 1.0× | 无 | 60.067° | 11.400 s 净力 6.008 N，超过 6 N |
| 02 | 3.16.0 / 0.65× | 无 | 60.143° | 17.740 s 净力 6.061 N，超过 6 N |
| 03 | 3.3.0 / 1.0× | 无 | 60.026° | 12.318 s 距离 5.004 mm，超过 5 mm |
| 04 | 3.16.0 / 1.0× | servo-z1 | 60.080° | 11.400 s 净力 6.124 N，超过 6 N |
| 05 | 3.3.0 / 1.0× | servo-z1 | 60.038° | 9/9 通过，直至末步 |

本表为不同开发配置的五次尝试。失败回合继续积分供诊断，首次失败之后的事件均未计入成绩。所有回合使用同一参考哈希和同一判据哈希。在 3.16.0 下开门净力超限的物理步均落在 20 ms 目标更新后的第一个 2 ms 步。返回 3.3.0 后，未补偿回合的开门净力峰值 5.768 N，剩余首败为把手位置偏差。[五回合目录与原件哈希](../results/piper_desktop/open_20261202/attempts.json) · [同相位位姿比较](../results/piper_desktop/open_20261202/attempt_03/source_pose_comparison.json)

## 在第二平台重放成功配置

板端实机服务不参与此流程。下列路径来自第二平台的独立部署目录，输出使用新目录名。渲染只读取实际已经积分的姿态。

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
base=results/piper_desktop
ref="$base/open_reference_20261202/reference.npz"
fixture="$base/fixture_v1/fixture.xml"
run="$base/open_20261202/replay-$(date +%Y%m%d-%H%M%S)"
py=env-mj330-torch/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -m deployment.piper_desktop.simulate_open "$fixture" "$ref" assets/u1 "$run" --servo-calibration "$base/open_20261202/servo_z1/servo.npz"
"$py" -m deployment.piper_desktop.judge_open "$run/physics.npz" --output "$run/judge.json"
MUJOCO_GL=egl "$py" -m deployment.piper_desktop.render_open "$fixture" "$run"
```
