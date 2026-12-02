# Piper H 低速空载演示 · 开发平台仿真与 NX 部署

[现场首试短段，43.74 s](../results/piper_desktop/air_demo_20261202/short/simulated_air_short.mp4) · [完整往返演示，127.34 s](../results/piper_desktop/air_demo_20261202/full/simulated_air_full.mp4)

将连续开关门成功回合中机械臂**实际走过的六轴和两指轨迹**缩幅、平滑并重新定时。NX 执行方式为按时间给定六轴位置与夹口全宽，用真机反馈检查跟踪。两份视频均由第二开发平台上的无门 MuJoCo 3.3.0 物理仿真生成。本轮真实机械臂运动命令为 0。现场确认后的首次试验限定为短段。[原完整仿真](PIPER_DESKTOP_SIM_CYCLE_20261202.md)

## 起姿、腕部与夹爪

- 本次从 NX 的专用 USB-CAN 被动采样，连续 51 次反馈均为六轴 0°、夹口 39.5 mm；采样期间总线 TX 增量为零。上轮读到的 J2 129.5°已发生变化。本次两条计划都从新的实测状态起步，先平滑到准备姿态 **[0, 28, −48, 0, 12, 0]°**，夹口约 34 mm。最终回到六轴 0°、夹口 34 mm。[起姿实测](../results/piper_desktop/air_demo_20261202/initial.json)
- 围绕准备姿态分别缩小六轴的源轨迹变化幅度。完整计划中 J1 约 −50° 至 0°，J5 为 **−40.51° 至 +12.18°**；此前开关门仿真最靠边的 J5 指令为 −87.64°。规划的夹口在演示运动段为 **18–38 mm**，起步保留实际 39.5 mm。现场发送端继续限定 SDK 全宽 **15–40 mm**、力设定不超过 **1 N**。[完整计划与逐段幅度](../results/piper_desktop/air_demo_20261202/full/admission.json)
- 短段独立构造。到准备位后伸手约 **23 cm 净位移**，松开的两指空抓至约 18 mm，重新张开，沿到达方向撤回并收臂停稳。此轨迹不经过往返演示中的拉、推弧。[短段计划与阶段](../results/piper_desktop/air_demo_20261202/short/admission.json)

## 第二开发平台物理验证

场景模型保留六轴、两根耦合滑动手指、腕相机与支架几何和有限力矩位置伺服。移除门、门框、把手与抓取物；在底座安装平面设置覆盖工作区的 1.72 m 方形桌面。每 20 ms 一组目标，物理步长 2 ms。实机 MOVE_J 与仿真中的重力补偿伺服有不同动态响应。[空载场景](../results/piper_desktop/air_demo_20261202/scene.xml)

| 测量 | 首试短段 | 完整空载演示 |
|---|---:|---:|
| 仿真时长 / 物理步 | 43.74 s / 21,870 | 127.34 s / 63,670 |
| 关节目标最大速度 | 11.25°/s | 10.29°/s |
| 关节目标最大加速度 | 21.25°/s² | 23.29°/s² |
| 夹口目标最大全宽速度 | 5.62 mm/s | 5.13 mm/s |
| 六轴实际跟踪误差峰值 | 0.915° | 0.857° |
| 夹口全宽跟踪误差峰值 | 0.100 mm | 0.323 mm |
| 终末连续停稳 | 2.82 s | 3.12 s |

两段均通过物理检查，超过 0.01 N 的意外接触点数为 0，无求解器告警。两个回合的 20 ms 采样中，各移动碰撞体至模型台面的最小净距约 80 mm，腕相机壳体至台面最小净距约 294 mm。双视频均为 1280×720、50 fps 原速，短段 2,188 帧，完整段 6,368 帧。画面中的线是运动过程中夹爪中心已走过的路线。[短段验证](../results/piper_desktop/air_demo_20261202/short/simulation.json) · [完整版验证](../results/piper_desktop/air_demo_20261202/full/simulation.json)

**现场净空仍需确认。** 例如短段中，将移动连杆、腕部支架、相机和夹爪的模型包围盒合并，以底座为原点得到约 x = −32.4 至 +43.8 cm、y = −19.2 至 +9.9 cm、z = +5.1 至 +59.1 cm 的采样范围。这个范围是核对现场时的几何参考，未计入实际线缆弯垂、固定夹具、桌上物和人员余量。[两条演示的扫掠范围](../results/piper_desktop/air_demo_20261202/workspace_envelope.json)

## NX 与现场短试

板端程序根目录为 `/home/NVIDIA/projects/nx-piper-fixed-20261201`。两条轨迹及对应的第二平台仿真通过记录均按 SHA-256 绑定。默认入口验证文件，纯接收路径可在原时钟查看真实反馈和计划。只有短段具备现场执行入口，并与现有 π 面板共用排他运动锁。[发布清单](../results/piper_desktop/air_demo_20261202/air_field_release.json) · [NX 只读与现场操作说明](../deployment/piper_desktop/AIR_FIELD.md)

板上对短段按 20 ms 实时预演 43.740 s：2,188/2,188 拍都读到新鲜反馈，反馈年龄 P99 为 3.361 ms、最大 3.387 ms，整拍超期 0。开始和结束时实测均为六轴 0°、夹口 39.5 mm，CAN TX 计数 15,083 → 15,083。板端使用假设备运行 11 个发送与中止逻辑测试，真实 SDK 执行入口未调用。[NX 部署、文件哈希与只读预演记录](../results/piper_desktop/air_demo_20261202/nx_field_verification.json)

实际短试前，操作者确认底座刚性固定、全程手臂与腕线有净空、场内无人靠近且能立即物理停止。程序核对起姿、真实控制器限位、新鲜反馈及首拍衔接。离开已核对的起姿时拒绝发送；不自动回零重新对位。短段按已登记的 5% MOVE_J 与 20 ms 指令周期执行。SDK 的 5% 是控制器参数，真机实测速率与停止响应仍须由现场短试验证。失去反馈时停止后续目标；仅在仍可读取新鲜、健康反馈时可请求一次实测位置保持。本轮没有测试真实动力下的停止或急停效果。

## 复现空载物理仿真

在第二开发平台部署目录，以下命令将已冻结的计划重新仿真到新目录。默认现场入口的调用方式见上方板端说明。

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
d=results/piper_desktop/air_demo_20261202
stamp=$(date +%Y%m%d-%H%M%S)
for mode in short full; do
  run="$d/replay-$stamp/$mode"
  OPENBLAS_NUM_THREADS=1 env-mj330-torch/bin/python -m deployment.piper_desktop.simulate_air_demo "$d/scene.xml" "$d/$mode/plan.npz" "$d/initial.json" "$run" --mode "$mode"
done
```
