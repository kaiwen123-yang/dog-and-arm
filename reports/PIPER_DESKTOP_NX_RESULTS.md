# PiperH-Desk-Hybrid-v1 · NX 部署与预抓取验证

2026-12-01，北京时间。Windows 用于开发，第二开发平台用于恢复、导出和桌面仿真，Jetson Orin NX 独立运行反馈、推理和记录。**本轮实机只读**。两次实机窗口共 500 拍，运动命令 0 条。桌面仿真只推进到无接触预抓取。

## NX 与 π 系列

经第二开发平台实测网线 SSH 可达 `NVIDIA@192.168.137.4`，链路 1 Gbps；USB-C 配置为 `192.168.137.104`，本轮未换线验通。模组 P3767-0000，Orin NX 16 GB，Ubuntu 22.04.5、L4T 36.4.3、内核 5.15.148-tegra、CUDA 12.6、40 W 功耗档。刷机记录登记为亚博 Orin SUPER 载板，设备树报告 P3768 参考配置。本轮没有读取载板实物丝印。NX 墙钟与第二平台相差约 327 s，反馈、推理与图像按同一 NX 单调钟对齐。[硬件、功耗与散热实测](../deployment/piper_desktop/evidence/nx_pi_environment.json)

第二平台 `~/research/pi-piper-nx` 的 68 个部署文件共 14,774,083 B，逐一核对 Windows 开发副本与 NX `/home/NVIDIA/projects/pi-piper`，全部相同。NX 的 π0（19 文件、12,014,410,480 B）与 π0.5（20 文件、12,441,704,490 B）均为第 9999 步，全包哈希通过。板上已齐，本轮重复传输 0 B。此次 π 核验未重新运行 π 抓取；下文 50 Hz 数据均来自 u1。示教与训练原件的现存位置为第二平台。[逐文件迁移核对](../deployment/piper_desktop/evidence/nx_pi_migration.json)

## u1 源包与推理等价性

- 源为 `recovery_b_stance_u1_r1/checkpoint_000001.pt`，79,900,155 B，SHA-256 `c95671dbeefe8bdb7738c677f8447ec396d87119e0caaad4969a77ed71ed9f07`。第二平台和 H 盘恢复清单交叉核实了权重、配置和两侧完整训练参考。原 native 成功轨迹从 H 盘按成员选取，保留关节状态、速度、原始/裁剪动作与物理时钟。源身份为参考前馈、累计 15,000 次动作 BC、解析根平移臂补偿和随后一次 H32 更新；u0 已取得名义成功。新训练更新数为零。[文件来源与哈希](../deployment/piper_desktop/evidence/source_inventory.json) · [成功轨迹](../deployment/piper_desktop/evidence/source_nominal_trajectories.json)
- 部署包在 NX 的 `~/projects/nx-piper-fixed-20261201/assets/u1`。运行时载入 FP32 Actor、冻结统计、动作映射与参考。独立导出两次结果逐文件相同。历史为 10×77，位置列减 home；23 路动作与 24 路本体使用各自名称顺序。原 546 维 goal 保留 10 个未来参考采样和六维解析项。仅在合成后统一裁剪，再映射到 rad 和夹口全宽 m。[导出、复现命令与完整接口](../deployment/piper_desktop/POLICY.md)
- 对原前拉、背推成功回合分别取初始化、抓持阶段、开门、释放、最后决策，另外用各自末帧检验尾窗。10 个真实日志决策的原 raw23 重算逐元素一致。对这 12 项，NX GPU 相对原实现的最大绝对误差分别为 goal 3.35×10⁻⁷ 以内、history 4.66×10⁻¹⁰、raw23 与 clipped23 均 5.97×10⁻⁸ 以内，六轴物理目标 1.41×10⁻⁷ rad 以内、夹口 2.99×10⁻⁹ m 以内。另取原接触记录中双指实际受力的前拉第 847 拍、背推第 846 拍，CPU/GPU 复核通过。合计 12 个原轨迹决策与 2 个末帧探针。[逐样本 NX GPU 数据](../deployment/piper_desktop/evidence/policy_nx_gpu.json) · [双指接触复核](../deployment/piper_desktop/evidence/policy_nx_contacts_cuda.json) · [NX CPU](../deployment/piper_desktop/evidence/policy_nx_cpu.json) · [第二平台](../deployment/piper_desktop/evidence/policy_dev2_cpu.json)
- batch 1、预热 30 次、正式 300 次，从组装 goal 到七路目标，CPU 中位/P95/P99/最大为 5.698/5.936/7.220/8.664 ms，GPU 为 4.230/4.284/4.299/4.330 ms。本轮采用板上原生 PyTorch，未引入 ONNX、TensorRT 或 INT8。

## 刚性固定臂预抓取

场景从当前 rail_bridge_front60_v2 装配提取官方 Piper H、双指耦合及腕部附件，安装到名义水平桌面。刚性场景有六个臂关节、两根真实滑动手指和一个被动门铰，共 9 个自由度，7 个执行器；门无执行器。原装配的 root 到 Piper base 平移为 [0.110, 0, 0.0945] m，两坐标系朝向一致。名义夹持杆直径 24 mm。桌面尺寸、门轴及把手的齐次变换、被动阻力和网格均有记录。现场刚性固定、门位、桌面尺寸及目标角留待实测。[固定臂场景](../results/piper_desktop/fixture_v1/fixture.xml) · [几何与逐阶段抽样](../results/piper_desktop/fixture_v1/geometry.json) · [现场登记项](../config/piper_desktop_nx.yaml)

从 pull 参考第 338 到 594 帧保留整个预抓取段，共 257 帧。以停车平移和水平航向冻结虚拟根，对每个源 TCP 的位置和朝向重新求六臂角，重算相应关节速度及安装后 Jacobian。虚拟腿轮保持各自 home，根速度为零。完整预抓取段的最大 IK 误差为 0.044 mm、0.032°。对随后接近、抓持、开门、保持、释放、撤臂、释放后保持和收臂，每阶段另取 11 个静态姿态检查可达性；没有由这些样本构成完整控制动作。257 帧的重算增益与原 ReferenceArmMap 最大差 1.94×10⁻¹³ rad/m。施加 [0.4, −0.7, 0.5] mm 测试偏移时，非零六轴修正的两实现最大差 7.60×10⁻¹⁶ rad。固定根与适配参考根重合时，解析项由矩阵乘零位移自然为零。[独立映射与历史核对](../deployment/piper_desktop/evidence/desk_mapping_parity.json)[适配参考](../results/piper_desktop/fixture_v1/pregrasp.npz)

用 native MuJoCo 3.3.0 生成场景和参考，以第二平台的 MuJoCo 3.16.0、FP32 CPU Actor 做动力学闭环。每次决策读取模拟实测关节，执行该拍目标后再更新历史，每拍包含 10 个 2 ms 物理步。共 **257 次决策、2,570 步、5.14 s**；这一段未发生臂接触、超关节限位或求解器告警。TCP 距把手中心最近 80.83 mm，最终门角 0°。末点六轴相对参考最大误差 0.01210 rad，夹口误差 −0.169 mm。[积分结果](../results/piper_desktop/sim_prefix_01/summary.json) · [预抓取原速短片](../results/piper_desktop/sim_prefix_01/simulated_pregrasp.mp4) · [逐拍状态与目标](../results/piper_desktop/sim_prefix_01/decision_qpos_target.npy)

## NX 真实反馈与 50 Hz 只读策略

按 USB 身份选择 1 Mbps 的 `can_piper`，以有内核时间戳的三帧组读取六轴和独立夹口帧，用相邻真实反馈估计因果速度。20 ms 决策边界取一次状态，初始化历史用首个测量重复填充，随后逐拍滚动。夹口全宽映射到仿真手指的 +w/2、−w/2；SDK 夹口接口仍使用全宽。shadow 全程没有发过关节目标，历史沿用零上一动作上下文。每拍记录原始/裁剪预测、七路物理目标、实际六轴与夹口、速度、两组反馈时间以及分项时延。数据先保存在内存，窗口结束后写盘；相机在独立进程录像。[板端入口](../deployment/piper_desktop/shadow.py) · [现场 SDK 与 MOVE_J 修复核对](../deployment/piper_desktop/evidence/nx_pi_field_sdk.json)

两组均为 FP32 GPU，通过相同的预抓取参考，以 0.25 倍速推进相位并同比缩放参考速度。在 50 Hz 上各观察 250 拍，约 5 秒。表中完成时间从该拍**计划唤醒时刻**计到预测及内存记录结束，包括唤醒迟到。实机伺服响应时间尚未测量。

| 工况 | 完成时间 P50/P95/P99/最大，ms | 相邻实际起拍 P99/最大，ms | 反馈年龄 P99/最大，ms | 跳拍 / 逾 20 ms | CAN TX 增量 |
|---|---|---|---|---|---|
| 相机关闭 | 9.036 / 9.458 / 9.850 / 9.878 | 20.012 / 20.064 | 3.492 / 3.533 | 0 / 0 | 0 |
| RGB-D＋双 CameraInfo 录制 | 10.790 / 11.718 / 11.887 / 12.024 | 20.050 / 20.164 | 1.625 / 1.640 | 0 / 0 | 0 |

两组 SocketCAN 溢出、接口接收错误和丢弃均为 0。关闭相机组有 1 个不完整或错序的关节帧组被接收器舍弃，开启组为 0。接收器另有单独的无模型 250 拍验证。相机开启组的实际决策窗口内保存了 100 帧 640×480 RGB8、150 帧 640×400 原始 16UC1 深度，以及各 100/150 条 CameraInfo。队列丢弃 0，峰值 59/64；335,093,760 B 原始 rosbag 保存在 NX。本轮颜色图像约 20 Hz，深度约 30 Hz。[相机关时序](../results/piper_desktop/shadow_off_01/summary.json) · [相机开时序](../results/piper_desktop/shadow_on_01/summary.json) · [成品包位置、哈希与重叠计数](../deployment/piper_desktop/evidence/nx_pi_camera.json)

**实机起姿与仿真参考有实质差异。** 两次首拍现场六轴反馈均为 0 rad，夹口为 39.5 mm。仿真无接触准备位的 J2/J3/J5 为 +45.87°/−80.20°/+34.36°，首个真实反馈预测目标为 +46.15°/−80.04°/+34.34°。首拍预测只进日志。真实任务接续需在登记的治具中建立连续可达的无接触起姿，核实空载目标跟踪和正常停止、中止、断流行为，然后才有短程接触的依据。真实门力为 NA。[首拍七路对照](../results/piper_desktop/field_start_comparison.json) · [原始反馈与预测](../results/piper_desktop/shadow_on_01/decisions.npz)

## 已验证的入口与接续范围

板端运行以下命令可复跑相同只读工况。新建结果目录名保留往次记录。可执行文件均已在上述设备运行。

```bash
cd /home/NVIDIA/projects/nx-piper-fixed-20261201
run=$(date +%Y%m%d-%H%M%S)
out=results/piper_desktop
env-u1/bin/python -m deployment.piper_desktop.shadow assets/u1 "$out/fixture_v1/pregrasp.npz" "$out/shadow-off-$run" --ticks 250 --device cuda --camera-condition off
python3 -m deployment.piper_desktop.camera_session "$out/dc1-$run" -- env-u1/bin/python -m deployment.piper_desktop.shadow assets/u1 "$out/fixture_v1/pregrasp.npz" "$out/shadow-on-$run" --ticks 250 --device cuda --camera-condition recording
```

第二平台重新生成场景、参考并运行相同预抓取物理前缀使用以下命令。已部署的桌面包使用独立环境入口，读取现有版本化模型与已验证的物理依赖。

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
run=$(date +%Y%m%d-%H%M%S)
out=results/piper_desktop
ref=~/research/dog-and-arm-b0-contact/results/raw_large/b0/full_warp_hold_park_r1/pull_60_train
OPENBLAS_NUM_THREADS=1 .env-native/bin/python -m deployment.piper_desktop.prepare_scene "$ref" "$out/fixture-$run"
OPENBLAS_NUM_THREADS=1 env-source/bin/python -m deployment.piper_desktop.simulate_prefix "$out/fixture-$run" assets/u1 "$out/sim-$run"
```

从审查锚点 `6b367026` 补读 main 的 MM04 训练账、收集加速和冻结评测变更，本支线从最新只读核对的 main `a6e886e8` 单独提交。只读快照中 D54 的 MM04 有 13 项正在运行，MM03 保持 r104 暂停。此次增加的训练步、真实开门、真实关门、人工接管均为 0。真实刚性治具与门角测量、空载动作与停机验证、接触、整回合及视频为后续阶段。[主线现场快照](../deployment/piper_desktop/evidence/source_mainline_snapshot.json) · [部署支线接续](../prompts/PIPER_DESKTOP_NX_START.txt)
