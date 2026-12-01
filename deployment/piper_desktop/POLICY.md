# 冻结 u1 的推理与复核

板端包位于 `/home/NVIDIA/projects/nx-piper-fixed-20261201/assets/u1`。开发平台的同一包位于 `/home/kaiwen/research/nx-piper-fixed-20261201/assets/u1`。两个目录都包含 `actor.pt`、两个原参考的全长决策序列、比对样本和 `manifest.json`。可以用仓库里的 `evidence/policy_manifest.json` 核对文件 SHA-256。源权重是累计 15,000 次动作 BC、解析根平移臂补偿后的单次 H32 更新。其前一节点已在名义工况成功。

## 控制时钟与张量

- 决策周期 20 ms。原始回合从 frame 0 开始，重置时将实测状态重复 10 次，初始上一动作全零。每个决策边界移除最老帧，追加当前实测帧，最新帧在 `history[-1]`。
- 每帧按顺序存放体坐标系下重力方向 3、体角速度 3、关节位置相对 home 的偏差 24、关节速度 24、该帧之前实际执行的归一化动作 23。24 维状态的名称按 `joint_names24` 排列，23 维指令按 `action_names` 排列。两者的腿轮顺序不同。
- 546 维目标由三块构成。前 480 维为 10 组 24 个绝对关节位置和 24 个关节速度。其后 60 维为同一参考窗口相对当前虚拟根的姿态，每帧取旋转矩阵前两列，按行展开。末 6 维为源参考 FK/Jacobian 对根平移差给出的六轴补偿，范围 ±0.05 rad。两条参考各自有独立的最后有效帧。
- 原速时未来窗口取 `frame+[0,5,…,45]`。原 u1 超过末帧的窗口槽整体清零，当前参考用尽后拒绝继续。降速接口按 `floor(frame+phase_rate*[0,5,…,45])` 取源采样点，速度乘以 `phase_rate`；调用者按同一比例推进参考钟，观测仍以实际 50 Hz 更新。新的固定场景可以用 `build_goal()` 传入重定位后的参考和重新推导的增益。
- Actor 将冻结的目标归一化后编码为 32 维 tanh 潜变量，和独立归一化的十帧观测一起解码。合成参考前馈、按原力矩/增益尺度换算的网络残差、六轴解析补偿后，在 23 维上统一截断至 [-1,1]。输出 `target7 = (offset + scale * clipped)[16:23]`，前六路为 rad，末路为全夹口宽度 m。这里直接给出物理目标，没有硬件发送接口。

## NX 只读回放与测速

以下命令以新的输出文件名写出每个样本的 546/10×77/23/23/7 误差和计时。正式结果在 `evidence/policy_nx_cpu.json` 与 `evidence/policy_nx_gpu.json`。300 次计时包含组装目标、FP32 推理、结果回传 CPU 和动作映射，采集线程和落盘另由 shadow 入口测量。

```bash
cd /home/NVIDIA/projects/nx-piper-fixed-20261201
run=$(date +%Y%m%d-%H%M%S)
env-u1/bin/python -m deployment.piper_desktop.verify_policy --bundle assets/u1 \
  --device cpu --output "results/policy/${run}-cpu.json"
env-u1/bin/python -m deployment.piper_desktop.verify_policy --bundle assets/u1 \
  --device cuda:0 --output "results/policy/${run}-gpu.json"
```

复核的十个已执行决策分别来自前拉和背推的原始 native 名义成功回合，取初始、抓持、开门、释放和最后执行帧。每一帧的十步历史来自该回合 qpos、qvel 和上一拍 clipped_action。源实现重算的 raw_action 逐元素吻合两条原始日志。两次成功都先于各自参考末帧，另有两个独立探针使用最后实测历史与参考的精确末帧测试补零。

两条轨迹的抓持阶段中点均早于双指接触。单独的双指接触样本来自前拉第 847 帧和背推第 846 帧。原始 2 ms 仿真记录中两指接触力分别为 2.629/2.050 N 和 3.339/2.381 N。源实现重算的两组 raw23 均与已执行日志完全一致。第二平台和 NX CPU/GPU 的逐通道误差见 `evidence/policy_*_contacts_*.json`。在板端向上面的验证命令加上 `--samples results/policy/contacts/source_bilateral_decisions.npz` 即可只核对这两个决策。

独立固定臂预抓参考的全部 257 帧通过了原 `ReferenceArmMap` 复核，具体见 `evidence/desk_mapping_parity.json`。其中传感器复核使用可重复的合成输入，覆盖非水平根姿态、非零夹口/六轴状态、四次已发送命令及未发送时的历史保持。实机读取的样本另存于 shadow 运行目录。

## 从历史权重重建

在第二平台上运行下列命令可建立新目录。导出器先校验登记的原检查点与配置哈希。源实现一次性读取历史训练检查点，在线进程只加载 actor 的运动编码器、解码器、固定的归一化和动作映射。两个独立导出的清单以及其中四个输出文件的 SHA-256 已逐项比对相同。

```bash
cd /home/kaiwen/research/nx-piper-fixed-20261201
export PYTHONPATH="$PWD:$HOME/research/dog-and-arm-success-hd"
export PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XDG_CACHE_HOME="$PWD/cache"
src="$HOME/research/dog-and-arm-b0-contact/results"
native=recovery_b_stance_u1_native_r1
env-source/bin/python -m deployment.piper_desktop.export_policy \
  --checkpoint "$src/b0/recovery_b_stance_u1_r1/checkpoint_000001.pt" \
  --config "$src/b0/recovery_b_stance_u1_r1/actual_config.json" \
  --references "$src/raw_large/b0/full_warp_hold_park_r1" \
  --native "source-assets/results/raw_large/b0/$native" \
  --results "$HOME/research/dog-and-arm-success-hd/results/b0/$native" \
  --output "assets/rebuilt-u1-$(date +%Y%m%d-%H%M%S)"
```
