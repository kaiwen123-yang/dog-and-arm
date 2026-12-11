# 面向接触丰富移动操作的多模态状态感知与世界模型引导腿臂联合控制

**Multimodal State Estimation and World-Model-Guided Whole-Body Control for Contact-Rich Mobile Manipulation**

固定执行提交 [e517d0116c](https://github.com/kaiwen123-yang/dog-and-arm/tree/e517d0116ca7bbf00f53403e071e64f7b50564b7)。 暂定方法为 SuperMimic-VLA（SMV）。由语言找目标，机身与腕部多模态信念感知，世界模型校准接触动作、精修联合策略并参与执行纠偏。从初态连续推拉 15° 和 25°、保持、释放、撤离。原腕部 O-full 与新增 O+ 分列，远程找门、绕障到退离另列。

冻结特权对照同一确认集各 512/512。33 个学习包整程共 0/4,224。S1 尚未签字。当前只发布规划与离线核查，训练、上传与清理需在 D54 接入后核实。禁止对实机发指令。先核对已有 tmux、独立账本和现场修改，计划分支 mm11-joint-20261211，运行分支 mm11-run。

- [总路线与 S1–S4](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_ROADMAP.md)
- [机身相机、雷达与建图避障](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_NAVIGATION.md)
- [六线与阶段目标](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_PLAN.md)
- [执行细则与验收](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_OPERATIONS.md)
- [D54 启动提示词](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/prompts/MM11_START.txt)
- [当前计分板](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/results/mm11/SCOREBOARD.md)
- [任务图](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/config/mm11_dag.yaml)
- [数据契约](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/SMV_DATA_CONTRACT.md)
- [世界模型继承](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_WM_REUSE.md)
- [研究现状复核](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_ASSESSMENT_20261211.md)
- [补充文献与版本](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/docs/MM11_LITERATURE_REVIEW.md)
- [MM10 全部回执复算](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/README.md)
- [机身传感器诊断](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/assessment_checks.md)
- [四段影片和同拍时序](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/four_films.md)
- [力峰和两部原片](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/video.md)
- [Release 对账](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/reports/joint_20261211/releases.md)
- [每日日志](https://github.com/kaiwen123-yang/dog-and-arm/blob/e517d0116ca7bbf00f53403e071e64f7b50564b7/logs/DAILY_PROGRESS.md)
