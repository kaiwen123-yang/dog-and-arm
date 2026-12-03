# MM06 真实执行记录

截至北京时间 2026-12-03T13:23:29+08:00，教师原生采集完成 48/48 回合，教师完整成功 48 回合，已记录 1,261,898 个教师物理子步。共同 H06 已选出 3/3 个种子父包。三主方法及条件增强已保留 19,968 个学生决策。 种子 1701、1702、1703 的共同 BC 最新进度分别为 8192, 8192, 8192 次，每次 256 个有效决策。

正式原生评测尚无完整分母，学生完整成功率与保留集均记 NA。


教师原速录像与每案物理记录位于 receipts/F/videos 与 all_case_results.jsonl。48 案采集包含 3 个训练场景、4 个任务、4 种观察动作变体。

48 个局部锚点有 36 个完整对照。第一次快照恢复异常涉及其余锚点，计费的不确定上限为 36,000 个物理子步。

最终执行接口选择与锚点计费见 receipts/B/interface/frozen.json。已保留的局部响应支付 108000 子步。

待恢复的作业为 train-M06-CUR-1702-b1-q01, train-M06-CUR-1703-b1-q01。

共同 BC 第一段原生开发合计 6/12 到站，0/12 停稳，0/12 完整成功。

腕部有效曝光与各阶段监督行数见 receipts/A/teacher-observation.json。

三方法共享各自种子的 H06 父包。前两块登记总额 9,437,184 个学生决策。延续和接触模型增强服从同块进展及配对验证。

[逐案成绩](../results/multimodal/mm06_20261203/all_case_results.jsonl) · [预算](../results/multimodal/mm06_20261203/budget.json) · [恢复位置与命令](../results/multimodal/mm06_20261203/manifest.json) · [历史回执](../results/multimodal/mm06_20261203/mm05-readback/inventory.json)
