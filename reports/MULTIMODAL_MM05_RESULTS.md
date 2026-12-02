# MM05 腿臂开门实训

d54 的 tmux 正在执行登记工作，正式评测待候选冻结。

截至 2026-12-02T20:54:07+08:00，原生低层已支付 12,582,912 个学生决策，完整任务已支付 10,223,616 个，隔离 GPU 低层已支付 6,291,456 个。

## 初始父点与失败学习

72 个整门组合案、3 次独立重载，三种子共同选中 H9-old。新 Q9 只收同一实际执行低层的学生数据，原工程教师转移只用于监督和合法起点。

## 实付账本

|包|方法|种子|工作块|有效学生决策|实际学生子步|优化更新|
|---|---|---:|---|---:|---:|---|
|B|L05-BC|1701|block1|1048576|10485577|{"bc": 1024, "ppo": 0}|
|B|L05-BC|1701|block2|1048576|10485462|{"bc": 1024, "ppo": 0}|
|B|L05-BC|1702|block1|1048576|10485610|{"bc": 1024, "ppo": 0}|
|B|L05-BC|1702|block2|1048576|10485682|{"bc": 1024, "ppo": 0}|
|B|L05-BC|1703|block1|1048576|10485603|{"bc": 1024, "ppo": 0}|
|B|L05-BC|1703|block2|1048576|10485661|{"bc": 1024, "ppo": 0}|
|B|L05-PPO|1701|block1|1048576|10485169|{"bc": 1024, "ppo": 4096}|
|B|L05-PPO|1701|block2|1048576|10485490|{"bc": 1024, "ppo": 4096}|
|B|L05-PPO|1702|block1|1048576|10485637|{"bc": 1024, "ppo": 4096}|
|B|L05-PPO|1702|block2|1048576|10485563|{"bc": 1024, "ppo": 4096}|
|B|L05-PPO|1703|block1|1048576|10485704|{"bc": 1024, "ppo": 4096}|
|B|L05-PPO|1703|block2|1048576|10485480|{"bc": 1024, "ppo": 4096}|
|D|M05-BC|1701|block1|524288|5241074|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-BC|1701|block2|524288|5242736|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-BC|1702|block1|524288|5240979|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-BC|1702|block2|524288|5242872|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-BC|1703|block1|524288|5240892|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-BC|1703|block2|524288|5242000|{"critic_warm": 0, "critic": 0, "actor_td3": 0, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1701|block1|524288|5233434|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1701|block2|524288|5238246|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1702|block1|524288|5239333|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1702|block2|524288|5238907|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1703|block1|524288|5237465|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-CUR|1703|block2|524288|5239199|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1701|block1|524288|5227413|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1701|block2|524288|5240746|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1702|block1|524288|5229300|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1702|block2|524288|5241631|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1703|block1|524288|5237277|{"critic_warm": 2048, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-RL|1703|block2|524288|5241432|{"critic_warm": 0, "critic": 16384, "actor_td3": 8192, "bc": 2048, "model_joint": 0}|
|D|M05-starter|1701|block1|262144|2617556|{"critic_warm": 2048, "critic": 8192, "actor_td3": 4096, "bc": 1024, "model_joint": 0}|
|D|M05-starter|1702|block1|262144|2614072|{"critic_warm": 2048, "critic": 8192, "actor_td3": 4096, "bc": 1024, "model_joint": 0}|
|D|M05-starter|1703|block1|262144|2617709|{"critic_warm": 2048, "critic": 8192, "actor_td3": 4096, "bc": 1024, "model_joint": 0}|
|GPU|L05-PPO-GPU|1701|block1|1048576|10484670|{"ppo": 4096, "bc": 1024}|
|GPU|L05-PPO-GPU|1701|block2|1048576|10485307|{"ppo": 4096, "bc": 1024}|
|GPU|L05-PPO-GPU|1702|block1|1048576|10485237|{"ppo": 4096, "bc": 1024}|
|GPU|L05-PPO-GPU|1702|block2|1048576|10484627|{"ppo": 4096, "bc": 1024}|
|GPU|L05-PPO-GPU|1703|block1|1048576|10485602|{"ppo": 4096, "bc": 1024}|
|GPU|L05-PPO-GPU|1703|block2|1048576|10485313|{"ppo": 4096, "bc": 1024}|
|E|接触世界模型|1701|—|—|—|{"WM_updates": 4000, "bridge_updates": 600}|
|E|接触世界模型|1702|—|—|—|{"WM_updates": 4000, "bridge_updates": 600}|
|E|接触世界模型|1703|—|—|—|{"WM_updates": 4000, "bridge_updates": 600}|
|C|base|1701|—|—|—|4000|
|C|memory|1701|—|—|—|4000|
|C|oracle|1701|—|—|—|4000|
|C|base|1702|—|—|—|4000|
|C|memory|1702|—|—|—|4000|
|C|oracle|1702|—|—|—|4000|
|C|base|1703|—|—|—|4000|
|C|memory|1703|—|—|—|4000|
|C|oracle|1703|—|—|—|4000|

## 视频与恢复

代表影片、轨迹与模型身份见视频索引。完整模型、优化器、采样队列、原生状态和原始数据保存在 d54 的 /root/autodl-tmp/mm05-20261202。
GPU 每 15 秒采样，本次截至统计点共有 1819 个资源样本。

## 因果记忆与世界模型

C 每个方法和种子完成 4,000 次监督更新。8 案开发条件的顺序事件总数按 base→memory 计，1701 为 4→6，1702 为 3→2，1703 为 5→7。

接触模型每种子完成 4,000 次 WM 和 600 次 bridge 更新。补采后得到 12、12、12 个独立列账的学生首触锚点，供 H8 原生方向复核。补采发生在本次模型拟合之后。

## 计算与数据保留

首轮 64 环境形状用完 8,192 次决策尝试后未通过末步账目核验。大资产存于 d54。早期低层 645 个回合的逐行数组和 GPU 10 个已消费批次的完整临时样本未保留，逐案回执与最新恢复包仍可用。
在连续 25196 s 的已提交计数窗口，学生吞吐为 1127.8 决策/s，实际学生物理吞吐为 11274.1 子步/s，CPU 平均使用 12.9 核。

[先行训练原速视频](../results/multimodal/mm05_20261202/videos/M05-starter-first-rotation-training-median.mp4)取自首轮三个种子的真实失败回合。首败为 timeout:settle，物理时长 14.46 s。

[D54 调度与生产吞吐](MM05_D54_THROUGHPUT_20261202.md)
