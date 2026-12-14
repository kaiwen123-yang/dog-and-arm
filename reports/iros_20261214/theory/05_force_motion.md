## 05　力位混合 · 受力方向不确定时，怎样分配控制权

### 5.1 第一版的局限和已有结果

第一版把一组方向投影作加权平均，隐含不同方向误分代价相等。[Force Policy](https://arxiv.org/abs/2602.22088)已学习交互坐标系与力位混合，[MATCH](https://arxiv.org/abs/2604.19677)会按维度学习力控和位控模式，[约束分解阻抗](https://arxiv.org/abs/2610.16316)已由轨迹多样性识别可动子空间。仅在线改变选择矩阵，论文区分度低。

以门弧为例，错把径向挤压当切向推进，可能耗尽夹持余量。错把本来可推进的方向当柔顺方向，又可能在高摩擦下永远开不到目标。**同等大小的方向误差，在两种情况下的动作后果不同。**

### 5.2 在方向风险不对称时推导连续选择矩阵

在统一量纲下取三维平移空间。每个假设 $i$ 有可信的受限方向正交投影 $P_i=P_i^\top=P_i^2$。$S$ 为流向力反馈或顺应支路的连续分配。$\alpha_i,\beta_i\ge0$ 分别表示漏掉受限方向和丢失可推进方向的代价，$\gamma>0$ 约束对上拍 $S_0$ 的变化。拟定

$$
\min_{0\preceq S\preceq I}
\sum_i\left[\alpha_i\|(I-S)P_i\|_F^2+
\beta_i\|S(I-P_i)\|_F^2\right]
+\gamma\|S-S_0\|_F^2 .
$$

定义

$$
A=\gamma I+\sum_i[\alpha_iP_i+\beta_i(I-P_i)],
\qquad C=\gamma S_0+\sum_i\alpha_iP_i .
$$

去掉常数后目标为 $\operatorname{tr}(SAS)-2\operatorname{tr}(CS)$。对任一对称微扰 $U$ 求方向导数，得到 $\operatorname{tr}[(AS+SA-2C)U]$。由于 $A\succeq\gamma I$，二阶变化严格为正，唯一驻点满足 Sylvester 方程

$$
\boxed{AS+SA=2C.}
$$

若 $A=Q\operatorname{diag}(\lambda_i)Q^\top$，在该基中 $\tilde S_{ij}=2\tilde C_{ij}/(\lambda_i+\lambda_j)$。这对不共享特征向量的投影也成立。若所有 $\alpha_i=\beta_i$，$A$ 退化为标量乘单位矩阵，恰好回到第一版的加权平均。无需额外增加模型给出相同效果。

**谱界的直接证明。** 若 $0\preceq S_0\preceq I$，有 $C\succeq0$ 且 $A-C=\gamma(I-S_0)+\sum_i\beta_i(I-P_i)\succeq0$。唯一解也可写为

$$
S=2\int_0^\infty e^{-At}C e^{-At}\,\mathrm dt .
$$

对被积矩阵求导并在两端积分即可核对方程，且每一项均半正定。同理将 $C$ 换为 $A-C$ 得 $I-S\succeq0$。故唯一驻点已在约束内。$S$ 一般不幂等，不能叫作严格的正交投影。$\square$

**敏感度。** 两次解记作 $S$ 与 $S+\Delta S$。将方程相减，得到

$$
A\Delta S+\Delta S A
=2\Delta C-\Delta A(S+\Delta S)-(S+\Delta S)\Delta A .
$$

用 $A$ 的特征基、$\lambda_{\min}(A)\ge\gamma$ 和 $\|S+\Delta S\|_2\le1$，可得 $\|\Delta S\|_F\le(\|\Delta C\|_F+\|\Delta A\|_F)/\gamma$。该式说明过小的平滑项会放大方向估计与权重抖动。较大 $\gamma$ 也可能拖慢突变响应，须将这一滞后计入 I07。

### 5.3 让代价来自后续物理约束

建议先以统一物理尺度归一化位置、推进、力、张开度和支撑限制。对每个假设，在相同线性化点分别试算“误将受限方向归为纯位置”和“误将可推进方向归为纯顺应”，用造成的约束松弛损失 $\Delta g_{ij}^{F},\Delta g_{ij}^{P}$ 构造

$$
\alpha_i=\pi_i\left(\alpha_0+\sum_j\lambda_{ij}[\Delta g^F_{ij}]_+\right),\quad
\beta_i=\pi_i\left(\beta_0+\sum_j\lambda_{ij}[\Delta g^P_{ij}]_+\right).
$$

$\pi_i$ 是候选优先级，$\lambda_{ij}$ 是上一可用解的非负约束乘子。拟议方案把同样的几何法向映射为不同的控制代价。权重改变只作用于偏好，不能删掉小概率但后果严重的情形。使用上次已知量或同一轮内的有限次冻结迭代，避免循环定义。该选择是需要验证的启发式，不由 Sylvester 方程自动推出最优闭环。

### 5.4 功率、夹持和观测不确定性

用 $v=(I-S)v_p+Sv_a$，令 $f_p=(I-S)^\top f$、$f_a=S^\top f$。由转置恒等式 $f^\top v=f_p^\top v_p+f_a^\top v_a$。若真实执行器输出 $v_{\rm act}=v+\delta v$，还欠 $f^\top\delta v$。它必须由 I04 统一核算。不能把全力同时送入两份能量罐。若用六维扳手，则需先统一作用点和特征长度。

双指接触净扳手为 $w=G_c\lambda$。对于 $G_c\zeta=0$，$\lambda$ 和 $\lambda+\zeta$ 给出相同净扳手。额外的摩擦锥、开度误差和物理先验可以约束这部分，但单夹口并不拥有任意内部力控制权。若相容接触方向太宽，先限制推进，不能把不确定方向全部投掉后继续加力。

### 5.5 独立验证与否定条件

固定观察器、手臂执行器和能量预算，独立改变门轴偏角、腕姿、切向推进需求和径向接触。比较固定投影、学习硬切换、等权软平均、非对称代价固定、由约束敏感度调节、相同参数的传统混合控制。检查门弧进度、力位串扰、触发延迟、丢失夹持及功率账。

若改变 $\alpha/\beta$ 在相同进度下不影响冲突场景的真实后续可行性，或改善来自放慢，否定独立性能贡献。**矩阵方程是标准二次优化结果，潜在差异只在代价依据与共同可行性的可验证联系。**

[返回理论目录](README.md)
