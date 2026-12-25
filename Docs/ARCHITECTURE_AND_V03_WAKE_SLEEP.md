# Zygote 架构技术白皮书与 v0.3 Wake-Sleep 演进蓝图

> **版本覆盖**：Zygote v0.1（48 神经元分层回路） → Zygote v0.2（24 微柱皮层与 256-Byte 持续流学习） → Zygote v0.3（清醒交互 + 慢波睡眠重放巩固，Wake-Sleep CLS 蓝图）  
> **原生运行时**：Apple Silicon Unified Memory / MLX 矢量化生物群体引擎

---

## 1. 核心设计哲学与三层生物时间尺度

当代主流深度学习架构（Transformer 与静态 RNN）建立在**“训练期全局反向传播 + 推理期冻结权重”**的二分假设之上。这一假设带来了两个结构性瓶颈：
1. **上下文清空即失忆（Context-Wipe Amnesia）**：所谓的 In-Context Learning（ICL）将新知识暂存在瞬态 KV Cache 或隐状态向量 $h_t$ 中，并未改变任何突触传导率。一旦会话边界清空瞬态上下文（`reset_transient`），模型在下一会话首步便立即退化回随机猜测。
2. **参数体积与先天归纳偏置脱耦**：模型直接保存数百万至数百亿个静态浮点权重，缺乏生物神经系统“以极小基因组编码发育程序与可塑性法则”的压缩能力。

**Zygote** 借鉴计算神经科学中的 **Genomic Bottleneck（基因组瓶颈，Zador 2019）** 假说，将智能体拆解为严格正交但逐层耦合的**三层生物时间尺度**：

| 时间尺度 | 生物对应阶段 | 数学状态与载体 | 优化/动力学驱动力 | 关键不变式 |
| :--- | :--- | :--- | :--- | :--- |
| **$\tau_{\text{evo}}$ 跨代演化**<br>（Phylogeny） | DNA 基因组种子 | $\theta \in \mathbb{R}^{D}$（v0.1: `208` 基因 = `832 B`；v0.2: `224` 基因 = `896 B`，均 `< 1 KB`） | 可分离协方差矩阵自适应进化策略（Sep-CMA-ES）+ 突触/沉降代谢惩罚 | **绝不直接存储静态权重图**；仅编码形态发生场、门控参数与局部可塑性超参数 |
| **$\tau_{\text{dev}}$ 个体发育**<br>（Morphogenesis） | 胚胎过生长 → 经验依赖修剪与萌发 | 结构掩码 $M \in \{0, 1\}$、营养存活分 $T_{ij}$、表观遗传慢开关 $(\text{surprise\_ema}, \text{wm\_usage\_ema})$ | BDNF 类神经营养因子效用累积 + 矢量化分位数修剪（Pruning）与萌发（Sprouting） | **同基因异体分化**：完全相同的 DNA 在不同栖息地发育出截然不同的成年物理拓扑 |
| **$\tau_{\text{life}}$ 终身实时学习**<br>（Lifetime Plasticity） | 毫秒级神经沉降 + 秒级快/慢突触可塑性 | 瞬态膜电位/发放 $(v_t, h_t)$、快突触 $W_{\text{fast}}$、慢固化突触 $W_{\text{slow}}$ | **零反向传播（0 Backprop）**：Rao-Ballard 局部预测误差 / 三因子 RPE + 活跃行 Oja 稳态衰减 | 清空瞬态活动 $(v_t, h_t) \leftarrow 0$ 时，物理掩码 $M$ 与突触 $(W_{\text{fast}}, W_{\text{slow}})$ 完整保留已学知识 |

---

## 2. 从 v0.1 到 v0.2：关键数学与生物机制拆解

Zygote v0.1 在 48 神经元（`10 Sensory + 18 H_fast + 18 H_mem + 2 Motor`）回路上验证了三因子多巴胺 RPE 可塑性与同卵双胞胎分化（纯经验 Jaccard 分化达 `0.780`）。**Zygote v0.2** 将这一范式推向更具挑战性的**无分词原始 256-Byte 持续字节流**（随机猜测准确率仅 $1/256 = 0.39\%$），以 `896 Bytes` 的 DNA 发育控制 **24 个皮层微柱（384 个皮层神经元，163,840 个候选突触）**。

### 2.1 零硬编码字节 ID：162D Walsh 树突多项式基与齿状回 `k-WTA` 稀疏编码

为彻底杜绝在模型代码中针对 `'='`、`'?'`、`':'`、`';'`、`'[ '` 等特殊 ASCII 字节写死分支逻辑（`Zero Hardcoded Byte IDs`），`cortex_genome.py` 对全部 $b \in \{0, \dots, 255\}$ 采用纯粹基于二进制位结构的生物树突非线性展开：

1. **8-Bit 双极性位展开**：将输入字节 $b$ 展开为双极向量 $\mathbf{x}(b) \in \{-1, +1\}^8$。
2. **162 维 Walsh 树突多项式基（1~4 阶位乘积）**：模拟锥体神经元顶树突分支上的非线性巧合检测（Coincidence Detection），构造全部 1、2、3、4 阶位交互项：
   $$\Phi_{\text{Walsh}}(b) = \Big[\underbrace{x_i}_{\binom{8}{1}=8},\; \underbrace{x_i x_j}_{\binom{8}{2}=28},\; \underbrace{x_i x_j x_k}_{\binom{8}{3}=56},\; \underbrace{x_i x_j x_k x_l}_{\binom{8}{4}=70}\Big] \in \{-1, +1\}^{162}$$
   因为 $8 + 28 + 56 + 70 = 162$，任意复杂的字节类别（字母、数字、标点括号）在 162 维 Walsh 空间中均可被线性超平面清晰分离。
3. **海马齿状回（Dentate Gyrus）式 `k-WTA` 模式分离**：通过固定正交随机基底 $P_{\text{base}} \in \mathbb{R}^{162 \times 64}$ 与基因组演化的 16 维受体增益（平铺为 64 维 $g_{\text{rec}}$）投影到 64 个丘脑受体神经元 `S_cur`，并施加 $k=8$ 的 Winner-Take-All 软阈值稀疏化与 $L_2$ 归一化：
   $$r_0(b) = \big(\Phi_{\text{Walsh}}(b) P_{\text{base}}\big) \odot g_{\text{rec}}(\theta), \qquad s_{\text{cur}}(b) = \frac{\max\big(0,\, r_0(b) - \operatorname{TopK}_8(r_0(b))\big)}{\big\|\max\big(0,\, r_0(b) - \operatorname{TopK}_8(r_0(b))\big)\big\|_2 + \epsilon}$$
   单测证明，任意不同符号键在 `rec64` 上的平均余弦重叠度 `< 0.12`，天然具备抗干扰的正交稀疏表征。同时，相邻位奇偶校验特征 `GATE_FEAT_16`（8 个原始位 + 8 个环形相邻位乘积）为神经调质门控提供纯位级输入。

### 2.2 24 微柱拓扑对齐与双时钟皮层动力学（`H_fast` vs `H_mem`）

皮层由 `24` 个微柱（每柱 `16` 个神经元，共 `384` 个神经元）组成，划分为四个功能区，并严格禁止任何 `Sensory -> Readout` 的跨皮层短路旁路：

- **Cols 0..3 (`0..63`, `S_cur`)**：当前时刻字节 $b_t$ 的丘脑瞬时受体层；
- **Cols 4..7 (`64..127`, `S_lag`)**：上一时刻字节 $b_{t-1}$ 的丘脑延迟中继层；
- **Cols 8..15 (`128..255`, `H_fast`)**：快速关联皮层微柱（含受基因组 `inhib_ratio` 控制的 Dale 定律抑制性中间神经元，符号为 $-1$）；
- **Cols 16..23 (`256..383`, `H_mem`)**：前额叶工作记忆微柱（Prefrontal Working Memory）。

**基因组形态发生解码**：DNA 仅用 8 维环形拓扑坐标 `COL_POS` 经双线性形态发生网络 $Z W_{\text{pre}} Z^\top / \sqrt{8} + B_{\text{tract}}$ 生成 $24 \times 16$ 的微柱束亲和力矩阵，再展开为 $384 \times 256$ 的神经元级连接亲和力，并注入微柱拓扑对齐模板（`_TOPO_SLAG_HF`、`_TOPO_SCUR_HM`）以及 `H_mem` 对角自环突触（Autapses）初始高亲和力。结构不合法通路（如 `S_lag -> H_mem` 与 `H_fast -> H_mem`）在 `VALID_CTX_MASK` 中被硬性屏蔽，确保前额叶工作记忆免受高频回声污染。

**双时钟更新机制**：
- **慢时钟 `H_mem`（每外部字节步仅更新 1 次，PBWM 门控保护）**：
  $$v_{\text{hm}}(t) = (1 - g_{\text{wm}})\Big(0.05\, v_{\text{hm}}(t-1) + 0.95\, h_{\text{hm}}(t-1) W_{\text{ctx}}^{\text{hm}\to\text{hm}}\Big) + g_{\text{wm}} \Big(s_{\text{cur}}(t) W_{\text{ctx}}^{\text{scur}\to\text{hm}}\Big)$$
  $$h_{\text{hm}}(t) = \operatorname{kWTA-L2}_{k=24}\big(v_{\text{hm}}(t)\big)$$
  注意系数 `0.05` 与 `0.95` 的物理意义：若发育期将 $W_{\text{ctx}}^{\text{hm}\to\text{hm}}$ 自环突触修剪掉（如在无需长延迟记忆的 Habitat A 中），膜电位将以 $0.05^L$ 在 2 步内迅速归零，做到**严格零掩码泄漏**；反之当自环突触完好且 $g_{\text{wm}} \approx 0$（门控关闭）时，`H_mem` 能跨越 5~7 个真实 ASCII 干扰符（`. - ~ _ * +`）无损保持帧标签身份。
- **快时钟 `H_fast`（每字节步内部 $1 \dots 3$ Ticks 自适应能量沉降）**：
  融合 $s_{\text{lag1}}$（主驱动，绑定 `K -> : -> V` 相邻延迟模态）、$0.25\, s_{\text{cur}}$ 与 `hf_mem_mix` 比例的 $h_{\text{hm}}$ 投射，在内部循环中通过带 Dale 正负号的递归权重 $W_{\text{ctx}}^{\text{hf}\to\text{hf}}$ 迭代沉降，一旦相邻 Tick 发放变化 $\Delta < \epsilon_{\text{halt}}$ 即自适应提前停机（Adaptive Halting）。

### 2.3 演化获得的双神经调质门控：胆碱能 `g_ach` 与基底节 `g_wm`

模型不依赖任何外部监督标签告知“现在是写入事实还是考试提问”，而是完全由基因组演化出两条 16 维线性神经调质通路：

1. **基底节-前额叶工作记忆门控 `g_wm`（PBWM, O'Reilly & Frank 2006）**：
   $$g_{\text{wm}}(t) = \sigma\big(\langle f_{\text{lag1}},\, w_{\text{wm}} \rangle + b_{\text{wm}} - 1.5\big) \cdot \mathbb{I}_{\text{has\_lag1}}$$
   先天偏置设为默认关闭（$-1.5$ 生物偏置）。演化使 $w_{\text{wm}}$ 自动识别帧起始符 `'['` 的 16D 位奇偶特征 $f_{\text{lag1}}$：仅在 `'['` 后的标签字节处打开门控写入 `H_mem`，而在随后的干扰符、`?`、`]`、`:` 期间全程锁死门控，抵御干扰覆盖。
2. **胆碱能编码/检索切换门控 `g_ach`（Hasselmo 2006 乙酰胆碱假说）**：
   $$g_{\text{ach}}(t) = \sigma\big(\langle f_{\text{lag2}},\, w_{\text{ach}} \rangle + b_{\text{ach}}\big) \cdot \mathbb{I}_{\text{has\_lag2}}$$
   在 `=K:V;` 或 `[Tag...=]:V;` 中，当输入到达 `:`（准备预测并学习 `V`）时，两步前的字节 $b_{t-2}$（或语法标识位）携带了 `=` vs `?` 的区分信息。演化出的 $g_{\text{ach}}$ 在事实声明（`=`）时高水平释放乙酰胆碱开启突触可塑性写入；在未揭示答案的考题（`?K:;`，流中下一个实际字节是分号 `;` 而非答案！）时压低 $g_{\text{ach}} \to 0$，防止考题分号 `;` 污染已存储的键值突触权重。

### 2.4 Rao-Ballard 局部预测误差 + 活跃行 Oja 稳态衰减 + 慢速突触固化

读出层将皮层投射向量 $h_{\text{proj}} = [h_{\text{hf}}; h_{\text{hm}}] \in \mathbb{R}^{256}$ 映射至 256 字节分类分布 $p = \operatorname{softmax}\big(\beta_{\text{logit}} \cdot h_{\text{proj}} ((W_{\text{out}}^{\text{slow}} + W_{\text{out}}^{\text{fast}}) \odot M_{\text{out}})\big)$。当下一字节 $b_{t+1}$ 抵达时，执行纯局部预测编码更新：

1. **Rao-Ballard 局部预测误差**：
   $$e_t = \operatorname{onehot}(b_{t+1}) - p_t \in [-1, 1]^{256}, \qquad \text{surprise}_t = \frac{1}{2}\|e_t\|_1 \in [0, 1]$$
2. **仅作用于活跃突触前行的局部 Oja 更新（Active-Row Predictive-Oja）**：
   $$\Delta W_{\text{out}}^{\text{fast}} = \big(\eta_{\text{rows}} \cdot g_{\text{ach}}\big) \odot \big(h_{\text{proj}} \otimes e_t\big) - \eta_{\text{oja}} \cdot g_{\text{ach}} \cdot \big(h_{\text{proj}}^2 \otimes \mathbf{1}_{256}^\top\big) \odot W_{\text{out}}^{\text{fast}}$$
   **核心数学精妙点**：传统权重衰减（Weight Decay）会在每一步无差别抹除所有未激活键的记忆；而这里的 Oja 衰减项严格乘以突触前发放平方 $h_{\text{proj}, i}^2$ 与 $g_{\text{ach}}$：
   - 对于当前**未激活**的稀疏微柱神经元（$h_{\text{proj}, i} = 0$），Oja 衰减为严格的 **0**，闲置键（Idle Keys）的绑定记忆得以跨越任意多次会话清空长久保存；
   - 对于当前**激活**且发生规则重绑定（Rebinding）的键（$h_{\text{proj}, i} > 0$），正负签署误差 $e_t$ 与 $h_{\text{proj}, i}^2 W_{\text{out}}^{\text{fast}}$ 协同作用，在 1~2 次曝光内迅速擦除旧值并覆写新值，且保证行范数有界（配合 `ROW_NORM_CAP = 4.5` 代谢上限）。
3. **双时间尺度慢速固化（Slow Synaptic Consolidation）**：
   $$W_{\text{out}}^{\text{slow}} \leftarrow \big((1 - \eta_{\text{cons}} g_{\text{ach}}) W_{\text{out}}^{\text{slow}} + \eta_{\text{cons}} g_{\text{ach}} W_{\text{out}}^{\text{fast}}\big) \odot M_{\text{out}}$$

### 2.5 基于 BDNF 类神经营养因子的矢量化分位数修剪与萌发

每一步字节交互都会在皮层内突触与读出突触上累积神经营养存活效用（Trophic Survival Score）：
- 读出突触效用：$u_{\text{out}} = |\Delta W_{\text{out}}^{\text{fast}}| + 0.25\, |h_{\text{proj}}| \otimes |W_{\text{out}}^{\text{fast}} + W_{\text{out}}^{\text{slow}}|$
- 皮层内部效用：$u_{\text{ctx}} = |h_{\text{pre}} \otimes h_{\text{post}} \odot W_{\text{ctx}}|$
- 指数移动平均：$T \leftarrow \big(\gamma_{\text{trophic}} T + (1 - \gamma_{\text{trophic}}) u\big) \odot M$

每隔固定发育步数，`developmental_remodel()` 执行**零 Python 边循环的矢量化分位数结构重塑**（`np.partition`）：
1. 在所有当前活跃边中，按营养分 $T$（并列时按先天发育亲和力 `aff` 破平局）一次性淘汰最低的 `prune_rate` 比例突触（不低于成年存活底线 `min_density`），将其掩码、快慢权重与营养分同步清零；
2. 在休眠合法边中，按发育亲和力加微弱探索噪声重新萌发 `sprout_ratio < 1` 比例的新突触（净效应为从胚胎 `~68%` 过生长修剪至成年 `~35%` 精简拓扑）。

这直接造就了**功能双分离（Functional Double Dissociation）**：在 Habitat A 中发育的 Twin A 修剪掉闲置的 `H_mem` 通路、强化 `S_lag -> H_fast -> Out`；在 Habitat B 中发育的 Twin B 则高密度保留 `S_cur -> H_mem -> H_mem -> Out` 自环工作记忆束。

---

## 3. 与业界代表性开源方案的严格横向对比

下表从**真实架构机制、记忆载体、可塑性法则与开源协议**四个维度，将 Zygote v0.2 与当前最具代表性的三类生物启发/后 Transformer 开源架构进行严格横向对齐（注：各项目针对的任务域与评估协议不同，此处仅陈述可核查的真实机制差异，不做跨基准跑分虚构）：

| 对比维度 | **Zygote v0.2**（本项目） | **LNDP** (`erwanplantec/LNDP`, MIT) | **BDH / Dragon Hatchling** (`pathwaycom/bdh`, MIT) | **CTM** (`SakanaAI/continuous-thought-machines`, Apache-2.0) |
| :--- | :--- | :--- | :--- | :--- |
| **核心范式定位** | `< 1 KB` 基因组演化 + 经验依赖微柱修剪 + 零反传预测-Oja 持续学习 | 终身神经发育程序（Lifelong Neural Developmental Programs），自组装结构与突触可塑性 | 后 Transformer 无标度局部交互神经元粒子网络（Hebbian 工作记忆状态空间形式） | 引入神经元级时间历史处理器与神经同步（Neural Synchronization）的连续思考机 |
| **训练期优化算法** | **跨代 Sep-CMA-ES**（演化 `< 1 KB` DNA，全程 0 梯度反传） | **进化策略（ES）** 演化局部细胞生长、分裂、修剪与自组织规则 | **全局梯度反向传播**（训练期优化网络参数，推理期利用递归突触状态 $\rho$） | **全局梯度反向传播（BPTT）**（联合最小损失 Tick 与最高确定性 Tick 训练） |
| **测试期/终身权重更新** | **实时更新**：胆碱能门控 Rao-Ballard 预测-Oja 快/慢突触 + 结构修剪 | **实时更新**：基于局部神经活动的持续突触权重更新与动态图结构增删 | **固定维度递归突触状态**：成对正稀疏神经元活动写入连接状态矩阵（替代增长型 KV Cache）；公开仓库基础版为推理架构演示 | **测试期参数冻结**：在内部思考 Tick 轴上展开动态神经活动轨迹与跨注意力查询，不修改模型权重 |
| **内部时间步（Ticks）与停机** | `H_fast` 多步递归沉降 + 基于发放变化率 $\Delta < \epsilon_{\text{halt}}$ 的能量自适应停机；`H_mem` 单步 PBWM 门控双时钟 | 连续环境交互步驱动发育与活动传播，无显式双时钟前额叶门控分离 | 按序逐 Token 状态空间更新，激活向量保持高维、非负、稀疏与单义性（Monosemanticity） | 显式解耦内部思考 Ticks（如迷宫求解中展开数十个内部 Tick），每个神经元拥有独立小 MLP 处理输入历史，以内积度量神经元对同步性 |
| **上下文清空（Session Wipe）后的知识存留** | **完全存留**：`reset_transient()` 清零全部膜电位与延迟缓冲后，$W_{\text{out}}^{\text{fast/slow}}$ 与物理掩码 $M$ 仍保持键值记忆 | **可存留于生长后的网络结构与权重**（主要面向控制任务如 CartPole 自组装验证） | 若保留递归突触状态矩阵 $\rho$ 则跨序列延续；若清空全部运行时递归状态 $\rho$，则恢复为基线预训练权重 | 依赖内部 Tick 历史缓冲与输入特征交叉注意力；清空活动历史后无跨会话突触权重记忆 |
| **硬件原生目标** | Apple Silicon 统一内存（`MLX` `[Pop, ...]` 群体矢量化单核执行） | JAX / Python 图自组织模拟 | PyTorch GPU 低秩状态空间张量形式（`BDH-GPU`） | PyTorch CUDA（按任务划分训练脚本，如图像分类与无位置编码迷宫规划） |

**机制小结**：
- 相较于 **CTM**（侧重测试期在冻结权重上展开内部时间同步推理）与 **BDH**（侧重用梯度训练具有稀疏正激活和 Hebbian 状态矩阵的 Transformer 替代品），**Zygote** 走的是**彻底无反向传播的“基因组瓶颈 + 发育修剪 + 局部预测可塑性”**路线；
- 相较于 **LNDP**（在控制任务上验证图自组装），**Zygote v0.2** 通过 Walsh 树突基底、微柱拓扑对齐、演化双门控（`g_ach` / `g_wm`）以及活跃行 Oja 法则，将纯演化发育模型的精确在线学习能力扩展到了 `163,840` 候选突触与 `256-way` 原始字节流精确预测。

---

## 4. Zygote v0.3 可执行演进蓝图：清醒交互 + 睡眠回放巩固（Wake-Sleep CLS）

### 4.1 目标痛点：顺序多任务持续学习中的灾难性遗忘

在 v0.2 中，活跃行 Oja 更新优雅地解决了**同一任务内闲置键保持**与**同键新值快速覆写（Rebinding）**的问题。然而，当智能体面临**跨任务顺序持续学习（Continual Sequential Learning：`Task 1 → Task 2 → Task 3`，且进入后续任务后绝不再回看旧任务原始字节流）**时，仍存在两大生物级挑战：

1. **表征重叠导致的灾难性干扰（Representational Overlap Interference）**：当 Task 1、Task 2、Task 3 映射到不同的上下文语法域或共享部分 `H_fast` / `H_mem` 稀疏微柱集群（$k=24$ out of $128$）时，Task 2 的高频大梯度快权重更新 `w_out_fast` 及行范数缩放（`ROW_NORM_CAP`）会逐步挤压和侵蚀 Task 1 已写入的慢权重。
2. **缺乏离线系统级巩固（Systems Consolidation）**：哺乳动物大脑依遵循 **互补学习系统理论（Complementary Learning Systems, CLS — McClelland, McNaughton & O'Reilly 1995）**：清醒期（Wake）由海马体以高学习率快速捕获单次情景（Episodic Buffer），而在慢波睡眠期（NREM Slow-Wave Sleep）切断外部丘脑感觉输入，通过尖波涟漪（Sharp-Wave Ripples, SWR）在皮层自发重放高惊讶度情景，将海马快记忆无损蒸馏固化进新皮层慢突触并保护核心突触。

### 4.2 最小数据结构变更（零破坏性扩展 `BatchedCortex`）

在严格保持 DNA `< 1.2 KB` 且**不引入任何反向传播或外部经验回放数据库**的前提下，对 `cortex_genome.py` 与 `cortex_organism.py` 做以下三项最小张量级扩展：

#### 变更 1：海马体环形情景缓冲环（Hippocampal Episodic Ring Buffer）
在 `BatchedCortex` 中新增固定极小容量的片上 MLX 张量环（例如容量 $C_{\text{hip}} = 32$ 条短字节片段，每条长度 $L_{\text{frag}} = 12$ bytes，每拷贝仅占 `384 Bytes` 内存）：
- `hip_tokens`: `mx.array` 形状 `[P, C_hip, L_frag]`（`int32`，环形写入近期高价值字节微片段）；
- `hip_priority`: `mx.array` 形状 `[P, C_hip]`（`float32`，记录片段写入时的累积预测惊讶度 $\sum g_{\text{ach}} \cdot \text{surprise}_t$）；
- `hip_ptr`: `mx.array` 形状 `[P]`（`int32`，优先替换最低 `hip_priority` 或最旧槽位）。
- **生物约束**：该缓冲环仅存储最近经历的极少量原始尖波涟漪种子片段（总大小 `< 0.5 KB`），不同于深度学习中动辄保存数万条样本的 Replay Buffer，主要依靠睡眠期皮层自发动力学完成重构与巩固。

#### 变更 2：突触元可塑性保护标签（Synaptic Tagging & Capture / Metaplasticity Consolidation）
在 `BatchedCortex` 读出层与皮层连接上引入受睡眠固化驱动的**突触刚度/重要性标签**（生物学对应 CaMKII / PKM$\zeta$ 突触标记捕获机制，计算上等价于纯局部无梯度的在线 Fisher 近似）：
- `syn_stiffness_out`: `mx.array` 形状 `[P, N_H, VOCAB_BYTES]`，取值 $\kappa_{ij} \in [0, 1]$；
- **清醒期保护调制**：修改 `plasticity_byte` 中的快/慢更新率，使已被睡眠高度固化的慢突触抵抗无关任务的盲目覆写，除非遇到极高胆碱能惊讶度（明确的主动规则反转）：
  $$\eta_{\text{eff}, ij} = \eta_{\text{rows}} \cdot \Big(1 - \lambda_{\text{prot}} \cdot \kappa_{ij} \cdot (1 - \text{surprise}_t^2)\Big)$$
  当新任务激活不同上下文但偶然共享部分突触前行 $i$ 时，高 $\kappa_{ij}$ 锁定旧任务列 $j$ 的慢权重 $W_{\text{out}, ij}^{\text{slow}}$；而当同一键真正发生显式反例（$\text{surprise}_t \to 1$）时，$(1 - \text{surprise}_t^2) \to 0$，保护锁自动释放以允许快速重绑定！

#### 变更 3：慢波睡眠自发重放调度器（NREM / REM Sleep Replay Scheduler）
在 `BatchedCortex` 中新增 `sleep_phase(n_ripples: int = 16)` 方法，并由新增的 **6 个睡眠基因**（仅增加 `24 Bytes` DNA！）控制：
- 新增基因：`sleep_surprise_thresh_raw`（触发入睡/记录涟漪的惊讶度阈值）、`swr_replay_lr_raw`（NREM 慢突触巩固速率）、`rem_noise_raw`（REM 期突触稳态去噪强度）、`stiffness_grow_raw`（突触刚度增长率）、`stiffness_decay_raw`（刚度自然半衰期）、`fast_clear_ratio_raw`（睡眠后海马/快权重清理比例）。
- **两阶段睡眠循环（切断外部感觉流）**：
  1. **NREM 尖波涟漪重放（Sharp-Wave Ripple Consolidation）**：按 `hip_priority` 采样缓冲槽中的微片段，关闭外部环境推进，在皮层内部自回归重放：
     - 用当前总权重 $(W_{\text{out}}^{\text{slow}} + W_{\text{out}}^{\text{fast}})$ 产生伪目标分布，将 $W_{\text{out}}^{\text{fast}}$ 中高频一致的关联批量蒸馏进 $W_{\text{out}}^{\text{slow}}$；
     - 同步提升被重放激活突触的保护刚度：$\kappa_{ij} \leftarrow \min\big(1,\, \kappa_{ij} + \eta_{\text{stiff}} |h_{\text{proj}, i} \cdot W_{\text{out}, ij}^{\text{slow}}|\big)$；
     - 按 `fast_clear_ratio` 衰减清空 `w_out_fast`（腾出清醒期快突触容量给下一个新任务，对应 **Synaptic Homeostasis Hypothesis, Tononi & Cirelli 2014**）。
  2. **REM 稳态突触修剪与正交化（REM Homeostatic Downscaling）**：注入微弱丘脑随机高斯/Walsh 梦境噪声，对低刚度（$\kappa_{ij} \ll 0.1$）且低营养分 $T_{ij}$ 的寄生亚阈值突触执行温和反 Hebbian 去相关与结构修剪，防止多任务累积后突触饱和。

### 4.3 v0.3 新增验收基准与单元测试设计

为严格量化 v0.3 抗灾难性遗忘能力，设计以下零妥协基准与单测套件：

1. **三阶段无回看顺序持续学习基准（`SequentialDisjointDomainsEnv`）**：
   - **协议**：
     - **Phase 1（Task 1，符号域 `A..F` 或前缀协议 `@K:V;`）**：清醒交互学习 → 清空上下文 → 触发 1 次 `sleep_phase()`；
     - **Phase 2（Task 2，符号域 `G..L` 或括号延迟帧 `[Tag...=]:V;`，绝不出现 Task 1 数据）**：清醒交互学习 → 清空上下文 → 触发 1 次 `sleep_phase()`；
     - **Phase 3（Task 3，混合算术/位移映射域 `#K:V;`，绝不出现 Task 1 & 2 数据）**：清醒交互学习 → 清空上下文 → 触发 1 次 `sleep_phase()`；
     - **Final Zero-Shot Recall Exam**：在彻底 `reset_transient()` 后，不给任何答案提示，依次混排抽考 `Task 1`、`Task 2`、`Task 3` 的全部未揭示考题（256-way exact byte match）。
   - **核心指标**：
     - **平均终态保持率（Average Retained Accuracy）**：$\frac{1}{3}(\text{Acc}_1 + \text{Acc}_2 + \text{Acc}_3) \ge 80\%$（随机基线 $0.39\%$）；
     - **后向遗忘率（Backward Transfer / Forgetting, BWT）**：$\text{Acc}_1^{\text{after T1}} - \text{Acc}_1^{\text{after T3}} \le 10\%$（对比关闭 `sleep_phase` 的 v0.2 基线预期遗忘率下降 $> 50\%$）；
     - **前向学习保留度（Forward Plasticity）**：不能靠“彻底冻死网络”作弊——若在 Final Exam 后新增 **Phase 4（Task 1 显式规则反转）**，模型仍须在 $\le 2$ 个曝光轮次内将旧键值更新为新值（验证可塑性-稳定性双重达标）。
2. **新增单元测试（`tests/test_cortex_v3_wake_sleep.py`）**：
   - `test_sleep_phase_zero_external_leakage`：确认睡眠期不读取任何未经历的未来考题信息，且空缓冲睡眠对网络输出分布保持幂等稳定；
   - `test_shh_fast_weight_clearance_and_slow_transfer`：验证一次 NREM 睡眠后 `||w_out_fast||` 显著下降（腾出快容量），而 `||w_out_slow||` 接管预测且清醒期考题准确率不降反升；
   - `test_stiffness_protects_task1_under_task2_load_while_allowing_explicit_rebind`：直接检验突触刚度 $\kappa_{ij}$ 对跨任务干扰的屏蔽力与对高惊讶度同键反转的解锁能力；
   - `test_genome_size_remains_under_1024_bytes`：加上 6 个睡眠基因后，`230 × 4 = 920 Bytes < 1 KB`，坚守基因组瓶颈红线。

### 4.4 风险与工程权衡分析

| 潜在风险维度 | 失效机理 | v0.3 架构级缓解与权衡策略 |
| :--- | :--- | :--- |
| **1. 幻觉自我强化（Hallucination Amplification）** | 若睡眠期采用纯自由自回归生成重放，尚未学稳的错误预测字节会被当作真值再次写入 $W_{\text{out}}^{\text{slow}}$，引发正反馈记忆扭曲。 | **锚定尖波涟漪 + 置信度门控**：NREM 重放以 `hip_tokens` 中高惊讶度真实短片段作为锚点前缀，且仅当读出分布归一化负熵（确定性）高于演化阈值时才允许向 $W_{\text{out}}^{\text{slow}}$ 转移权重。 |
| **2. 可塑性-稳定性死锁（Plasticity-Stability Deadlock）** | 突触刚度 $\kappa_{ij}$ 若单调递增至 1，经历十余个任务后整个 `256×256` 读出矩阵将被彻底锁死（丧失终身适应能力）。 | **惊讶度平方解锁 + REM 代谢半衰期**：高预测误差（$\text{surprise}_t \to 1$）瞬时穿透刚度保护；同时每次睡眠期对未被近期重放激活的刚度施加 `stiffness_decay` 指数衰减，并维持每行总刚度预算上限。 |
| **3. 情景缓冲环容量瓶颈 vs 基因组纯粹性** | 缓冲环过大会退化为传统深度强化学习的 Replay Buffer，违背生物低功耗原则；过小则可能被单一高频重复包刷屏（Buffer Washout）。 | **惊讶度门控入环 + 多样性替换**：仅当 $g_{\text{ach}} \cdot \text{surprise}_t > \tau_{\text{hip}}$（即新知识首次出现或发生反转时）才触发入环；已滚瓜烂熟的零误差重复曝光（$\text{surprise}_t \approx 0$）绝不占用海马槽位，使 32 个微槽足以覆盖数十种独立键值规则。 |
| **4. Apple MLX 演化期吞吐开销** | 在进化循环中加入睡眠阶段若包含长串行 Python 循环，会拖慢 `[Pop=64]` 在 Metal GPU 上的世代评估耗时。 | **批量并行涟漪张量步**：将 $C_{\text{hip}}$ 中采样的 $K$ 条短涟漪拼合为 `[Pop, K, L_frag]` 或短固定步数（如 `16` 步）纯 MLX 矩阵乘积一次性重放，单次睡眠耗时控制在毫秒级，对总演化时长影响 `< 8%`。 |
