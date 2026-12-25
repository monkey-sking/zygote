# Zygote 2024–2026 前沿文献调研、开源底座核查与外部基准路线图

> 核查日期：2026-12-25。本文严格区分 **`一手实证`**（直读 arXiv API 原文摘要、GitHub API 仓库元数据/LICENSE/README）与 **`二手检索摘要`**（搜索引擎聚合综述），供 `Zygote` 从 `v0.2` 演进至 `v0.3` 及外部基准验证直接参考。

---

## 一、2024–2026 五大前沿阵营核查表

| 阵营 / 代表工作 | 来源与许可证核查（2026-12-25） | 核心机制 | 相对 `Zygote` 的缺口 / 边界 |
| :--- | :--- | :--- | :--- |
| **1. Google Research：`Titans` → `Nested Learning`** | `一手`：[arXiv:2501.00663](https://arxiv.org/abs/2501.00663)（2024-12）、[arXiv:2512.24695](https://arxiv.org/abs/2512.24695)（2025-12）；社区复现 [lucidrains/titans-pytorch](https://github.com/lucidrains/titans-pytorch)（2,020★，**MIT**，`2026-12-22`） | `一手`：推理期在线更新深层记忆模块；将模型统一表述为多层嵌套优化问题（`二手摘要`：含惊讶度门控与多时间尺度 Continuum Memory System / Hope） | **网络拓扑完全静态锁死**，预训练依赖大规模全局反向传播，无发育修剪、无基因压缩分化 |
| **2. Stanford / NVIDIA：`TTT-E2E`** | `一手`：[arXiv:2512.23675](https://arxiv.org/abs/2512.23675)（2025-12）；[test-time-training/e2e](https://github.com/test-time-training/e2e)（723★，**`None` 无许可证**，`2026-02-15`） | `一手`：把长上下文建模转化为持续学习——滑窗 Transformer 在推理期通过 next-token 预测在线跑梯度下降压进权重，并靠元学习优化初值 | ① 推理期需保存激活并执行局部反向传播；② 长程非平稳流下存在**梯度可塑性丧失（Loss of Plasticity）**风险；③ 官方仓库无许可证，不可直接复用代码 |
| **3. Pathway：`BDH` → `BDH-CQ`** | `一手`：[arXiv:2509.26507](https://arxiv.org/abs/2509.26507)（2025-09）、[arXiv:2608.09888](https://arxiv.org/abs/2608.09888)（2026-08）；[pathwaycom/bdh](https://github.com/pathwaycom/bdh)（3,595★，**MIT**）；[pathwaycom/arc-task-gen](https://github.com/pathwaycom/arc-task-gen)（10,747★，**MIT**，`2026-08-11`） | `一手`：推理期持续更新循环记忆 + 在高维隐空间多步迭代推理（不吐外部 CoT），在 ARC-AGI-1 评测（`二手摘要`：150M 达 `29.5% pass@2`，单题推理约 `\$0.0007`） | `一手 README` 明确未开源推理期持续学习核心；仍靠反向传播预训练，无发育修剪与同 DNA 异体分化 |
| **4. 冻结 LLM + 记忆侧车：`Larimar` / `MemoryLLM` / `SEAL`** | `一手`：[IBM-Labs/larimar](https://github.com/IBM-Labs/larimar)（37★，**Apache-2.0**，`2025-09-18`，[arXiv:2403.11901](https://arxiv.org/abs/2403.11901)）；[wangyu-ustc/MemoryLLM](https://github.com/wangyu-ustc/MemoryLLM)（332★，**MIT**，`2025-07-28`）；[Continual-Intelligence/SEAL](https://github.com/Continual-Intelligence/SEAL)（1,911★，**MIT**，`2025-08-01`，[arXiv:2506.10943](https://arxiv.org/abs/2506.10943)） | `一手`：`Larimar` 为冻结 LLM 挂载分布式情景记忆侧车，支持单次（one-shot）无重训事实更新；`SEAL` 让 LLM 生成自编辑微调数据与指令更新权重 | `SEAL` 仍需昂贵微调循环；`Larimar` 证明了“冻结皮层 + 零反传侧车”路线在 ICML 与工程上的可行性，但其记忆结构本身静态，无经历驱动的拓扑演化 |
| **5. 局部学习 / 预测编码：`PCX` + `Prospective Configuration`** | `一手`：[liukidar/pcx](https://github.com/liukidar/pcx)（114★，**Apache-2.0**，`2026-10-26`，[arXiv:2407.01163](https://arxiv.org/abs/2407.01163)） | `一手`：标准化 JAX 预测编码基准库；`二手摘要`：牛津 Bogacz/Salvatori/Millidge 团队的 **Prospective Configuration**（先经反馈回路收敛到目标活动，再局部更新突触）已扩至 100+ 层并在持续学习中抗遗忘优于反向传播 | 依赖 JAX（Apple Silicon M5 无 Metal 加速），无基因演化与结构新陈代谢 |

---

## 二、三大科学洞见与可直接吸收的 `v0.3` 数学升级

### 1. Sutton *Nature*（2024）为 `Zygote` 的「修剪 + 萌发」提供核心理论支点
- `二手摘要`：Dohare & Richard Sutton（*Nature* 2024-08，*Loss of plasticity in deep continual learning*）证明，常规神经网络在非平稳流中长期靠梯度下降（SGD / Adam / TTT）持续学习，会不可逆地发生**可塑性丧失（Loss of Plasticity）**——单元饱和、死亡、有效秩坍缩；其根治手段 *Continual Backpropagation* 正是非梯度的**效用监测 + 淘汰低效单元 + 随机重新萌发连接（generate-and-test）**。
- **工程推论**：目前 `Titans` / `TTT-E2E` / `Gated DeltaNet` 均聚焦权重更新而缺少结构新陈代谢。**500–1,000 轮长程非平稳漂移马拉松**是 `Zygote` 最具决定性的差异化战场。

### 2. 借鉴 `Gated DeltaNet-2`（2026）：将标量 `g_ach` 升级为解耦的「通道级擦除门 + 写入门」
- `二手摘要`：2025–2026 线性快权重（`DeltaNet → Gated DeltaNet → Gated DeltaNet-2 / Sparse Delta Memory`）表明，单一标量门把擦除与写入绑死会加剧跨键串扰；拆分为**独立通道级擦除门（erase gate）与写入门（write gate）** + 稀疏寻址，可在同算力下大幅抬升记忆容量上限（突破线性矩阵 $m > d_k$ 的几何串扰瓶颈）。
- **落地到 `Zygote`**：`v0.2` 的 Rao-Ballard 局部预测误差（`target_oh - probs`）+ Dentate-Gyrus `k-WTA` 已等价于 Sparse Softmax Delta Rule；`v0.3` 可把标量胆碱能门 `g_ach` 升级为向量级独立擦除/写入门控，实现定向覆盖旧绑定而不波及无关微柱记忆。

### 3. 借鉴 Bazhenov Lab「无缓冲睡眠重放巩固（SRC）」与牛津「Prospective Configuration」
- `二手摘要`：UCSD Bazhenov 实验室的 **Sleep Replay Consolidation（SRC，2022–2026）** 证明：无需保存原始训练样本缓冲池，离线阶段仅靠低幅自发噪声触发皮层慢波振荡（Up/Down 状态），即可自发重激活旧记忆吸引子，并借局部赫布/STDP 规则把重叠记忆推向**正交子空间**，显著抑制 `Task 1 → Task 2 → Task 3` 灾难性遗忘。
- **落地到 `Zygote v0.3`**：
  1. 在输出误差驱动下增加短程反馈稳态迭代（Prospective Configuration 思路）后再局部改写突触；
  2. 在多任务间隔插入离线噪声慢波睡眠期（`sleep_replay()`），测试零原始样本回放下的旧任务保留曲线。

---

## 三、三条公认外部基准验证轨道（告别自编玩具题）

1. **轨道 A — Sutton 2024「千轮可塑性马拉松」**：
   - 连续 500–1,000 次非平稳映射置换，同预算对比 `Zygote`（完整发育与结构新陈代谢）、`Zygote-RandomSparse`（同稀疏度随机掩码消融）、`Online SGD / TTT-Linear`、以及 `Gated DeltaNet-2` 固定结构基线。
   - **检验目标**：验证 `Online SGD` 在长程漂移后段是否掉分，以及 `Zygote` 的结构新陈代谢与低内存（无反向图）优势。
2. **轨道 B — 接入 [pathwaycom/arc-task-gen](https://github.com/pathwaycom/arc-task-gen)（MIT，10.7K★）**：
   - 使用 Pathway 为 `BDH-CQ` 开源的 ARC-AGI-1 同分布原创任务生成器（先切小网格 3×3 / 5×5 子集），检验 `Zygote` 内部多圈循环推敲（Internal Ticks）+ 零反传少样本规则归纳，与公开文献基准对齐。
3. **轨道 C — `Frozen Local MLX LLM + Zygote Sidecar` 跑 `LongMemEval` 知识更新子集**：
   - 参考 `IBM-Labs/larimar`（Apache-2.0）侧车思路，在 M5 Pro 64 GB 上用本地冻结 MLX 开源小模型/Embedding 作为“语言感觉皮层”，后端挂载 `Zygote` 微柱作为**活体海马体侧车**，在公开基准 **LongMemEval**（ICLR 2025）的 *Knowledge Updates* 与 *Multi-Session Recall* 子集上，与 **RAG** 和 **长上下文** 同场对比延迟、显存占用与跨会话事实覆写准确率。

---

## 四、核心战略聚焦

- **明确禁区**：不用零阶演化从零硬拼通用 LLM 百科预训练。
- **稀缺生态位**：**「`< 1–2 KB` 基因发育 + Sutton 式结构新陈代谢抗可塑性丧失 + 解耦擦除/写入 Sparse Delta 局部可塑性 + 无缓冲睡眠正交重放」**——产品化落点为 **① 本地冻结 LLM 旁路挂载的活体海马体侧车（Zygote Sidecar）** 与 **② 端侧千轮不退化的低功耗实时自适应核**。

---

## 五、补记：MLX 硬件稀疏加速实测、Sidecar 源码级接口与深层/程序演化（2026-12-25）

### 1. 本机 Apple M5 Pro GPU 实测：`mlx 0.33.0` 原生两大 Metal 内核直接破除“假稀疏”瓶颈
- **`mx.block_masked_mm(..., block_size=32, mask_rhs=...)`**（`一手本机实测`，`Device(gpu, 0)`，60 轮均值，75% 微柱束剪枝）：
  - `N=2048, B=64`（419 万候选突触）：`w * mask` 稠密 `1.168 ms` / 裸稠密 `0.735 ms` / **`mx.block_masked_mm` `0.427 ms`**（**实测 `2.73×` vs 掩码、`1.72×` vs 裸稠密**，`max_abs_diff = 2.11e-3`）。
  - `N=4096, B=64`（1,678 万候选突触）：`w * mask` 稠密 `2.487 ms` / 裸稠密 `0.890 ms` / **`mx.block_masked_mm` `0.422 ms`**（**实测 `5.90×` vs 掩码、`2.11×` vs 裸稠密**，`max_abs_diff = 2.34e-3`）。
  - **直接架构动作**：`v0.3` 将微柱宽度升级为 **`COL_DIM = 32`** 并按微柱束做块掩码修剪，无需手写 C++ Metal Shader 即可把发育剪枝转化为实打实的 `2×–6×` 真实硬件加速与内存带宽削减。
- **`mx.fast.gated_delta_update`**（`一手源码核查`）：`mlx 0.33.0` 原生融合 Metal 内核（`ml-explore/mlx-lm` 已在 `mlx_lm/models/qwen3_next/layers.py:L144` 正式调用），可用于 `v0.3` 加速微柱内解耦擦除/写入快权重并构建最严苛的原生 `Gated DeltaNet` 基线。

### 2. `Zygote Sidecar` 挂接本地冻结 LLM 的零入侵源码接口
- **[ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)**（8,075★，**MIT**，`2026-12-17` 推送，`一手源码核查`）：
  - `mlx_lm/models/qwen3/model.py`（L38, L102）与 `mlx_lm/models/llama/model.py`（L48, L118）均原生暴露 `input_embeddings: Optional[mx.array] = None`。
  - **MVP 挂载方案**：不改一行 `mlx-lm` 源码——`Zygote` 接收本轮 query 嵌入后经活体突触检索出 `K=4~8` 个潜空间记忆前缀向量，直接拼到 `input_embeddings` 前部送入冻结的本地 `Qwen3 / Llama`（参考 [wangyu-ustc/MemoryLLM](https://github.com/wangyu-ustc/MemoryLLM) `M+` [arXiv:2502.00592](https://arxiv.org/abs/2502.00592) 潜空间记忆前缀与 [IBM-Labs/larimar](https://github.com/IBM-Labs/larimar) 侧车范式；Meta [facebookresearch/memory](https://github.com/facebookresearch/memory) 属集群预训练架构且 `license=NOASSERTION`，不采用）。
- **个人真实非平稳试验田**：除公开基准 `LongMemEval` 外，可直接对接本机 [organon](file:///Users/runking/dev/organon/README.md)（`v0.6.0`）的跨会话共激活与意图路由流，实测零云费、零反传下的本地持续自适应效果。

### 3. 深层无反传学习与程序级开放式演化（`v0.3 → v0.4` 备选）
- **Equilibrium Propagation + 睡眠重放**（`一手 arXiv 摘要`）：[arXiv:2509.26003](https://arxiv.org/abs/2509.26003)（残差跳连将 Hopfield 能量网 EP 可训深度翻倍）与 [arXiv:2508.14081](https://arxiv.org/abs/2508.14081)（多层循环 EP 引入睡眠重放缓解类增量灾难性遗忘）；叠加主动树突（Active Dendrites，`二手摘要`）可用于多层上下文子回路切分。
- **突破 CMA-ES 连续参数上限**（`一手 GitHub + arXiv`）：[SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)（1,632★，**Apache-2.0**，`2026-12-24` 推送，[arXiv:2509.19349](https://arxiv.org/abs/2509.19349)）支持 LLM 驱动的程序级开放式演化——可作为外层直接演化 `Zygote` 的局部可塑性方程与修剪代码本身，内层仍由 `Sep-CMA-ES` + M5 Pro GPU 块稀疏内核快速试炼筛选。

