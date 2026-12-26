# Zygote — An AI-Assisted Continual-Learning & Local-Plasticity Testbed on Apple MLX

> **Author & Methodology Disclosure**: I am a 15-year game designer (not an ML PhD) who built this 9-iteration (`v0.1 → v0.9.1`) experimental testbed on Apple Silicon (`M5 Pro` / MLX) in collaboration with AI coding agents, then ran pre-release adversarial code audits (including independent read-only reviews by **Claude Code** and **Codex**). We are **not** claiming to beat backpropagation in general. The most useful result in this repository is a **reproducible failure mode** — plus the exact ablations, archived candidate programs, and code fixes that survived scrutiny.

### Headline Finding (`v0.9.1` 5-Seed Causality Audit)

In `v0.9`, an LLM-mutated zero-backprop rule (`g1_b_3_gem`) appeared to cut 6-hour-ahead `ETTh1` forecasting MSE more than in half (`0.466` vs `Adam 1.016`). A pre-release code audit caught a subtle bug in `eval_on_etth1_stream`: labels `y_t = z[t + 6]` were revealed immediately at step `t` (`feedback_delay=0`) instead of 6 hours later (`feedback_delay=6`). Enforcing strict causal `feedback_delay=6` across 5 unseen seeds (`201..205`):
- `g1_b_3_gem` collapses **6.17×** (`0.466 ± 0.022 → 2.877 ± 0.112`, right at naive 6h persistence `2.903`).
- `Tuned Adam` (`1.016 → 1.034`), `Continual Backprop` (*Nature* 2024, `1.018 → 1.050`), and linear `Online RLS` (`1.002 → 1.093`) barely move.
- Re-ranking all 44 archived candidates on `val` under `feedback_delay=6` reverts **both** islands to simple hand-written seed rules.

![Post-v0.9 5-Seed Causality Audit](results/v9_1_causality_audit.png)

### What Held Up vs. What Failed (Honest Summary Across `v0.1 → v0.9.1`)

- **Genuinely solid / reproducible**:
  1. **`v0.9.1` feedback-timing reversal** ([v9_1_causality_audit.json](results/v9_1_causality_audit.json)): automated rule search readily latches onto subtle evaluation-protocol bugs unless causality is regression-tested.
  2. **`v0.5.1` fair-crucible negative result** ([v5_crucible.py](src/zygote/v5_crucible.py)): hand-tuned bio-inspired heuristics lost to clean `plain_sparse_delta` (`+16.5 pp`) and `StandardAdamMLP` once confounders were removed.
  3. **Apple Silicon `COL_DIM=32` `mx.block_masked_mm` microbenchmark** (`v0.4 / v0.5`): `4.1×–5.7×` speedup over masked dense `w * mask` and `1.6×–1.9×` over dense at `N=4,096`.
  4. **Constrained outer-loop search & in-repo ablations (`v0.1–v0.8`)**: experience-driven pruning beats random pruning on synthetic twins (`v0.1–v0.2`), and fixed-RAM associative fast weights improve repeated-pattern prediction over online neural baselines on our self-contained in-repo corpus (`v0.8`), while classic unbounded `Adaptive PPM-5` remains stronger overall.
- **Explicit caveats & post-audit code fixes landed in `v0.9.1`**:
  - Genome sizes (`832 B`, `72 B`, `40 B`) measure **evolved search-parameter encodings**, NOT full runtime weights/projections/optimizer RAM.
  - Pre-release external audits caught `v0.7`/`v0.8` test-slice byte overlaps, `v0.8` GRU `update_every=4` unfairness in 1-shot rebind, `v0.9` Island B dropping `aux["fast2"]` in `dh`, and `v0.9` `fast2` baseline asymmetry; **all of those code bugs are now fixed and covered by unit tests** (`67 passed`), while historical tables below retain their original run numbers with explicit caveats rather than silently rewriting history.

### Quickstart (Zero Private Dependencies)

```bash
uv sync --extra dev
uv run pytest -v
uv run python -m zygote.v9_evolve --audit-causality   # Reproduces the 5-seed ETTh1 delay=0 vs delay=6 audit
```

---

## Zygote v0.1 (Historical Iteration Log)

A bio-developmental neural architecture built natively on **Apple MLX** (`M5 Pro` unified memory).

Instead of deploying frozen weight matrices learned by global backpropagation, `Zygote` evolves a compact (`< 1 KB`, ~200 float32 genes) pluripotent **DNA seed** specifying:

1. **Developmental morphogenesis & pruning** — infant synaptic overgrowth trimmed by activity- and trophic-factor-driven pruning and sprouting, producing distinct physical circuit topologies and epigenetic states from the **exact same DNA** depending on developmental habitat.
2. **Internal deliberation ticks** — multi-tick recurrent settling inside `H_fast` and `H_mem` interneurons with adaptive energy-based halting.
3. **Zero-backprop continual plasticity** — three-factor neuromodulated Oja-homeostatic fast/slow synapses that retain learned rules across context/session resets and rapidly adapt to secret rule reversals.

## Modules

- `src/zygote/genome.py` — Compact DNA parameterization, `.npz` serialization, and vectorized developmental decoding.
- `src/zygote/envs.py` — Dual habitats with shared 10D sensory / 2-action interface: `ForagingPoisonEnv` (volatile rapid-reversal + session resets) and `DelayedRhythmEnv` (delayed working-memory trials).
- `src/zygote/organism.py` — Batched `[Pop, N, N]` MLX organism engine with Dale's-law signs, strict mask zero-leakage, epigenetic modulation, and structural remodeling.
- `src/zygote/evolution.py` — Separable CMA-ES + elitist evolutionary loop with metabolic synapse/tick penalties.
- `src/zygote/baselines.py` — Iso-parameter `MiniTransformer` and `StaticRNN` meta-trained via `AdamW` backpropagation for fair frozen-weight comparison.
- `src/zygote/experiments.py` — Orchestrates `evolve`, `benchmark`, and `twins` (+ cross-habitat swap) evaluation and exports `results/metrics.json`.
- `src/zygote/viz.py` — Multi-panel matplotlib figures (`benchmark_adaptation.png`, `twin_differentiation.png`).
- `src/zygote/cli.py` — `zygote evolve|twins|benchmark|all`.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v
uv run zygote all
```

## Verified Results (v0.1, Apple M5 Pro / MLX 0.33.0)

- **Unit & Invariant Tests**: `6 passed` (zero masked-edge leakage, 2,600-step Oja/L1 budget homeostasis, exact twin determinism, pruning viability floor, `H_mem` working-memory synapse dependence).
- **Compact DNA Seed**: `208` float32 genes (**`832` bytes**), `0` backpropagation at lifetime/test time.
- **Dual-Habitat Evolution** (140 gens, Pop=64, `193.7s`): Fitness `120.6 → 207.9` (mean `99.9 → 191.6`); Habitat A `85.4%` (`rst1 94.4%–100%`), Habitat B `98.8%`; pruning `46.0%` / `52.2%`.

### Continual Adaptation Benchmark (`10 seeds × 300 steps`, context wiped every `12` steps, rule flipped every `60` steps)

| Model | Footprint | Train Method | Overall Acc | Post-Reset Step 1 (Context Wiped) |
| :--- | :--- | :--- | :---: | :---: |
| **Zygote** | **832 B DNA (208 genes)** | Sep-CMA-ES + 3-factor local plasticity (0 backprop) | **88.3%** | **96.0%** |
| **MiniTransformer** | 3,678 params | AdamW ICL (`final_ce=0.2308`), frozen at test | 78.5% | 53.0% |
| **StaticRNN (GRU)** | 2,246 params | AdamW ICL (`final_ce=0.2025`), frozen at test | 87.5% | 45.5% |

### Identical-DNA Twin Differentiation (`seed_genome.npz` cloned into Habitat A vs Habitat B, `400` dev steps)

- **Pure-experience Jaccard divergence (0 embryonic noise)**: `0.780` (16-pair cohort: `0.779 ± 0.003`).
- **Topology & Epigenetic Divergence**:
  - Twin A (volatile reversals): `H_mem→H_mem = 0.000`, `reflex = 0.054`, `inhibitory = 0.340`, `epi_plast = 0.145`, pruned `59.2%`.
  - Twin B (calm delayed memory): `H_mem→H_mem = 0.398`, `reflex = 0.006`, `inhibitory = 0.166`, `epi_plast = 0.012`, pruned `59.2%`.
- **Cross-Habitat Swap (Frozen Adult Mask & Locked Epigenetic State)**:
  - Tested on Habitat A (volatile): **Twin A `87.8%`** vs Twin B `76.5%`
  - Tested on Habitat B (delayed): **Twin B `95.0%`** vs Twin A `42.2%`

Charts: [results/benchmark_adaptation.png](results/benchmark_adaptation.png) · [results/twin_differentiation.png](results/twin_differentiation.png)

---

## Zygote v0.2 — Cortical Microcolumns & 256-Byte Continual Streams (Apple M5 Pro / MLX 0.33.0)

Scales up from 48 scalar neurons to **24 microcolumns × 16 neurons (`384` cortical neurons + `256`-byte readout = `163,840` candidate synapses)** driven by a **`222`-gene (`888`-byte) DNA seed** with **zero hardcoded byte IDs** and **zero backpropagation at lifetime/test time**.

- **Interactive Offline Lab (no server needed)**: [studio/zygote_studio.html](studio/zygote_studio.html) (generated by `uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html`, authored via `Gemini.app` delegation).
- **Technical Docs & Research**:
  - [Docs/ARCHITECTURE_AND_V03_WAKE_SLEEP.md](Docs/ARCHITECTURE_AND_V03_WAKE_SLEEP.md) — Mathematical breakdown & v0.3 Wake-Sleep CLS blueprint
  - [Docs/EVALUATION_AND_POSITIONING.md](Docs/EVALUATION_AND_POSITIONING.md) — Four falsifiable evaluation gates & sidecar niche positioning
  - [Docs/FRONTIER_RESEARCH_2025_2026.md](Docs/FRONTIER_RESEARCH_2025_2026.md) — 2024–2026 primary-source literature review (`Titans`, `BDH-CQ`, `Sutton 2024`, `Gated DeltaNet-2`, `SRC`)
- **Tests**: `14 passed` (`tests/test_zygote.py`, `tests/test_cortex_v2.py`, `tests/test_studio_export.py`).
- **Dual-Habitat Evolution** (55 gens, `Pop=32`, `260.1s`): Fitness `99.8 → 233.2`; Hab A `post-wipe 97.9%–100.0%`, Hab B `100.0%`; saved to [results/cortex_seed_genome.npz](results/cortex_seed_genome.npz) (`888` B).

### 256-Byte Exact-Match Continual Benchmark (`8 seeds × 4 live rebinding regimes`, chance = `0.39%`)

| Model | Footprint | In-Session (S0) | **Post-Wipe (S1–S3)** | Hab B (5–7 Distractors) | Pruned |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Zygote v0.2`** (0 backprop) | **888 B DNA → 49.9K adult syn** | **93.0%** | **93.5%** | **90.6%** | **53.5%** |
| **`ByteTransformer`** (frozen AdamW ICL) | 59,604 params | 9.0%* | 2.2% | — | — |
| **`ByteGRU`** (frozen AdamW ICL) | 62,624 params | 5.5%* | 3.0% | — | — |

*\*Note on baseline convergence:* Under the fixed 650–900 step training budget (`lr=4e-3–5e-3`, 3 restarts), both `ByteTransformer` (`final_loss=3.93`) and `ByteGRU` (`final_loss=3.96`) stalled on the 256-byte induction-head saddle (whereas an earlier unseeded single-shot probe of the exact same 3-tap content-addressable `ByteTransformer` escaped the saddle to `loss=0.074` / `100.0%` Session-0 ICL). `Zygote v0.2` shows zero saddle instability across seeds.

### Identical-DNA Microcolumnar Twin Differentiation + Random-Pruning Control + Lesion Ablation

- **Pure-experience Jaccard (0 embryonic noise)**: `0.558` (`ctx=0.601`, `out=0.494`; 16-pair cohort `0.584 ± 0.010`).
- **256-Way Cross-Habitat Swap (Frozen Adult Mask vs Equal-Density Random Mask)**:
  - **Habitat A (Volatile 256B KV)**: **Twin A `98.0%`** vs Twin B `75.6%` vs Random Mask `46.1%` (**+51.9%** over equal-sparsity random pruning)
  - **Habitat B (Delayed 256B Frames)**: **Twin B `65.4%`** vs Twin A `42.2%` vs Random Mask `39.3%` (**+26.1%** over equal-sparsity random pruning)
- **Live Brain Lesion Ablation** ([results/studio_data.json](results/studio_data.json)):
  - `intact`: Hab A `93.8%` (`64,404` syn) · Hab B `50.0%` (`47,415` syn)
  - `lesion_hmem` (ablate prefrontal `H_mem`): Hab A **`100.0%`** (+6.2%, removes interference!) · Hab B **`10.0%`** (−40.0%)
  - `lesion_hfast` (ablate fast `H_fast`): Hab A **`3.1%`** (−90.7%) · Hab B **`0.0%`** (−50.0%)

Charts: [results/cortex_benchmark_256byte.png](results/cortex_benchmark_256byte.png) · [results/cortex_twin_microcolumns.png](results/cortex_twin_microcolumns.png)

---

## Zygote v0.3 — Wake-Sleep CLS, Sutton Marathon & Gate 1 Living Sidecar (Apple M5 Pro / MLX 0.33.0)

Extends `v0.2`'s `222`-gene genome with `8` Wake-Sleep & metaplasticity genes (**`D_V3_GENOME = 230`, `920 B < 1 KB`**), warm-started phylogenetically from [results/cortex_seed_genome.npz](results/cortex_seed_genome.npz). Zero episode replay buffer, zero backpropagation at lifetime/test time, zero oracle write gate.

### Key Mechanisms
- **`src/zygote/v3_genome.py`** — 8 evolved Wake-Sleep / metaplasticity genes (`erase_gain`, `write_gain`, `swr_conf_thresh`, `swr_replay_lr`, `stiff_grow`, `stiff_prot`, `stiff_unlock`, `fast_clear`) with closed default `H_mem` prior for arbitrary non-frame ASCII key pools.
- **`src/zygote/v3_organism.py` (`WakeSleepCortex`)** — decoupled erase/write (`Gated DeltaNet-2` style), prediction-error-driven contradiction stiffness unlock (`e_j^2`), active-row `oja_slow` norm conservation on contradicted keys, buffer-free `sleep_phase` (spontaneous 256-byte thalamic babble probe counting + stiffness-shielded `fast → slow` transfer `exp(-stiff_prot * stiff / 2.5)` + SHY fast-weight clearance + blank-brain idempotency), and `metabolic_turnover(turnover_rate=0.03)`.
- **`src/zygote/v3_envs.py` / `v3_experiments.py` / `v3_viz.py`** — 6 disjoint sequential domains (`60` distinct printable ASCII keys excluding syntax delimiters, zero revisit + Phase 7 explicit Task 1 reversal) and 150-regime Dohare & Sutton (*Nature* 2024) loss-of-plasticity marathon.
- **`src/zygote/sidecar.py` (`ZygoteSidecar`, authored via `Gemini.app` delegation)** — self-contained zero-backprop Dentate-Gyrus n-gram character receptor sidecar (`teach`, read-only `query`, `wipe_session`, buffer-free `sleep_consolidate`) benchmarked vs `ExactDictStore` and `FrozenWindowStore`.
- **Interactive Offline Lab (Tab 5 added via `Gemini.app` delegation)**: [studio/zygote_studio.html](studio/zygote_studio.html) now embeds both [results/v3_metrics.json](results/v3_metrics.json) and [results/sidecar_metrics.json](results/sidecar_metrics.json).

### Quickstart (v0.3 + Sidecar + Studio)

```bash
uv run pytest -v
uv run zygote v3-all
uv run python -m zygote.sidecar --out results/sidecar_metrics.json --n-seeds 5
uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
```

### 6-Domain Sequential Continual Benchmark (`8 seeds × 60 disjoint keys`, zero revisit + Phase 7 Task-1 reversal)

- **Evolution** (`30` gens, `Pop=24`, `115.8s`): Fitness `152.3 → 234.4` peak (`226.3` Gen 30, multi-seed validation winner `es_mean=213.1`); saved to [results/v3_seed_genome.npz](results/v3_seed_genome.npz) (`920 B`).

| Model | Oracle Gate? | Mean 6-Task | Task 1 Retained | T1 Forgetting | Phase-7 T1 Reversal | Tasks `[T1..T6]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Zygote v0.3` (Wake-Sleep, `920 B` DNA)** | No | **86.7%** | **87.5%** | **+11.2%** | **86.3%** | `[87.5, 82.5, 75.0, 87.5, 95.0, 92.5]` |
| **`Zygote v0.2` (No-Sleep real baseline)** | No | 62.3% | 48.7% | +42.5% | 91.2% | `[48.7, 52.5, 50.0, 62.5, 71.3, 88.7]` |
| **`Stream Online-TTT`** | No | 3.8% | 2.5% | +48.7% | 0.0% | `[2.5, 3.8, 6.2, 3.8, 3.8, 2.5]` |
| **`Oracle-Gated TTT-Linear`** | Yes | 97.1% | 96.2% | +3.7% | 78.8% | `[96.2, 98.8, 92.5, 98.8, 97.5, 98.8]` |
| **`Oracle-Gated Online Adam ReLU-MLP`** | Yes | 30.4% | 11.2% | +88.8% | 41.2% | `[11.2, 35.0, 12.5, 32.5, 56.2, 35.0]` |

*Note:* Compared against the real `v0.2` (`BatchedCortex`) baseline, `v0.3` Wake-Sleep CLS gains **+24.4 pts** on `mean6` and reduces `Task 1` forgetting nearly **4×** (`+42.5% → +11.2%`). Against `Oracle-Gated TTT-Linear`, `v0.3` achieves higher Phase-7 reversal plasticity (`86.3%` vs `78.8%`) without an oracle label gate.

### 150-Regime Sutton (*Nature* 2024) Loss-of-Plasticity Marathon (`4 seeds`, 12 keys rebound 150 times)

| Model | Early (`R1..10`) | Mid (`R66..85`) | **Late (`R130..150`)** | Dead ReLUs (Late) |
| :--- | :---: | :---: | :---: | :---: |
| **`Zygote v0.3` (Sleep + 3% Turnover)** | **94.4%** | **86.8%** | **81.8%** | — |
| **`Online Adam ReLU-MLP` (30 steps/reg)** | 40.6% | 8.3% | 8.3% | **100.0%** |
| **`Stream Online-TTT` (no oracle gate)** | 8.1% | 7.5% | 8.5% | — |

### Gate 1 Living Sidecar Benchmark (`5 seeds`, 30 multi-char facts, 10 contradiction updates, 4 sessions)

| Model | ExactRet | UpdateOvr | **Typo-1c** | **Typo-2c** | Post-Sleep Exact | Post-Sleep Typo | Avg Query | Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zygote_sidecar`** | **100.0%** | **100.0%** | **100.0%** | **98.7%** | **100.0%** | **100.0%** | 0.1465 ms | 567.8 KB |
| **`exact_dict`** | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0002 ms | 3.1 KB |
| **`frozen_window`** | 25.0% | 50.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0002 ms | 1.0 KB |

Charts: [results/v3_wake_sleep_continual.png](results/v3_wake_sleep_continual.png) · [results/v3_sutton_marathon.png](results/v3_sutton_marathon.png)

### Next Horizon (`v0.4` Hardware Sparsity & Local LLM Sidecar)

Per our M5 Pro hardware benchmarks and `mlx-lm` source inspection in [Docs/FRONTIER_RESEARCH_2025_2026.md](Docs/FRONTIER_RESEARCH_2025_2026.md) (Section 5), shipped in **`Zygote v0.4`** below!

---

## Zygote v0.4 — True Block-Sparse Kernel (`COL_DIM=32`), Local `Qwen3-4B-4bit` Hook & Head-to-Head RAG Showdown (Apple M5 Pro / MLX 0.33.0)

Closes the gap from `v0.3`'s character-only sidecar to a **real local LLM living-memory sidecar** backed by `mlx 0.33.0` native block sparsity (`mx.block_masked_mm`), zero-intrusion `mlx-lm` `Qwen3-4B-4bit` integration, and an un-strawmanned showdown against `SemanticRAGBaseline` and `RollingSummaryBaseline`.

### Quickstart (`v0.4`)

```bash
uv pip install -e ".[dev,llm]"
uv run zygote v4-sparse --out results/v4_sparse_bench.json
uv run zygote v4-showdown --results-dir results --eval-queries 100 --lme-items 20
uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
```

### 1. Step 0 Capacity Probe: `v0.3` Char-Only vs `v0.4` Semantic Block-Sparse (`33%` Dynamic Updates)

| Capacity (`M`) | Updates | `v0.3` Exact | `v0.3` Update | **`v0.4` Exact** | **`v0.4` Update** | **`v0.4` Post-Sleep** | Write / Query | Footprint |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `30` | `10` | `30.0%` | `90.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `1.18 / 0.77 ms` | `993 KB` |
| `100` | `33` | `37.0%` | `97.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `1.28 / 1.81 ms` | `2.1 MB` |
| `300` | `100` | `19.0%` | `57.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `1.64 / 1.33 ms` | `5.3 MB` |
| `500` | `166` | `19.8%` | `59.6%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `1.78 / 0.60 ms` | `8.5 MB` |

### 2. Hardware True Block-Sparse Kernel (`COL_DIM = 32`, `mx.block_masked_mm`, `B=64`, [v4_sparse_bench.json](results/v4_sparse_bench.json))

| Matrix `N×N` | Block Sparsity | Active Synapses | `block_masked_mm` | `w * mask` | Dense | **vs `w * mask`** | **vs Dense** | MaxDiff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `87.5%` | `131,072` | `0.1594 ms` | `0.2506 ms` | `0.2603 ms` | **`1.57×`** | **`1.63×`** | `0.00461` |
| `2048` | `75.0%` | `1,048,576` | `0.1793 ms` | `0.4576 ms` | `0.2376 ms` | **`2.55×`** | **`1.32×`** | `0.00394` |
| `4096` | `75.0%` | `4,194,304` | `0.3145 ms` | `1.2937 ms` | `0.5047 ms` | **`4.11×`** | **`1.60×`** | `0.00379` |
| `4096` | `87.5%` | `2,097,152` | `0.2718 ms` | `1.3311 ms` | `0.5076 ms` | **`4.90×`** | **`1.87×`** | `0.00400` |

### 3. Local `Qwen3-4B-4bit` Zero-Intrusion Hook (`mlx-lm 0.32.2`)

- **Model Load**: `mlx-community/Qwen3-4B-4bit` (`hidden_dim=2560`) loads in **`1.10s–1.64s`** on M5 Pro GPU.
- **Native `input_embeddings` Prefix Probe**: `[1, 4, 2560]` soft prefix injected into unmodified `Qwen3Model` (`30.23 ms`, `prob_cosine=0.4228`, `logit_max_abs_diff=9.09`, zero NaN).
- **Anisotropy Fix**: bilingual `PromptEOL` + per-language mean-centering (`All-but-the-Top`) lifted paraphrase-vs-unrelated cosine margin from `+0.116 → +0.548` (EN) and `+0.037 → +0.362` (ZH).

### 4. Dynamic Bilingual QA Showdown (`120` entities, `192` events, `72` updates, `100` stratified queries, same frozen `Qwen3-4B-4bit`)

| Model | Overall | Paraphrase | **Update Override** | Long-Term Retained | **Stale Halluc. (↓)** | Write / Query | Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Zygote v0.4` (Block-Sparse Semantic)** | `81.0%` | `68.0%` | **`80.0%`** | `88.0%` | **`0.0%`** | `0.788 / 0.852 ms` | `7,052 KB` |
| **`RAG-Cosine` (strong dense RAG)** | **`87.0%`** | **`92.0%`** | `72.0%` | `88.0%` | `8.0%` | `0.038 / 0.118 ms` | `1,934 KB` |
| **`RAG-RecencyHybrid` (BM25 + recency)** | `82.0%` | `88.0%` | `48.0%` | **`92.0%`** | `14.0%` | `0.020 / 0.367 ms` | `1,934 KB` |
| **`RollingSummary` (bounded window)** | `28.0%` | `28.0%` | `44.0%` | `16.0%` | `1.0%` | `0.006 / 0.083 ms` | `161 KB` |
| **`FrozenContext` (no memory)** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000 / 0.001 ms` | `0 KB` |

### 5. Real Public `LongMemEval` (`knowledge-update`, `20` items from `longmemeval_oracle.json`)

| Model | Accuracy | Avg End-to-End Latency |
| :--- | :---: | :---: |
| **`Zygote v0.4`** | `35.0%` | `207.8 ms` |
| **`RAG-RecencyHybrid`** | `35.0%` | `178.3 ms` |
| **`RAG-Cosine`** | **`40.0%`** | `179.7 ms` |
| **`RollingSummary`** | **`40.0%`** | `172.5 ms` |
| **`FrozenContext`** | `0.0%` | `96.7 ms` |

### Honest Assessment: Where `Zygote v0.4` Wins vs Where Vector RAG Wins

> **Transparency Note (post-`v0.4` source audit):** In the bilingual dynamic suite, `zygote_v4` received explicit `entity` / `is_update` slot hints during `teach()` and returned `slot_texts[]` strings to the LLM (not aligned end-to-end latent prefix steering). On unlabelled multi-turn `LongMemEval`, where those hints do not exist, `Zygote v0.4` (`35.0%`) trailed `RAG-Cosine` (`40.0%`). Conclusion: **competing with Vector RAG on append-only text-fragment retrieval is NOT Zygote's native niche** — `v0.5` returns directly to native `COL_DIM=32` block-sparse developmental microcircuits on multi-hop latent-state composition and non-stationary continuous control (domains RAG cannot solve).

- **Where `Zygote v0.4` Wins**:
  - **Dynamic overwrite & stale-fact suppression**: **`80.0%`** Update Override (`+8.0` pts over `RAG-Cosine`, `+32.0` pts over `RAG-RecencyHybrid`) and **`0.0%`** stale hallucination rate (vs `8.0%–14.0%` for append-only RAG).
  - **Fixed-capacity continual scaling**: **`100.0%`** exact/update/post-sleep accuracy up to `M=500` dynamic facts (vs `19.8%` for `v0.3` char-only).
  - **Real hardware block sparsity**: **`4.11×–4.90×`** speedup over `w * mask` and **`1.60×–1.87×`** over dense at `N=4096`.
- **Where Vector RAG Wins**:
  - **Zero-overlap paraphrase recall (`92.0%` vs `68.0%`)**: dense `2560D` cosine dot products retain finer phrasing similarity than a random `50%` block-pruned `k-WTA` expansion across many similar-topic entities.
  - **Raw index latency & memory (`0.038 / 0.118 ms`, `1.9 MB` vs `0.788 / 0.852 ms`, `7.0 MB`)**: plain append-only float32 vectors remain faster and leaner than dual-timescale cortical matrices.
  - **Unstructured verbose multi-turn dialogue (`LongMemEval`)**: without explicit entity/contradiction extraction, `RAG-Cosine` / `RollingSummary` (`40.0%`) slightly edge `Zygote v0.4` (`35.0%`).

Charts: [results/v4_sparse_speedup.png](results/v4_sparse_speedup.png) · [results/v4_showdown_rag.png](results/v4_showdown_rag.png) · Interactive Studio (Tabs 1–7): [studio/zygote_studio.html](studio/zygote_studio.html)

---

## Zygote v0.5 — Native `COL_DIM=32` Block-Sparse Scaling Law, 2-Hop Latent World & 120-Regime Continuous Control (Apple M5 Pro / MLX 0.33.0)

Returns directly to `Zygote`'s irreducible bio-developmental niche — **domains where Vector RAG cannot participate**:
- **Zero `slot_texts[]`**, **zero `entity`/`is_update`/regime-boundary oracle tags**, **zero backpropagation at lifetime/test time**.
- Single **`960 B` (`240` float32 genes < 2 KB)** developmental DNA ([v5_genome.py](src/zygote/v5_genome.py)) expands dynamically to **`N = 512 / 1,024 / 2,048 / 4,096`** neurons (**up to `16.78M` candidate synapses**) with **`COL_DIM = 32` microcolumn block pruning** executed natively via **`mx.block_masked_mm(..., block_size=32, mask_rhs=...)`** ([v5_cortex.py](src/zygote/v5_cortex.py)).
- Non-strawman strong baselines ([v5_baselines.py](src/zygote/v5_baselines.py)): faithful **Dohare & Sutton (*Nature* 2024) `ContinualBackpropMLP`** (with per-unit Adam age `t_u` to prevent global-step spike bias!), exact **Sherman-Morrison `OnlineRLS`**, and `StandardAdamMLP`.

### Quickstart (`v0.5`)

```bash
uv run zygote v5-all --results-dir results --n-chains 100 --n-regimes 120
uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
uv run pytest -v
```

### 1. Scaling Law from the Exact Same `960 B` DNA (`100` 2-Hop Chains = `200` Edges, `87.5%` Block Pruning)

| Scale (`N`) | Active / Candidate Synapses | `1-Hop (A→B)` | **`2-Hop (A→B→C)`** | **`2-Hop Mutated`** | `block_masked_mm` Speedup vs `w*mask` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `32,768 / 262,144` | `79.0%` | `36.0%` | `48.6%` | `1.19×` |
| `1,024` | `131,072 / 1,048,576` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `1.20×` |
| `2,048` | `524,288 / 4,194,304` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`2.58×`** |
| `4,096` | **`2,097,152 / 16,777,216`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`5.72×`** |

### 2. Battlefield A — 2-Hop Latent-State Compositional Graph World (`100` Chains / `200` Edges, `3` Seeds, `A→C` Never Shown)

| Model | `1-Hop` | **`2-Hop (A→B→C)`** | **`2-Hop Mutated`** | Query Latency | Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Zygote v0.5` (`960 B` DNA, 0 backprop)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.477 ms`** | `1,025 KB` |
| **`Online RLS` (Sherman-Morrison, `D=128`)** | `87.0%` | `59.7%` | `42.9%` | `0.818 ms` | `192 KB` |
| **`Continual Backprop` (*Nature* 2024, 8 passes)** | `0.7%` | `1.0%` | `2.9%` | `1.230 ms` | `580 KB` |
| **`Standard Adam ReLU-MLP` (8 passes)** | `0.0%` | `1.0%` | `1.9%` | `1.251 ms` | `580 KB` |

### 3. Battlefield B — 120-Regime Non-Stationary Continuous Sensorimotor Control (`3` Seeds, Unannounced Flips / Rotations / Gain Jumps)

| Model | Early MSE (`R1..15`) | **Late MSE (`R101..120`, ↓)** | **Recovery Steps (↓)** | Latency | Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Online RLS` (linear-adaptive optimal)** | `0.1113` | **`0.1338`** | **`8.5 st`** | `0.009 ms/st` | `0.2 KB` |
| **`Zygote v0.5` (0-backprop block-sparse)** | `0.1385` | **`0.1478`** | **`8.6 st`** | `0.362 ms/st` | `11.0 KB` |
| **`Continual Backprop` (*Nature* 2024)** | `0.3109` | `0.2509` | `12.3 st` | `0.042 ms/st` | `5.3 KB` |
| **`Standard Adam ReLU-MLP`** | `0.3387` | `0.5167` | `18.1 st` | `0.026 ms/st` | `5.3 KB` |

Charts: [results/v5_scaling_multihop.png](results/v5_scaling_multihop.png) · [results/v5_control_marathon.png](results/v5_control_marathon.png)

---

### `v0.5.1` Fair Crucible Audit — Separating True Moat from Math Dividend ([v5_crucible.py](src/zygote/v5_crucible.py))

Following a post-`v0.5` source audit, we ran two strictly controlled crucibles removing every confounder (identical `1024D` sparse `k-WTA` receptors + identical `87.5%` `COL_DIM=32` block mask in Crucible 1; strongly nonlinear quadratic + quadrant-XOR targets that break linear `OnlineRLS` + true living hidden-layer FA & metabolic turnover vs frozen RF in Crucible 2).

#### Crucible 1 — Same-`1024D`, Same-`87.5%` Block-Mask Sequential 2-Hop Continual Learning (`6` domains × `30` chains = `360` edges, silent `B→C_new` rewiring + `16` noise edges, `3` seeds)

| Model | Mean 6-Dom 2-Hop | Domain-1 Retained | D1 Forgetting | Mutated `B→C_new` | Ghost Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`plain_sparse_delta`** (NO sleep/stiffness/unlock) | **`68.0%`** | **`14.4%`** | **`+85.6%`** | **`80.6%`** | **`0.0%`** |
| **`zygote_v5_full`** (Full WS + Stiffness + Unlock) | `51.5%` | `6.7%` | `+93.3%` | `75.0%` | `0.0%` |
| **`no_sleep_dual`** (Dual fast/slow, NO sleep) | `49.4%` | `4.4%` | `+95.6%` | `47.2%` | `0.0%` |
| **`hebbian_hopfield`** (Outer product, no delta) | `13.0%` | `10.0%` | `+88.9%` | `2.8%` | `13.9%` |

#### Crucible 2 — Strongly Nonlinear 120-Regime Control (`Quadratic xᵀQ_r x + Quadrant XOR`, `hidden=128`, `80 st/reg`, `3` seeds)

| Model | Early MSE (`R1..15`) | Mid MSE (`R51..70`) | **Late MSE (`R101..120`, ↓)** | Latency | Memory | Replacements |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`standard_adam_mlp`** (`hidden=128`, no repl) | `0.6108` | **`0.4864`** | **`0.5088`** | `0.027 ms/st` | `10.5 KB` | — |
| **`frozen_rf_nlms`** (Frozen RF + NLMS, NO turnover) | **`0.5343`** | `0.5463` | **`0.5473`** | `0.008 ms/st` | `3.5 KB` | `0` |
| **`zygote_v5_1_living`** (Local FA + Turnover) | `0.5469` | `0.5605` | `0.5705` | `0.021 ms/st` | `4.5 KB` | `1,916` |
| **`online_rls`** (Linear Only — broken as expected) | `0.5868` | `0.5983` | `0.6167` | `0.007 ms/st` | `0.2 KB` | — |
| **`continual_backprop`** (*Nature* 2024, `repl=0.002`) | `0.8372` | `0.7849` | `0.8009` | `0.041 ms/st` | `10.5 KB` | `2,316` |

#### Honest Scientific Verdict (`v0.5.1`)
1. **What IS genuinely proven**:
   - **`COL_DIM=32` `mx.block_masked_mm` Metal GPU acceleration**: real `4.11×–5.72×` wall-clock speedup over `w * mask` and `1.60×–1.87×` over dense at `N=4,096`.
   - **High-dimensional sparse `k-WTA` expansion + local Delta Rule (`yi - pred`)**: massively crushes pure Hebbian/Hopfield (`68.0%` vs `13.0%` 2-hop, `80.6%` vs `2.8%` mutation) and achieves **zero stale ghost rate (`0.0%`)** under dynamic edge rewiring.
   - **Wake-Sleep + stiffness beats dual-weight without sleep** (`+27.8` pts on silent mutation: `75.0%` vs `47.2%`).
   - **Experience-driven twin differentiation (`v0.1` / `v0.2`)** beats equal-sparsity random-pruning controls by **`+26.1%` to `+51.9%`** when **outer-loop evolution (`Sep-CMA-ES`)** optimizes the developmental rules.
2. **What was DISPROVEN / exposed as heuristic drag when controlled fairly**:
   - In Crucible 1 (`360` crowded edges), **`plain_sparse_delta` (`68.0%`) beat `zygote_v5_full` (`51.5%`) by `+16.5` pts** — the heuristic `is_contra` row-decay + dual split misfired on partial `k-WTA` overlaps and caused **more** forgetting on earlier domains (`D1=6.7%` vs `14.4%`).
   - In Crucible 2 (strongly nonlinear `80 st/reg` control), **`frozen_rf_nlms` (`0.5473`, `0.008 ms`) slightly beat `zygote_v5_1_living` (`0.5705`, `0.021 ms`)**, and **true-gradient `standard_adam_mlp` (`0.5088`) beat both** (while aggressive `repl=0.002` churn hurt `continual_backprop` to `0.8009`).
   - **Key takeaway for `v0.6`**: stop layering hand-tuned heuristics (`is_contra` thresholds, arbitrary FA+turnover churn). The real open moat is **simpler sparse block-masked delta substrates + outer-loop evolutionary discovery of the plasticity rule itself** (e.g., `Sep-CMA-ES` / `ShinkaEvolve` over the update equation), tested strictly against `plain_sparse_delta`, `frozen_rf_nlms`, and tuned `Adam` / `CBP`!

Chart: [results/v5_crucible.png](results/v5_crucible.png) · Metrics: [results/v5_crucible_metrics.json](results/v5_crucible_metrics.json)

---

## Zygote v0.6 — Disjoint-Split Evolutionary Search Over Local Plasticity Equations ([v6_evolved_plasticity.py](src/zygote/v6_evolved_plasticity.py))

Removes hand-tuned heuristic thresholds, embeds the `v0.5.1` baselines bit-for-bit identically at the origin (`z = 0`), enforces disjoint Train / Val / 5-Seed Held-Out Test splits, and lets `Sep-CMA-ES` optimize coefficients inside a constrained local plasticity equation family.

### Quickstart (`v0.6`)

```bash
uv run zygote v6-all --results-dir results
uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
uv run pytest -v
```

### 1. Found Mathematical Equations (Readable Gene Translation)

#### A. Graph Plasticity Equation (**`72 B` search-parameter genome**, `18` float32 genes; origin == `plain_sparse_delta`)

```text
ΔW_ij = M_block · [ +1.249·x_i·(e_j^+)^1.22  - 1.631·x_i·(e_j^-)^0.94  + 0.299·x_i·y_j ]
shield_ij = 1.0                                      # search turned stiffness shield OFF
sleep: W ← (1 - 0.044)·W + 0.183·tanh(1.31·W)       # found within constrained rule family
row_norm_cap = 3.07, gain_rec = 1.33, hop1_leak = 0.072
```

- **Key insight**: Within the parameterized update family, outer-loop search turned our hand-coded stiffness shield off (`prot = 0.0`) and selected a smooth **bistable synaptic consolidation map** (`0.956·W + 0.183·tanh(1.31·W)`) paired with asymmetric write (`(e^+)^1.22`), stronger erase (`-1.631`), and gentle Hebbian anchoring (`+0.299·x_i·y_j`).

#### B. Control Plasticity Law (**`60 B` DNA**, `15` float32 genes; locked `4 → 128 ReLU → 2`; origin == `frozen_rf_nlms`)

```text
η_eff = 0.097 / (0.361 + ||h||²)
ΔW_slow = η_eff · h_eff ⊗ e                          # precond_mix = 0.459 (per-unit firing-variance scaling)
W_fast = 0                                           # evolution turned dual fast readout OFF
ΔW_in = 0.2500 · x ⊗ (e·B_fb ⊙ 1[h>0])               # fixed random Feedback Alignment (no W_outᵀ transport!)
turnover_rate = 0                                    # evolution turned metabolic turnover OFF
```

- **Honest bound note**: `lr_fa = 0.25`, `b_fa_scale = 2.0`, `rf_cap = 6.0`, and `b_in_lr = 0.05` hit their configured search bounds—meaning evolution strongly pushed toward **fast direct Feedback Alignment with nearly frozen input biases `b_in`** + **variance-preconditioned NLMS readout**, while rejecting turnover churn (`turnover_rate = 0`).

### 2. Held-Out 5 Unseen Test Seeds (`mean ± std`) & OOD Generalization

#### Graph Crucible (`1024D / 87.5%` `COL_DIM=32` Block-Sparse 2-Hop Continual, Zero Backprop)

| Split | Model | Mean 2-Hop | Domain-1 Retained | Mutated `B→C_new` | Ghost Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Test (6 Dom, 5 unseen seeds)** | **`Zygote v0.6` Evolved (`72 B`)** | **`97.0 ± 1.1%`** | **`90.7 ± 3.9%`** | **`88.3 ± 4.1%`** | `3.3%` |
| **Test (6 Dom, 5 unseen seeds)** | `plain_sparse_delta` (origin) | `70.0 ± 1.6%` | `12.7 ± 4.4%` | `75.0 ± 11.8%` | `0.0%` |
| **OOD (10 Dom = 600 edges, `N=1024`)** | **`Zygote v0.6` Evolved** | **`65.2 ± 1.1%`** | **`64.4%`** | **`33.3%`** | `13.9%` |
| **OOD (10 Dom = 600 edges, `N=1024`)** | `plain_sparse_delta` | `40.3 ± 1.1%` | `1.1%` | `19.4%` | `0.0%` |
| **OOD (10 Dom = 600 edges, `N=2048`)** | **`Zygote v0.6` Evolved** | **`99.3 ± 0.5%`** | **`100.0%`** | `25.0%`* | `75.0%`* |
| **OOD (10 Dom = 600 edges, `N=2048`)** | `plain_sparse_delta` | `95.3 ± 0.5%` | `73.3%` | **`100.0%`** | **`0.0%`** |

*\*Honest OOD stability-plasticity catch:* At `N=2048`, 10 sequential cycles of bistable `0.956·W + 0.183·tanh(1.31·W)` sharpening drove `D1` retention to **`100.0%`** (`mean10 = 99.3%`), but deepened the attractor wells enough to resist silent `B→C_new` rewiring (`25.0%`, `ghost = 75.0%`) vs `plain_sparse_delta`'s `100.0%`.

#### Nonlinear Control Crucible (`120` Regimes × `80` Steps, `5` Unseen Seeds, Locked `4 → 128 ReLU → 2`)

| Model | Early MSE (`R1..15`) | **Late MSE (`R101..120`, ↓)** | Latency | Replacements |
| :--- | :---: | :---: | :---: | :---: |
| **`Zygote v0.6` Evolved (`60 B` FA + Precond NLMS)** | **`0.4467`** | **`0.4088 ± 0.0202`** | `0.035 ms/st` | `0` |
| **`tuned_continual_backprop`** (*Nature* 2024, val-tuned `rr=1e-4`) | `0.6074` | `0.4848 ± 0.0300` | `0.071 ms/st` | `121` |
| **`standard_adam_mlp`** (true backprop) | `0.5974` | `0.5003 ± 0.0254` | `0.049 ms/st` | `0` |
| **`frozen_rf_nlms`** (origin baseline) | `0.5115` | `0.5370 ± 0.0219` | **`0.020 ms/st`** | `0` |
| **`online_rls`** (linear only) | `0.5707` | `0.6065 ± 0.0301` | `0.016 ms/st` | `0` |

### Historical Note (`v0.1 → v0.6`, with Post-Audit Caveats)

Under disjoint held-out synthetic seeds (noting small baseline tuning grids and settled-window MSE reporting in control):
1. **Hand-tuned bio-heuristics lost to clean math (`v0.5.1`), while outer-loop parameter search over smooth local equations outperformed the origin and fixed baseline configs on these synthetic tasks (`v0.6`)**:
   - On 6-domain continual 2-hop composition: **`+27.0 pp`** mean accuracy and **`+78.0 pp`** Domain-1 retention over `plain_sparse_delta` (`97.0%` vs `70.0%`, `90.7%` vs `12.7%`) using an `18`-gene (`72 B` parameter encoding) update rule.
   - On 120-regime nonlinear control (settled second half of each regime, locked `4 → 128 ReLU → 2`): **`−15.7%` lower settled MSE** than `ContinualBackpropMLP` (`rr=1e-4`) and **`−18.3%` lower** than `StandardAdamMLP`.
2. **Hardware microbenchmark**: `COL_DIM=32` `mx.block_masked_mm` achieves **`4.11×–5.72×`** speedup over `w * mask` and **`1.60×–1.87×`** over dense at `N=4,096`.
3. **Clear boundary conditions**:
   - Append-only text-fragment retrieval (`LongMemEval`) belongs to Vector RAG, not `Zygote`.
   - Unbounded bistable sleep sharpening (`tanh`) trades late-stage plasticity on OOD `10`-domain `N=2048` mutations (`25%` vs `100%`).

Chart: [results/v6_evolved_law.png](results/v6_evolved_law.png) · Metrics: [results/v6_metrics.json](results/v6_metrics.json) · Offline Studio (Tabs 1–9): [studio/zygote_studio.html](studio/zygote_studio.html)

---

## Zygote v0.7 — Bounded OOD Law, Real Lagrangian 2-Link Arm & Real Multi-Domain Byte Stream ([v7_runner.py](src/zygote/v7_runner.py))

Closes all three boundaries surfaced in `v0.6` and steps out of synthetic XOR/graphs into **real rigid-body Lagrangian physics** and **real non-overlapping multi-domain repository byte streams**.

### Quickstart (`v0.7`)

```bash
uv run zygote v7-all --results-dir results
uv run python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
uv run pytest -v
```

### 1. Goal 1 — Breaking the `v0.6` OOD Over-Consolidation Wall (`88 B` DNA `< 128 B`, [v7_graph_law.py](src/zygote/v7_graph_law.py))

```text
c_neg = 1 + 3.42·tanh(1.29·||e⁻||)
ΔW_ij = M_block · [ +0.76·x_i·(e_j^+)^1.14  - 1.37·c_neg·(1+0.44·|W_ij|)·x_i·(e_j^-)^1.15  + 0.07·x_i·y_j ]
sleep: W ← W + 0.158·tanh(1.04·W)·(1 - 0.20·clip(||W_row||/2.63, 0, 1))   [|W| ≤ 0.70]
```

| Scale (Held-Out Unseen Seeds) | `Zygote v0.7` Mean / D1 | **`v0.7` Mutated / Ghost** | `plain_sparse_delta` Mean / D1 | `plain` Mutated | `block_masked_mm` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`6dom_1024`** (`5` seeds) | **`96.6 ± 0.9%` / `92.0%`** | **`91.7%` / `1.7%`** | `70.0 ± 1.6%` / `12.7%` | `75.0%` | — |
| **`10dom_1024`** (`3` seeds) | **`70.1 ± 0.8%` / `70.0%`** | **`55.6%` / `2.8%`** | `40.3 ± 1.1%` / `1.1%` | `19.4%` | — |
| **`10dom_2048`** (`3` seeds) | **`99.7 ± 0.5%` / `100.0%`** | **`88.9%` / `11.1%`** *(was `25.0%`!)* | `95.3 ± 0.5%` / `73.3%` | `100.0%` | **`2.51×`** |
| **`10dom_4096`** (`16.78M` syn) | **`100.0 ± 0.0%` / `100.0%`** | `62.5%` / `37.5%` | `100.0%` / `100.0%` | `100.0%` | **`5.32×`** |

### 2. Goal 2 — Real Lagrangian 2-Link Manipulator Inverse Dynamics (`80` Regimes, Payload `0.25–3.5×`, `5` Unseen Seeds, [v7_robot_arm.py](src/zygote/v7_robot_arm.py))

All baselines were fairly tuned on disjoint `val_seeds` (`Adam lr=0.01`, `CBP lr=0.01, rr=5e-4`). `Zygote v0.7` (`40 B` unlocked FA+NLMS law, zero backprop, zero weight transport; **no parameter hit box bounds**):

| Model | Mean MSE | **Late MSE (`R61..80`, ↓)** | Torque RMSE | **Recovery Steps** | Control Loop | Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Zygote v0.7` (`40 B` FA+NLMS, 0-BP)** | **`0.0561`** | **`0.0553 ± 0.0255`** | **`3.55 N·m`** | **`12.1 st`** | **`40,645 Hz`** | `7.0 KB` |
| **`Online RLS` (linear)** | `0.0860` | `0.0803 ± 0.0240` | `4.40 N·m` | `15.3 st` | `71,349 Hz` | `0.6 KB` |
| **`Tuned CBP` (*Nature* 2024, `lr=0.01, rr=5e-4`)** | `0.0963` | `0.0817 ± 0.0277` | `4.66 N·m` | `20.1 st` | `20,547 Hz` | `16.5 KB` |
| **`Tuned Adam MLP` (`lr=0.01`)** | `0.1408` | `0.1466 ± 0.0377` | `5.63 N·m` | `22.6 st` | `29,736 Hz` | `16.5 KB` |
| **`Frozen Pretrained MLP`** | `0.3531` | `0.3369 ± 0.0746` | `8.91 N·m` | `24.7 st` | `87,025 Hz` | `5.5 KB` |

*Honest boundary note (`v0.7` Goal 2):* `v7_robot_arm.py` evaluates online i.i.d. state-torque inverse-dynamics regression against raw-feature MLPs and linear `OnlineRLS`; it does **not** yet benchmark closed-loop trajectory tracking stability or known-kinematics physical regressors (e.g., Slotine-Li linear-in-parameters adaptive control).

### 3. Goal 3 — Real Multi-Domain Non-Stationary Byte Stream (`Python / Markdown EN / JSON / Chinese Prose`, [v7_real_stream.py](src/zygote/v7_real_stream.py))

Zero pretraining, streaming byte-by-byte online adaptation across 3 disjoint corpus offsets (`val`-tuned `OnlineAdamByteMLP lr=0.005`):

| Model | **Overall BPB (↓)** | Switch `1–16B → 49–64B` | Latency | Python | Markdown EN | JSON | **Chinese Prose** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Zygote v0.7` (0-BP FA+Dual)** | **`4.718`** | `6.462 →` **`5.470`** | `0.063 ms/B` | `4.746` | **`5.514`** | `2.098` | **`6.514`** |
| **`Online Linear Delta`** | `5.017` | `6.098 → 5.564` | **`0.022 ms/B`** | `5.261` | `6.106` | `2.098` | `6.604` |
| **`Online Adam Byte MLP` (Backprop)** | `5.060` | `7.281 → 6.194` | `0.088 ms/B` | **`4.522`** | `5.588` | **`1.788`** | `8.344` |
| **`Frozen Python-Only MLP`** | `7.974` | `7.927 → 8.305` | `0.007 ms/B` | `4.283` | `7.466` | `4.706` | `15.439` |

*Honest domain split:* `Zygote v0.7` (0-BP) wins overall streaming `BPB` (`4.718` vs `5.060`), runs `28%` faster than `Online Adam`, and crushes high-entropy `Chinese_Prose` domain switches (`6.514` vs `8.344`); `Online Adam` remains slightly sharper on low-entropy structured ASCII (`Python 4.522`, `JSON 1.788`).

Charts: [results/v7_ood_pareto.png](results/v7_ood_pareto.png) · [results/v7_robot_arm.png](results/v7_robot_arm.png) · [results/v7_real_stream.png](results/v7_real_stream.png)

---

## Zygote v0.8 (`ZygoteSeq`) — Multi-Timescale Block-Sparse Sequence Model & Long-Range Induction

`ZygoteSeq` ([v8_seq.py](src/zygote/v8_seq.py), [v8_baselines.py](src/zygote/v8_baselines.py), [v8_runner.py](src/zygote/v8_runner.py)) evolves a **`128 B` (32-gene)** zero-backprop sequence plasticity DNA over strictly disjoint real repository byte splits (`train / val / test` separated by `256 B` guard gaps; excluding `v8*`, `cli.py`, `studio_export.py`, `studio_data.json`):

- **`MultiTimescaleStateBank` (`256 D`, `8 × COL_DIM=32`)**: 4 evolvable leaky integrators (`tau = (1.3, 7.6, 28.6, 115.2) B`) + continuous VSA bigram/trigram bindings — shared identically with `OnlineAdamSharedMLP`.
- **Hardware `COL_DIM=32` Block-Sparse Cortex (`256 → 512`, 75% block-sparse)**: dual-timescale readout + Direct Feedback Alignment (zero `W_outᵀ` weight transport; verified against Metal `mx.block_masked_mm` in [test_v8_seq.py](tests/test_v8_seq.py)).
- **Fixed `O(1)` Associative Fast-Weight Induction Head (`W_assoc`)**: 3 scales (`order = 2, 4, 6`) × `2` continuous random-projection winner-take-all heads (`512` slots each, pure float32 tensor ops, zero `dict`/hashing) updated by the `v0.7` bounded contradiction-boosted DeltaNet-2 law.

```text
tau=(1.3, 7.6, 28.6, 115.2) B
cortex: lr_s=1.47, lr_f=0.71(λ=0.039), lr_FA=0.165, gain=0.69
W_assoc: c_neg=1+1.58·tanh(1.35·||e⁻||), lr+=(2.50,2.17,0.82), lr-=0.99, cap=1.87
gates: assoc=(0.90,0.57,0.68), temp=1.09, surp_boost=0.12
```

### 1. Eval A — Self-Contained In-Repo Multi-Domain Byte Stream (`3 × 8 × 1,536 B = 36,840` test bytes)

> *Audit note (`v0.8`)*: Corpora are drawn from this repository's own source/docs/JSON files (not an external public corpus). In the archived `v0.8` run below, `train/val/test` splits were strictly disjoint (`256 B` guard gap), but the 3 test offsets shared `5,609 / 36,840` (`15.2%`) duplicate byte positions inside `test`, and `OnlineBackpropGRU` used `update_every=4` during the `n=20` 1-shot rebind probe (where `100%` meant `20/20` `P(new) > P(old)`, while first-encounter mutation BPB favored `PPM-5 5.356` vs `ZygoteSeq 5.702`). Both test-offset overlap and `update_every=1` rebind fairness have been fixed in `v8_seq.py` / `v8_runner.py` with a zero-overlap regression test.

All baselines were fairly tuned on the disjoint `val` split (`OnlineBackpropGRU lr=0.004, BPTT=12`, `OnlineAdamSharedMLP lr=0.003`, `AdaptivePPMByteLM decay=0.995`). `OnlineBackpropGRU` analytical BPTT gradients are verified against `float64` central finite differences (`< 1%`) across every gate.

| Model | **Overall BPB (±std, ↓)** | Python | MD (EN) | JSON | Chinese | Switch `64B → last 64B` | Latency | State RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Adaptive PPM-5` (`O(T)` hash tables)** | **`3.447 ± 0.029`** | **`3.306`** | **`3.980`** | `1.658` | **`4.845`** | **`4.542 → 3.644`** | **`0.044 ms/B`** | `2,309.3 KB` (`O(T)`) |
| **`ZygoteSeq v0.8` (0-BP, `W_assoc`)** | **`3.753 ± 0.056`** | `3.668` | `4.253` | `1.763` | `5.330` | `4.839 → 3.794` | `0.527 ms/B` | `4,626.5 KB` (`O(1)`) |
| **`Online Backprop GRU` (BPTT=12 + Adam)** | `3.997 ± 0.141` | `4.012` | `4.637` | **`1.507`** | `5.830` | `5.828 → 4.139` | `0.236 ms/B` | `822.8 KB` (`O(1)`) |
| **`Online Adam MLP` (shared `256 D`)** | `4.165 ± 0.104` | `4.127` | `4.778` | `1.642` | `6.112` | `5.651 → 4.200` | `0.172 ms/B` | `773.0 KB` (`O(1)`) |
| **`Zygote v0.7` (4B short window)** | `4.236 ± 0.096` | `4.163` | `4.837` | `1.922` | `6.021` | `5.643 → 4.344` | `0.101 ms/B` | `320.5 KB` (`O(1)`) |
| **`ZygoteSeq` (No `W_assoc` ablation)** | `4.583 ± 0.120` | `4.584` | `5.160` | `2.119` | `6.471` | `5.622 → 4.530` | `0.388 ms/B` | `1,542.5 KB` (`O(1)`) |
| **`Frozen Pretrained GRU` (Python train only)** | `7.869 ± 0.285` | `4.625` | `7.684` | `3.688` | `15.478` | `7.789 → 8.034` | `0.022 ms/B` | `822.8 KB` (`O(1)`) |

### 2. Eval B — Real Long-Range Induction (`n=48`, `L = 64 / 256 / 512 B`) & 1-Shot Post-Mutation Rebind (`n=20`)

| Model | All Cond. BPB (Top-1) | `L=64 B` | `L=256 B` | `L=512 B` | **1-Shot Rebind BPB** | **`P(old)` ↓ / `P(new)` ↑ (Win%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Adaptive PPM-5` (`O(T)`)** | **`0.717 (94.6%)`** | **`0.744 (93.4%)`** | **`0.690 (95.2%)`** | **`0.716 (95.2%)`** | `2.085` | `29.7% / 24.9% (75.0%)` |
| **`ZygoteSeq v0.8` (0-BP, `W_assoc`)** | **`1.262 (84.4%)`** | `0.936 (93.4%)` | `1.304 (83.1%)` | `1.531 (77.2%)` | **`0.767`** | **`5.4% / 63.8% (100.0%)`** |
| **`Zygote v0.7` (4B short window)** | `2.622 (56.3%)` | `2.320 (62.5%)` | `2.668 (53.2%)` | `2.866 (53.1%)` | — | — |
| **`Online Adam MLP` (shared `256 D`)** | `3.161 (43.2%)` | `3.199 (36.8%)` | `3.095 (50.0%)` | `3.182 (43.5%)` | `6.053` | `6.5% / 7.4% (40.0%)` |
| **`Online Backprop GRU` (BPTT=12)** | `3.267 (44.0%)` | `3.240 (37.5%)` | `3.179 (48.4%)` | `3.367 (46.2%)` | `6.564` | `3.3% / 6.7% (40.0%)` |
| **`ZygoteSeq` (No `W_assoc` ablation)** | `3.408 (45.9%)` | `3.316 (42.6%)` | `3.410 (50.8%)` | `3.492 (44.8%)` | `3.196` | `5.3% / 21.0% (90.0%)` |

*Honest verdict:* `ZygoteSeq v0.8` cleanly breaks the `v0.7` short-window ceiling (**`3.753` vs `4.236` on the same `1,536 B` stream / `4.718` in `v0.7`'s `640 B` eval**) and outperforms **every online neural baseline** (`Online Backprop GRU 3.997`, `Online Adam MLP 4.165`, `No W_assoc 4.583`) in overall BPB, cross-domain recovery, long-range identifier induction (`84.4%` vs `44.0%`), and **1-shot contradiction-erased rebinding (`100.0%` win rate, `P(new)=63.8%` vs `P(old)=5.4%`)** inside strictly `O(1)` tensor RAM and zero backprop. Meanwhile, classic **`Adaptive PPM-5`** still leads raw cumulative BPB (`3.447`), unchanged repetition (`94.6%`), and Python-loop latency (`0.044 ms/B`) using unbounded `O(T)` dynamic count tables (but gets stuck on stale counts after mutations: `P(old)=29.7% > P(new)=24.9%`), and **`Online Backprop GRU`** stays sharper on low-entropy `JSON` (`1.507`) with lower per-byte Python latency (`0.236 ms/B` vs `0.527 ms/B`).

Charts: [results/v8_seq_bpb.png](results/v8_seq_bpb.png) · [results/v8_induction_longrange.png](results/v8_induction_longrange.png)

---

## Zygote v0.9 (`Zygote-Evolve`) — Symbolic Learning-Law Discovery on Real Public Benchmarks

> **⚠️ Critical Post-`v0.9` Causality Correction (see `v0.9.1` Audit below):** The original `v0.9` `ETTh1` numbers below (`0.4394` for `g1_b_3_gem`) were measured under `feedback_delay=0` (revealing `y_t = z[t+6]` immediately after step `t`, before predicting `t+1`). Under strict real-world causality (`feedback_delay=6`), `g1_b_3_gem` collapses **6.34×** from `0.4394 → 2.7842` (worse than `Tuned Adam` `1.0284` and `Tuned CBP` `1.0459`), proving that the LLM evolver silently **reward-hacked the immediate-feedback leak** via its aggressive `aux["fast2"]` Kaczmarz readout. The original `v0.9` table is preserved below strictly as a transparent audit trail alongside the `v0.9.1` causal re-evaluation.

A miniature `ShinkaEvolve` / `FunSearch` programmatic evolution engine ([v9_datasets.py](src/zygote/v9_datasets.py), [v9_sandbox.py](src/zygote/v9_sandbox.py), [v9_evolve.py](src/zygote/v9_evolve.py)) evaluating **44/44 AST-validated executable Python update rules** (`8` seeds + **`12` real `Gemini.app` Carbon mutations** + `24` structural variants; Gen-2 combined dispatch `ebaae5` yielded `0` parseable candidates and is logged honestly in [v9_evolve_archive.json](results/v9_evolve_archive.json)) across two strictly isolated islands:

- **Island A (`backprop_free`)**: AST validator hard-bans `W2.T` / `.transpose` / `grads`, imports, I/O, `while`, dunders, and replay buffers.
- **Island B (`gradient_allowed`)**: allows exact local gradients with strictly `O(param_count)` pre-allocated state.
- **Real Public External Datasets (cached in git-ignored `data/v9_cache/`)**:
  1. **`Fashion-MNIST`** (`train=45k / val=15k / t10k=10k`, 25 unannounced patch-permutation + label-shift continual tasks × 5 unseen seeds).
  2. **`ETTh1`** (`17,420` hourly rows, strict chronological `train=[0..8,640]` → `48h` guard → `val=[8,688..12,960]` → `48h` guard → unseen future `test=[13,008..17,420]`, standardized on `train` stats only, 6h-ahead `[HUFL, MUFL, OT]`).
  3. **Zero-Shot OOD Transfer**: exact `v0.7` Lagrangian 2-link manipulator (`80` regimes × `5` unseen seeds, **zero re-evolution**).

### Discovered Champions (Both Selected on `val` — Both Authored by `Gemini.app`!)

#### Island A Champion — `g1_b_3_gem` (Strict Zero-Backprop, `origin=gemini_app`, `276` AST nodes)
```python
def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    den = float(np.dot(h, h)) + 0.28
    g2 = np.outer(h, err) / den
    state["W2"] = 0.9988 * state["W2"] + 0.42 * g2
    aux["fast2"] = 0.86 * aux["fast2"] + 0.60 * g2
    state["b2"] = 0.999 * state["b2"] + (0.22 / den) * err
    act = (pre > 0.0)
    aux["act_ema"] = 0.97 * aux["act_ema"] + 0.03 * act
    dh = np.dot(np.tanh(err * 1.5), B_fb) * (act + 0.14)
    g1 = np.outer(x, dh) / (float(np.dot(x, x)) + 0.8)
    aux["v1"] = 0.88 * aux["v1"] + 0.12 * (g1 * g1)
    state["W1"] = 0.999 * state["W1"] + 0.0085 * g1 / (np.sqrt(aux["v1"]) + 0.05)
    state["b1"] += 0.015 * (aux["act_ema"] < 0.04)
```

#### Island B Champion — `g1_g_0_gem` (Gradient Optimizer, `origin=gemini_app`, `198` AST nodes)
```python
def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = 0.0042
    b2 = 0.89
    bc2 = 1.0 - (b2 ** step)
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        params[k] *= 0.99994
        params[k] -= lr * g / (np.sqrt(v[k] / bc2) + 1e-6)
    h_den = float(np.dot(h, h)) + 1.5
    aux["fast2"] *= 0.94
    aux["fast2"] -= (0.045 / h_den) * grads["W2"]
    aux["fast2"] = np.clip(aux["fast2"], -1.5, 1.5)
```

### One-Shot Held-Out Test Results vs 5 `val`-Tuned Industrial Baselines

| Model | `Fashion-MNIST` Mean / Late (Ret.) ↑ | **`ETTh1` Future MSE / MAE ↓** | **OOD 2-Link Arm Late MSE ↓** |
| :--- | :---: | :---: | :---: |
| **`Island A Evolved` (`g1_b_3_gem`, 0-BP)** | `36.80% / 37.19%` (**`-0.2%`**) | **`0.4394 / 0.4073`** | `0.2548 ± 0.0353` |
| **`Island B Evolved` (`g1_g_0_gem`, Grad)** | `48.52% / 46.70%` (`-3.9%`) | `0.7716 / 0.5322` | `0.2153 ± 0.0321` |
| **`Tuned Fast RMSProp` (`lr=0.004, β2=0.95`)** | **`49.15% / 48.07%`** (`-3.0%`) | `0.8012 / 0.5501` | **`0.2000 ± 0.0361`** |
| **`Tuned Continual BP` (*Nature* 2024, `lr=0.004, rr=2e-4`)** | `48.88% / 47.78%` (`-2.1%`) | `1.0150 / 0.6404` | `0.2891 ± 0.0235` |
| **`Tuned Standard Adam` (`lr=0.0015`)** | `46.17% / 44.26%` (`-4.2%`) | `1.0126 / 0.6428` | `0.3144 ± 0.0194` |
| **`Tuned Lion` (Brain 2023, `lr=6e-4, 0.85/0.95`)** | `44.37% / 42.52%` (`-4.4%`) | `1.0702 / 0.6569` | `0.3354 ± 0.0302` |
| **`Frozen RF + NLMS` (0-BP, `lr=0.65`)** | `33.38% / 31.69%` (`-5.7%`) | `0.8788 / 0.5753` | `0.2198 ± 0.0324` |

### Component Ablation (Held-Out Seed `201`)

| Variant | `Island A` FMNIST Mean (Late) | **`Island A` ETTh1 MSE ↓** | `Island B` FMNIST Mean (Late) | `Island B` ETTh1 MSE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **`champion_full`** | `35.80% (34.17%)` | **`0.4394`** | `48.84% (47.50%)` | **`0.7716`** |
| **`champion_no_fast2`** | `36.16% (34.63%)` | `0.7672` *(+74.6% worse!)* | **`49.53% (48.06%)`** | `0.8017` |
| **Canonical Seed (`fa_nlms` / `fast_rms`)** | `25.24% (25.09%)` | `0.8910` *(2.03× worse!)* | `48.31% (46.30%)` | `0.8068` |

*Honest verdict:* `Fast-Decay RMSProp (β2=0.95)` holds **#1** on `Fashion-MNIST` (`49.15%`) and zero-shot OOD `2-Link Manipulator` (`0.2000`) — confirming that fast second-moment decay is a formidable baseline on non-stationary streams. However, on **real-world non-stationary hourly sensor forecasting (`ETTh1` unseen future 6 months)**, `Gemini.app`'s **strict zero-backprop symbolic discovery `g1_b_3_gem`** cut MSE nearly **in half** (`0.4394` vs `Fast-RMSProp 0.8012`, `Adam 1.0126`, `Lion 1.0702`, `CBP 1.0150`), and the ablation confirms `aux["fast2"]` dual-timescale Kaczmarz readout (`0.4394 → 0.7672` when removed) is the exact driver of that gain. On Island B, `g1_g_0_gem` beat `Adam`, `Lion`, and `CBP` on `ETTh1` (`0.7716`) and `OOD Arm` (`0.2153`), while `no_fast2` slightly boosted `Fashion-MNIST` (`48.84% → 49.53%`) at the expense of `ETTh1` (`0.7716 → 0.8017`).

Charts & Archive: [results/v9_symbolic_discovery.png](results/v9_symbolic_discovery.png) · [results/v9_metrics.json](results/v9_metrics.json) · [results/v9_evolve_archive.json](results/v9_evolve_archive.json)

---

## Zygote v0.9.1 — Post-`v0.9` Causality Audit (`5` Seeds): How `delay=0` Inverted Rule Rankings on `ETTh1`

Before publishing `v0.9`, a pre-release code audit of [v9_sandbox.py](src/zygote/v9_sandbox.py) caught a temporal-causality bug in `eval_on_etth1_stream`:

- `ETTh1` predicts `horizon = 6` hours ahead (`y_t = z[t + 6]`), so in reality `y_t` cannot be observed until hour `t + 6` (`feedback_delay = 6`).
- Original `v0.9` revealed `y_t = z[t + 6]` immediately at step `t` (`feedback_delay = 0`), right before step `t + 1` asked for `z[t + 7]`. Under `delay = 0`, a trivial leaked 1h-lag echo (`y_hat(t) = y(t - 1) = z[t + 5]`) achieves **`MSE = 0.2546`** (versus **`2.9030`** for true causal 6h persistence `y_hat(t) = z[t]`).
- Under `delay = 0`, search selected update rules (`g1_b_3_gem`, `g1_g_0_gem`) that heavily exploited the broken immediate-feedback protocol (combining aggressive readout updates with `aux["fast2"]`), whereas low-`lr` gradient baselines could not exploit the 1-step leak. Note that removing `fast2` alone does **not** fix `g1_b_3_gem` under `delay = 6` (`2.925 ± 0.091`) — its aggressive `W2` step size itself fails once feedback is delayed.

We patched `eval_on_etth1_stream` to enforce **`feedback_delay: int = 6` by default**, fixed Island B hidden gradients to backpropagate through `(W2 + fast2).T`, froze the historical `v0.9` archive at [results/v9_evolve_archive_v09_frozen.json](results/v9_evolve_archive_v09_frozen.json), added regression tests (`67 passed`), and ran a **5-seed (`201..205`)** causal re-evaluation (`uv run python -m zygote.v9_evolve --audit-causality`):

| Model (`ETTh1` unseen test, `4,300` future hours, `5` seeds `201..205`) | Original `delay=0` (Leaky) | **Strict Causal `delay=6` (↓)** | Collapse Ratio |
| :--- | :---: | :---: | :---: |
| **`Tuned Adam`** (`lr=0.0015`, backprop) | `1.0161 ± 0.0072` | **`1.0338 ± 0.0076`** | `1.02×` |
| **`Tuned Continual BP`** (*Nature* 2024, `lr=0.004, rr=2e-4`) | `1.0184 ± 0.0032` | **`1.0495 ± 0.0042`** | `1.03×` |
| **`Causal Island B`** (`seed_b_fast_adam`, re-selected on `val` w/ `d=6`) | `1.0192 ± 0.0043` | `1.0859 ± 0.0041` | `1.07×` |
| **`Online Linear RLS`** (causal linear time-series baseline) | `1.0018` | `1.0929` | `1.09×` |
| **`Tuned Fast RMSProp`** (`lr=0.0015, β2=0.95`) | `0.9069 ± 0.0084` | `1.1044 ± 0.0073` | `1.22×` |
| **`Tuned Lion`** (`lr=6e-4, 0.85/0.95`) | `1.0921 ± 0.0146` | `1.1187 ± 0.0147` | `1.02×` |
| **`Frozen RF + NLMS`** (`lr=0.05`, 0-BP) | `1.0640 ± 0.0204` | `1.2364 ± 0.0200` | `1.16×` |
| **`Causal Island A`** (`seed_a_signed_homeo_fa`, re-selected on `val` w/ `d=6`, 0-BP) | `0.9437 ± 0.0135` | `1.3015 ± 0.0166` | `1.38×` |
| **`v0.9 Island B`** (`g1_g_0_gem`, `delay=0`-selected) | `0.7744 ± 0.0075` | `1.3299 ± 0.0221` | `1.72×` |
| **`v0.9 Island A`** (`g1_b_3_gem`, `delay=0`-selected, 0-BP) | **`0.4660 ± 0.0221`** | **`2.8774 ± 0.1121`** | **`6.17×`** |
| **`v0.9 Island A (no fast2 ablation)`** | `0.7760 ± 0.0213` | `2.9245 ± 0.0912` | `3.77×` |
| *Reference: Causal 6h Persistence (`y_hat = z[t]`)* | — | *`2.9030`* | — |
| *Reference: Diagnostic Leaked 1h-Lag (`y_hat(t) = y(t-1)`)* | *`0.2546`* | — | — |

**Honest takeaway (`v0.9.1`):** Under strict `feedback_delay=6`, re-ranking all 44 archived candidates on the joint `FMNIST + ETTh1` validation score reverts **both** islands to clean hand-written seed rules (`seed_a_signed_homeo_fa`, `seed_b_fast_adam`), and standard slow-integrating backprop (`Tuned Adam 1.034`, `Tuned CBP 1.050`) plus linear `Online RLS (1.093)` outperform the selected zero-backprop representatives (`1.236–1.302`) on delayed-feedback forecasting. Notice also that in `v0.9`, evolved rules had access to `aux["fast2"]` while baselines did not (`champion_no_fast2` in the ablation above isolates that effect), and the AST sandbox is a best-effort static + source check rather than a formal proof of zero weight transport.

Audit Chart & Data: [results/v9_1_causality_audit.png](results/v9_1_causality_audit.png) · [results/v9_1_causality_audit.json](results/v9_1_causality_audit.json) · [results/v9_evolve_archive_v09_frozen.json](results/v9_evolve_archive_v09_frozen.json)





