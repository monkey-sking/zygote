# Zygote v0.1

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

