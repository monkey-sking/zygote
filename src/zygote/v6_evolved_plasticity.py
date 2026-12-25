"""Zygote v0.6 — Zero-Loophole Evolutionary Discovery of Local Plasticity Laws.

Strictly removes every hand-tuned heuristic threshold (`if p_mag > 0.35`, etc.) and
embeds the `v0.5.1` Fair Crucible champions EXACTLY at the origin (`z = 0`):
1. **Graph Law (`D_GRAPH_LAW = 18`, `72 B`)** on `1024D / 87.5%` `COL_DIM=32` block-sparse
   2-hop continual learning (`6` domains × `30` chains = `360` edges + silent rewiring + noise):
   - Origin `z = 0` is **bit-for-bit identical** to `plain_sparse_delta`.
   - Zero `.item()` GPU→CPU syncs inside edge loop!
2. **Control Law (`D_CTRL_LAW = 15`, `60 B`)** on locked `4 → 128 ReLU → 2` strongly
   nonlinear 120-regime control (`Quadratic x^T Q_r x + Quadrant XOR`):
   - Origin `z = 0` is **bit-for-bit identical** to `frozen_rf_nlms`.
   - Strictly NO `W_out.T` weight transport (fixed random feedback `B_fb` only if `lr_fa > 0`).
3. **Strict Train / Val / Held-Out Test / OOD Seed Splits**:
   - Graph: train `(101,102,103)`, val `(201,202,203)`, test `(9300,9353,9406,9501,9557)`,
     OOD-10Dom `(9601,9602,9603)`, OOD-2048 `(9701,9702,9703)`.
   - Control: train `(301,302)`, val `(401,402)`, test `(7700,7743,7786,7829,7872)`.

CLI usage:
    python -m zygote.v6_evolved_plasticity --results-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np

from .evolution import SepCMAES
from .v5_baselines import ContinualBackpropMLP, OnlineRLS, StandardAdamMLP
from .v5_cortex import BLOCK_SIZE, _kwta_l2_mx, build_generic_receptors
from .v5_crucible import _build_strongly_nonlinear_regimes, _sample_nonlinear_step
from .v5_genome import decode_v5_genome, default_v5_genome

# Strict disjoint seed splits (zero leakage!)
GRAPH_TRAIN_SEEDS = (101, 102, 103)
GRAPH_VAL_SEEDS = (201, 202, 203)
GRAPH_TEST_SEEDS = (9300, 9353, 9406, 9501, 9557)
OOD_10DOM_SEEDS = (9601, 9602, 9603)
OOD_2048_SEEDS = (9701, 9702, 9703)

CTRL_TRAIN_SEEDS = (301, 302)
CTRL_VAL_SEEDS = (401, 402)
CTRL_TEST_SEEDS = (7700, 7743, 7786, 7829, 7872)

D_GRAPH_LAW = 18
D_CTRL_LAW = 15

GRAPH_GENE_NAMES = [
    "lr_pos", "lr_neg", "gamma_pos", "gamma_neg", "hebb_mix", "oja",
    "prot", "u_grow", "u_decay", "k_r", "k_e", "b_unlock",
    "sleep_decay", "sleep_sharp", "sleep_kappa", "row_norm_cap", "gain_rec", "hop1_leak",
]
CTRL_GENE_NAMES = [
    "lr_slow", "denom_eps", "lr_fast", "fast_decay", "lr_bias",
    "err_boost", "precond_mix", "oja_out", "l2_out", "lr_fa",
    "b_fa_scale", "rf_cap", "turnover_rate", "err_gate_fa", "b_in_lr",
]


def _relu_f(x: float) -> float:
    return float(x) if x > 0.0 else 0.0


# ---------------------------------------------------------------------------
# 1. Graph Local Plasticity Law (18 genes = 72 B; origin == plain_sparse_delta)
# ---------------------------------------------------------------------------

def origin_graph_theta() -> np.ndarray:
    """Raw gene vector `z = 0` that decodes bit-for-bit to `plain_sparse_delta`."""
    return np.zeros(D_GRAPH_LAW, dtype=np.float32)


def decode_graph_law(theta: np.ndarray) -> dict[str, float]:
    """Decode raw gene vector `z ∈ R^18` into smooth local plasticity parameters."""
    z = np.asarray(theta, dtype=np.float32).reshape(-1)
    assert z.shape[0] == D_GRAPH_LAW, f"Expected {D_GRAPH_LAW} graph genes, got {z.shape[0]}"
    return {
        "lr_pos": float(np.clip(1.35 * np.exp(0.45 * float(z[0])), 0.20, 3.80)),
        "lr_neg": float(np.clip(1.35 * np.exp(0.45 * float(z[1])), 0.20, 3.80)),
        "gamma_pos": float(np.clip(np.exp(0.35 * float(z[2])), 0.40, 2.50)),
        "gamma_neg": float(np.clip(np.exp(0.35 * float(z[3])), 0.40, 2.50)),
        "hebb_mix": float(np.clip(0.50 * float(z[4]), -0.40, 1.20)) if abs(float(z[4])) > 1e-6 else 0.0,
        "oja": float(np.clip(0.08 * _relu_f(float(z[5])), 0.0, 0.40)),
        "prot": float(np.clip(3.50 * _relu_f(float(z[6])), 0.0, 12.0)),
        "u_grow": float(np.clip(1.50 * _relu_f(float(z[7])), 0.0, 6.0)),
        "u_decay": float(np.clip(0.95 - 0.25 * _relu_f(float(z[8])) + 0.04 * _relu_f(-float(z[8])), 0.40, 0.999)),
        "k_r": float(np.clip(3.00 * _relu_f(float(z[9])), 0.0, 10.0)),
        "k_e": float(np.clip(4.00 * _relu_f(float(z[10])), 0.0, 12.0)),
        "b_unlock": float(np.clip(1.50 * float(z[11]), -4.0, 6.0)),
        "sleep_decay": float(np.clip(0.15 * _relu_f(float(z[12])), 0.0, 0.50)),
        "sleep_sharp": float(np.clip(0.35 * _relu_f(float(z[13])), 0.0, 1.20)),
        "sleep_kappa": float(np.clip(np.exp(0.45 * float(z[14])), 0.35, 4.0)),
        "row_norm_cap": float(np.clip(3.20 * np.exp(0.30 * float(z[15])), 1.40, 8.50)),
        "gain_rec": float(np.clip(1.15 * np.exp(0.20 * float(z[16])), 0.65, 2.20)),
        "hop1_leak": float(np.clip(0.25 * _relu_f(float(z[17])), 0.0, 0.60)),
    }


def format_graph_law_equation(law: dict[str, float]) -> str:
    """Translate decoded graph plasticity genes into a readable mathematical equation."""
    parts = [
        f"ΔW_ij = M_block · shield_ij · [",
        f"  +{law['lr_pos']:.3f}·x_i·(e_j^+)^{law['gamma_pos']:.2f}",
        f"  -{law['lr_neg']:.3f}·x_i·(e_j^-)^{law['gamma_neg']:.2f}",
    ]
    if abs(law["hebb_mix"]) > 1e-4:
        parts.append(f"  {law['hebb_mix']:+.3f}·x_i·y_j")
    if law["oja"] > 1e-4:
        parts.append(f"  -{law['oja']:.4f}·x_i²·W_ij")
    parts.append("]")
    if law["prot"] > 1e-4 and law["u_grow"] > 1e-4:
        parts.append(
            f"shield_ij = exp(-{law['prot']:.2f}·U_ij·(1 - σ({law['k_r']:.2f}·||e^-|| + {law['k_e']:.2f}·|e_j| - {law['b_unlock']:.2f})))"
        )
        parts.append(f"U_ij ← {law['u_decay']:.3f}·U_ij + {law['u_grow']:.2f}·|ΔW_ij|")
    else:
        parts.append("shield_ij = 1.0 (evolution kept consolidation shield OFF)")
    if law["sleep_decay"] > 1e-4 or law["sleep_sharp"] > 1e-4:
        parts.append(
            f"sleep: W ← (1-{law['sleep_decay']:.3f})·W + {law['sleep_sharp']:.3f}·tanh({law['sleep_kappa']:.2f}·W)"
        )
    else:
        parts.append("sleep: identity (evolution kept sleep sharpening OFF)")
    parts.append(f"row_norm_cap={law['row_norm_cap']:.2f}, gain_rec={law['gain_rec']:.2f}, hop1_leak={law['hop1_leak']:.3f}")
    return "\n".join(parts)


def _build_graph_episode(n_domains: int, chains_per_domain: int, n_neurons: int, active_block_frac: float, seed: int) -> dict[str, Any]:
    vocab_size = n_domains * chains_per_domain * 3 + 50
    rng = np.random.default_rng(seed)
    v5_theta = default_v5_genome(seed=2026)
    dna = decode_v5_genome(v5_theta, n_neurons=n_neurons, active_block_frac=active_block_frac, seed=seed)
    receptors = build_generic_receptors(vocab_size, n_neurons, dna.k_active, seed=seed + 101)

    pool = np.arange(vocab_size, dtype=np.int32)
    rng.shuffle(pool)
    domains = []
    cursor = 0
    for _ in range(n_domains):
        a = pool[cursor : cursor + chains_per_domain].tolist(); cursor += chains_per_domain
        b = pool[cursor : cursor + chains_per_domain].tolist(); cursor += chains_per_domain
        c = pool[cursor : cursor + chains_per_domain].tolist(); cursor += chains_per_domain
        domains.append((list(zip(a, b)), list(zip(b, c)), list(zip(a, c))))
    spare = pool[cursor:].tolist()

    n_mut = max(4, int(round(chains_per_domain * 0.40)))
    mut_idx = rng.choice(chains_per_domain, size=n_mut, replace=False)
    d0_h1, d0_h2, d0_q2 = domains[0]
    mut_edges, mut_queries, old_targets = [], [], []
    for k, ii in enumerate(mut_idx):
        idx = int(ii)
        mut_edges.append((d0_h2[idx][0], int(spare[k % len(spare)])))
        mut_queries.append((d0_q2[idx][0], int(spare[k % len(spare)])))
        old_targets.append(d0_h2[idx][1])
    noise_edges = [(int(rng.choice(spare)), int(rng.choice(spare))) for _ in range(16)]

    return {
        "vocab_size": vocab_size,
        "n_neurons": n_neurons,
        "k_active": dna.k_active,
        "receptors": receptors,
        "block_mask_np": dna.block_mask_np,
        "domains": domains,
        "mut_edges": mut_edges + noise_edges,
        "mut_queries": mut_queries,
        "old_targets": old_targets,
    }


def eval_graph_law_on_episode(law: dict[str, float], ep: dict[str, Any], passes: int = 2) -> dict[str, float]:
    """Run smooth local plasticity law `law` on one graph episode (ZERO `.item()` syncs in loop!)."""
    receptors = ep["receptors"]
    N = int(ep["n_neurons"])
    k_active = int(ep["k_active"])
    bm = mx.array(ep["block_mask_np"])
    em = mx.array(
        np.repeat(np.repeat(ep["block_mask_np"], BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1).astype(np.float32)
    )

    W = mx.zeros((N, N), dtype=mx.float32)
    U = mx.zeros((N, N), dtype=mx.float32)
    mx.eval(W, U)

    lr_pos = law["lr_pos"]
    lr_neg = law["lr_neg"]
    g_pos = law["gamma_pos"]
    g_neg = law["gamma_neg"]
    hebb = law["hebb_mix"]
    oja = law["oja"]
    prot = law["prot"]
    u_grow = law["u_grow"]
    u_decay = law["u_decay"]
    k_r = law["k_r"]
    k_e = law["k_e"]
    b_unl = law["b_unlock"]
    sl_dec = law["sleep_decay"]
    sl_shp = law["sleep_sharp"]
    sl_kap = law["sleep_kappa"]
    cap = law["row_norm_cap"]
    gain = law["gain_rec"]
    h1_leak = law["hop1_leak"]

    use_shield = (prot > 1e-6) and (u_grow > 1e-6)
    use_sleep = (sl_dec > 1e-6) or (sl_shp > 1e-6)
    use_pow_pos = abs(g_pos - 1.0) > 1e-5
    use_pow_neg = abs(g_neg - 1.0) > 1e-5
    use_hebb = abs(hebb) > 1e-6
    use_oja = oja > 1e-6

    def _observe(edges: list[tuple[int, int]]) -> None:
        nonlocal W, U
        hx = receptors[mx.array(np.array([e[0] for e in edges], dtype=np.int32))]
        hy = receptors[mx.array(np.array([e[1] for e in edges], dtype=np.int32))]
        for _ in range(passes):
            for i in range(len(edges)):
                xi = hx[i : i + 1]
                yi = hy[i : i + 1]
                pred = mx.block_masked_mm(xi, W, block_size=BLOCK_SIZE, mask_rhs=bm)
                err = yi - pred
                e_pos = mx.maximum(0.0, err)
                e_neg = mx.maximum(0.0, -err)

                if use_pow_pos:
                    t_pos = lr_pos * mx.power(e_pos + 1e-8, g_pos) * (e_pos > 0.0).astype(mx.float32)
                else:
                    t_pos = lr_pos * e_pos
                if use_pow_neg:
                    t_neg = -lr_neg * mx.power(e_neg + 1e-8, g_neg) * (e_neg > 0.0).astype(mx.float32)
                else:
                    t_neg = -lr_neg * e_neg

                eff_err = t_pos + t_neg
                if use_hebb:
                    eff_err = eff_err + hebb * yi
                dw = mx.matmul(xi.T, eff_err)
                if use_oja:
                    dw = dw - oja * (mx.square(xi.T) * W)
                if use_shield:
                    row_eneg = mx.linalg.norm(e_neg, axis=-1, keepdims=True)
                    unlock = mx.sigmoid(k_r * row_eneg + k_e * mx.abs(err) - b_unl)
                    shield = mx.exp(-prot * U * (1.0 - unlock))
                    dw = dw * shield
                dw = dw * em
                W = mx.clip(W + dw, -2.5, 2.5) * em
                if use_shield:
                    U = mx.clip(u_decay * U + u_grow * mx.abs(dw), 0.0, 10.0) * em
                if (i + 1) % 24 == 0:
                    mx.eval(W, U) if use_shield else mx.eval(W)

        if use_sleep:
            W = ((1.0 - sl_dec) * W + sl_shp * mx.tanh(sl_kap * W)) * em
        row_n = mx.linalg.norm(W, axis=-1, keepdims=True)
        W = (W * mx.minimum(1.0, cap / (row_n + 1e-6))) * em
        mx.eval(W, U)

    def _query(pairs: list[tuple[int, int]]) -> np.ndarray:
        s_ids = mx.array(np.array([p[0] for p in pairs], dtype=np.int32))
        h0 = receptors[s_ids]
        h = h0
        for hop in range(2):
            z = mx.block_masked_mm(h, W, block_size=BLOCK_SIZE, mask_rhs=bm)
            if hop == 1 and h1_leak > 1e-6:
                z = z + h1_leak * h0
            h = _kwta_l2_mx(z * gain, k=k_active)
        logits = mx.matmul(h, receptors.T)
        mx.eval(logits)
        return np.argmax(np.array(logits), axis=-1).astype(np.int32)

    d1_init = 0.0
    for d_idx, (h1, h2, q2) in enumerate(ep["domains"]):
        _observe(h1 + h2)
        if d_idx == 0:
            p0 = _query(q2)
            d1_init = float(np.mean(p0 == np.array([q[1] for q in q2])))

    ret = [float(np.mean(_query(q2) == np.array([q[1] for q in q2]))) for _, _, q2 in ep["domains"]]
    _observe(ep["mut_edges"])
    pm = _query(ep["mut_queries"])
    mut_acc = float(np.mean(pm == np.array([q[1] for q in ep["mut_queries"]])))
    ghost = float(np.mean(pm == np.array(ep["old_targets"])))
    return {
        "d1_init_2hop": d1_init,
        "d1_retained_2hop": ret[0],
        "d1_forgetting": d1_init - ret[0],
        "mean6_retained_2hop": float(np.mean(ret)),
        "mutated_2hop_acc": mut_acc,
        "ghost_rate": ghost,
        "_W_pruned_max": float(mx.max(mx.abs(W * (1.0 - em))).item()),
    }


def _agg_graph(rows: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for k in ("d1_init_2hop", "d1_retained_2hop", "d1_forgetting", "mean6_retained_2hop", "mutated_2hop_acc", "ghost_rate"):
        vals = [r[k] for r in rows]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def _graph_fitness(r: dict[str, float]) -> float:
    return (
        100.0 * r["mean6_retained_2hop"]
        + 45.0 * r["d1_retained_2hop"]
        + 35.0 * r["mutated_2hop_acc"]
        - 40.0 * r["ghost_rate"]
    )


def evolve_graph_law(pop_size: int = 16, generations: int = 22, seed: int = 2026) -> tuple[np.ndarray, dict[str, float], list[dict]]:
    """Evolve smooth local graph plasticity law strictly on `GRAPH_TRAIN_SEEDS`, validate on `GRAPH_VAL_SEEDS`."""
    train_eps = [_build_graph_episode(6, 30, 1024, 0.125, s) for s in GRAPH_TRAIN_SEEDS]
    val_eps = [_build_graph_episode(6, 30, 1024, 0.125, s) for s in GRAPH_VAL_SEEDS]

    x0 = origin_graph_theta()
    es = SepCMAES(x0=x0, sigma0=0.48, pop_size=pop_size, seed=seed)
    best_eval_fit = -1e9
    best_eval_theta = x0.copy()
    history = []
    t0 = time.time()

    print(f"[v6-graph] Evolving D={D_GRAPH_LAW} ({D_GRAPH_LAW*4} B) plasticity law | Pop={pop_size} | Gens={generations} | train={GRAPH_TRAIN_SEEDS}")
    for gen in range(generations):
        pop = es.ask()
        # Keep champion origin anchored in Gen 0
        if gen == 0:
            pop[0] = x0
        # Rotate 2 train episodes per gen for fast, low-variance evaluation
        ep_a = train_eps[gen % len(train_eps)]
        ep_b = train_eps[(gen + 1) % len(train_eps)]
        fits = np.zeros(pop_size, dtype=np.float32)
        m6_list, d1_list, mut_list = [], [], []
        for i in range(pop_size):
            law = decode_graph_law(pop[i])
            ra = eval_graph_law_on_episode(law, ep_a)
            rb = eval_graph_law_on_episode(law, ep_b)
            avg_r = {k: 0.5 * (ra[k] + rb[k]) for k in ra if not k.startswith("_")}
            fits[i] = _graph_fitness(avg_r)
            m6_list.append(avg_r["mean6_retained_2hop"])
            d1_list.append(avg_r["d1_retained_2hop"])
            mut_list.append(avg_r["mutated_2hop_acc"])
        es.tell(pop, fits)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_eval_fit:
            best_eval_fit = float(fits[bi])
            best_eval_theta = pop[bi].astype(np.float32).copy()
        row = {
            "gen": gen,
            "best_fit": round(float(fits[bi]), 2),
            "mean_fit": round(float(fits.mean()), 2),
            "best_m6": round(m6_list[bi], 4),
            "best_d1": round(d1_list[bi], 4),
            "best_mut": round(mut_list[bi], 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        if gen == 0 or (gen + 1) % 5 == 0 or gen == generations - 1:
            print(
                f"  Gen {gen+1:2d}/{generations} | fit={row['best_fit']:6.1f} (mean {row['mean_fit']:5.1f}) "
                f"| m6={row['best_m6']*100:5.1f}% | D1={row['best_d1']*100:5.1f}% | mut={row['best_mut']*100:5.1f}% "
                f"| σ={es.sigma:.3f} | {row['elapsed_s']:.1f}s"
            )

    # Strict validation selection across [origin_plain_delta, best_eval, es_best, es_mean]
    cands = [x0, best_eval_theta, es.best_theta, es.mean.astype(np.float32)]
    names = ["origin_plain_delta", "best_eval", "es_best", "es_mean"]
    val_scores = []
    for nm, th in zip(names, cands):
        law = decode_graph_law(th)
        vrows = [eval_graph_law_on_episode(law, ep) for ep in val_eps]
        agg = _agg_graph(vrows)
        val_scores.append(_graph_fitness(agg))
        print(f"  [val] {nm:20s} | fit={val_scores[-1]:6.1f} | m6={agg['mean6_retained_2hop']*100:5.1f}% | D1={agg['d1_retained_2hop']*100:5.1f}% | mut={agg['mutated_2hop_acc']*100:5.1f}%")
    win_i = int(np.argmax(val_scores))
    win_theta = cands[win_i]
    win_law = decode_graph_law(win_theta)
    print(f"[v6-graph] Selected winner: {names[win_i]} (val_fit={val_scores[win_i]:.1f})")
    return win_theta, win_law, history


# ---------------------------------------------------------------------------
# 2. Control Local Plasticity Law (15 genes = 60 B; origin == frozen_rf_nlms)
# ---------------------------------------------------------------------------

def origin_ctrl_theta() -> np.ndarray:
    """Raw gene vector `z = 0` that decodes bit-for-bit to `frozen_rf_nlms`."""
    return np.zeros(D_CTRL_LAW, dtype=np.float32)


def decode_ctrl_law(theta: np.ndarray) -> dict[str, float]:
    z = np.asarray(theta, dtype=np.float32).reshape(-1)
    assert z.shape[0] == D_CTRL_LAW, f"Expected {D_CTRL_LAW} ctrl genes, got {z.shape[0]}"
    return {
        "lr_slow": float(np.clip(0.45 * np.exp(0.50 * float(z[0])), 0.05, 1.80)),
        "denom_eps": float(np.clip(0.25 * np.exp(0.60 * float(z[1])), 0.02, 4.00)),
        "lr_fast": float(np.clip(0.60 * _relu_f(float(z[2])), 0.0, 1.80)),
        "fast_decay": float(np.clip(0.15 * np.exp(0.60 * float(z[3])), 0.02, 0.80)),
        "lr_bias": float(np.clip(0.25 * _relu_f(float(z[4])), 0.0, 1.00)),
        "err_boost": float(np.clip(0.50 * _relu_f(float(z[5])), 0.0, 2.50)),
        "precond_mix": float(np.clip(0.50 * _relu_f(float(z[6])), 0.0, 1.00)),
        "oja_out": float(np.clip(0.05 * _relu_f(float(z[7])), 0.0, 0.25)),
        "l2_out": float(np.clip(0.015 * _relu_f(float(z[8])), 0.0, 0.08)),
        "lr_fa": float(np.clip(0.05 * _relu_f(float(z[9])), 0.0, 0.25)),
        "b_fa_scale": float(np.clip(0.50 * np.exp(0.35 * float(z[10])), 0.10, 2.00)),
        "rf_cap": float(np.clip(2.20 * np.exp(0.30 * float(z[11])), 0.80, 6.00)),
        "turnover_rate": float(np.clip(0.01 * _relu_f(float(z[12])), 0.0, 0.05)),
        "err_gate_fa": float(np.clip(0.40 * _relu_f(float(z[13])), 0.0, 1.50)),
        "b_in_lr": float(np.clip(0.50 * np.exp(0.40 * float(z[14])), 0.05, 2.00)),
    }


def format_ctrl_law_equation(law: dict[str, float]) -> str:
    lines = [
        f"η_eff = ({law['lr_slow']:.3f} + {law['err_boost']:.3f}·||e||) / ({law['denom_eps']:.3f} + ||h||²)",
        f"ΔW_slow = η_eff · h ⊗ e" + (f" - {law['oja_out']:.4f}·h²·W_slow" if law["oja_out"] > 1e-4 else "") + (f" - {law['l2_out']:.4f}·W_slow" if law["l2_out"] > 1e-4 else ""),
    ]
    if law["lr_fast"] > 1e-4:
        lines.append(f"W_fast ← (1-{law['fast_decay']:.3f})·W_fast + ({law['lr_fast']:.3f}/denom)·h ⊗ e")
    else:
        lines.append("W_fast = 0 (evolution kept dual fast readout OFF)")
    if law["lr_bias"] > 1e-4:
        lines.append(f"Δb_out = {law['lr_bias']:.3f} · e")
    if law["precond_mix"] > 1e-4:
        lines.append(f"precond_mix = {law['precond_mix']:.3f} (per-unit firing-variance scaling)")
    if law["lr_fa"] > 1e-4:
        lines.append(f"ΔW_in = {law['lr_fa']:.4f} · x ⊗ (e·B_fb ⊙ 1[h>0]) (no W_outᵀ transport!)")
    else:
        lines.append("ΔW_in = 0 (evolution kept hidden layer FROZEN!)")
    if law["turnover_rate"] > 1e-4:
        lines.append(f"turnover_rate = {law['turnover_rate']:.4f} (utility-driven replacement)")
    else:
        lines.append("turnover_rate = 0 (evolution kept metabolic turnover OFF!)")
    return "\n".join(lines)


class EvolvedCtrlAgent:
    """Locked `4 → 128 ReLU → 2` local plasticity agent (origin == `frozen_rf_nlms`)."""

    def __init__(self, law: dict[str, float], obs_dim: int = 4, act_dim: int = 2, n_hidden: int = 128, seed: int = 0) -> None:
        self.law = law
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_hidden = n_hidden
        self.rng = np.random.default_rng(seed)

        # Identical initial weights to `LivingBlockSparseAgent` in `v5_crucible.py`!
        self.W_in = self.rng.normal(0.0, 0.95, size=(obs_dim, n_hidden)).astype(np.float32)
        self.b_in = self.rng.uniform(-1.0, 1.0, size=n_hidden).astype(np.float32)
        self.B_fb = self.rng.normal(0.0, law["b_fa_scale"] / np.sqrt(float(act_dim)), size=(act_dim, n_hidden)).astype(np.float32)

        self.W_slow = np.zeros((n_hidden, act_dim), dtype=np.float32)
        self.W_fast = np.zeros((n_hidden, act_dim), dtype=np.float32)
        self.b_out = np.zeros(act_dim, dtype=np.float32)
        self.v_h = np.ones(n_hidden, dtype=np.float32)
        self.act_ema = np.zeros(n_hidden, dtype=np.float32)
        self.ages = np.zeros(n_hidden, dtype=np.int32)
        self._repl_budget = 0.0
        self.total_replacements = 0

    def update(self, obs: np.ndarray, target: np.ndarray) -> float:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        t = np.asarray(target, dtype=np.float32).reshape(-1)
        h = np.maximum(0.0, x @ self.W_in + self.b_in)
        pred = h @ (self.W_slow + self.W_fast) + self.b_out
        err = t - pred
        mse = float(np.mean(err * err))

        law = self.law
        h_sq = float(np.dot(h, h))
        e_norm = float(np.linalg.norm(err))
        denom = law["denom_eps"] + h_sq
        eta_s = (law["lr_slow"] + law["err_boost"] * e_norm) / denom

        if law["precond_mix"] > 1e-6:
            self.v_h = 0.96 * self.v_h + 0.04 * (h * h)
            h_eff = h / np.power(self.v_h + 0.1, 0.5 * law["precond_mix"])
        else:
            h_eff = h

        if law["l2_out"] > 1e-6:
            self.W_slow *= (1.0 - law["l2_out"])
        if law["oja_out"] > 1e-6:
            self.W_slow -= law["oja_out"] * np.square(h)[:, None] * self.W_slow
        self.W_slow = np.clip(self.W_slow + eta_s * np.outer(h_eff, err), -4.0, 4.0)

        if law["lr_fast"] > 1e-6:
            self.W_fast = (1.0 - law["fast_decay"]) * self.W_fast + (law["lr_fast"] / denom) * np.outer(h_eff, err)
            self.W_fast = np.clip(self.W_fast, -4.0, 4.0)
        if law["lr_bias"] > 1e-6:
            self.b_out = np.clip(self.b_out + law["lr_bias"] * err, -3.0, 3.0)

        if law["lr_fa"] > 1e-6:
            gate = (h > 1e-5).astype(np.float32)
            if law["err_gate_fa"] > 1e-6:
                e_gate = float(np.clip(e_norm - law["err_gate_fa"], 0.0, 2.0))
            else:
                e_gate = 1.0
            dh = (err @ self.B_fb) * gate * e_gate
            self.W_in += law["lr_fa"] * np.outer(x, dh)
            self.b_in += law["lr_fa"] * law["b_in_lr"] * dh
            in_n = np.linalg.norm(self.W_in, axis=0, keepdims=True)
            self.W_in *= np.minimum(1.0, law["rf_cap"] / (in_n + 1e-6))
            self.b_in = np.clip(self.b_in, -2.5, 2.5)

        if law["turnover_rate"] > 1e-6:
            self.ages += 1
            self.act_ema = 0.96 * self.act_ema + 0.04 * np.abs(h)
            elig = np.nonzero(self.ages >= 30)[0]
            if len(elig) > 0:
                self._repl_budget += law["turnover_rate"] * float(len(elig))
                n_rep = int(np.floor(self._repl_budget))
                if n_rep > 0:
                    self._repl_budget -= float(n_rep)
                    n_rep = min(n_rep, len(elig))
                    util = self.act_ema[elig] * np.sum(np.abs(self.W_slow[elig]), axis=1)
                    pick = elig[np.argpartition(util, n_rep - 1)[:n_rep]]
                    for u in pick:
                        ui = int(u)
                        self.W_in[:, ui] = self.rng.normal(0.0, 0.95, size=self.obs_dim).astype(np.float32)
                        self.b_in[ui] = float(self.rng.uniform(-1.0, 1.0))
                        self.W_slow[ui, :] = 0.0
                        self.W_fast[ui, :] = 0.0
                        self.act_ema[ui] = 0.0
                        self.ages[ui] = 0
                        self.total_replacements += 1
        return mse

    def memory_footprint_bytes(self) -> int:
        extra = self.W_fast.nbytes if self.law["lr_fast"] > 1e-6 else 0
        extra += self.B_fb.nbytes if self.law["lr_fa"] > 1e-6 else 0
        return int(self.W_in.nbytes + self.b_in.nbytes + self.W_slow.nbytes + self.b_out.nbytes + extra)


def _eval_ctrl_law_seed(law: dict[str, float], seed: int, n_regimes: int = 120, steps_per_regime: int = 80) -> tuple[np.ndarray, float, float]:
    regs = _build_strongly_nonlinear_regimes(n_regimes=n_regimes, seed=seed)
    rng = np.random.default_rng(seed + 11)
    ag = EvolvedCtrlAgent(law, seed=seed)
    curve = np.zeros(n_regimes, dtype=np.float32)
    t0 = time.perf_counter()
    for ri, reg in enumerate(regs):
        ms = [ag.update(*_sample_nonlinear_step(reg, rng)) for _ in range(steps_per_regime)]
        curve[ri] = float(np.mean(ms[steps_per_regime // 2 :]))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / float(n_regimes * steps_per_regime)
    return curve, dt_ms, float(ag.total_replacements)


def evolve_ctrl_law(pop_size: int = 20, generations: int = 28, seed: int = 2027) -> tuple[np.ndarray, dict[str, float], list[dict]]:
    x0 = origin_ctrl_theta()
    es = SepCMAES(x0=x0, sigma0=0.50, pop_size=pop_size, seed=seed)
    best_eval_fit = -1e9
    best_eval_theta = x0.copy()
    history = []
    t0 = time.time()

    print(f"[v6-ctrl] Evolving D={D_CTRL_LAW} ({D_CTRL_LAW*4} B) control law (locked 4->128 ReLU->2) | Pop={pop_size} | Gens={generations} | train={CTRL_TRAIN_SEEDS}")
    for gen in range(generations):
        pop = es.ask()
        if gen == 0:
            pop[0] = x0
        s_tr = CTRL_TRAIN_SEEDS[gen % len(CTRL_TRAIN_SEEDS)]
        fits = np.zeros(pop_size, dtype=np.float32)
        lates = []
        for i in range(pop_size):
            law = decode_ctrl_law(pop[i])
            c, _, _ = _eval_ctrl_law_seed(law, s_tr, n_regimes=120, steps_per_regime=80)
            late = float(c[-25:].mean())
            overall = float(c.mean())
            fits[i] = -(100.0 * late + 40.0 * overall)
            lates.append(late)
        es.tell(pop, fits)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_eval_fit:
            best_eval_fit = float(fits[bi])
            best_eval_theta = pop[bi].astype(np.float32).copy()
        row = {"gen": gen, "best_late": round(lates[bi], 4), "mean_late": round(float(np.mean(lates)), 4), "elapsed_s": round(time.time() - t0, 1)}
        history.append(row)
        if gen == 0 or (gen + 1) % 7 == 0 or gen == generations - 1:
            print(f"  Gen {gen+1:2d}/{generations} | best_lateMSE={row['best_late']:.4f} (mean {row['mean_late']:.4f}) | σ={es.sigma:.3f} | {row['elapsed_s']:.1f}s")

    cands = [x0, best_eval_theta, es.best_theta, es.mean.astype(np.float32)]
    names = ["origin_frozen_rf", "best_eval", "es_best", "es_mean"]
    val_scores = []
    for nm, th in zip(names, cands):
        law = decode_ctrl_law(th)
        v_lates = [float(_eval_ctrl_law_seed(law, s)[0][-25:].mean()) for s in CTRL_VAL_SEEDS]
        val_scores.append(-float(np.mean(v_lates)))
        print(f"  [val] {nm:20s} | val_lateMSE={np.mean(v_lates):.4f}")
    win_i = int(np.argmax(val_scores))
    win_theta = cands[win_i]
    win_law = decode_ctrl_law(win_theta)
    print(f"[v6-ctrl] Selected winner: {names[win_i]} (val_lateMSE={-val_scores[win_i]:.4f})")
    return win_theta, win_law, history


# ---------------------------------------------------------------------------
# 3. Held-Out 5-Seed Evaluation & OOD Generalization
# ---------------------------------------------------------------------------

def evaluate_held_out_and_ood(g_law: dict[str, float], c_law: dict[str, float]) -> dict[str, Any]:
    origin_g = decode_graph_law(origin_graph_theta())
    origin_c = decode_ctrl_law(origin_ctrl_theta())

    print(f"\n[v6-test] Held-Out Graph Test ({len(GRAPH_TEST_SEEDS)} UNSEEN seeds: {GRAPH_TEST_SEEDS})...")
    g_test_out = {}
    for name, law in (("zygote_v6_evolved", g_law), ("plain_sparse_delta", origin_g)):
        rows = [eval_graph_law_on_episode(law, _build_graph_episode(6, 30, 1024, 0.125, s)) for s in GRAPH_TEST_SEEDS]
        agg = _agg_graph(rows)
        g_test_out[name] = agg
        print(
            f"  {name:20s} | m6={agg['mean6_retained_2hop']*100:5.1f}±{agg['mean6_retained_2hop_std']*100:4.1f}% "
            f"| D1={agg['d1_retained_2hop']*100:5.1f}±{agg['d1_retained_2hop_std']*100:4.1f}% "
            f"| mut={agg['mutated_2hop_acc']*100:5.1f}±{agg['mutated_2hop_acc_std']*100:4.1f}% "
            f"| ghost={agg['ghost_rate']*100:4.1f}%"
        )

    print("\n[v6-ood] OOD Generalization (10 domains = 600 edges!)...")
    ood_out = {}
    for ood_name, n_dom, n_neur, seeds in (
        ("ood_10dom_1024", 10, 1024, OOD_10DOM_SEEDS),
        ("ood_10dom_2048", 10, 2048, OOD_2048_SEEDS),
    ):
        ood_out[ood_name] = {}
        for name, law in (("zygote_v6_evolved", g_law), ("plain_sparse_delta", origin_g)):
            rows = [eval_graph_law_on_episode(law, _build_graph_episode(n_dom, 30, n_neur, 0.125, s)) for s in seeds]
            agg = _agg_graph(rows)
            ood_out[ood_name][name] = agg
            print(
                f"  {ood_name} {name:18s} | mean10={agg['mean6_retained_2hop']*100:5.1f}±{agg['mean6_retained_2hop_std']*100:4.1f}% "
                f"| D1={agg['d1_retained_2hop']*100:5.1f}% | mut={agg['mutated_2hop_acc']*100:5.1f}% | ghost={agg['ghost_rate']*100:4.1f}%"
            )

    print(f"\n[v6-test] Held-Out Nonlinear Control Test ({len(CTRL_TEST_SEEDS)} UNSEEN seeds: {CTRL_TEST_SEEDS}, locked 4->128 ReLU->2)...")
    keys = ("zygote_v6_evolved_ctrl", "frozen_rf_nlms", "tuned_continual_backprop", "standard_adam_mlp", "online_rls")
    c_curves = {k: [] for k in keys}
    c_lat = {k: [] for k in keys}
    c_repl = {k: [] for k in keys}

    for seed in CTRL_TEST_SEEDS:
        regs = _build_strongly_nonlinear_regimes(120, seed=seed)
        # 1. Evolved local plasticity law
        cc, dt, rp = _eval_ctrl_law_seed(c_law, seed)
        c_curves["zygote_v6_evolved_ctrl"].append(cc); c_lat["zygote_v6_evolved_ctrl"].append(dt); c_repl["zygote_v6_evolved_ctrl"].append(rp)
        # 2. Frozen RF + NLMS origin
        cc, dt, rp = _eval_ctrl_law_seed(origin_c, seed)
        c_curves["frozen_rf_nlms"].append(cc); c_lat["frozen_rf_nlms"].append(dt); c_repl["frozen_rf_nlms"].append(rp)
        # 3-5. Baselines
        for key, ag in (
            ("tuned_continual_backprop", ContinualBackpropMLP(4, 128, 2, lr=0.015, replacement_rate=0.0001, maturity_threshold=40, seed=seed)),
            ("standard_adam_mlp", StandardAdamMLP(4, 128, 2, lr=0.015, seed=seed)),
            ("online_rls", OnlineRLS(4, 2, forgetting_factor=0.92, delta=10.0)),
        ):
            rng = np.random.default_rng(seed + 11)
            curve = np.zeros(120, dtype=np.float32)
            t0 = time.perf_counter()
            for ri, reg in enumerate(regs):
                ms = [ag.update(*_sample_nonlinear_step(reg, rng)) for _ in range(80)]
                curve[ri] = float(np.mean(ms[40:]))
            c_curves[key].append(curve)
            c_lat[key].append((time.perf_counter() - t0) * 1000.0 / float(120 * 80))
            c_repl[key].append(float(getattr(ag, "total_replacements", 0)))

    c_test_out = {}
    for k in keys:
        mat = np.stack(c_curves[k], axis=0)
        mean_c = mat.mean(axis=0)
        lates = mat[:, -20:].mean(axis=1)
        c_test_out[k] = {
            "mse_curve": [round(float(x), 4) for x in mean_c],
            "early_mse": round(float(mean_c[:15].mean()), 4),
            "late_mse": round(float(lates.mean()), 4),
            "late_mse_std": round(float(lates.std()), 4),
            "step_ms": round(float(np.mean(c_lat[k])), 4),
            "total_replacements": round(float(np.mean(c_repl[k])), 1),
        }
        r = c_test_out[k]
        print(
            f"  {k:26s} | early={r['early_mse']:.4f} | late={r['late_mse']:.4f}±{r['late_mse_std']:.4f} "
            f"| {r['step_ms']:.3f}ms/st | repl={r['total_replacements']:.0f}"
        )

    return {"graph_test": g_test_out, "graph_ood": ood_out, "ctrl_test": c_test_out}


def plot_v6_results(payload: dict[str, Any], out_path: str | Path) -> None:
    gt = payload["eval"]["graph_test"]
    ood = payload["eval"]["graph_ood"]
    ct = payload["eval"]["ctrl_test"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1.05, 1.35]})

    # Panel 1: Held-Out 5-Seed Graph Continual Test
    cats = ["Mean 6-Dom\n2-Hop", "Domain-1\nRetained", "Mutated\nB→C_new"]
    xc = np.arange(len(cats))
    w = 0.34
    for i, (key, lbl, col) in enumerate((("zygote_v6_evolved", "Zygote v0.6 Evolved", "#0f766e"), ("plain_sparse_delta", "Plain Sparse Delta", "#64748b"))):
        vals = [gt[key]["mean6_retained_2hop"] * 100, gt[key]["d1_retained_2hop"] * 100, gt[key]["mutated_2hop_acc"] * 100]
        errs = [gt[key]["mean6_retained_2hop_std"] * 100, gt[key]["d1_retained_2hop_std"] * 100, gt[key]["mutated_2hop_acc_std"] * 100]
        ax1.bar(xc + (i - 0.5) * w, vals, width=w * 0.92, yerr=errs, capsize=3, color=col, label=lbl, alpha=0.92)
    ax1.set_xticks(xc); ax1.set_xticklabels(cats, fontsize=8.6)
    ax1.set_ylim(0, 118); ax1.set_ylabel("2-Hop Accuracy (%)")
    ax1.set_title("Held-Out Test (5 Unseen Seeds, 6 Dom)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--"); ax1.legend(fontsize=8.0, loc="upper center", frameon=True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel 2: OOD Generalization (10 Domains / 600 Edges at N=1024 & N=2048)
    ocats = ["OOD 10-Dom\nN=1024 (Mean)", "OOD 10-Dom\nN=1024 (D1)", "OOD 10-Dom\nN=2048 (Mean)", "OOD 10-Dom\nN=2048 (D1)"]
    xo = np.arange(len(ocats))
    for i, (key, lbl, col) in enumerate((("zygote_v6_evolved", "Zygote v0.6 Evolved", "#0f766e"), ("plain_sparse_delta", "Plain Sparse Delta", "#64748b"))):
        vals = [
            ood["ood_10dom_1024"][key]["mean6_retained_2hop"] * 100,
            ood["ood_10dom_1024"][key]["d1_retained_2hop"] * 100,
            ood["ood_10dom_2048"][key]["mean6_retained_2hop"] * 100,
            ood["ood_10dom_2048"][key]["d1_retained_2hop"] * 100,
        ]
        ax2.bar(xo + (i - 0.5) * w, vals, width=w * 0.92, color=col, label=lbl, alpha=0.92)
    ax2.set_xticks(xo); ax2.set_xticklabels(ocats, fontsize=7.8)
    ax2.set_ylim(0, 118); ax2.set_ylabel("2-Hop Accuracy (%)")
    ax2.set_title("OOD Generalization (10 Dom = 600 Edges)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--"); ax2.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel 3: Held-Out 5-Seed Nonlinear Control (4->128 ReLU->2)
    regs = np.arange(1, 121)
    specs = [
        ("zygote_v6_evolved_ctrl", "Zygote v0.6 Evolved", "#0f766e", "-"),
        ("frozen_rf_nlms", "Frozen RF + NLMS", "#64748b", "--"),
        ("tuned_continual_backprop", "CBP (tuned rr=1e-4)", "#d97706", "-."),
        ("standard_adam_mlp", "Standard Adam MLP", "#be123c", "-"),
        ("online_rls", "Online RLS (Linear)", "#2563eb", ":"),
    ]
    for k, lbl, col, ls in specs:
        arr = np.asarray(ct[k]["mse_curve"], dtype=np.float32)
        sm = np.convolve(np.pad(arr, (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")[:120]
        ax3.plot(regs, sm, color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} ({ct[k]['late_mse']:.3f})")
    ax3.set_xlim(1, 120); ax3.set_xlabel("Unannounced Nonlinear Control Regime (1..120)")
    ax3.set_ylabel("Tracking MSE (↓ better)")
    ax3.set_title("Held-Out Control (5 Unseen Seeds, 4→128 ReLU→2)", fontweight="bold")
    ax3.grid(alpha=0.25, linestyle="--"); ax3.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    fig.suptitle("Zygote v0.6 — Zero-Loophole Evolutionary Discovery of Local Plasticity Laws", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zygote v0.6 zero-loophole plasticity law evolution.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--graph-pop", type=int, default=16)
    parser.add_argument("--graph-gens", type=int, default=22)
    parser.add_argument("--ctrl-pop", type=int, default=20)
    parser.add_argument("--ctrl-gens", type=int, default=28)
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    g_theta, g_law, g_hist = evolve_graph_law(pop_size=args.graph_pop, generations=args.graph_gens)
    c_theta, c_law, c_hist = evolve_ctrl_law(pop_size=args.ctrl_pop, generations=args.ctrl_gens)

    print("\n=== Discovered Graph Plasticity Law (72 B DNA) ===")
    g_eq = format_graph_law_equation(g_law)
    print(g_eq)
    print("\n=== Discovered Control Plasticity Law (60 B DNA) ===")
    c_eq = format_ctrl_law_equation(c_law)
    print(c_eq)

    ev = evaluate_held_out_and_ood(g_law, c_law)
    payload = {
        "schema_version": "v6_metrics",
        "splits": {
            "graph_train": list(GRAPH_TRAIN_SEEDS),
            "graph_val": list(GRAPH_VAL_SEEDS),
            "graph_test": list(GRAPH_TEST_SEEDS),
            "ood_10dom": list(OOD_10DOM_SEEDS),
            "ood_2048": list(OOD_2048_SEEDS),
            "ctrl_train": list(CTRL_TRAIN_SEEDS),
            "ctrl_val": list(CTRL_VAL_SEEDS),
            "ctrl_test": list(CTRL_TEST_SEEDS),
        },
        "graph_law_bytes": D_GRAPH_LAW * 4,
        "ctrl_law_bytes": D_CTRL_LAW * 4,
        "graph_law": {k: round(v, 5) for k, v in g_law.items()},
        "ctrl_law": {k: round(v, 5) for k, v in c_law.items()},
        "graph_equation": g_eq,
        "ctrl_equation": c_eq,
        "graph_history": g_hist,
        "ctrl_history": c_hist,
        "eval": ev,
    }
    out_json = args.results_dir / "v6_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_v6_results(payload, args.results_dir / "v6_evolved_law.png")
    print(f"\n[v6] Saved -> {out_json} & {args.results_dir / 'v6_evolved_law.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
