"""Zygote v0.7 Goal 1 — Bounded / Self-Limiting Plasticity Law breaking OOD 10-Dom over-consolidation.

Upgrades `v0.6`'s `72 B` law (`0.956*W + 0.183*tanh(1.31*W)` which drove `N=2048` 10-dom
retention to `99.3%` but stalled mutation at `25.0%` / `ghost=75.0%`) with:
1. **Row-energy-gated self-limiting sleep consolidation** (`1 - sl_sat * clamp(||W_row|| / cap, 0, 1)`),
   preventing bistable wells from deepening infinitely after 10 cycles.
2. **Smooth error-driven contradiction unlock** (`1 + k_contra * tanh(r_scale * ||e_neg||)`),
   boosting erase/rewrite smoothly when a strong old prediction is violated (zero hard `if`).
3. **Mixed multi-horizon curriculum (`4 / 6 / 10` domains)** inside `Sep-CMA-ES` training.

`D_V7_GRAPH = 22` float32 genes (`88 B < 128 B`), reducing **bit-for-bit identically**
at `z = 0` to `plain_sparse_delta`.
"""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
import numpy as np

from .evolution import SepCMAES
from .v5_cortex import BLOCK_SIZE, _kwta_l2_mx
from .v6_evolved_plasticity import _build_graph_episode, _relu_f

# Strict disjoint seed splits (zero overlap with v6 or test!)
V7_GRAPH_TRAIN_SEEDS = (1101, 1102, 1103)
V7_GRAPH_VAL_SEEDS = (1201, 1202)
V7_GRAPH_TEST_6_1024 = (9300, 9353, 9406, 9501, 9557)   # same 5 unseen test seeds as v0.6!
V7_GRAPH_TEST_10_1024 = (9601, 9602, 9603)              # same 3 OOD seeds as v0.6!
V7_GRAPH_TEST_10_2048 = (9701, 9702, 9703)              # same 3 OOD seeds as v0.6!
V7_GRAPH_TEST_10_4096 = (9801, 9802)                    # 16.78M candidate synapses scale test!

D_V7_GRAPH = 22


def origin_v7_graph_theta() -> np.ndarray:
    """`z = 0` decodes bit-for-bit identically to `plain_sparse_delta`."""
    return np.zeros(D_V7_GRAPH, dtype=np.float32)


def decode_v7_graph_law(theta: np.ndarray) -> dict[str, float]:
    z = np.asarray(theta, dtype=np.float32).reshape(-1)
    assert z.shape[0] == D_V7_GRAPH, f"Expected {D_V7_GRAPH} genes, got {z.shape[0]}"
    return {
        "lr_pos": float(np.clip(1.35 * np.exp(0.45 * float(z[0])), 0.25, 4.00)),
        "lr_neg": float(np.clip(1.35 * np.exp(0.45 * float(z[1])), 0.25, 4.50)),
        "gamma_pos": float(np.clip(np.exp(0.35 * float(z[2])), 0.45, 2.40)),
        "gamma_neg": float(np.clip(np.exp(0.35 * float(z[3])), 0.45, 2.40)),
        "hebb_mix": float(np.clip(0.45 * float(z[4]), -0.35, 1.00)) if abs(float(z[4])) > 1e-6 else 0.0,
        "oja": float(np.clip(0.08 * _relu_f(float(z[5])), 0.0, 0.35)),
        # Smooth violation-boosted erase (0 at origin!)
        "k_contra": float(np.clip(1.80 * _relu_f(float(z[6])), 0.0, 6.00)),
        "r_contra": float(np.clip(np.exp(0.45 * float(z[7])), 0.30, 4.00)),
        "k_contra_pos": float(np.clip(1.20 * _relu_f(float(z[8])), 0.0, 4.00)),
        # Bounded / self-limiting sleep consolidation map (identity at origin!)
        "sleep_decay": float(np.clip(0.16 * _relu_f(float(z[9])), 0.0, 0.45)),
        "sleep_sharp": float(np.clip(0.30 * _relu_f(float(z[10])), 0.0, 0.90)),
        "sleep_kappa": float(np.clip(np.exp(0.40 * float(z[11])), 0.40, 3.50)),
        "sleep_sat": float(np.clip(0.65 * _relu_f(float(z[12])), 0.0, 1.20)),
        "sleep_w_cap": float(np.clip(1.10 * np.exp(0.35 * float(z[13])), 0.45, 2.50)),
        # Smooth active-edge pruning threshold (0 at origin)
        "sleep_trim": float(np.clip(0.03 * _relu_f(float(z[14])), 0.0, 0.12)),
        # Row energy cap & recurrent decoding
        "row_norm_cap": float(np.clip(3.20 * np.exp(0.28 * float(z[15])), 1.50, 7.50)),
        "gain_rec": float(np.clip(1.15 * np.exp(0.20 * float(z[16])), 0.70, 2.10)),
        "hop1_leak": float(np.clip(0.20 * _relu_f(float(z[17])), 0.0, 0.50)),
        # Smooth per-edge saturation damping on positive writes (0 at origin)
        "write_sat": float(np.clip(0.40 * _relu_f(float(z[18])), 0.0, 1.50)),
        # Smooth negative erase boost proportional to |W_ij| (helps wipe deep wells during contradiction!)
        "erase_w_boost": float(np.clip(0.80 * _relu_f(float(z[19])), 0.0, 3.00)),
        # Soft global row-energy decay on sleep (prevents runaway norm across 10+ cycles)
        "sleep_row_damp": float(np.clip(0.20 * _relu_f(float(z[20])), 0.0, 0.50)),
        # Soft pre-sleep cap ratio
        "w_clip": float(np.clip(2.50 * np.exp(0.25 * float(z[21])), 1.20, 4.50)),
    }


def format_v7_graph_equation(law: dict[str, float]) -> str:
    parts = [
        f"c_neg = 1 + {law['k_contra']:.2f}·tanh({law['r_contra']:.2f}·||e⁻||)",
        f"c_pos = 1 + {law['k_contra_pos']:.2f}·tanh({law['r_contra']:.2f}·||e⁻||)",
        f"ΔW_ij = M_block · [ +{law['lr_pos']:.2f}·c_pos·x_i·(e_j^+)^{law['gamma_pos']:.2f}·(1 - {law['write_sat']:.2f}·|W_ij|)_+"
        f" - {law['lr_neg']:.2f}·c_neg·(1+{law['erase_w_boost']:.2f}·|W_ij|)·x_i·(e_j^-)^{law['gamma_neg']:.2f}"
        + (f" {law['hebb_mix']:+.2f}·x_i·y_j" if abs(law["hebb_mix"]) > 1e-4 else "")
        + (f" - {law['oja']:.3f}·x_i²·W_ij" if law["oja"] > 1e-4 else "")
        + " ]",
    ]
    if law["sleep_decay"] > 1e-4 or law["sleep_sharp"] > 1e-4:
        parts.append(
            f"sleep: W ← (1-{law['sleep_decay']:.3f})·W + {law['sleep_sharp']:.3f}·tanh({law['sleep_kappa']:.2f}·W)·"
            f"(1 - {law['sleep_sat']:.2f}·clip(||W_row||/{law['row_norm_cap']:.2f}, 0, 1))  [|W|≤{law['sleep_w_cap']:.2f}]"
        )
    else:
        parts.append("sleep: identity")
    parts.append(f"row_norm_cap={law['row_norm_cap']:.2f}, w_clip={law['w_clip']:.2f}, gain_rec={law['gain_rec']:.2f}, hop1_leak={law['hop1_leak']:.3f}")
    return "\n".join(parts)


def eval_v7_graph_episode(
    law: dict[str, float],
    ep: dict[str, Any],
    passes: int = 2,
    measure_speed: bool = False,
) -> dict[str, float]:
    """Run bounded local plasticity law on one block-sparse graph episode (0 `.item()` syncs)."""
    receptors = ep["receptors"]
    N = int(ep["n_neurons"])
    k_active = int(ep["k_active"])
    bm = mx.array(ep["block_mask_np"])
    em = mx.array(
        np.repeat(np.repeat(ep["block_mask_np"], BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1).astype(np.float32)
    )
    W = mx.zeros((N, N), dtype=mx.float32)
    mx.eval(W)

    lr_pos = law["lr_pos"]
    lr_neg = law["lr_neg"]
    g_pos = law["gamma_pos"]
    g_neg = law["gamma_neg"]
    hebb = law["hebb_mix"]
    oja = law["oja"]
    kc = law["k_contra"]
    rc = law["r_contra"]
    kcp = law["k_contra_pos"]
    sl_dec = law["sleep_decay"]
    sl_shp = law["sleep_sharp"]
    sl_kap = law["sleep_kappa"]
    sl_sat = law["sleep_sat"]
    sl_wcap = law["sleep_w_cap"]
    sl_trim = law["sleep_trim"]
    sl_rdamp = law["sleep_row_damp"]
    cap = law["row_norm_cap"]
    w_clip = law["w_clip"]
    gain = law["gain_rec"]
    h1_leak = law["hop1_leak"]
    w_sat = law["write_sat"]
    ew_boost = law["erase_w_boost"]

    use_pow_p = abs(g_pos - 1.0) > 1e-5
    use_pow_n = abs(g_neg - 1.0) > 1e-5
    use_contra = (kc > 1e-5) or (kcp > 1e-5)
    use_sleep = (sl_dec > 1e-5) or (sl_shp > 1e-5) or (sl_trim > 1e-5)

    def _observe(edges: list[tuple[int, int]]) -> None:
        nonlocal W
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

                tp = lr_pos * (mx.power(e_pos + 1e-8, g_pos) * (e_pos > 0.0).astype(mx.float32) if use_pow_p else e_pos)
                tn = -lr_neg * (mx.power(e_neg + 1e-8, g_neg) * (e_neg > 0.0).astype(mx.float32) if use_pow_n else e_neg)

                if use_contra:
                    en_norm = mx.linalg.norm(e_neg, axis=-1, keepdims=True)
                    ct = mx.tanh(rc * en_norm)
                    if kcp > 1e-5:
                        tp = tp * (1.0 + kcp * ct)
                    if kc > 1e-5:
                        tn = tn * (1.0 + kc * ct)

                dw_p = mx.matmul(xi.T, tp)
                if w_sat > 1e-5:
                    dw_p = dw_p * mx.maximum(0.05, 1.0 - w_sat * mx.abs(W))
                dw_n = mx.matmul(xi.T, tn)
                if ew_boost > 1e-5:
                    dw_n = dw_n * (1.0 + ew_boost * mx.abs(W))
                dw = dw_p + dw_n
                if abs(hebb) > 1e-5:
                    dw = dw + hebb * mx.matmul(xi.T, yi)
                if oja > 1e-5:
                    dw = dw - oja * (mx.square(xi.T) * W)
                W = mx.clip(W + dw * em, -w_clip, w_clip) * em
                if (i + 1) % 24 == 0:
                    mx.eval(W)

        if use_sleep:
            rn = mx.linalg.norm(W, axis=-1, keepdims=True)
            sat_gate = mx.maximum(0.0, 1.0 - sl_sat * mx.clip(rn / max(cap, 0.5), 0.0, 1.2))
            W_prop = (1.0 - sl_dec) * W + sl_shp * mx.tanh(sl_kap * W) * sat_gate
            # Bound sleep attractor amplitude so wells NEVER deepen past `sl_wcap`!
            W = mx.clip(W_prop, -sl_wcap, sl_wcap) * em
            if sl_trim > 1e-5:
                W = mx.where(mx.abs(W) < sl_trim, mx.zeros_like(W), W)
            if sl_rdamp > 1e-5:
                W = W * (1.0 - sl_rdamp * mx.clip(rn / max(cap, 0.5) - 0.85, 0.0, 1.0))

        rn2 = mx.linalg.norm(W, axis=-1, keepdims=True)
        W = (W * mx.minimum(1.0, cap / (rn2 + 1e-6))) * em
        mx.eval(W)

    def _query(pairs: list[tuple[int, int]]) -> tuple[np.ndarray, float]:
        s_ids = mx.array(np.array([p[0] for p in pairs], dtype=np.int32))
        h0 = receptors[s_ids]
        h = h0
        mx.eval(h, W)
        t0 = time.perf_counter()
        for hop in range(2):
            z = mx.block_masked_mm(h, W, block_size=BLOCK_SIZE, mask_rhs=bm)
            if hop == 1 and h1_leak > 1e-5:
                z = z + h1_leak * h0
            h = _kwta_l2_mx(z * gain, k=k_active)
        logits = mx.matmul(h, receptors.T)
        mx.eval(logits)
        dt = (time.perf_counter() - t0) * 1000.0
        return np.argmax(np.array(logits), axis=-1).astype(np.int32), dt

    d1_init = 0.0
    for d_idx, (h1, h2, q2) in enumerate(ep["domains"]):
        _observe(h1 + h2)
        if d_idx == 0:
            p0, _ = _query(q2)
            d1_init = float(np.mean(p0 == np.array([q[1] for q in q2])))

    rets = []
    q_ms = 0.0
    for _, _, q2 in ep["domains"]:
        pq, dt = _query(q2)
        rets.append(float(np.mean(pq == np.array([q[1] for q in q2]))))
        q_ms += dt
    _observe(ep["mut_edges"])
    pm, _ = _query(ep["mut_queries"])
    mut_acc = float(np.mean(pm == np.array([q[1] for q in ep["mut_queries"]])))
    ghost = float(np.mean(pm == np.array(ep["old_targets"])))

    out = {
        "d1_init_2hop": d1_init,
        "d1_retained_2hop": rets[0],
        "d1_forgetting": d1_init - rets[0],
        "mean_retained_2hop": float(np.mean(rets)),
        "mutated_2hop_acc": mut_acc,
        "ghost_rate": ghost,
        "query_ms": q_ms / float(len(ep["domains"])),
        "_W_pruned_max": float(mx.max(mx.abs(W * (1.0 - em))).item()),
    }
    if measure_speed:
        x_b = mx.array(np.random.default_rng(7).normal(0.0, 1.0, size=(64, N)).astype(np.float32))
        mx.eval(x_b)
        for _ in range(6):
            mx.eval(mx.block_masked_mm(x_b, W, block_size=BLOCK_SIZE, mask_rhs=bm))
            mx.eval(mx.matmul(x_b, W * em))
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            mx.eval(mx.block_masked_mm(x_b, W, block_size=BLOCK_SIZE, mask_rhs=bm))
        mx.synchronize()
        t_sp = (time.perf_counter() - t0) / 25.0
        t1 = time.perf_counter()
        for _ in range(25):
            mx.eval(mx.matmul(x_b, W * em))
        mx.synchronize()
        t_md = (time.perf_counter() - t1) / 25.0
        out["speedup_vs_masked"] = float(t_md / max(t_sp, 1e-8))
    return out


def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for k in ("d1_retained_2hop", "d1_forgetting", "mean_retained_2hop", "mutated_2hop_acc", "ghost_rate", "query_ms"):
        vals = [r[k] for r in rows]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    if "speedup_vs_masked" in rows[0]:
        out["speedup_vs_masked"] = round(float(np.mean([r["speedup_vs_masked"] for r in rows])), 3)
    return out


def run_v7_graph_study(pop_size: int = 16, generations: int = 20, seed: int = 2027) -> dict[str, Any]:
    """Mixed-curriculum (`4 / 6 / 10` dom) evolution + multi-scale held-out test up to `N=4096`."""
    # Pre-build mixed curriculum training episodes (6-dom & 10-dom N=1024 + 10-dom N=2048!)
    train_6 = [_build_graph_episode(6, 30, 1024, 0.125, s) for s in V7_GRAPH_TRAIN_SEEDS]
    train_4 = [_build_graph_episode(4, 30, 1024, 0.125, s + 10) for s in V7_GRAPH_TRAIN_SEEDS[:2]]
    train_10 = [_build_graph_episode(10, 30, 1024, 0.125, s + 20) for s in V7_GRAPH_TRAIN_SEEDS[:2]]

    val_6 = [_build_graph_episode(6, 30, 1024, 0.125, s) for s in V7_GRAPH_VAL_SEEDS]
    val_10_2k = [_build_graph_episode(10, 30, 2048, 0.125, s + 30) for s in V7_GRAPH_VAL_SEEDS]

    x0 = origin_v7_graph_theta()
    # Warm-hint? NO — pure origin `plain_sparse_delta` (`z = 0`) so zero bias!
    es = SepCMAES(x0=x0, sigma0=0.50, pop_size=pop_size, seed=seed)
    best_fit = -1e9
    best_th = x0.copy()
    history = []
    t0 = time.time()

    print(f"[v7-graph] Mixed-curriculum evolution D={D_V7_GRAPH} ({D_V7_GRAPH*4} B) | Pop={pop_size} | Gens={generations}")
    for gen in range(generations):
        pop = es.ask()
        if gen == 0:
            pop[0] = x0
        ep_a = train_6[gen % len(train_6)]
        # Alternate 4-domain and 10-domain pressure so the law MUST balance stability AND plasticity!
        ep_b = train_10[gen % len(train_10)] if (gen % 2 == 0) else train_4[gen % len(train_4)]
        fits = np.zeros(pop_size, dtype=np.float32)
        for i in range(pop_size):
            law = decode_v7_graph_law(pop[i])
            ra = eval_v7_graph_episode(law, ep_a)
            rb = eval_v7_graph_episode(law, ep_b)
            # Strongly reward HIGH retention AND HIGH mutation AND LOW ghost simultaneously!
            f_a = 80.0 * ra["mean_retained_2hop"] + 30.0 * ra["d1_retained_2hop"] + 50.0 * ra["mutated_2hop_acc"] - 60.0 * ra["ghost_rate"]
            f_b = 80.0 * rb["mean_retained_2hop"] + 30.0 * rb["d1_retained_2hop"] + 55.0 * rb["mutated_2hop_acc"] - 65.0 * rb["ghost_rate"]
            fits[i] = 0.5 * (f_a + f_b)
        es.tell(pop, fits)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi])
            best_th = pop[bi].astype(np.float32).copy()
        history.append({"gen": gen, "best_fit": round(float(fits[bi]), 2), "mean_fit": round(float(fits.mean()), 2), "elapsed_s": round(time.time() - t0, 1)})
        if gen == 0 or (gen + 1) % 5 == 0 or gen == generations - 1:
            print(f"  Gen {gen+1:2d}/{generations} | fit={fits[bi]:6.1f} (mean {fits.mean():5.1f}) | σ={es.sigma:.3f} | {time.time()-t0:.1f}s")

    # Select winner strictly on disjoint validation seeds (6-dom 1024 + 10-dom 2048!)
    cands = [x0, best_th, es.best_theta, es.mean.astype(np.float32)]
    cnames = ["origin_plain_delta", "best_eval", "es_best", "es_mean"]
    vscores = []
    for nm, th in zip(cnames, cands):
        law = decode_v7_graph_law(th)
        r6 = _agg([eval_v7_graph_episode(law, ep) for ep in val_6])
        r2k = _agg([eval_v7_graph_episode(law, ep) for ep in val_10_2k])
        sc = (
            60.0 * r6["mean_retained_2hop"] + 35.0 * r6["mutated_2hop_acc"] - 35.0 * r6["ghost_rate"]
            + 65.0 * r2k["mean_retained_2hop"] + 55.0 * r2k["mutated_2hop_acc"] - 55.0 * r2k["ghost_rate"]
        )
        vscores.append(sc)
        print(f"  [val] {nm:18s} | sc={sc:6.1f} | 6d={r6['mean_retained_2hop']*100:5.1f}% m={r6['mutated_2hop_acc']*100:5.1f}% | 10d2k={r2k['mean_retained_2hop']*100:5.1f}% m={r2k['mutated_2hop_acc']*100:5.1f}% g={r2k['ghost_rate']*100:4.1f}%")
    wi = int(np.argmax(vscores))
    win_law = decode_v7_graph_law(cands[wi])
    origin_law = decode_v7_graph_law(x0)
    print(f"[v7-graph] Selected: {cnames[wi]}\n{format_v7_graph_equation(win_law)}")

    # Held-out evaluation across ALL 4 scales (including N=4096 16.78M synapses!)
    evals: dict[str, dict[str, Any]] = {}
    configs = [
        ("6dom_1024", 6, 1024, V7_GRAPH_TEST_6_1024, False),
        ("10dom_1024", 10, 1024, V7_GRAPH_TEST_10_1024, False),
        ("10dom_2048", 10, 2048, V7_GRAPH_TEST_10_2048, True),
        ("10dom_4096", 10, 4096, V7_GRAPH_TEST_10_4096, True),
    ]
    print("\n[v7-graph] Held-out multi-scale test:")
    for tag, n_dom, n_neur, seeds, m_sp in configs:
        evals[tag] = {}
        for nm, lw in (("zygote_v7", win_law), ("plain_sparse_delta", origin_law)):
            rows = [eval_v7_graph_episode(lw, _build_graph_episode(n_dom, 30, n_neur, 0.125, s), measure_speed=m_sp) for s in seeds]
            ag = _agg(rows)
            evals[tag][nm] = ag
            sp_txt = f" | sp={ag['speedup_vs_masked']:.2f}x" if "speedup_vs_masked" in ag else ""
            print(
                f"  {tag:11s} {nm:18s} | mean={ag['mean_retained_2hop']*100:5.1f}±{ag['mean_retained_2hop_std']*100:4.1f}% "
                f"| D1={ag['d1_retained_2hop']*100:5.1f}% | mut={ag['mutated_2hop_acc']*100:5.1f}% | ghost={ag['ghost_rate']*100:4.1f}%{sp_txt}"
            )

    return {
        "d_genes": D_V7_GRAPH,
        "dna_bytes": D_V7_GRAPH * 4,
        "selected": cnames[wi],
        "law": {k: round(v, 5) for k, v in win_law.items()},
        "equation": format_v7_graph_equation(win_law),
        "history": history,
        "eval": evals,
    }
