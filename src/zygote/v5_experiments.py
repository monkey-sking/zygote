"""Zygote v0.5 experiment suite: Scaling Law (`N=512..4096`), 2-Hop Latent World & 120-Regime Control.

CLI usage:
    python -m zygote.v5_experiments --results-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

from .v4_sparse_kernel import BLOCK_SIZE, BlockSparseCorticalLayer
from .v5_baselines import ContinualBackpropMLP, OnlineRLS, StandardAdamMLP
from .v5_cortex import BlockSparseCortex, BlockSparseSensorimotorAgent
from .v5_envs import (
    build_2hop_graph_episode,
    build_control_marathon_regimes,
    sample_control_step,
)
from .v5_genome import D_V5_GENOME, decode_v5_genome, default_v5_genome, save_v5_genome, v5_genome_bytes
from .v5_viz import plot_v5_control_marathon, plot_v5_scaling_and_multihop


def _bench_block_speedup(n: int, active_block_frac: float = 0.25, batch_size: int = 64) -> float:
    rng = np.random.default_rng(n)
    layer = BlockSparseCorticalLayer(n, n, active_frac=active_block_frac, block_size=BLOCK_SIZE, seed=n)
    x = mx.array(rng.normal(0.0, 1.0, size=(batch_size, n)).astype(np.float32))
    mx.eval(x)
    for _ in range(8):
        mx.eval(layer.forward_sparse(x))
        mx.eval(layer.forward_masked_dense(x))
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        mx.eval(layer.forward_sparse(x))
    mx.synchronize()
    t_sp = (time.perf_counter() - t0) / 30.0
    t1 = time.perf_counter()
    for _ in range(30):
        mx.eval(layer.forward_masked_dense(x))
    mx.synchronize()
    t_md = (time.perf_counter() - t1) / 30.0
    return float(t_md / max(t_sp, 1e-8))


def run_v5_scaling_law(
    theta: np.ndarray,
    sizes: tuple[int, ...] = (512, 1024, 2048, 4096),
    n_chains: int = 100,
    vocab_size: int = 340,
    active_block_frac: float = 0.125,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Expand the EXACT same 960 B DNA to `N=512..4096` on a dense 2-hop compositional graph!"""
    rows: list[dict[str, Any]] = []
    ep = build_2hop_graph_episode(n_chains=n_chains, vocab_size=vocab_size, mutation_frac=0.35, seed=seed)
    all_e = ep.edges_hop1 + ep.edges_hop2
    s_all = np.array([e[0] for e in all_e], dtype=np.int32)
    d_all = np.array([e[1] for e in all_e], dtype=np.int32)
    s_mut = np.array([e[0] for e in ep.mutated_hop2], dtype=np.int32)
    d_mut = np.array([e[1] for e in ep.mutated_hop2], dtype=np.int32)
    q1_s = np.array([q[0] for q in ep.queries_1hop], dtype=np.int32)
    q1_t = np.array([q[1] for q in ep.queries_1hop], dtype=np.int32)
    q2_s = np.array([q[0] for q in ep.queries_2hop], dtype=np.int32)
    q2_t = np.array([q[1] for q in ep.queries_2hop], dtype=np.int32)
    qm_s = np.array([q[0] for q in ep.queries_2hop_mutated], dtype=np.int32)
    qm_t = np.array([q[1] for q in ep.queries_2hop_mutated], dtype=np.int32)

    print(f"[v5-scale] Scaling Law ({n_chains} 2-hop chains = {len(all_e)} edges, {(1-active_block_frac)*100:.1f}% block pruning, single 960 B DNA)...")
    for n in sizes:
        dna = decode_v5_genome(theta, n_neurons=n, active_block_frac=active_block_frac, seed=seed + n)
        cortex = BlockSparseCortex(dna, vocab_size=vocab_size, seed=seed + n)
        cortex.observe_edge_batch(s_all, d_all, passes=2)
        p1, dt1 = cortex.query_multihop(q1_s, n_hops=1)
        p2, dt2 = cortex.query_multihop(q2_s, n_hops=2)
        acc_1h = float(np.mean(p1 == q1_t))
        acc_2h = float(np.mean(p2 == q2_t))

        # Sleep + silent dynamic edge mutation!
        cortex.sleep_phase()
        cortex.observe_edge_batch(s_mut, d_mut, passes=2)
        pm, _ = cortex.query_multihop(qm_s, n_hops=2)
        acc_m = float(np.mean(pm == qm_t))

        speedup = _bench_block_speedup(n, active_block_frac=active_block_frac, batch_size=64)
        rows.append(
            {
                "n_neurons": int(n),
                "candidate_synapses": int(cortex.total_synapses),
                "active_synapses": int(cortex.active_synapses),
                "block_sparsity": round(cortex.block_sparsity, 4),
                "acc_1hop": round(acc_1h, 4),
                "acc_2hop": round(acc_2h, 4),
                "acc_2hop_mutated": round(acc_m, 4),
                "step_ms": round(float(dt2), 4),
                "speedup_vs_masked": round(speedup, 3),
            }
        )
        print(
            f"  N={n:4d} ({cortex.active_synapses:>9,d}/{cortex.total_synapses:>10,d} syn) | "
            f"1-hop={acc_1h*100:5.1f}% | 2-hop={acc_2hop_fmt(acc_2h)} | mut={acc_m*100:5.1f}% | "
            f"q2={dt2:.3f}ms | speedup={speedup:.2f}x"
        )
    return rows


def acc_2hop_fmt(x: float) -> str:
    return f"{x*100:5.1f}%"


def _eval_graph_baseline(
    model_fn,
    receptors_np: np.ndarray,
    ep,
    passes: int = 2,
) -> tuple[float, float, float, float, int]:
    """Run any continuous vector baseline on the exact same 2-hop latent graph world."""
    m = model_fn()
    all_e = ep.edges_hop1 + ep.edges_hop2
    for _ in range(passes):
        for s, d in all_e:
            m.update(receptors_np[s], receptors_np[d])

    def _query_hops(qs: list[tuple[int, int]], n_hops: int) -> tuple[float, float]:
        hits = []
        t0 = time.perf_counter()
        for s, tgt in qs:
            h = receptors_np[s]
            for _ in range(n_hops):
                pred_v = m.predict(h)
                # Snap/project to normalized cortical firing pattern for next recurrent hop
                pn = np.maximum(0.0, pred_v)
                nrm = float(np.linalg.norm(pn))
                h = (pn / (nrm + 1e-8)).astype(np.float32) if nrm > 1e-6 else np.zeros_like(pn)
            pred_id = int(np.argmax(h @ receptors_np.T))
            hits.append(float(pred_id == tgt))
        dt = (time.perf_counter() - t0) * 1000.0
        return float(np.mean(hits)), dt

    a1, _ = _query_hops(ep.queries_1hop, 1)
    a2, dt2 = _query_hops(ep.queries_2hop, 2)
    for _ in range(passes):
        for s, d in ep.mutated_hop2:
            m.update(receptors_np[s], receptors_np[d])
    am, _ = _query_hops(ep.queries_2hop_mutated, 2)
    return a1, a2, am, dt2, m.memory_footprint_bytes()


def run_v5_multihop_battlefield(
    theta: np.ndarray,
    n_chains: int = 100,
    vocab_size: int = 340,
    n_seeds: int = 3,
) -> dict[str, Any]:
    """Battlefield A: `Zygote v0.5` (`N=1024`, 87.5% block-pruned) vs CBP, Online RLS & Adam MLP."""
    # Compact shared receptor dim for fair baseline runtime (`D=128` for baselines, `N=1024` for Zygote)
    # Note: RLS P matrix is [D, D], so D=128 keeps Sherman-Morrison super fast & fair (~64 KB P matrix!).
    d_base = 128
    print(f"[v5-multihop] Battlefield A: {n_chains} chains ({n_chains*2} edges), {n_seeds} seeds...")
    buckets: dict[str, dict[str, list[float]]] = {
        k: {"a1": [], "a2": [], "am": [], "ms": [], "kb": []}
        for k in ("zygote_v5", "online_rls", "continual_backprop", "standard_adam_mlp")
    }

    for si in range(n_seeds):
        seed = 5100 + si * 37
        ep = build_2hop_graph_episode(n_chains=n_chains, vocab_size=vocab_size, mutation_frac=0.35, seed=seed)
        dna = decode_v5_genome(theta, n_neurons=1024, active_block_frac=0.125, seed=seed)
        cortex = BlockSparseCortex(dna, vocab_size=vocab_size, seed=seed)

        all_e = ep.edges_hop1 + ep.edges_hop2
        cortex.observe_edge_batch(
            np.array([e[0] for e in all_e], dtype=np.int32),
            np.array([e[1] for e in all_e], dtype=np.int32),
            passes=2,
        )
        p1, _ = cortex.query_multihop(np.array([q[0] for q in ep.queries_1hop]), n_hops=1)
        p2, dt2 = cortex.query_multihop(np.array([q[0] for q in ep.queries_2hop]), n_hops=2)
        cortex.sleep_phase()
        cortex.observe_edge_batch(
            np.array([e[0] for e in ep.mutated_hop2], dtype=np.int32),
            np.array([e[1] for e in ep.mutated_hop2], dtype=np.int32),
            passes=2,
        )
        pm, _ = cortex.query_multihop(np.array([q[0] for q in ep.queries_2hop_mutated]), n_hops=2)
        z_kb = (cortex.active_synapses * 4 * 2 + cortex.block_mask_np.nbytes) / 1024.0
        buckets["zygote_v5"]["a1"].append(float(np.mean(p1 == np.array([q[1] for q in ep.queries_1hop]))))
        buckets["zygote_v5"]["a2"].append(float(np.mean(p2 == np.array([q[1] for q in ep.queries_2hop]))))
        buckets["zygote_v5"]["am"].append(float(np.mean(pm == np.array([q[1] for q in ep.queries_2hop_mutated]))))
        buckets["zygote_v5"]["ms"].append(float(dt2))
        buckets["zygote_v5"]["kb"].append(float(z_kb))

        # Build shared orthonormalized receptor bank for vector baselines (100% fair!)
        rng_r = np.random.default_rng(seed + 77)
        rb = rng_r.normal(0.0, 1.0, size=(vocab_size, d_base)).astype(np.float32)
        rb = np.maximum(0.0, rb)
        rb /= np.linalg.norm(rb, axis=1, keepdims=True) + 1e-8

        for key, fn, p_cnt in (
            ("online_rls", lambda: OnlineRLS(d_base, d_base, forgetting_factor=0.985, delta=5.0), 2),
            ("continual_backprop", lambda: ContinualBackpropMLP(d_base, 192, d_base, lr=0.015, replacement_rate=0.001, maturity_threshold=40, seed=seed), 8),
            ("standard_adam_mlp", lambda: StandardAdamMLP(d_base, 192, d_base, lr=0.015, seed=seed), 8),
        ):
            a1, a2, am, dt, fb = _eval_graph_baseline(fn, rb, ep, passes=p_cnt)
            buckets[key]["a1"].append(a1)
            buckets[key]["a2"].append(a2)
            buckets[key]["am"].append(am)
            buckets[key]["ms"].append(dt)
            buckets[key]["kb"].append(fb / 1024.0)

    models_out: dict[str, dict[str, Any]] = {}
    for k, d in buckets.items():
        row = {
            "acc_1hop": round(float(np.mean(d["a1"])), 4),
            "acc_2hop": round(float(np.mean(d["a2"])), 4),
            "acc_2hop_mutated": round(float(np.mean(d["am"])), 4),
            "step_ms": round(float(np.mean(d["ms"])), 4),
            "footprint_kb": round(float(np.mean(d["kb"])), 1),
        }
        if k == "zygote_v5":
            row["genome_bytes"] = int(v5_genome_bytes(theta))
        models_out[k] = row
        print(
            f"  {k:20s} | 1h={row['acc_1hop']*100:5.1f}% | 2h={row['acc_2hop']*100:5.1f}% "
            f"| mut={row['acc_2hop_mutated']*100:5.1f}% | q2={row['step_ms']:.3f}ms | mem={row['footprint_kb']:.0f}KB"
        )

    return {
        "n_chains": n_chains,
        "n_edges": n_chains * 2,
        "n_queries": n_chains,
        "n_seeds": n_seeds,
        "models": models_out,
    }


def run_v5_control_marathon(
    theta: np.ndarray,
    n_regimes: int = 120,
    steps_per_regime: int = 45,
    n_seeds: int = 3,
) -> dict[str, Any]:
    """Battlefield B: 120-regime non-stationary continuous control (no oracle boundaries!)."""
    print(f"[v5-control] Battlefield B: {n_regimes} regimes x {steps_per_regime} steps, {n_seeds} seeds...")
    keys = ("zygote_v5", "online_rls", "continual_backprop", "standard_adam_mlp")
    curves = {k: np.zeros((n_seeds, n_regimes), dtype=np.float32) for k in keys}
    recs = {k: [] for k in keys}
    lat_ms = {k: [] for k in keys}
    mem_kb = {k: [] for k in keys}

    for si in range(n_seeds):
        seed = 6200 + si * 41
        regimes = build_control_marathon_regimes(n_regimes=n_regimes, obs_dim=4, act_dim=2, seed=seed)
        dna = decode_v5_genome(theta, n_neurons=512, active_block_frac=0.25, seed=seed)
        agents = {
            "zygote_v5": BlockSparseSensorimotorAgent(dna, obs_dim=4, act_dim=2, n_hidden=256, active_block_frac=0.25, seed=seed),
            "online_rls": OnlineRLS(4, 2, forgetting_factor=0.90, delta=10.0),
            "continual_backprop": ContinualBackpropMLP(4, 64, 2, lr=0.02, replacement_rate=0.002, maturity_threshold=25, seed=seed),
            "standard_adam_mlp": StandardAdamMLP(4, 64, 2, lr=0.02, seed=seed),
        }
        rng = np.random.default_rng(seed + 19)

        for r_idx, reg in enumerate(regimes):
            step_mses: dict[str, list[float]] = {k: [] for k in keys}
            for _ in range(steps_per_regime):
                obs, tgt = sample_control_step(reg, rng)
                for k, ag in agents.items():
                    t0 = time.perf_counter()
                    mse = ag.update(obs, tgt)
                    lat_ms[k].append((time.perf_counter() - t0) * 1000.0)
                    step_mses[k].append(mse)
            for k in keys:
                arr = np.asarray(step_mses[k], dtype=np.float32)
                # Track second-half steady-state MSE inside each regime
                curves[k][si, r_idx] = float(np.mean(arr[steps_per_regime // 2 :]))
                # Recovery steps until rolling 3-step MSE < 0.25
                rec = float(steps_per_regime)
                for st_i in range(2, steps_per_regime):
                    if float(np.mean(arr[st_i - 2 : st_i + 1])) < 0.25:
                        rec = float(st_i + 1)
                        break
                recs[k].append(rec)
        for k, ag in agents.items():
            mem_kb[k].append(ag.memory_footprint_bytes() / 1024.0)

    models_out: dict[str, dict[str, Any]] = {}
    for k in keys:
        mean_c = curves[k].mean(axis=0)
        row = {
            "mse_curve": [round(float(x), 4) for x in mean_c],
            "early_mse": round(float(mean_c[:15].mean()), 4),
            "late_mse": round(float(mean_c[-20:].mean()), 4),
            "recovery_steps": round(float(np.mean(recs[k])), 2),
            "step_ms": round(float(np.mean(lat_ms[k])), 4),
            "footprint_kb": round(float(np.mean(mem_kb[k])), 1),
        }
        models_out[k] = row
        print(
            f"  {k:20s} | earlyMSE={row['early_mse']:.4f} | lateMSE={row['late_mse']:.4f} "
            f"| rec={row['recovery_steps']:4.1f}st | {row['step_ms']:.3f}ms/st | mem={row['footprint_kb']:.1f}KB"
        )

    return {
        "n_regimes": n_regimes,
        "steps_per_regime": steps_per_regime,
        "n_seeds": n_seeds,
        "regime_indices": list(range(1, n_regimes + 1)),
        "models": models_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zygote v0.5 scaling law, 2-hop world & 120-regime control.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-chains", type=int, default=100)
    parser.add_argument("--n-regimes", type=int, default=120)
    args = parser.parse_args(argv)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    theta = default_v5_genome(seed=2026)
    save_v5_genome(
        args.results_dir / "v5_seed_genome.npz",
        theta,
        metadata={"d_genome": D_V5_GENOME, "byte_size": v5_genome_bytes(theta)},
    )

    scaling = run_v5_scaling_law(theta, n_chains=args.n_chains)
    multihop = run_v5_multihop_battlefield(theta, n_chains=args.n_chains)
    control = run_v5_control_marathon(theta, n_regimes=args.n_regimes)

    payload = {
        "schema_version": "v5_metrics",
        "d_genome": D_V5_GENOME,
        "genome_bytes": v5_genome_bytes(theta),
        "scaling_law": scaling,
        "multihop_battlefield": multihop,
        "control_marathon": control,
    }
    out_json = args.results_dir / "v5_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_v5_scaling_and_multihop(payload, args.results_dir / "v5_scaling_multihop.png")
    plot_v5_control_marathon(payload, args.results_dir / "v5_control_marathon.png")
    print(f"[v5] Saved -> {out_json}, v5_scaling_multihop.png, v5_control_marathon.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
