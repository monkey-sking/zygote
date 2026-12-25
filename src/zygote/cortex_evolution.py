"""Separable CMA-ES evolution for Zygote v0.2 microcolumnar cortex on dual 256-byte streams."""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .cortex_envs import build_delayed_frame_episode, build_kv_rebind_episode
from .cortex_genome import (
    D_CORTEX_GENOME,
    N_CANDIDATE_TOTAL,
    cortex_genome_bytes,
    decode_cortex_genomes,
    default_cortex_genome,
    save_cortex_genome,
)
from .cortex_organism import BatchedCortex
from .evolution import SepCMAES


def evaluate_cortex_population(
    thetas: np.ndarray,
    gen_seed: int,
    morph_interval: int = 85,
    lambda_edge: float = 10.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate [Pop, D_CORTEX_GENOME] across both 256-byte continual habitats in parallel."""
    P = thetas.shape[0]
    dna = decode_cortex_genomes(thetas, embryo_noise_std=0.04, embryo_seed=gen_seed, per_individual_noise=True)

    # --- Habitat A: ByteKVRebindEnv (2 regimes x [Session 0 + 3 post-wipe exam sessions]) ---
    ep_a = build_kv_rebind_episode(
        n_regimes=2,
        n_post_wipe_sessions=3,
        exposure_passes=2,
        queries_per_session=8,
        seed=gen_seed + 101,
    )
    pop_a = BatchedCortex(dna, seed=gen_seed + 111)
    T_a = len(ep_a.bytes_seq)
    dev_end_a = int(T_a * 0.72)

    in_sess_corr = np.zeros(P, dtype=np.float32)
    in_sess_cnt = 0.0
    post_wipe_corr = np.zeros(P, dtype=np.float32)
    post_wipe_cnt = 0.0

    for t in range(T_a):
        if ep_a.reset_mask[t]:
            pop_a.reset_transient()
        b_cur = int(ep_a.bytes_seq[t])
        b_nxt = int(ep_a.next_bytes[t])
        is_sc = bool(ep_a.scored_mask[t])
        preds, _ = pop_a.forward_byte(b_cur, return_preds=is_sc)
        if is_sc:
            assert preds is not None
            hit = (preds == int(ep_a.target_bytes[t])).astype(np.float32)
            if ep_a.in_session_mask[t]:
                in_sess_corr += hit
                in_sess_cnt += 1.0
            if ep_a.post_wipe_mask[t]:
                post_wipe_corr += hit
                post_wipe_cnt += 1.0
        pop_a.plasticity_byte(b_nxt)
        if (t + 1) < dev_end_a and (t + 1) % morph_interval == 0:
            pop_a.developmental_remodel()
        if (t + 1) % 45 == 0:
            pop_a.eval_state()

    pop_a.eval_state()
    st_a = pop_a.topology_stats()
    acc_a_in = in_sess_corr / max(in_sess_cnt, 1.0)
    acc_a_pw = post_wipe_corr / max(post_wipe_cnt, 1.0)

    # --- Habitat B: ByteDelayedFrameEnv (2 regimes x 2-pass exposure + 12 query frames w/ 5..7 distractors) ---
    ep_b = build_delayed_frame_episode(
        n_regimes=2,
        exposure_passes=2,
        queries_per_regime=12,
        delay_range=(5, 7),
        seed=gen_seed + 202,
    )
    pop_b = BatchedCortex(dna, seed=gen_seed + 222)
    T_b = len(ep_b.bytes_seq)
    dev_end_b = int(T_b * 0.72)

    b_corr = np.zeros(P, dtype=np.float32)
    b_cnt = 0.0

    for t in range(T_b):
        if ep_b.reset_mask[t]:
            pop_b.reset_transient()
        b_cur = int(ep_b.bytes_seq[t])
        b_nxt = int(ep_b.next_bytes[t])
        is_sc = bool(ep_b.scored_mask[t])
        preds, _ = pop_b.forward_byte(b_cur, return_preds=is_sc)
        if is_sc:
            assert preds is not None
            b_corr += (preds == int(ep_b.target_bytes[t])).astype(np.float32)
            b_cnt += 1.0
        pop_b.plasticity_byte(b_nxt)
        if (t + 1) < dev_end_b and (t + 1) % morph_interval == 0:
            pop_b.developmental_remodel()
        if (t + 1) % 45 == 0:
            pop_b.eval_state()

    pop_b.eval_state()
    st_b = pop_b.topology_stats()
    acc_b = b_corr / max(b_cnt, 1.0)

    # Multi-habitat 256-byte fitness (chance = 0.39%!)
    # Mild metabolic penalty on spurious H_mem firing in Habitat A keeps PBWM gate closed on non-frame streams
    fitness = (
        90.0 * acc_a_pw
        + 25.0 * acc_a_in
        + 110.0 * acc_b
        + 30.0 * np.minimum(acc_a_pw, acc_b)
        - lambda_edge * (st_a["synapse_density"] + st_b["synapse_density"])
        - 8.0 * st_a["wm_usage_ema"]
    )
    best_i = int(np.argmax(fitness))
    summary = {
        "best_fitness": float(fitness[best_i]),
        "mean_fitness": float(fitness.mean()),
        "hab_a_in_session_best": float(acc_a_in[best_i]),
        "hab_a_post_wipe_best": float(acc_a_pw[best_i]),
        "hab_b_delayed_best": float(acc_b[best_i]),
        "hab_a_post_wipe_mean": float(acc_a_pw.mean()),
        "hab_b_delayed_mean": float(acc_b.mean()),
        "adult_synapses_a_best": float(st_a["active_total_synapses"][best_i]),
        "adult_synapses_b_best": float(st_b["active_total_synapses"][best_i]),
        "pruning_a_best": float(st_a["pruning_ratio"][best_i]),
        "pruning_b_best": float(st_b["pruning_ratio"][best_i]),
    }
    return fitness.astype(np.float32), summary


def run_cortex_evolution(
    results_dir: str | Path = "results",
    pop_size: int = 32,
    generations: int = 70,
    seed: int = 2026,
    log_every: int = 5,
) -> tuple[np.ndarray, list[dict]]:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    x0 = default_cortex_genome()
    es = SepCMAES(x0=x0, sigma0=0.45, pop_size=pop_size, seed=seed)
    history: list[dict] = []
    best_score = -1e9
    best_theta = x0.copy()

    print(
        f"[cortex-evolve] Device={mx.default_device()} | D_GENOME={D_CORTEX_GENOME} ({cortex_genome_bytes(x0)} B) "
        f"| Candidate synapses={N_CANDIDATE_TOTAL:,} | Pop={pop_size} | Gens={generations}"
    )

    for gen in range(generations):
        pop = es.ask()
        fitness, summary = evaluate_cortex_population(pop, gen_seed=seed + gen * 53)
        es.tell(pop, fitness)
        summary["gen"] = gen
        summary["sigma"] = float(es.sigma)
        summary["elapsed_s"] = round(time.time() - t0, 2)
        history.append(summary)

        if summary["best_fitness"] > best_score:
            best_score = summary["best_fitness"]
            best_theta = pop[int(np.argmax(fitness))].astype(np.float32).copy()

        if gen == 0 or (gen + 1) % log_every == 0 or gen == generations - 1:
            print(
                f"  Gen {gen+1:2d}/{generations} | fit={summary['best_fitness']:6.1f} (mean {summary['mean_fitness']:5.1f}) "
                f"| HabA pw={summary['hab_a_post_wipe_best']*100:5.1f}% in={summary['hab_a_in_session_best']*100:5.1f}% "
                f"| HabB={summary['hab_b_delayed_best']*100:5.1f}% "
                f"| synA={summary['adult_synapses_a_best']/1e3:4.1f}K (pr {summary['pruning_a_best']*100:4.1f}%) "
                f"| σ={es.sigma:.3f} | {summary['elapsed_s']:.1f}s"
            )

    # Multi-seed validation over 3 candidates
    candidates = np.stack([best_theta, es.best_theta, es.mean.astype(np.float32)], axis=0)
    val_scores = np.zeros(3, dtype=np.float64)
    for vs in (8101, 8102, 8103):
        vf, _ = evaluate_cortex_population(candidates, gen_seed=vs)
        val_scores += vf
    val_scores /= 3.0
    w_idx = int(np.argmax(val_scores))
    winner = candidates[w_idx]

    print(
        f"[cortex-evolve] Validation: best_eval={val_scores[0]:.1f}, es_best={val_scores[1]:.1f}, "
        f"es_mean={val_scores[2]:.1f} -> selected idx={w_idx}"
    )
    save_cortex_genome(
        out / "cortex_seed_genome.npz",
        winner,
        metadata={
            "d_genome": D_CORTEX_GENOME,
            "byte_size": cortex_genome_bytes(winner),
            "candidate_synapses": N_CANDIDATE_TOTAL,
            "generations": generations,
            "pop_size": pop_size,
            "val_fitness": float(val_scores[w_idx]),
        },
    )
    (out / "cortex_evolution_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[cortex-evolve] Saved {out / 'cortex_seed_genome.npz'} ({cortex_genome_bytes(winner)} B) in {time.time() - t0:.1f}s")
    return winner, history
