"""Orchestrates benchmark comparison and identical-DNA twin differentiation experiments."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .baselines import MiniTransformer, StaticRNN, eval_rnn_step, eval_transformer_step, train_baseline_icl
from .envs import DelayedRhythmEnv, ForagingPoisonEnv
from .genome import D_GENOME, decode_genomes, genome_byte_size, load_genome
from .organism import BatchedPopulation
from .viz import plot_benchmark, plot_twins


def _recovery_steps(per_step_acc: np.ndarray, reversal_times: list[int], window: int = 5, thresh: float = 0.75) -> float:
    """Mean number of steps after each reversal to reach >= thresh rolling accuracy."""
    vals = []
    T = len(per_step_acc)
    for rt in reversal_times:
        end = min(T, rt + 55)
        found = end - rt
        for dt in range(end - rt - window + 1):
            if float(np.mean(per_step_acc[rt + dt : rt + dt + window])) >= thresh:
                found = dt + window
                break
        vals.append(float(found))
    return float(np.mean(vals)) if vals else float("nan")


def run_benchmark(
    results_dir: str | Path = "results",
    n_seeds: int = 10,
    total_steps: int = 300,
    reversal_interval: int = 60,
    session_len: int = 12,
    dev_steps: int = 120,
) -> dict:
    """Compare evolved Zygote (zero backprop at test time) vs frozen MiniTransformer & StaticRNN."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, meta = load_genome(out / "seed_genome.npz")

    # Meta-train both static baselines with saddle-point restarts so both are strong ICL competitors
    tf, tf_info = train_baseline_icl(MiniTransformer, "MiniTransformer", seed=101, lr=3e-3)
    rnn, rnn_info = train_baseline_icl(StaticRNN, "StaticRNN", seed=202, lr=6e-3, max_restarts=8)
    tf.eval()
    rnn.eval()

    acc_zyg = np.zeros((n_seeds, total_steps), dtype=np.float32)
    acc_tf = np.zeros((n_seeds, total_steps), dtype=np.float32)
    acc_rnn = np.zeros((n_seeds, total_steps), dtype=np.float32)
    pruning_ratios = []
    adult_densities = []
    mean_ticks = []

    reversal_times = [t for t in range(reversal_interval, total_steps, reversal_interval)]
    reset_step1_indices = [
        t for t in range(session_len, total_steps, session_len) if (t % reversal_interval != 0)
    ]

    for s_idx in range(n_seeds):
        seed = 5000 + s_idx * 17
        # 1. Zygote evaluation (single organism, deterministic eval after optional warm-up)
        dna = decode_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=seed, per_individual_noise=True)
        pop = BatchedPopulation(dna, seed=seed + 11)
        env_z = ForagingPoisonEnv(1, reversal_interval=reversal_interval, session_len=session_len, seed=seed)
        sensory, info = env_z.reset(seed=seed)
        for t in range(total_steps):
            if info["reset_transient"]:
                pop.reset_transient()
            # Slightly greedy selection for crisp continual readout while preserving plasticity
            act, _, ticks = pop.forward_step(sensory, sample_actions=False, deterministic_eval=True)
            next_sensory, rew, corr, next_info = env_z.step(act)
            pop.plasticity_step(act, rew, info["scored"], info["is_delay"])
            acc_zyg[s_idx, t] = float(corr[0])
            mean_ticks.append(float(ticks[0]))
            if (t + 1) < dev_steps and (t + 1) % 25 == 0:
                pop.developmental_remodel()
            if (t + 1) % 25 == 0:
                pop.eval_state()
            sensory, info = next_sensory, next_info
        pop.eval_state()
        st = pop.topology_stats()
        pruning_ratios.append(float(st["pruning_ratio"][0]))
        adult_densities.append(float(st["edge_density"][0]))

        # 2. MiniTransformer evaluation (context buffer wiped on session_reset)
        env_tf = ForagingPoisonEnv(1, reversal_interval=reversal_interval, session_len=session_len, seed=seed)
        sensory, info = env_tf.reset(seed=seed)
        ctx_buf: list[np.ndarray] = []
        for t in range(total_steps):
            if info["reset_transient"]:
                ctx_buf.clear()
            ctx_buf.append(sensory[0].copy())
            act_i = eval_transformer_step(tf, ctx_buf)
            next_sensory, _, corr, next_info = env_tf.step(np.array([act_i], dtype=np.int32))
            acc_tf[s_idx, t] = float(corr[0])
            sensory, info = next_sensory, next_info

        # 3. StaticRNN evaluation (hidden state wiped on session_reset)
        env_rn = ForagingPoisonEnv(1, reversal_interval=reversal_interval, session_len=session_len, seed=seed)
        sensory, info = env_rn.reset(seed=seed)
        h_rn: mx.array | None = None
        for t in range(total_steps):
            if info["reset_transient"]:
                h_rn = None
            act_i, h_rn = eval_rnn_step(rnn, sensory[0], h_rn)
            next_sensory, _, corr, next_info = env_rn.step(np.array([act_i], dtype=np.int32))
            acc_rnn[s_idx, t] = float(corr[0])
            sensory, info = next_sensory, next_info

    mean_z = acc_zyg.mean(axis=0)
    mean_tf = acc_tf.mean(axis=0)
    mean_rn = acc_rnn.mean(axis=0)

    # Also compute Step-1 post-session-reset accuracy in the mature phase (excluding first regime's warmup or all regimes)
    rst1_all_z = float(acc_zyg[:, reset_step1_indices].mean())
    rst1_all_tf = float(acc_tf[:, reset_step1_indices].mean())
    rst1_all_rn = float(acc_rnn[:, reset_step1_indices].mean())

    # Post-reversal adaptation speed (average steps to reach >= 75% rolling accuracy)
    rec_z = _recovery_steps(mean_z, reversal_times, window=5, thresh=0.75)
    rec_tf = _recovery_steps(mean_tf, reversal_times, window=5, thresh=0.75)
    rec_rn = _recovery_steps(mean_rn, reversal_times, window=5, thresh=0.75)

    # Measure raw step-1 accuracy right after reversal (t == rt) vs steady post-reset inside same regime
    bench = {
        "n_seeds": n_seeds,
        "total_steps": total_steps,
        "reversal_interval": reversal_interval,
        "session_len": session_len,
        "reversal_times": reversal_times,
        "reset_step1_indices": reset_step1_indices,
        "zygote": {
            "genome_genes": int(D_GENOME),
            "genome_bytes": int(genome_byte_size(theta)),
            "overall_accuracy": float(mean_z.mean()),
            "post_session_reset_step1_accuracy": rst1_all_z,
            "post_reversal_adaptation_steps": rec_z,
            "pruning_ratio": float(np.mean(pruning_ratios)),
            "adult_edge_density": float(np.mean(adult_densities)),
            "mean_ticks": float(np.mean(mean_ticks)),
        },
        "mini_transformer": {
            "params": int(tf_info["params"]),
            "final_ce": float(tf_info["final_ce"]),
            "overall_accuracy": float(mean_tf.mean()),
            "post_session_reset_step1_accuracy": rst1_all_tf,
            "post_reversal_adaptation_steps": rec_tf,
        },
        "static_rnn": {
            "params": int(rnn_info["params"]),
            "final_ce": float(rnn_info["final_ce"]),
            "overall_accuracy": float(mean_rn.mean()),
            "post_session_reset_step1_accuracy": rst1_all_rn,
            "post_reversal_adaptation_steps": rec_rn,
        },
    }

    plot_benchmark(
        out / "benchmark_adaptation.png",
        acc_zyg=mean_z,
        acc_tf=mean_tf,
        acc_rnn=mean_rn,
        reversal_times=reversal_times,
        session_len=session_len,
        metrics=bench,
    )

    print("[benchmark] Results:")
    print(
        f"  Zygote (DNA={D_GENOME} genes / {genome_byte_size(theta)} B, 0 backprop): "
        f"overall={bench['zygote']['overall_accuracy']*100:.1f}%, "
        f"post-reset step1={rst1_all_z*100:.1f}%, "
        f"rev-recover={rec_z:.1f} steps, "
        f"pruned={bench['zygote']['pruning_ratio']*100:.1f}%"
    )
    print(
        f"  MiniTransformer (params={tf_info['params']}, frozen): "
        f"overall={bench['mini_transformer']['overall_accuracy']*100:.1f}%, "
        f"post-reset step1={rst1_all_tf*100:.1f}%, "
        f"rev-recover={rec_tf:.1f} steps"
    )
    print(
        f"  StaticRNN (params={rnn_info['params']}, frozen): "
        f"overall={bench['static_rnn']['overall_accuracy']*100:.1f}%, "
        f"post-reset step1={rst1_all_rn*100:.1f}%, "
        f"rev-recover={rec_rn:.1f} steps"
    )
    return bench


def _eval_adult_in_habitat_a(
    pop_template: BatchedPopulation,
    steps: int = 240,
    reversal_interval: int = 60,
    session_len: int = 12,
    seed: int = 777,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-swap test on fresh volatile Habitat A reversals (structural Mask & epigenetic state FROZEN)."""
    dna = pop_template.dna
    p = BatchedPopulation(dna, seed=seed + 1)
    # Transplant adult physical topology, slow synapses, and locked epigenetic phenotype;
    # reset fast weights so both twins learn the new habitat's task rule from scratch.
    p.mask = mx.array(pop_template.mask)
    p.infant_mask = mx.array(pop_template.infant_mask)
    p.w_slow = mx.array(pop_template.w_slow)
    p.w_fast = mx.zeros_like(pop_template.w_fast)
    p.volatility = mx.array(pop_template.volatility)
    p.delay_ema = mx.array(pop_template.delay_ema)
    p.epigenetic_locked = True
    p.eval_state()

    env = ForagingPoisonEnv(p.P, reversal_interval=reversal_interval, session_len=session_len, seed=seed)
    sensory, info = env.reset(seed=seed)
    corr_sum = np.zeros(p.P, dtype=np.float32)
    rst1_sum = np.zeros(p.P, dtype=np.float32)
    rst1_cnt = 0.0
    for t in range(steps):
        if info["reset_transient"]:
            p.reset_transient()
        act, _, _ = p.forward_step(sensory, sample_actions=False, deterministic_eval=True)
        ns, rew, corr, ninfo = env.step(act)
        p.plasticity_step(act, rew, info["scored"], info["is_delay"])
        corr_sum += corr.astype(np.float32)
        if t > 0 and info["reset_transient"] and (not info["is_reversal"]):
            rst1_sum += corr.astype(np.float32)
            rst1_cnt += 1.0
        if (t + 1) % 25 == 0:
            p.eval_state()
        sensory, info = ns, ninfo
    return corr_sum / float(steps), rst1_sum / max(rst1_cnt, 1.0)


def _eval_adult_in_habitat_b(
    pop_template: BatchedPopulation,
    steps: int = 240,
    seed: int = 888,
) -> np.ndarray:
    """Cross-swap test on fresh delayed working-memory Habitat B trials (structural Mask & epigenetic state FROZEN)."""
    dna = pop_template.dna
    p = BatchedPopulation(dna, seed=seed + 1)
    p.mask = mx.array(pop_template.mask)
    p.infant_mask = mx.array(pop_template.infant_mask)
    p.w_slow = mx.array(pop_template.w_slow)
    p.w_fast = mx.zeros_like(pop_template.w_fast)
    p.volatility = mx.array(pop_template.volatility)
    p.delay_ema = mx.array(pop_template.delay_ema)
    p.epigenetic_locked = True
    p.eval_state()

    env = DelayedRhythmEnv(p.P, delay_steps=2, reversal_interval=120, seed=seed)
    sensory, info = env.reset(seed=seed)
    corr_sum = np.zeros(p.P, dtype=np.float32)
    scored_cnt = 0.0
    for t in range(steps):
        if info["reset_transient"]:
            p.reset_transient()
        act, _, _ = p.forward_step(sensory, sample_actions=False, deterministic_eval=True)
        ns, rew, corr, ninfo = env.step(act)
        p.plasticity_step(act, rew, info["scored"], info["is_delay"])
        if info["scored"][0]:
            corr_sum += corr.astype(np.float32)
            scored_cnt += 1.0
        if (t + 1) % 25 == 0:
            p.eval_state()
        sensory, info = ns, ninfo
    return corr_sum / max(scored_cnt, 1.0)


def _jaccard_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Edge-level Jaccard distance between [P, N, N] binary adjacency masks."""
    inter = ((mask_a > 0.5) & (mask_b > 0.5)).sum(axis=(1, 2)).astype(np.float32)
    union = ((mask_a > 0.5) | (mask_b > 0.5)).sum(axis=(1, 2)).astype(np.float32)
    return 1.0 - inter / np.maximum(union, 1.0)


def _develop_twins(
    theta: np.ndarray,
    n_pairs: int,
    dev_steps: int,
    morph_interval: int,
    embryo_noise_std: float,
    seed: int,
) -> tuple[BatchedPopulation, BatchedPopulation]:
    thetas = np.repeat(theta[None, :], n_pairs, axis=0)
    # Identical embryo DNA & noise for each pair (pure experience-driven divergence when embryo_noise_std=0)
    dna_a = decode_genomes(thetas, embryo_noise_std=embryo_noise_std, embryo_seed=seed, per_individual_noise=True)
    dna_b = decode_genomes(thetas, embryo_noise_std=embryo_noise_std, embryo_seed=seed, per_individual_noise=True)

    twin_a = BatchedPopulation(dna_a, seed=seed + 10)
    twin_b = BatchedPopulation(dna_b, seed=seed + 10)

    env_a = ForagingPoisonEnv(n_pairs, reversal_interval=40, session_len=12, seed=seed + 20)
    env_b = DelayedRhythmEnv(n_pairs, delay_steps=2, reversal_interval=200, seed=seed + 30)

    s_a, i_a = env_a.reset(seed=seed + 20)
    s_b, i_b = env_b.reset(seed=seed + 30)

    for t in range(dev_steps):
        if i_a["reset_transient"]:
            twin_a.reset_transient()
        act_a, _, _ = twin_a.forward_step(s_a, sample_actions=True)
        ns_a, rew_a, _, ni_a = env_a.step(act_a)
        twin_a.plasticity_step(act_a, rew_a, i_a["scored"], i_a["is_delay"])
        s_a, i_a = ns_a, ni_a

        if i_b["reset_transient"]:
            twin_b.reset_transient()
        act_b, _, _ = twin_b.forward_step(s_b, sample_actions=True)
        ns_b, rew_b, _, ni_b = env_b.step(act_b)
        twin_b.plasticity_step(act_b, rew_b, i_b["scored"], i_b["is_delay"])
        s_b, i_b = ns_b, ni_b

        if (t + 1) % morph_interval == 0:
            twin_a.developmental_remodel()
            twin_b.developmental_remodel()
            twin_a.eval_state()
            twin_b.eval_state()

    twin_a.eval_state()
    twin_b.eval_state()
    return twin_a, twin_b


def run_twins(
    results_dir: str | Path = "results",
    n_pairs: int = 16,
    dev_steps: int = 400,
    morph_interval: int = 25,
    seed: int = 314,
) -> dict:
    """Clone identical DNA twins into Habitat A vs Habitat B and measure structural divergence + swap."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, _ = load_genome(out / "seed_genome.npz")

    # 1. Pure experience-driven canonical pair (ZERO embryonic noise difference!)
    canon_a, canon_b = _develop_twins(
        theta=theta, n_pairs=1, dev_steps=dev_steps, morph_interval=morph_interval, embryo_noise_std=0.0, seed=seed
    )
    canon_jacc = float(_jaccard_distance(np.array(canon_a.mask), np.array(canon_b.mask))[0])

    # 2. Statistical cohort of 16 twin pairs (micro embryonic noise sigma_dev = 0.03)
    twin_a, twin_b = _develop_twins(
        theta=theta, n_pairs=n_pairs, dev_steps=dev_steps, morph_interval=morph_interval, embryo_noise_std=0.03, seed=seed + 100
    )
    st_a = twin_a.topology_stats()
    st_b = twin_b.topology_stats()
    jacc = _jaccard_distance(np.array(twin_a.mask), np.array(twin_b.mask))

    # 3. Cross-habitat swap test with FROZEN adult topologies
    a_on_a, a_rst1_on_a = _eval_adult_in_habitat_a(twin_a, seed=seed + 501)
    b_on_a, b_rst1_on_a = _eval_adult_in_habitat_a(twin_b, seed=seed + 501)
    a_on_b = _eval_adult_in_habitat_b(twin_a, seed=seed + 601)
    b_on_b = _eval_adult_in_habitat_b(twin_b, seed=seed + 601)

    metrics = {
        "n_pairs": n_pairs,
        "dev_steps": dev_steps,
        "pure_experience_jaccard_divergence": canon_jacc,
        "cohort_jaccard_divergence_mean": float(jacc.mean()),
        "cohort_jaccard_divergence_std": float(jacc.std()),
        "twin_a_stats": {
            "edge_density_mean": float(st_a["edge_density"].mean()),
            "edge_density_std": float(st_a["edge_density"].std()),
            "pruning_ratio_mean": float(st_a["pruning_ratio"].mean()),
            "recurrent_hh_ratio_mean": float(st_a["recurrent_hh_ratio"].mean()),
            "recurrent_hh_ratio_std": float(st_a["recurrent_hh_ratio"].std()),
            "hmem_rec_ratio_mean": float(st_a["hmem_rec_ratio"].mean()),
            "reflex_ratio_mean": float(st_a["reflex_ratio"].mean()),
            "inhibitory_edge_ratio_mean": float(st_a["inhibitory_edge_ratio"].mean()),
            "inhibitory_edge_ratio_std": float(st_a["inhibitory_edge_ratio"].std()),
            "epigenetic_plasticity_gain_mean": float(st_a["epigenetic_plasticity_gain"].mean()),
            "epigenetic_plasticity_gain_std": float(st_a["epigenetic_plasticity_gain"].std()),
            "epigenetic_rec_gain_mean": float(st_a["epigenetic_rec_gain"].mean()),
        },
        "twin_b_stats": {
            "edge_density_mean": float(st_b["edge_density"].mean()),
            "edge_density_std": float(st_b["edge_density"].std()),
            "pruning_ratio_mean": float(st_b["pruning_ratio"].mean()),
            "recurrent_hh_ratio_mean": float(st_b["recurrent_hh_ratio"].mean()),
            "recurrent_hh_ratio_std": float(st_b["recurrent_hh_ratio"].std()),
            "hmem_rec_ratio_mean": float(st_b["hmem_rec_ratio"].mean()),
            "reflex_ratio_mean": float(st_b["reflex_ratio"].mean()),
            "inhibitory_edge_ratio_mean": float(st_b["inhibitory_edge_ratio"].mean()),
            "inhibitory_edge_ratio_std": float(st_b["inhibitory_edge_ratio"].std()),
            "epigenetic_plasticity_gain_mean": float(st_b["epigenetic_plasticity_gain"].mean()),
            "epigenetic_plasticity_gain_std": float(st_b["epigenetic_plasticity_gain"].std()),
            "epigenetic_rec_gain_mean": float(st_b["epigenetic_rec_gain"].mean()),
        },
        "cross_swap": {
            "twin_a_on_habitat_a": float(a_on_a.mean()),
            "twin_a_rst1_on_habitat_a": float(a_rst1_on_a.mean()),
            "twin_b_on_habitat_a": float(b_on_a.mean()),
            "twin_b_rst1_on_habitat_a": float(b_rst1_on_a.mean()),
            "twin_a_on_habitat_b": float(a_on_b.mean()),
            "twin_b_on_habitat_b": float(b_on_b.mean()),
        },
    }

    plot_twins(
        out / "twin_differentiation.png",
        infant_mask=np.array(canon_a.infant_mask[0]),
        mask_a=np.array(canon_a.mask[0]),
        mask_b=np.array(canon_b.mask[0]),
        dale_sign=np.array(canon_a.dna.dale_sign[0]),
        metrics=metrics,
    )

    print("[twins] Same-DNA Twin Differentiation Results:")
    print(
        f"  Pure-experience (0 noise) Jaccard divergence: {canon_jacc:.3f} | "
        f"16-pair cohort: {jacc.mean():.3f} ± {jacc.std():.3f}"
    )
    print(
        f"  Twin A (Habitat A, volatile): density={st_a['edge_density'].mean():.3f}, "
        f"HH_rec={st_a['recurrent_hh_ratio'].mean():.3f}, Hmem_rec={st_a['hmem_rec_ratio'].mean():.3f}, "
        f"reflex={st_a['reflex_ratio'].mean():.3f}, epi_plast={st_a['epigenetic_plasticity_gain'].mean():.3f}"
    )
    print(
        f"  Twin B (Habitat B, delayed) : density={st_b['edge_density'].mean():.3f}, "
        f"HH_rec={st_b['recurrent_hh_ratio'].mean():.3f}, Hmem_rec={st_b['hmem_rec_ratio'].mean():.3f}, "
        f"reflex={st_b['reflex_ratio'].mean():.3f}, epi_plast={st_b['epigenetic_plasticity_gain'].mean():.3f}"
    )
    print(
        f"  Cross-Swap | Hab A: TwinA={a_on_a.mean()*100:.1f}% vs TwinB={b_on_a.mean()*100:.1f}% "
        f"| Hab B: TwinA={a_on_b.mean()*100:.1f}% vs TwinB={b_on_b.mean()*100:.1f}%"
    )
    return metrics


def save_metrics_json(results_dir: str | Path, benchmark: dict | None = None, twins: dict | None = None) -> Path:
    out = Path(results_dir)
    path = out / "metrics.json"
    existing: dict = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    if benchmark is not None:
        existing["benchmark"] = benchmark
    if twins is not None:
        existing["twins"] = twins
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path
