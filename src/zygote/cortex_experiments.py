"""Orchestrates Zygote v0.2 256-byte continual benchmark and microcolumnar twin differentiation."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .cortex_baselines import ByteGRU, ByteTransformer, eval_byte_transformer_step, train_byte_baseline_icl
from .cortex_envs import build_delayed_frame_episode, build_kv_rebind_episode
from .cortex_genome import (
    D_CORTEX_GENOME,
    N_CANDIDATE_TOTAL,
    cortex_genome_bytes,
    decode_cortex_genomes,
    load_cortex_genome,
)
from .cortex_organism import BatchedCortex
from .cortex_viz import plot_cortex_benchmark, plot_cortex_twins


def _jaccard_distance(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    i = ((m1 > 0.5) & (m2 > 0.5)).sum(axis=(1, 2)).astype(np.float32)
    u = ((m1 > 0.5) | (m2 > 0.5)).sum(axis=(1, 2)).astype(np.float32)
    return 1.0 - i / np.maximum(u, 1.0)


def run_cortex_benchmark(
    results_dir: str | Path = "results",
    n_seeds: int = 8,
    n_regimes: int = 4,
) -> dict:
    """Compare evolved Zygote v0.2 (0 backprop) vs iso-parameter frozen ByteTransformer & ByteGRU."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, meta = load_cortex_genome(out / "cortex_seed_genome.npz")

    tf, tf_info = train_byte_baseline_icl(ByteTransformer, "ByteTransformer", steps=650, batch_size=32, lr=4e-3, seed=42, aux_weight=0.0, max_restarts=3)
    gru, gru_info = train_byte_baseline_icl(ByteGRU, "ByteGRU", steps=900, batch_size=32, lr=5e-3, seed=42, aux_weight=0.0, max_restarts=3)
    tf.eval()
    gru.eval()

    # Track accuracy per session [0=In-Session, 1=Post-Wipe #1, 2=Post-Wipe #2, 3=Post-Wipe #3]
    z_by_sess = {s: [] for s in range(4)}
    tf_by_sess = {s: [] for s in range(4)}
    gru_by_sess = {s: [] for s in range(4)}
    z_by_reg = {r: [] for r in range(n_regimes)}
    tf_by_reg = {r: [] for r in range(n_regimes)}
    gru_by_reg = {r: [] for r in range(n_regimes)}
    z_synapses = []
    z_pruned = []
    z_hab_b_acc = []

    for s_idx in range(n_seeds):
        seed = 6000 + s_idx * 31
        ep = build_kv_rebind_episode(
            n_regimes=n_regimes,
            n_post_wipe_sessions=3,
            exposure_passes=2,
            queries_per_session=8,
            seed=seed,
        )
        T = len(ep.bytes_seq)
        dev_end = int(T * 0.55)

        dna = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.04, embryo_seed=seed, per_individual_noise=True)
        pop = BatchedCortex(dna, seed=seed + 13)
        ctx_buf: list[int] = []
        h_gru: mx.array | None = None

        for t in range(T):
            if ep.reset_mask[t]:
                pop.reset_transient()
                ctx_buf.clear()
                h_gru = None
            bc = int(ep.bytes_seq[t])
            bn = int(ep.next_bytes[t])
            is_sc = bool(ep.scored_mask[t])

            zp, _ = pop.forward_byte(bc, return_preds=is_sc)
            ctx_buf.append(bc)
            gp, h_gru = gru.step(bc, h_gru)

            if is_sc:
                assert zp is not None
                tfp = eval_byte_transformer_step(tf, ctx_buf)
                tgt = int(ep.target_bytes[t])
                sess = int(ep.session_id[t])
                reg = int(ep.regime_id[t])
                z_by_sess[sess].append(float(zp[0] == tgt))
                tf_by_sess[sess].append(float(tfp == tgt))
                gru_by_sess[sess].append(float(gp == tgt))
                if ep.post_wipe_mask[t]:
                    z_by_reg[reg].append(float(zp[0] == tgt))
                    tf_by_reg[reg].append(float(tfp == tgt))
                    gru_by_reg[reg].append(float(gp == tgt))

            pop.plasticity_byte(bn)
            if (t + 1) < dev_end and (t + 1) % 50 == 0:
                pop.developmental_remodel()
            if (t + 1) % 40 == 0:
                pop.eval_state()

        pop.eval_state()
        st = pop.topology_stats()
        z_synapses.append(float(st["active_total_synapses"][0]))
        z_pruned.append(float(st["pruning_ratio"][0]))

        # Also evaluate Zygote v0.2 on Habitat B (6-distractor delayed 256-byte frames, 2-pass parity)
        ep_b = build_delayed_frame_episode(n_regimes=2, exposure_passes=2, queries_per_regime=12, delay_range=(5, 7), seed=seed + 500)
        pop_b = BatchedCortex(dna, seed=seed + 511)
        b_hits = []
        for t in range(len(ep_b.bytes_seq)):
            if ep_b.reset_mask[t]:
                pop_b.reset_transient()
            is_sc = bool(ep_b.scored_mask[t])
            zp, _ = pop_b.forward_byte(int(ep_b.bytes_seq[t]), return_preds=is_sc)
            if is_sc:
                assert zp is not None
                b_hits.append(float(zp[0] == int(ep_b.target_bytes[t])))
            pop_b.plasticity_byte(int(ep_b.next_bytes[t]))
            if (t + 1) < int(len(ep_b.bytes_seq) * 0.65) and (t + 1) % 50 == 0:
                pop_b.developmental_remodel()
            if (t + 1) % 40 == 0:
                pop_b.eval_state()
        z_hab_b_acc.append(float(np.mean(b_hits)))

    def avg_list(d: dict[int, list[float]]) -> list[float]:
        return [float(np.mean(d[k])) for k in sorted(d.keys())]

    z_pw = float(np.mean(z_by_sess[1] + z_by_sess[2] + z_by_sess[3]))
    tf_pw = float(np.mean(tf_by_sess[1] + tf_by_sess[2] + tf_by_sess[3]))
    gru_pw = float(np.mean(gru_by_sess[1] + gru_by_sess[2] + gru_by_sess[3]))

    bench = {
        "n_seeds": n_seeds,
        "n_regimes": n_regimes,
        "vocab_size": 256,
        "chance_accuracy": 1.0 / 256.0,
        "zygote_v2": {
            "genome_genes": int(D_CORTEX_GENOME),
            "genome_bytes": int(cortex_genome_bytes(theta)),
            "candidate_synapses": int(N_CANDIDATE_TOTAL),
            "adult_active_synapses_mean": float(np.mean(z_synapses)),
            "pruning_ratio_mean": float(np.mean(z_pruned)),
            "in_session_acc": float(np.mean(z_by_sess[0])),
            "post_wipe_acc": z_pw,
            "by_session_acc": avg_list(z_by_sess),
            "post_wipe_by_regime_acc": avg_list(z_by_reg),
            "hab_b_delayed_acc": float(np.mean(z_hab_b_acc)),
        },
        "byte_transformer": {
            "params": int(tf_info["params"]),
            "final_loss": float(tf_info["final_loss"]),
            "in_session_acc": float(np.mean(tf_by_sess[0])),
            "post_wipe_acc": tf_pw,
            "by_session_acc": avg_list(tf_by_sess),
            "post_wipe_by_regime_acc": avg_list(tf_by_reg),
        },
        "byte_gru": {
            "params": int(gru_info["params"]),
            "final_loss": float(gru_info["final_loss"]),
            "in_session_acc": float(np.mean(gru_by_sess[0])),
            "post_wipe_acc": gru_pw,
            "by_session_acc": avg_list(gru_by_sess),
            "post_wipe_by_regime_acc": avg_list(gru_by_reg),
        },
    }

    plot_cortex_benchmark(out / "cortex_benchmark_256byte.png", bench)
    print("[cortex-benchmark] 256-Byte Exact-Match Results (chance = 0.39%):")
    print(
        f"  Zygote v0.2 (DNA={cortex_genome_bytes(theta)} B -> {np.mean(z_synapses)/1e3:.1f}K adult syn, 0 backprop): "
        f"in-sess={bench['zygote_v2']['in_session_acc']*100:.1f}%, post-wipe={z_pw*100:.1f}%, "
        f"HabB-delayed={bench['zygote_v2']['hab_b_delayed_acc']*100:.1f}%, pruned={bench['zygote_v2']['pruning_ratio_mean']*100:.1f}%"
    )
    print(
        f"  ByteTransformer ({tf_info['params']:,} params, frozen AdamW ICL): "
        f"in-sess={bench['byte_transformer']['in_session_acc']*100:.1f}%, post-wipe={tf_pw*100:.1f}%"
    )
    print(
        f"  ByteGRU ({gru_info['params']:,} params, frozen AdamW ICL): "
        f"in-sess={bench['byte_gru']['in_session_acc']*100:.1f}%, post-wipe={gru_pw*100:.1f}%"
    )
    return bench


def _develop_cortex_twins(
    theta: np.ndarray,
    n_pairs: int,
    embryo_noise_std: float,
    morph_interval: int,
    seed: int,
) -> tuple[BatchedCortex, BatchedCortex]:
    thetas = np.repeat(theta[None, :], n_pairs, axis=0)
    dna_a = decode_cortex_genomes(thetas, embryo_noise_std=embryo_noise_std, embryo_seed=seed, per_individual_noise=True)
    dna_b = decode_cortex_genomes(thetas, embryo_noise_std=embryo_noise_std, embryo_seed=seed, per_individual_noise=True)

    twin_a = BatchedCortex(dna_a, seed=seed + 10)
    twin_b = BatchedCortex(dna_b, seed=seed + 10)

    ep_a = build_kv_rebind_episode(n_regimes=3, n_post_wipe_sessions=3, exposure_passes=2, queries_per_session=8, seed=seed + 20)
    ep_b = build_delayed_frame_episode(n_regimes=3, exposure_passes=2, queries_per_regime=12, delay_range=(5, 7), seed=seed + 30)

    for t in range(len(ep_a.bytes_seq)):
        if ep_a.reset_mask[t]:
            twin_a.reset_transient()
        twin_a.forward_byte(int(ep_a.bytes_seq[t]), return_preds=False)
        twin_a.plasticity_byte(int(ep_a.next_bytes[t]))
        if (t + 1) % morph_interval == 0:
            twin_a.developmental_remodel()
        if (t + 1) % 35 == 0:
            twin_a.eval_state()

    for t in range(len(ep_b.bytes_seq)):
        if ep_b.reset_mask[t]:
            twin_b.reset_transient()
        twin_b.forward_byte(int(ep_b.bytes_seq[t]), return_preds=False)
        twin_b.plasticity_byte(int(ep_b.next_bytes[t]))
        if (t + 1) % morph_interval == 0:
            twin_b.developmental_remodel()
        if (t + 1) % 35 == 0:
            twin_b.eval_state()

    twin_a.eval_state()
    twin_b.eval_state()
    return twin_a, twin_b


def _transplant_adult(src: BatchedCortex, seed: int) -> BatchedCortex:
    p = BatchedCortex(src.dna, seed=seed)
    p.mask_ctx = mx.array(src.mask_ctx)
    p.infant_mask_ctx = mx.array(src.infant_mask_ctx)
    p.mask_out = mx.array(src.mask_out)
    p.infant_mask_out = mx.array(src.infant_mask_out)
    p.w_ctx = mx.array(src.w_ctx)
    # Reset task-specific readout bindings so cross-habitat swap tests structural specialization fairly!
    p.w_out_fast = mx.zeros_like(src.w_out_fast)
    p.w_out_slow = mx.zeros_like(src.w_out_slow)
    p.surprise_ema = mx.array(src.surprise_ema)
    p.wm_usage_ema = mx.array(src.wm_usage_ema)
    p.epigenetic_locked = True
    p.eval_state()
    return p


def _eval_swap_on_a(adult: BatchedCortex, seed: int) -> float:
    p = _transplant_adult(adult, seed=seed)
    ep = build_kv_rebind_episode(n_regimes=2, n_post_wipe_sessions=2, exposure_passes=2, queries_per_session=8, seed=seed + 11)
    hits = np.zeros(p.P, dtype=np.float32)
    cnt = 0.0
    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            p.reset_transient()
        is_pw = bool(ep.post_wipe_mask[t])
        preds, _ = p.forward_byte(int(ep.bytes_seq[t]), return_preds=is_pw)
        if is_pw:
            assert preds is not None
            hits += (preds == int(ep.target_bytes[t])).astype(np.float32)
            cnt += 1.0
        p.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 35 == 0:
            p.eval_state()
    return float((hits / max(cnt, 1.0)).mean())


def _eval_swap_on_b(adult: BatchedCortex, seed: int) -> float:
    p = _transplant_adult(adult, seed=seed)
    ep = build_delayed_frame_episode(n_regimes=2, exposure_passes=2, queries_per_regime=12, delay_range=(5, 7), seed=seed + 22)
    hits = np.zeros(p.P, dtype=np.float32)
    cnt = 0.0
    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            p.reset_transient()
        is_sc = bool(ep.scored_mask[t])
        preds, _ = p.forward_byte(int(ep.bytes_seq[t]), return_preds=is_sc)
        if is_sc:
            assert preds is not None
            hits += (preds == int(ep.target_bytes[t])).astype(np.float32)
            cnt += 1.0
        p.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 35 == 0:
            p.eval_state()
    return float((hits / max(cnt, 1.0)).mean())


def run_cortex_twins(
    results_dir: str | Path = "results",
    n_pairs: int = 16,
    morph_interval: int = 55,
    seed: int = 777,
) -> dict:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, _ = load_cortex_genome(out / "cortex_seed_genome.npz")

    # 1. Pure-experience canonical pair (0 embryonic noise difference)
    canon_a, canon_b = _develop_cortex_twins(theta, n_pairs=1, embryo_noise_std=0.0, morph_interval=morph_interval, seed=seed)
    jacc_ctx_c = float(_jaccard_distance(np.array(canon_a.mask_ctx), np.array(canon_b.mask_ctx))[0])
    jacc_out_c = float(_jaccard_distance(np.array(canon_a.mask_out), np.array(canon_b.mask_out))[0])
    jacc_tot_c = 0.6 * jacc_ctx_c + 0.4 * jacc_out_c

    # 2. Cohort of 16 microcolumnar twin pairs
    twin_a, twin_b = _develop_cortex_twins(theta, n_pairs=n_pairs, embryo_noise_std=0.04, morph_interval=morph_interval, seed=seed + 100)
    st_a = twin_a.topology_stats()
    st_b = twin_b.topology_stats()
    jacc_ctx = _jaccard_distance(np.array(twin_a.mask_ctx), np.array(twin_b.mask_ctx))
    jacc_out = _jaccard_distance(np.array(twin_a.mask_out), np.array(twin_b.mask_out))
    jacc_tot = 0.6 * jacc_ctx + 0.4 * jacc_out

    # 3. Cross-habitat swap on frozen adult physical microcolumns & locked epigenetics
    a_on_a = _eval_swap_on_a(twin_a, seed=seed + 501)
    b_on_a = _eval_swap_on_a(twin_b, seed=seed + 501)
    a_on_b = _eval_swap_on_b(twin_a, seed=seed + 601)
    b_on_b = _eval_swap_on_b(twin_b, seed=seed + 601)

    # 4. Random-pruning control at EXACT same adult synapse counts (proves developmental topology > sparsity)
    rng_ctrl = np.random.default_rng(seed + 909)
    rand_ctrl = _transplant_adult(twin_a, seed=seed + 909)
    inf_mc = np.array(twin_a.infant_mask_ctx)
    inf_mo = np.array(twin_a.infant_mask_out)
    tgt_mc = np.array(twin_a.mask_ctx)
    tgt_mo = np.array(twin_a.mask_out)
    rand_mc = np.zeros_like(inf_mc)
    rand_mo = np.zeros_like(inf_mo)
    for p_i in range(n_pairs):
        idx_c = np.nonzero(inf_mc[p_i].reshape(-1) > 0.5)[0]
        keep_c = int(tgt_mc[p_i].sum())
        pick_c = rng_ctrl.choice(idx_c, size=min(keep_c, len(idx_c)), replace=False)
        flat_c = np.zeros(inf_mc[p_i].size, dtype=np.float32)
        flat_c[pick_c] = 1.0
        rand_mc[p_i] = flat_c.reshape(inf_mc[p_i].shape)

        idx_o = np.nonzero(inf_mo[p_i].reshape(-1) > 0.5)[0]
        keep_o = int(tgt_mo[p_i].sum())
        pick_o = rng_ctrl.choice(idx_o, size=min(keep_o, len(idx_o)), replace=False)
        flat_o = np.zeros(inf_mo[p_i].size, dtype=np.float32)
        flat_o[pick_o] = 1.0
        rand_mo[p_i] = flat_o.reshape(inf_mo[p_i].shape)

    rand_ctrl.mask_ctx = mx.array(rand_mc)
    rand_ctrl.mask_out = mx.array(rand_mo)
    rand_ctrl.w_ctx = mx.array(twin_a.dna.w_ctx_init) * rand_ctrl.mask_ctx
    rand_ctrl.surprise_ema = mx.full((n_pairs,), 0.5, dtype=mx.float32)
    rand_ctrl.wm_usage_ema = mx.full((n_pairs,), 0.5, dtype=mx.float32)
    rand_ctrl.eval_state()
    r_on_a = _eval_swap_on_a(rand_ctrl, seed=seed + 501)
    r_on_b = _eval_swap_on_b(rand_ctrl, seed=seed + 601)

    metrics = {
        "n_pairs": n_pairs,
        "pure_experience_jaccard_ctx": jacc_ctx_c,
        "pure_experience_jaccard_out": jacc_out_c,
        "pure_experience_jaccard_combined": jacc_tot_c,
        "cohort_jaccard_combined_mean": float(jacc_tot.mean()),
        "cohort_jaccard_combined_std": float(jacc_tot.std()),
        "twin_a_stats": {k: float(v.mean()) for k, v in st_a.items()},
        "twin_b_stats": {k: float(v.mean()) for k, v in st_b.items()},
        "cross_swap_256byte": {
            "twin_a_on_habitat_a": a_on_a,
            "twin_b_on_habitat_a": b_on_a,
            "random_on_habitat_a": r_on_a,
            "twin_a_on_habitat_b": a_on_b,
            "twin_b_on_habitat_b": b_on_b,
            "random_on_habitat_b": r_on_b,
        },
    }

    plot_cortex_twins(
        out / "cortex_twin_microcolumns.png",
        mask_ctx_inf=np.array(canon_a.infant_mask_ctx[0]),
        mask_ctx_a=np.array(canon_a.mask_ctx[0]),
        mask_ctx_b=np.array(canon_b.mask_ctx[0]),
        metrics=metrics,
    )

    print("[cortex-twins] Identical-DNA Microcolumnar Differentiation:")
    print(
        f"  Pure-exp Jaccard: ctx={jacc_ctx_c:.3f}, out={jacc_out_c:.3f}, combined={jacc_tot_c:.3f} "
        f"| cohort={jacc_tot.mean():.3f} ± {jacc_tot.std():.3f}"
    )
    print(
        f"  Twin A (volatile): adult_syn={st_a['active_total_synapses'].mean()/1e3:.1f}K, "
        f"Slag→Hf={st_a['slag_hf_density'].mean():.3f}, Hm→Hm={st_a['hm_rec_density'].mean():.3f}, "
        f"Hf→Out={st_a['hf_out_density'].mean():.3f}, Hm→Out={st_a['hm_out_density'].mean():.3f}, "
        f"wm_ema={st_a['wm_usage_ema'].mean():.3f}"
    )
    print(
        f"  Twin B (delayed) : adult_syn={st_b['active_total_synapses'].mean()/1e3:.1f}K, "
        f"Slag→Hf={st_b['slag_hf_density'].mean():.3f}, Hm→Hm={st_b['hm_rec_density'].mean():.3f}, "
        f"Hf→Out={st_b['hf_out_density'].mean():.3f}, Hm→Out={st_b['hm_out_density'].mean():.3f}, "
        f"wm_ema={st_b['wm_usage_ema'].mean():.3f}"
    )
    print(
        f"  Cross-Swap (256-way) | Hab A: TwinA={a_on_a*100:.1f}% vs TwinB={b_on_a*100:.1f}% (rand={r_on_a*100:.1f}%) "
        f"| Hab B: TwinA={a_on_b*100:.1f}% vs TwinB={b_on_b*100:.1f}% (rand={r_on_b*100:.1f}%)"
    )
    return metrics


def save_cortex_metrics(results_dir: str | Path, benchmark: dict | None = None, twins: dict | None = None) -> Path:
    out = Path(results_dir)
    path = out / "cortex_metrics.json"
    existing: dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if benchmark is not None:
        existing["benchmark"] = benchmark
    if twins is not None:
        existing["twins"] = twins
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path
