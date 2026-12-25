"""Unit & invariant test suite for Zygote v0.2 microcolumnar cortex (256-byte streams)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from zygote.cortex_envs import (
    BYTE_COLON,
    BYTE_EQ,
    BYTE_LBRACK,
    BYTE_Q,
    BYTE_RBRACK,
    BYTE_SEMI,
    DISTRACTORS,
    VOCAB_BYTES,
    build_delayed_frame_episode,
    build_kv_rebind_episode,
)
from zygote.cortex_genome import (
    D_CORTEX_GENOME,
    MASK_CTX_HM_REC,
    N_CANDIDATE_TOTAL,
    N_CORTEX,
    N_H,
    VALID_CTX_MASK,
    cortex_genome_bytes,
    decode_cortex_genomes,
    default_cortex_genome,
    load_cortex_genome,
    save_cortex_genome,
)
from zygote.cortex_organism import BatchedCortex, ROW_NORM_CAP, W_OUT_MAX


def test_cortex_genome_compact_and_receptor_orthogonality(tmp_path):
    theta = default_cortex_genome()
    assert cortex_genome_bytes(theta) < 2048
    assert N_CANDIDATE_TOTAL == 163_840
    p = tmp_path / "cg.npz"
    save_cortex_genome(p, theta, metadata={"v": "0.2"})
    loaded, meta = load_cortex_genome(p)
    assert np.allclose(theta, loaded)
    assert meta["v"] == "0.2"

    dna = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=0, per_individual_noise=False)
    rec = np.array(dna.rec64[0])  # [256, 64]
    keys = [ord("A") + i for i in range(12)]
    sub = rec[keys]
    cos = sub @ sub.T
    np.fill_diagonal(cos, 0.0)
    assert float(cos.mean()) < 0.12, f"Expected sparse orthogonal Dentate-Gyrus receptors, got mean cos {cos.mean()}"


def test_cortex_zero_leakage_across_masked_synapses():
    theta = default_cortex_genome()
    dna = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=1, per_individual_noise=False)
    pop = BatchedCortex(dna, seed=1)
    pop.mask_ctx = mx.zeros((1, N_CORTEX, N_H), dtype=mx.float32)
    pop.mask_out = mx.zeros((1, N_H, VOCAB_BYTES), dtype=mx.float32)
    pop.w_ctx = mx.ones((1, N_CORTEX, N_H), dtype=mx.float32)
    pop.w_out_fast = mx.ones((1, N_H, VOCAB_BYTES), dtype=mx.float32)
    pop.eval_state()

    _, l1 = pop.forward_byte(ord("A"))
    pop.reset_transient()
    _, l2 = pop.forward_byte(ord("Z"))
    assert np.allclose(np.array(l1), 0.0, atol=1e-6)
    assert np.allclose(np.array(l2), 0.0, atol=1e-6)

    pop.plasticity_byte(ord("5"))
    pop.eval_state()
    assert np.all(np.array(pop.w_out_fast) == 0.0)
    assert np.all(np.array(pop.w_out_slow) == 0.0)


def test_cortex_long_run_bounds_over_2000_bytes():
    theta = default_cortex_genome()
    dna = decode_cortex_genomes(np.repeat(theta[None, :], 2, axis=0), embryo_noise_std=0.03, embryo_seed=3)
    pop = BatchedCortex(dna, seed=3)
    # Build > 2000-byte stream
    ep = build_kv_rebind_episode(n_regimes=10, n_post_wipe_sessions=3, exposure_passes=2, queries_per_session=8, seed=9)
    assert len(ep.bytes_seq) > 2000

    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            pop.reset_transient()
        _, logits = pop.forward_byte(int(ep.bytes_seq[t]))
        pop.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 40 == 0:
            pop.eval_state()
            assert np.isfinite(np.array(logits)).all()

    pop.eval_state()
    wf = np.array(pop.w_out_fast)
    ws = np.array(pop.w_out_slow)
    assert np.isfinite(wf).all() and np.isfinite(ws).all()
    assert float(np.abs(wf).max()) <= W_OUT_MAX + 1e-4
    assert float(np.linalg.norm(wf + ws, axis=-1).max()) <= ROW_NORM_CAP + 1e-3


def test_cortex_exact_twin_determinism():
    theta = default_cortex_genome()
    dna1 = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=42, per_individual_noise=True)
    dna2 = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=42, per_individual_noise=True)
    p1 = BatchedCortex(dna1, seed=7)
    p2 = BatchedCortex(dna2, seed=7)
    ep = build_kv_rebind_episode(n_regimes=1, n_post_wipe_sessions=1, exposure_passes=1, queries_per_session=6, seed=7)
    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            p1.reset_transient()
            p2.reset_transient()
        pr1, l1 = p1.forward_byte(int(ep.bytes_seq[t]))
        pr2, l2 = p2.forward_byte(int(ep.bytes_seq[t]))
        assert np.array_equal(pr1, pr2)
        assert np.allclose(np.array(l1), np.array(l2), atol=1e-6)
        p1.plasticity_byte(int(ep.next_bytes[t]))
        p2.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 40 == 0:
            p1.developmental_remodel()
            p2.developmental_remodel()
            p1.eval_state()
            p2.eval_state()
    assert np.array_equal(np.array(p1.mask_ctx), np.array(p2.mask_ctx))
    assert np.array_equal(np.array(p1.mask_out), np.array(p2.mask_out))


def test_cortex_pruning_sprouting_and_viability():
    theta = default_cortex_genome()
    dna = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.02, embryo_seed=11)
    pop = BatchedCortex(dna, seed=11)
    init_total = float(pop.topology_stats()["active_total_synapses"][0])
    ep = build_kv_rebind_episode(n_regimes=2, n_post_wipe_sessions=2, seed=11)
    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            pop.reset_transient()
        pop.forward_byte(int(ep.bytes_seq[t]))
        pop.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 45 == 0:
            pop.developmental_remodel()
            pop.eval_state()

    st = pop.topology_stats()
    adult_total = float(st["active_total_synapses"][0])
    assert adult_total < init_total * 0.72
    assert adult_total >= 40_000.0
    mc = np.array(pop.mask_ctx[0])
    mo = np.array(pop.mask_out[0])
    assert np.all(mc[VALID_CTX_MASK == 0.0] == 0.0)
    assert np.all(np.array(pop.w_ctx[0])[mc == 0.0] == 0.0)
    assert np.all(np.array(pop.w_out_fast[0])[mo == 0.0] == 0.0)


def test_cortex_hmem_distractor_persistence_depends_on_recurrence():
    """H_mem preserves tag identity across 6 real ASCII distractors ONLY when H_mem->H_mem is intact."""
    theta = default_cortex_genome()
    # Force PBWM gate open on '[' during this isolated unit check (testing recurrence physics only)
    dna = decode_cortex_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=5, per_individual_noise=False)

    def run_tag(tag_byte: int, prune_rec: bool) -> np.ndarray:
        pop = BatchedCortex(dna, seed=5)
        # Override w_wm/b_wm minimally to open strictly when b_{t-1} == '[' in this mechanics test
        pop.dna.b_wm = mx.array([20.0], dtype=mx.float32)
        if prune_rec:
            pop.mask_ctx = pop.mask_ctx * mx.array((1.0 - MASK_CTX_HM_REC)[None, :, :])
            pop.w_ctx = pop.w_ctx * pop.mask_ctx
            pop.eval_state()
        seq = [BYTE_LBRACK, tag_byte] + DISTRACTORS + [BYTE_Q, BYTE_RBRACK, BYTE_COLON]
        pop.reset_transient()
        for i, b in enumerate(seq):
            # Open gate strictly on step 1 (tag_byte), close on distractors (steps 2..end)
            pop.dna.b_wm = mx.array([20.0 if i == 1 else -20.0], dtype=mx.float32)
            pop.forward_byte(b)
            pop.plasticity_byte(BYTE_SEMI)
        return np.array(pop.h_hm[0])

    intact_sep = float(np.linalg.norm(run_tag(ord("A"), False) - run_tag(ord("G"), False)))
    pruned_sep = float(np.linalg.norm(run_tag(ord("A"), True) - run_tag(ord("G"), True)))
    assert intact_sep > 0.50, f"Expected intact H_mem separation > 0.50 across 6 distractors, got {intact_sep}"
    assert pruned_sep < intact_sep * 0.05, f"Expected pruned H_mem separation collapse, got {pruned_sep} vs {intact_sep}"
