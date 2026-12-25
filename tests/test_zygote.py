"""Unit & invariant test suite for Zygote v0.1."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from zygote.envs import DelayedRhythmEnv, ForagingPoisonEnv, N_ACTIONS, SENSORY_DIM
from zygote.genome import (
    D_GENOME,
    MASK_HMEM_REC,
    N_SENSORY,
    N_TOTAL,
    SLICE_HM,
    VALID_EDGE_MASK,
    decode_genomes,
    default_genome,
    genome_byte_size,
    load_genome,
    save_genome,
)
from zygote.organism import INCOMING_BUDGET_MAX, W_MAX, BatchedPopulation


def test_genome_compact_and_roundtrip(tmp_path):
    theta = default_genome()
    assert D_GENOME < 280
    assert genome_byte_size(theta) < 2048
    p = tmp_path / "g.npz"
    save_genome(p, theta, metadata={"tag": "test"})
    loaded, meta = load_genome(p)
    assert np.allclose(theta, loaded)
    assert meta["tag"] == "test"


def test_zero_signal_leakage_across_masked_synapses():
    theta = default_genome()
    dna = decode_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=0, per_individual_noise=False)
    pop = BatchedPopulation(dna, seed=0)

    # Force a strict disconnected mask on all hidden/motor edges and verify zero output drive change
    pop.mask = mx.zeros((1, N_TOTAL, N_TOTAL), dtype=mx.float32)
    pop.w_slow = mx.full((1, N_TOTAL, N_TOTAL), 2.0, dtype=mx.float32)
    pop.w_fast = mx.full((1, N_TOTAL, N_TOTAL), 2.0, dtype=mx.float32)
    pop.eval_state()

    w_eff = np.array(pop.effective_weights())
    assert np.all(w_eff == 0.0)

    # Sensory stimulus must NOT leak into hidden or motor membrane potential beyond intrinsic bias
    s_zero = np.zeros((1, SENSORY_DIM), dtype=np.float32)
    s_huge = np.ones((1, SENSORY_DIM), dtype=np.float32) * 2.0
    _, logits_0, _ = pop.forward_step(s_zero, deterministic_eval=True)
    pop.reset_transient()
    _, logits_1, _ = pop.forward_step(s_huge, deterministic_eval=True)
    assert np.allclose(np.array(logits_0), np.array(logits_1), atol=1e-6)

    # Plasticity step must leave w_fast, w_slow, elig, and trophic strictly 0 where mask == 0
    pop.plasticity_step(
        chosen_actions=np.array([1], dtype=np.int32),
        rewards=np.array([1.0], dtype=np.float32),
        scored_mask=np.array([True]),
        is_delay_mask=np.array([False]),
    )
    pop.eval_state()
    assert np.all(np.array(pop.w_fast) == 0.0)
    assert np.all(np.array(pop.w_slow) == 0.0)
    assert np.all(np.array(pop.elig) == 0.0)


def test_long_run_homeostasis_bounds_2600_steps():
    theta = default_genome()
    dna = decode_genomes(np.repeat(theta[None, :], 4, axis=0), embryo_noise_std=0.03, embryo_seed=7)
    pop = BatchedPopulation(dna, seed=7)
    env = ForagingPoisonEnv(batch_size=4, reversal_interval=50, session_len=12, seed=7)
    sensory, info = env.reset(seed=7)

    for t in range(2600):
        if info["reset_transient"]:
            pop.reset_transient()
        act, logits, _ = pop.forward_step(sensory, sample_actions=True)
        ns, rew, _, ninfo = env.step(act)
        pop.plasticity_step(act, rew, info["scored"], info["is_delay"])
        if (t + 1) % 25 == 0:
            pop.eval_state()
            assert np.isfinite(np.array(logits)).all()
        sensory, info = ns, ninfo

    pop.eval_state()
    w_s = np.array(pop.w_slow)
    w_f = np.array(pop.w_fast)
    h = np.array(pop.h)
    assert np.isfinite(w_s).all() and np.isfinite(w_f).all() and np.isfinite(h).all()
    assert w_s.min() >= 0.0 and w_f.min() >= 0.0
    assert w_s.max() <= W_MAX + 1e-4 and w_f.max() <= W_MAX + 1e-4
    # Incoming L1 budget conservation holds for every postsynaptic neuron
    in_sum = (w_s + w_f).sum(axis=1)
    assert in_sum.max() <= INCOMING_BUDGET_MAX + 1e-3


def test_exact_twin_determinism():
    theta = default_genome()
    dna1 = decode_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=99, per_individual_noise=True)
    dna2 = decode_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=99, per_individual_noise=True)
    p1 = BatchedPopulation(dna1, seed=55)
    p2 = BatchedPopulation(dna2, seed=55)
    env1 = ForagingPoisonEnv(1, reversal_interval=30, session_len=10, seed=123)
    env2 = ForagingPoisonEnv(1, reversal_interval=30, session_len=10, seed=123)

    s1, i1 = env1.reset(seed=123)
    s2, i2 = env2.reset(seed=123)
    for t in range(120):
        if i1["reset_transient"]:
            p1.reset_transient()
            p2.reset_transient()
        a1, l1, _ = p1.forward_step(s1, sample_actions=False, deterministic_eval=True)
        a2, l2, _ = p2.forward_step(s2, sample_actions=False, deterministic_eval=True)
        assert np.array_equal(a1, a2)
        assert np.allclose(np.array(l1), np.array(l2), atol=1e-6)
        ns1, r1, _, ni1 = env1.step(a1)
        ns2, r2, _, ni2 = env2.step(a2)
        p1.plasticity_step(a1, r1, i1["scored"], i1["is_delay"])
        p2.plasticity_step(a2, r2, i2["scored"], i2["is_delay"])
        s1, i1 = ns1, ni1
        s2, i2 = ns2, ni2
        if (t + 1) % 25 == 0:
            p1.developmental_remodel()
            p2.developmental_remodel()
            p1.eval_state()
            p2.eval_state()

    assert np.array_equal(np.array(p1.mask), np.array(p2.mask))
    assert np.allclose(np.array(p1.w_fast), np.array(p2.w_fast), atol=1e-6)


def test_pruning_sprouting_and_viability_floor():
    theta = default_genome()
    dna = decode_genomes(theta[None, :], embryo_noise_std=0.02, embryo_seed=3)
    pop = BatchedPopulation(dna, seed=3)
    init_edges = float(np.array(pop.mask).sum())
    env = DelayedRhythmEnv(1, delay_steps=2, seed=3)
    s, info = env.reset(seed=3)

    for t in range(300):
        if info["reset_transient"]:
            pop.reset_transient()
        act, _, _ = pop.forward_step(s, sample_actions=True)
        ns, rew, _, ninfo = env.step(act)
        pop.plasticity_step(act, rew, info["scored"], info["is_delay"])
        if (t + 1) % 25 == 0:
            pop.developmental_remodel()
            pop.eval_state()
        s, info = ns, ninfo

    mask_np = np.array(pop.mask[0])
    adult_edges = float(mask_np.sum())
    n_valid = float((VALID_EDGE_MASK > 0.5).sum())
    min_allowed = float(np.array(pop.dna.min_density[0])) * n_valid
    assert adult_edges < init_edges * 0.72  # meaningful net pruning occurred
    assert adult_edges >= min_allowed - 1.0  # viability floor respected
    # No incoming connections leaked into sensory block
    assert np.all(mask_np[:, :N_SENSORY] == 0.0)
    # Motor neurons retain at least 3 incoming edges each
    assert np.all(mask_np[:, -N_ACTIONS:].sum(axis=0) >= 3.0)
    # Zero weights where pruned
    assert np.all(np.array(pop.w_slow[0])[mask_np == 0.0] == 0.0)
    assert np.all(np.array(pop.w_fast[0])[mask_np == 0.0] == 0.0)


def test_hmem_working_memory_synapse_dependence():
    """Cue identity at t=0 persists to query t=3 ONLY when H_mem->H_mem synapses are intact."""
    theta = default_genome()
    dna = decode_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=5, per_individual_noise=False)

    def run_cue(cue_idx: int, prune_hmem_rec: bool) -> np.ndarray:
        pop = BatchedPopulation(dna, seed=5)
        if prune_hmem_rec:
            pop.mask = pop.mask * mx.array((1.0 - MASK_HMEM_REC)[None, :, :])
            pop.w_slow = pop.w_slow * pop.mask
            pop.eval_state()
        cue_vec = np.zeros((1, SENSORY_DIM), dtype=np.float32)
        cue_vec[0, cue_idx] = 1.0
        cue_vec[0, 5] = 1.0
        delay_vec = np.zeros((1, SENSORY_DIM), dtype=np.float32)
        delay_vec[0, 5] = 1.0
        query_vec = np.zeros((1, SENSORY_DIM), dtype=np.float32)
        query_vec[0, 4] = 1.0
        query_vec[0, 5] = 1.0

        pop.reset_transient()
        pop.forward_step(cue_vec, deterministic_eval=True)    # t=0: cue
        pop.forward_step(delay_vec, deterministic_eval=True)  # t=1: delay 1
        pop.forward_step(delay_vec, deterministic_eval=True)  # t=2: delay 2
        pop.forward_step(query_vec, deterministic_eval=True)  # t=3: query
        return np.array(pop.h[0, SLICE_HM])

    intact_diff = float(np.linalg.norm(run_cue(0, False) - run_cue(2, False)))
    pruned_diff = float(np.linalg.norm(run_cue(0, True) - run_cue(2, True)))
    assert intact_diff > 0.20, f"Expected intact H_mem cue separation > 0.20, got {intact_diff}"
    assert pruned_diff < intact_diff * 0.15, f"Expected pruned H_mem separation collapse, got {pruned_diff} vs {intact_diff}"
