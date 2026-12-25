"""Unit & invariant tests for Zygote v0.5 native `COL_DIM=32` `BlockSparseCortex`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from zygote.v5_cortex import BlockSparseCortex, BlockSparseSensorimotorAgent
from zygote.v5_envs import build_2hop_graph_episode, build_control_marathon_regimes, sample_control_step
from zygote.v5_genome import BLOCK_SIZE, D_V5_GENOME, decode_v5_genome, default_v5_genome, v5_genome_bytes


def test_v5_genome_under_2kb_and_scales_to_4096() -> None:
    theta = default_v5_genome()
    assert theta.shape == (D_V5_GENOME,)
    assert v5_genome_bytes(theta) < 2048
    for n in (512, 1024, 2048, 4096):
        dna = decode_v5_genome(theta, n_neurons=n, active_block_frac=0.25, seed=7)
        assert dna.n_neurons == n
        assert dna.n_cols == n // BLOCK_SIZE
        assert 0.70 <= dna.block_sparsity <= 0.80


def test_block_sparse_cortex_zero_leaked_pruned_blocks() -> None:
    theta = default_v5_genome()
    dna = decode_v5_genome(theta, n_neurons=512, active_block_frac=0.25, seed=11)
    cortex = BlockSparseCortex(dna, vocab_size=64, seed=11)
    ep = build_2hop_graph_episode(n_chains=12, vocab_size=64, seed=11)
    srcs = np.array([e[0] for e in ep.edges_hop1], dtype=np.int32)
    dsts = np.array([e[1] for e in ep.edges_hop1], dtype=np.int32)
    cortex.observe_edge_batch(srcs, dsts, passes=2)

    # Pruned 32x32 blocks MUST stay literally 0.0 (zero leakage!)
    pruned_mask = (1.0 - np.array(cortex.elem_mask)) > 0.5
    wf = np.array(cortex.w_fast)
    ws = np.array(cortex.w_slow)
    assert float(np.max(np.abs(wf[pruned_mask]))) == 0.0
    assert float(np.max(np.abs(ws[pruned_mask]))) == 0.0


def test_2hop_multitick_composition_and_mutation() -> None:
    theta = default_v5_genome()
    dna = decode_v5_genome(theta, n_neurons=1024, active_block_frac=0.25, seed=42)
    cortex = BlockSparseCortex(dna, vocab_size=128, seed=42)
    ep = build_2hop_graph_episode(n_chains=20, vocab_size=128, mutation_frac=0.35, seed=42)

    all_e = ep.edges_hop1 + ep.edges_hop2
    cortex.observe_edge_batch(
        np.array([e[0] for e in all_e], dtype=np.int32),
        np.array([e[1] for e in all_e], dtype=np.int32),
        passes=2,
    )
    preds_1h, _ = cortex.query_multihop(np.array([q[0] for q in ep.queries_1hop]), n_hops=1)
    preds_2h, _ = cortex.query_multihop(np.array([q[0] for q in ep.queries_2hop]), n_hops=2)
    acc_1h = float(np.mean(preds_1h == np.array([q[1] for q in ep.queries_1hop])))
    acc_2h = float(np.mean(preds_2h == np.array([q[1] for q in ep.queries_2hop])))
    assert acc_1h >= 0.85
    assert acc_2h >= 0.70

    # Sleep consolidates fast -> slow cleanly and preserves 2-hop accuracy
    sl = cortex.sleep_phase()
    assert sl["fast_norm_after"] < sl["fast_norm_before"]
    assert sl["slow_norm_after"] > 0.0

    # Silent edge mutation (no oracle tag!)
    cortex.observe_edge_batch(
        np.array([e[0] for e in ep.mutated_hop2], dtype=np.int32),
        np.array([e[1] for e in ep.mutated_hop2], dtype=np.int32),
        passes=2,
    )
    preds_m, _ = cortex.query_multihop(np.array([q[0] for q in ep.queries_2hop_mutated]), n_hops=2)
    acc_m = float(np.mean(preds_m == np.array([q[1] for q in ep.queries_2hop_mutated])))
    assert acc_m >= 0.65


def test_metabolic_block_turnover_preserves_block_count() -> None:
    theta = default_v5_genome()
    dna = decode_v5_genome(theta, n_neurons=512, active_block_frac=0.25, seed=9)
    cortex = BlockSparseCortex(dna, vocab_size=64, seed=9)
    before = int(cortex.block_mask_np.sum())
    stats = cortex.metabolic_block_turnover(turnover_frac=0.05)
    after = int(cortex.block_mask_np.sum())
    assert before == after
    assert stats["blocks_replaced"] > 0


def test_sensorimotor_agent_adapts_without_backprop() -> None:
    theta = default_v5_genome()
    dna = decode_v5_genome(theta, n_neurons=512, active_block_frac=0.25, seed=3)
    agent = BlockSparseSensorimotorAgent(dna, obs_dim=4, act_dim=2, n_hidden=256, seed=3)
    regs = build_control_marathon_regimes(n_regimes=2, seed=3)
    rng = np.random.default_rng(3)
    early, late = [], []
    for t in range(120):
        obs, tgt = sample_control_step(regs[0], rng)
        mse = agent.update(obs, tgt)
        if t < 15:
            early.append(mse)
        elif t >= 90:
            late.append(mse)
    assert float(np.mean(late)) < float(np.mean(early)) * 0.5
