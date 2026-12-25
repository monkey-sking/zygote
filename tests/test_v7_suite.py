"""Unit tests for Zygote v0.7 bounded graph law, real Lagrangian 2-link arm & real byte stream."""

from __future__ import annotations

import numpy as np

from zygote.v5_crucible import _MatchedSparseGraphModel
from zygote.v6_evolved_plasticity import _build_graph_episode
from zygote.v7_graph_law import (
    D_V7_GRAPH,
    V7_GRAPH_TEST_10_1024,
    V7_GRAPH_TEST_10_2048,
    V7_GRAPH_TEST_6_1024,
    V7_GRAPH_TRAIN_SEEDS,
    V7_GRAPH_VAL_SEEDS,
    decode_v7_graph_law,
    eval_v7_graph_episode,
    origin_v7_graph_theta,
)
from zygote.v7_real_stream import _OnlineLinearByteDelta, _ZygoteV7ByteModel, _encode_ctx_hash
from zygote.v7_robot_arm import (
    V7_ARM_TEST_SEEDS,
    V7_ARM_TRAIN_SEEDS,
    V7_ARM_VAL_SEEDS,
    UnifiedBlockSparseArmAgent,
    build_arm_regimes,
    decode_v7_arm_law,
    sample_arm_step,
)


def test_v7_seed_splits_strictly_disjoint() -> None:
    g_sets = [set(V7_GRAPH_TRAIN_SEEDS), set(V7_GRAPH_VAL_SEEDS), set(V7_GRAPH_TEST_6_1024), set(V7_GRAPH_TEST_10_1024), set(V7_GRAPH_TEST_10_2048)]
    for i in range(len(g_sets)):
        for j in range(i + 1, len(g_sets)):
            assert g_sets[i].isdisjoint(g_sets[j])
    a_sets = [set(V7_ARM_TRAIN_SEEDS), set(V7_ARM_VAL_SEEDS), set(V7_ARM_TEST_SEEDS)]
    for i in range(len(a_sets)):
        for j in range(i + 1, len(a_sets)):
            assert a_sets[i].isdisjoint(a_sets[j])


def test_v7_graph_origin_matches_plain_delta_and_zero_leak() -> None:
    assert origin_v7_graph_theta().shape == (D_V7_GRAPH,)
    assert D_V7_GRAPH * 4 < 128
    ep = _build_graph_episode(2, 10, 512, 0.25, seed=77)
    r7 = eval_v7_graph_episode(decode_v7_graph_law(origin_v7_graph_theta()), ep, passes=2)
    assert r7["_W_pruned_max"] == 0.0

    m = _MatchedSparseGraphModel("plain_sparse_delta", ep["receptors"], ep["block_mask_np"], gain_rec=1.15, k_active=ep["k_active"])
    for h1, h2, _ in ep["domains"]:
        m.observe_edges(h1 + h2, passes=2)
    rets = [float(np.mean(m.query_2hop(q2) == np.array([q[1] for q in q2]))) for _, _, q2 in ep["domains"]]
    assert abs(r7["mean_retained_2hop"] - float(np.mean(rets))) < 1e-6


def test_v7_robot_arm_lagrangian_physics_and_agent() -> None:
    regs = build_arm_regimes(n_regimes=4, seed=11)
    rng = np.random.default_rng(11)
    ag = UnifiedBlockSparseArmAgent(decode_v7_arm_law(np.zeros(10)), seed=11)
    early, late = [], []
    for t in range(120):
        obs, tgt = sample_arm_step(regs[0], rng)
        assert obs.shape == (8,) and tgt.shape == (2,)
        assert np.isfinite(tgt).all()
        mse = ag.update(obs, tgt)
        if t < 20:
            early.append(mse)
        elif t >= 90:
            late.append(mse)
    assert float(np.mean(late)) < float(np.mean(early))


def test_v7_real_byte_stream_models_learn_online() -> None:
    rng = np.random.default_rng(3)
    proj = rng.normal(0.0, 1.0, size=(4, 256, 128)).astype(np.float32)
    buf = b"def hello_world(): return 42\n" * 16
    z = _ZygoteV7ByteModel(seed=3)
    ld = _OnlineLinearByteDelta()
    z_bpb, l_bpb = [], []
    for t in range(4, len(buf)):
        x = _encode_ctx_hash((buf[t-4], buf[t-3], buf[t-2], buf[t-1]), proj)
        z_bpb.append(z.step(x, buf[t]))
        l_bpb.append(ld.step(x, buf[t]))
    # Both must crush uniform 8.0 BPB on repeating real Python syntax!
    assert float(np.mean(z_bpb[-64:])) < 2.5
    assert float(np.mean(l_bpb[-64:])) < 3.0
