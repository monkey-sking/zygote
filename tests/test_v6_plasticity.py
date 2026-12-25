"""Unit tests for Zygote v0.6 zero-loophole plasticity law evolution."""

from __future__ import annotations

import numpy as np

from zygote.v5_crucible import LivingBlockSparseAgent, _MatchedSparseGraphModel, _build_strongly_nonlinear_regimes, _sample_nonlinear_step
from zygote.v6_evolved_plasticity import (
    CTRL_TEST_SEEDS,
    CTRL_TRAIN_SEEDS,
    CTRL_VAL_SEEDS,
    EvolvedCtrlAgent,
    GRAPH_TEST_SEEDS,
    GRAPH_TRAIN_SEEDS,
    GRAPH_VAL_SEEDS,
    OOD_10DOM_SEEDS,
    OOD_2048_SEEDS,
    _build_graph_episode,
    decode_ctrl_law,
    decode_graph_law,
    eval_graph_law_on_episode,
    format_ctrl_law_equation,
    format_graph_law_equation,
    origin_ctrl_theta,
    origin_graph_theta,
)


def test_seed_splits_strictly_disjoint() -> None:
    g_sets = [set(GRAPH_TRAIN_SEEDS), set(GRAPH_VAL_SEEDS), set(GRAPH_TEST_SEEDS), set(OOD_10DOM_SEEDS), set(OOD_2048_SEEDS)]
    for i in range(len(g_sets)):
        for j in range(i + 1, len(g_sets)):
            assert g_sets[i].isdisjoint(g_sets[j])
    c_sets = [set(CTRL_TRAIN_SEEDS), set(CTRL_VAL_SEEDS), set(CTRL_TEST_SEEDS)]
    for i in range(len(c_sets)):
        for j in range(i + 1, len(c_sets)):
            assert c_sets[i].isdisjoint(c_sets[j])


def test_graph_origin_matches_plain_sparse_delta_exactly() -> None:
    ep = _build_graph_episode(n_domains=2, chains_per_domain=10, n_neurons=512, active_block_frac=0.25, seed=77)
    law = decode_graph_law(origin_graph_theta())
    r_v6 = eval_graph_law_on_episode(law, ep, passes=2)
    assert r_v6["_W_pruned_max"] == 0.0

    # Compare directly against v5_crucible's plain_sparse_delta
    m = _MatchedSparseGraphModel("plain_sparse_delta", ep["receptors"], ep["block_mask_np"], gain_rec=1.15, k_active=ep["k_active"])
    for h1, h2, _ in ep["domains"]:
        m.observe_edges(h1 + h2, passes=2)
    rets = [float(np.mean(m.query_2hop(q2) == np.array([q[1] for q in q2]))) for _, _, q2 in ep["domains"]]
    assert abs(r_v6["mean6_retained_2hop"] - float(np.mean(rets))) < 1e-6
    assert abs(r_v6["d1_retained_2hop"] - rets[0]) < 1e-6


def test_ctrl_origin_matches_frozen_rf_nlms_exactly() -> None:
    law = decode_ctrl_law(origin_ctrl_theta())
    regs = _build_strongly_nonlinear_regimes(n_regimes=2, seed=55)
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    a_v6 = EvolvedCtrlAgent(law, seed=55)
    a_rf = LivingBlockSparseAgent(4, 2, n_hidden=128, living=False, lr_readout=0.45, seed=55)
    for r in regs:
        for _ in range(30):
            m1 = a_v6.update(*_sample_nonlinear_step(r, rng1))
            m2 = a_rf.update(*_sample_nonlinear_step(r, rng2))
            assert abs(m1 - m2) < 1e-6


def test_readable_equation_formatting() -> None:
    g_eq = format_graph_law_equation(decode_graph_law(origin_graph_theta()))
    c_eq = format_ctrl_law_equation(decode_ctrl_law(origin_ctrl_theta()))
    assert "ΔW_ij" in g_eq and "shield_ij" in g_eq
    assert "η_eff" in c_eq and "ΔW_in = 0" in c_eq
