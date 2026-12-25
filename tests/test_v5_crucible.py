"""Unit tests for Zygote v0.5.1 Fair Crucible Audit."""

from __future__ import annotations

import numpy as np

from zygote.v5_crucible import (
    LivingBlockSparseAgent,
    _build_strongly_nonlinear_regimes,
    _sample_nonlinear_step,
    run_crucible_1_matched_2hop,
)


def test_living_agent_executes_metabolic_turnover() -> None:
    rng = np.random.default_rng(7)
    regs = _build_strongly_nonlinear_regimes(n_regimes=1, seed=7)
    ag = LivingBlockSparseAgent(4, 2, n_hidden=64, living=True, turnover_every=20, n_replace=4, seed=7)
    for _ in range(90):
        x, y = _sample_nonlinear_step(regs[0], rng)
        ag.update(x, y)
    assert ag.total_replacements > 0


def test_frozen_agent_never_mutates_hidden_weights() -> None:
    rng = np.random.default_rng(9)
    regs = _build_strongly_nonlinear_regimes(n_regimes=1, seed=9)
    ag = LivingBlockSparseAgent(4, 2, n_hidden=64, living=False, seed=9)
    w0 = ag.W_in.copy()
    b0 = ag.b_in.copy()
    for _ in range(50):
        x, y = _sample_nonlinear_step(regs[0], rng)
        ag.update(x, y)
    assert np.array_equal(w0, ag.W_in)
    assert np.array_equal(b0, ag.b_in)
    assert ag.total_replacements == 0


def test_crucible_1_smoke() -> None:
    res = run_crucible_1_matched_2hop(n_domains=2, chains_per_domain=10, n_seeds=1, n_neurons=512, active_block_frac=0.25)
    assert "zygote_v5_full" in res["models"]
    assert "plain_sparse_delta" in res["models"]
    assert res["models"]["zygote_v5_full"]["mean6_retained_2hop"] >= 0.50
