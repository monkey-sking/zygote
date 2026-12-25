"""Unit tests for Zygote v0.5 strong baselines (`StandardAdamMLP`, `ContinualBackpropMLP`, `OnlineRLS`)."""

from __future__ import annotations

import numpy as np

from zygote.v5_baselines import ContinualBackpropMLP, OnlineRLS, StandardAdamMLP


def test_standard_adam_mlp_learns_nonlinear_mapping() -> None:
    rng = np.random.default_rng(7)
    mlp = StandardAdamMLP(4, 32, 2, lr=0.02, seed=7)
    W_true = rng.normal(0.0, 1.0, size=(4, 2)).astype(np.float32)
    early, late = [], []
    for t in range(180):
        x = rng.normal(0.0, 1.0, size=4).astype(np.float32)
        y = np.tanh(x @ W_true)
        mse = mlp.update(x, y)
        if t < 20:
            early.append(mse)
        elif t >= 150:
            late.append(mse)
    assert float(np.mean(late)) < float(np.mean(early)) * 0.25
    assert mlp.param_count() == (4 * 32 + 32 + 32 * 2 + 2)
    assert mlp.memory_footprint_bytes() == 3 * mlp.param_count() * 4


def test_continual_backprop_replaces_mature_units() -> None:
    rng = np.random.default_rng(11)
    cbp = ContinualBackpropMLP(4, 32, 2, lr=0.02, replacement_rate=0.05, maturity_threshold=10, seed=11)
    W_true = rng.normal(0.0, 1.0, size=(4, 2)).astype(np.float32)
    for t in range(120):
        if t == 60:
            W_true = -W_true
        x = rng.normal(0.0, 1.0, size=4).astype(np.float32)
        cbp.update(x, np.tanh(x @ W_true))
    assert cbp.total_replacements > 0
    st = cbp.utility_stats()
    assert st["dead_frac"] < 0.85


def test_online_rls_tracks_abrupt_polarity_flip() -> None:
    rng = np.random.default_rng(21)
    rls = OnlineRLS(4, 2, forgetting_factor=0.92, delta=10.0)
    W_true = rng.normal(0.0, 1.0, size=(4, 2)).astype(np.float32)
    for t in range(250):
        if t == 100:
            W_true = -W_true
        x = rng.normal(0.0, 1.0, size=4).astype(np.float32)
        rls.update(x, x @ W_true)
    # Check accurate tracking after flip
    errs = []
    for _ in range(30):
        x = rng.normal(0.0, 1.0, size=4).astype(np.float32)
        errs.append(float(np.mean((rls.predict(x) - x @ W_true) ** 2)))
    assert float(np.mean(errs)) < 0.05
    assert np.isfinite(rls.P).all()


def test_baseline_interface_parity() -> None:
    for m in (
        StandardAdamMLP(4, 16, 2, seed=1),
        ContinualBackpropMLP(4, 16, 2, seed=1),
        OnlineRLS(4, 2),
    ):
        x = np.ones(4, dtype=np.float32)
        y = np.zeros(2, dtype=np.float32)
        assert m.predict(x).shape == (2,)
        assert isinstance(m.update(x, y), float)
        assert m.param_count() > 0
        assert m.memory_footprint_bytes() > 0
        m.reset_state()
