"""Tests for Zygote v0.9 (`Zygote-Evolve`): AST anti-cheat security, zero weight transport,
replay-buffer blocking, and real optimizer baseline sanity."""

from __future__ import annotations

import numpy as np
import pytest

from zygote.v9_sandbox import (
    SandboxError,
    compile_candidate,
    eval_etth1_reference_baselines,
    eval_on_etth1_stream,
    eval_on_fmnist_stream,
    make_adam_fn,
    make_cbp_fn,
    make_fast_rmsprop_fn,
    make_frozen_rf_nlms_fn,
    make_lion_fn,
    validate_candidate_ast,
)


def test_ast_blocks_imports_io_replay_and_weight_transport() -> None:
    bad_cases = [
        ("backprop_free", "import os\ndef update_rule(state, x, pre, h, pred, err, B_fb, aux): pass\n"),
        ("backprop_free", "def update_rule(state, x, pre, h, pred, err, B_fb, aux):\n    dh = err @ state['W2'].T\n"),
        ("backprop_free", "def update_rule(state, x, pre, h, pred, err, B_fb, aux):\n    dh = err @ state['W2']\n"),
        ("backprop_free", "def update_rule(state, x, pre, h, pred, err, B_fb, aux):\n    aux['buf'].append(x)\n"),
        ("backprop_free", "def update_rule(state, x, pre, h, pred, err, B_fb, aux):\n    while True:\n        pass\n"),
        ("gradient_allowed", "def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):\n    open('x', 'w')\n"),
        ("gradient_allowed", "def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):\n    eval('1+1')\n"),
        ("gradient_allowed", "def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):\n    x = params.__class__\n"),
    ]
    for island, src in bad_cases:
        with pytest.raises(SandboxError):
            validate_candidate_ast(src, island)


def test_valid_sandbox_compilation_and_baselines() -> None:
    good_a = """def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    denom = float(np.dot(h, h)) + 0.5
    state["W2"] += (0.2 / denom) * np.outer(h, err)
    dh = np.dot(err, B_fb) * (pre > 0.0)
    state["W1"] += (0.03 / (float(np.dot(x, x)) + 1.0)) * np.outer(x, dh)
"""
    fn_a, nodes_a = compile_candidate(good_a, "backprop_free")
    assert 10 < nodes_a < 200

    # Tiny synthetic smoke tensors (real public datasets verified in runner)
    rng = np.random.default_rng(0)
    tasks = [(rng.normal(size=(30, 12)).astype(np.float32), rng.integers(0, 10, size=30)) for _ in range(2)]
    x_ts = rng.normal(size=(40, 14)).astype(np.float32)
    y_ts = (x_ts[:, :3] * 0.5).astype(np.float32)

    r_a = eval_on_fmnist_stream(fn_a, "backprop_free", tasks, d_hid=16, seed=0)
    assert 0.0 <= r_a["mean_acc"] <= 1.0

    for fn, isl in (
        (make_adam_fn(lr=5e-3), "gradient_allowed"),
        (make_fast_rmsprop_fn(lr=5e-3, beta2=0.9), "gradient_allowed"),
        (make_lion_fn(lr=2e-3), "gradient_allowed"),
        (make_cbp_fn(lr=5e-3, replacement_rate=0.01), "gradient_allowed"),
        (make_frozen_rf_nlms_fn(lr=0.2), "backprop_free"),
    ):
        re = eval_on_etth1_stream(fn, isl, x_ts, y_ts, d_hid=16, seed=0, feedback_delay=6)
        assert np.isfinite(re["mean_mse"]) and re["mean_mse"] >= 0.0
        assert re["feedback_delay"] == 6
        assert re["updates_applied"] == len(x_ts) - 6


def test_etth1_causal_delay_blocks_future_label_leak() -> None:
    """Verify `eval_on_etth1_stream` with `feedback_delay=6` never reveals y[t] before t+6."""
    n = 20
    x_seq = np.arange(n * 14, dtype=np.float32).reshape(n, 14)
    y_seq = (np.arange(n, dtype=np.float32)[:, None] * 100.0 + np.array([1.0, 2.0, 3.0], dtype=np.float32))

    seen_targets: list[float] = []

    def _spy(state, x, pre, h, pred, err, B_fb, aux) -> None:
        # Recover yd = pred + err; verify it strictly matches x_seq[step-1] delayed by 6 steps
        yd0 = float((pred + err)[0])
        seen_targets.append(yd0)
        # x passed to updater must match x_seq[k], not current x_seq[k + 6]
        k = len(seen_targets) - 1
        assert np.allclose(x, x_seq[k])
        assert abs(yd0 - float(y_seq[k, 0])) < 1e-3

    res = eval_on_etth1_stream(_spy, "backprop_free", x_seq, y_seq, d_hid=8, seed=0, feedback_delay=6)
    assert res["updates_applied"] == n - 6
    assert len(seen_targets) == n - 6
    assert seen_targets[0] == pytest.approx(float(y_seq[0, 0]), abs=1e-3)
    assert seen_targets[-1] == pytest.approx(float(y_seq[n - 7, 0]), abs=1e-3)

    refs = eval_etth1_reference_baselines(x_seq, y_seq, feedback_delay=6)
    assert np.isfinite(refs["causal_6h_persistence"]["mean_mse"])
    assert np.isfinite(refs["online_linear_rls"]["mean_mse"])


def test_island_b_hidden_gradient_includes_fast2() -> None:
    """Verify Island B `grads['W1']` backpropagates through `W2 + aux['fast2']`, not `W2` alone."""
    x_seq = np.ones((8, 14), dtype=np.float32) * 0.5
    y_seq = np.ones((8, 3), dtype=np.float32)
    seen_g1_norms: list[float] = []

    def _probe(params, grads, opt_state, step, x, h, pre, err, aux) -> None:
        # Zero W2 and set fast2 non-zero on step 1 -> step 2 must still have non-zero W1 gradient!
        seen_g1_norms.append(float(np.linalg.norm(grads["W1"])))
        params["W2"].fill(0.0)
        aux["fast2"].fill(0.5)

    eval_on_etth1_stream(_probe, "gradient_allowed", x_seq, y_seq, d_hid=8, seed=0, feedback_delay=0)
    assert len(seen_g1_norms) == 8
    assert seen_g1_norms[1] > 1e-4, "Island B hidden gradient dropped aux['fast2']!"


