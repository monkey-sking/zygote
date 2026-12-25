"""Tests for Zygote v0.9 (`Zygote-Evolve`): AST anti-cheat security, zero weight transport,
replay-buffer blocking, and real optimizer baseline sanity."""

from __future__ import annotations

import numpy as np
import pytest

from zygote.v9_sandbox import (
    SandboxError,
    compile_candidate,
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
        re = eval_on_etth1_stream(fn, isl, x_ts, y_ts, d_hid=16, seed=0)
        assert np.isfinite(re["mean_mse"]) and re["mean_mse"] >= 0.0
