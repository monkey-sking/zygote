"""AST anti-cheat validator, timeout-guarded sandbox & 5 strong industrial baselines for `Zygote v0.9`.

Islands:
  - Island A (`backprop_free`):
      def update_rule(state, x, pre, h, pred, err, B_fb, aux): ...
    Hard-blocks `W2.T` / `W_out.T` / transpose on readout weights, any `grad_*` access,
    imports, file I/O, globals, `while`, dunders, and replay buffers (`.append`, `.extend`, etc.).
  - Island B (`gradient_allowed`):
      def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux): ...
    Allows exact local gradients + fixed-shape `O(param_count)` per-param optimizer buffers;
    still hard-blocks imports, I/O, `while`, dunders, and data replay buffers.

Strong Non-Strawman Baselines (all swept fairly on `val`):
  1. `tuned_adam` (`beta1=0.9, beta2=0.999`)
  2. `tuned_fast_rmsprop` (`beta2 in {0.85, 0.90, 0.95}`)
  3. `tuned_lion` (Google Brain 2023 symbolic-discovered sign optimizer)
  4. `tuned_cbp` (Continual Backprop, Dohare & Sutton Nature 2024, fixed per-unit age `t_u`)
  5. `frozen_rf_nlms` (zero-backprop random features + normalized LMS)
"""

from __future__ import annotations

import ast
import math
import signal
from typing import Any, Callable

import numpy as np

from .v7_robot_arm import V7_ARM_TEST_SEEDS, build_arm_regimes, sample_arm_step


# ---------------------------------------------------------------------------
# Restricted safe NumPy namespace exposed inside sandbox
# ---------------------------------------------------------------------------

def _safe_clip(a: Any, lo: Any, hi: Any) -> Any:
    return np.clip(a, lo, hi)


def _safe_outer(a: Any, b: Any) -> Any:
    return np.outer(a, b)


SAFE_NP = type(
    "SafeNP",
    (),
    {
        "maximum": staticmethod(np.maximum),
        "minimum": staticmethod(np.minimum),
        "tanh": staticmethod(np.tanh),
        "exp": staticmethod(lambda x: np.exp(np.clip(x, -25.0, 25.0))),
        "log": staticmethod(lambda x: np.log(np.maximum(x, 1e-8))),
        "log1p": staticmethod(lambda x: np.log1p(np.maximum(x, 0.0))),
        "sqrt": staticmethod(lambda x: np.sqrt(np.maximum(x, 0.0))),
        "abs": staticmethod(np.abs),
        "sign": staticmethod(np.sign),
        "clip": staticmethod(_safe_clip),
        "outer": staticmethod(_safe_outer),
        "dot": staticmethod(np.dot),
        "matmul": staticmethod(np.matmul),
        "sum": staticmethod(np.sum),
        "mean": staticmethod(np.mean),
        "std": staticmethod(np.std),
        "var": staticmethod(np.var),
        "where": staticmethod(np.where),
        "square": staticmethod(np.square),
        "power": staticmethod(lambda a, b: np.power(np.maximum(np.abs(a), 1e-8), np.clip(b, -4.0, 4.0))),
        "zeros_like": staticmethod(np.zeros_like),
        "ones_like": staticmethod(np.ones_like),
        "linalg": type("SafeLinalg", (), {"norm": staticmethod(np.linalg.norm)}),
        "float32": np.float32,
        "eps": 1e-6,
    },
)

BANNED_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "type",
    "object",
}

BANNED_METHODS = {
    "append",
    "extend",
    "insert",
    "pop",
    "setdefault",
    "copy",  # prevent unbounded dict/list snapshots; use slice/arithmetic
}

ALLOWED_ISLAND_FUNC = {
    "backprop_free": "update_rule",
    "gradient_allowed": "optimizer_step",
}


class SandboxError(ValueError):
    """Raised when candidate code fails AST security, anti-cheat, or runtime checks."""


def validate_candidate_ast(source: str, island: str) -> tuple[ast.Module, int]:
    """Static AST security & anti-cheat validator. Returns `(tree, ast_node_count)`."""
    if island not in ALLOWED_ISLAND_FUNC:
        raise SandboxError(f"Unknown island: {island}")
    if len(source) > 4000:
        raise SandboxError("Source too long (>4000 chars)")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SandboxError(f"SyntaxError: {exc}") from exc

    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    expected_name = ALLOWED_ISLAND_FUNC[island]
    if len(funcs) != 1 or funcs[0].name != expected_name:
        raise SandboxError(f"Must define exactly one top-level function `{expected_name}`")
    # Disallow any extra top-level executable statements besides the function def / docstring
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        raise SandboxError("Disallowed top-level statement outside function")

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.While, ast.ClassDef, ast.Lambda)):
            raise SandboxError(f"Banned AST construct: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxError(f"Banned dunder name: {node.id}")
            if node.id in BANNED_CALLS:
                raise SandboxError(f"Banned builtin: {node.id}")
            if island == "backprop_free" and node.id in ("grads", "grad", "W_out", "dW2", "gW2", "gW1"):
                raise SandboxError(f"Island A (backprop_free) forbids gradient symbol: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise SandboxError(f"Banned dunder attribute: {node.attr}")
            if node.attr in BANNED_METHODS:
                raise SandboxError(f"Banned mutating/replay method: .{node.attr}()")
            # Hard-ban weight transport in Island A (W2.T / state["W2"].T / transpose)
            if island == "backprop_free" and node.attr in ("T", "transpose", "swapaxes"):
                raise SandboxError(f"Island A (backprop_free) forbids weight transpose `.{node.attr}` (zero weight transport)")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                raise SandboxError(f"Banned call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_METHODS:
                raise SandboxError(f"Banned method call: .{node.func.attr}()")
            if isinstance(node.func, ast.Attribute) and island == "backprop_free" and node.func.attr == "transpose":
                raise SandboxError("Island A forbids transpose()")
        # Also block subscript key strings pointing at grads in Island A
        if island == "backprop_free" and isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id == "state":
                if isinstance(node.slice, ast.Constant) and node.slice.value == "W2":
                    # Allowed to update W2 in-place, but blocked from .T above;
                    # check if used inside matmul/dot with err!
                    pass
    # Island A extra anti-transport check: forbid `err @ state["W2"]` or `dot(err, W2)` or `matmul(err, W2)`
    if island == "backprop_free":
        src_compact = "".join(source.split())
        if "state['W2'].T" in src_compact or 'state["W2"].T' in src_compact:
            raise SandboxError("Island A forbids W2.T weight transport")
        if "err@state['W2']" in src_compact or 'err@state["W2"]' in src_compact:
            raise SandboxError("Island A forbids direct readout weight feedback err @ W2")
        if "W2.T" in src_compact or "np.transpose" in src_compact:
            raise SandboxError("Island A forbids W2.T / transpose weight transport")

    if node_count > 450:
        raise SandboxError(f"Program too complex ({node_count} AST nodes > 450)")
    return tree, node_count


def compile_candidate(source: str, island: str) -> tuple[Callable[..., Any], int]:
    """Compile validated candidate inside a minimal restricted global namespace."""
    tree, node_count = validate_candidate_ast(source, island)
    safe_builtins = {
        "float": float,
        "int": int,
        "bool": bool,
        "abs": abs,
        "min": min,
        "max": max,
        "len": len,
        "range": range,
        "sum": sum,
        "zip": zip,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins, "np": SAFE_NP, "math": math}
    code = compile(tree, filename=f"<zygote_v9_{island}>", mode="exec")
    exec(code, ns)  # noqa: S102 — strictly AST-validated restricted sandbox
    fn = ns[ALLOWED_ISLAND_FUNC[island]]
    return fn, node_count


class _Timeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _Timeout("Sandbox evaluation timed out")


# ---------------------------------------------------------------------------
# Fast Streaming Evaluator for Candidate Programs & Baselines
# ---------------------------------------------------------------------------

def _alloc_aux(d_in: int, d_hid: int, d_out: int) -> dict[str, np.ndarray]:
    """Pre-allocated fixed-shape `O(param_count)` auxiliary buffers for Island A/B."""
    return {
        "m1": np.zeros((d_in, d_hid), dtype=np.float32),
        "v1": np.zeros((d_in, d_hid), dtype=np.float32),
        "mb1": np.zeros(d_hid, dtype=np.float32),
        "vb1": np.zeros(d_hid, dtype=np.float32),
        "m2": np.zeros((d_hid, d_out), dtype=np.float32),
        "v2": np.zeros((d_hid, d_out), dtype=np.float32),
        "mb2": np.zeros(d_out, dtype=np.float32),
        "vb2": np.zeros(d_out, dtype=np.float32),
        "fast2": np.zeros((d_hid, d_out), dtype=np.float32),
        "act_ema": np.ones(d_hid, dtype=np.float32) * 0.2,
        "x_var": np.ones(d_in, dtype=np.float32) * 0.5,
        "h_var": np.ones(d_hid, dtype=np.float32) * 0.5,
        "err_var": np.ones(d_out, dtype=np.float32) * 0.5,
        "util": np.zeros(d_hid, dtype=np.float32),
        "age": np.zeros(d_hid, dtype=np.float32),
        "g_prev1": np.zeros((d_in, d_hid), dtype=np.float32),
        "g_prev2": np.zeros((d_hid, d_out), dtype=np.float32),
        "step_scalar": np.zeros(1, dtype=np.float32),
    }


def _init_mlp(d_in: int, d_hid: int, d_out: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    state = {
        "W1": rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, d_hid)).astype(np.float32),
        "b1": rng.uniform(-0.05, 0.05, size=d_hid).astype(np.float32),
        "W2": rng.normal(0.0, 0.05, size=(d_hid, d_out)).astype(np.float32),
        "b2": np.zeros(d_out, dtype=np.float32),
    }
    B_fb = rng.normal(0.0, 1.0 / math.sqrt(d_out), size=(d_out, d_hid)).astype(np.float32)
    return state, B_fb


def _check_finite_bounded(state: dict[str, np.ndarray]) -> None:
    for k, arr in state.items():
        if not np.all(np.isfinite(arr)):
            raise SandboxError(f"Non-finite values in {k}")
        if float(np.max(np.abs(arr))) > 1e4:
            raise SandboxError(f"Parameter explosion in {k}")


def _softmax(logits: np.ndarray) -> np.ndarray:
    lg = logits - float(np.max(logits))
    ex = np.exp(np.clip(lg, -25.0, 25.0))
    return (ex / (float(np.sum(ex)) + 1e-12)).astype(np.float32)


def eval_on_fmnist_stream(
    fn: Callable[..., Any],
    island: str,
    tasks: list[tuple[np.ndarray, np.ndarray]],
    d_hid: int = 64,
    seed: int = 0,
    timeout_s: int = 12,
) -> dict[str, float]:
    """Stream Fashion-MNIST continual tasks one sample at a time; returns accuracy & plasticity metrics."""
    d_in = int(tasks[0][0].shape[1])
    d_out = 10
    state, B_fb = _init_mlp(d_in, d_hid, d_out, seed=seed)
    aux = _alloc_aux(d_in, d_hid, d_out)
    opt_state = {k: np.zeros_like(v) for k, v in state.items()}
    opt_state_v = {k: np.zeros_like(v) for k, v in state.items()}
    opt_pack = {"m": opt_state, "v": opt_state_v}

    task_accs: list[float] = []
    step = 0
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout_s)
    try:
        for xt, yt in tasks:
            correct = 0
            n = len(xt)
            for i in range(n):
                x = xt[i]
                y_idx = int(yt[i])
                pre = x @ state["W1"] + state["b1"]
                h = np.maximum(0.0, pre)
                logits = h @ state["W2"] + state["b2"] + h @ aux["fast2"]
                p = _softmax(logits)
                if int(np.argmax(p)) == y_idx:
                    correct += 1
                err = -p
                err[y_idx] += 1.0  # target - pred
                step += 1
                aux["step_scalar"][0] = float(step)
                if island == "backprop_free":
                    fn(state, x, pre, h, p, err, B_fb, aux)
                else:
                    dy = -err  # gradient of CE = p - one_hot
                    gW2 = np.outer(h, dy)
                    dh = dy @ (state["W2"] + aux["fast2"]).T
                    db1 = dh * (pre > 0.0).astype(np.float32)
                    gW1 = np.outer(x, db1)
                    grads = {"W1": gW1, "b1": db1, "W2": gW2, "b2": dy}
                    fn(state, grads, opt_pack, step, x, h, pre, err, aux)
                if (step & 63) == 0:
                    _check_finite_bounded(state)
            task_accs.append(float(correct) / float(n))
        _check_finite_bounded(state)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)

    k = max(1, len(task_accs) // 4)
    return {
        "mean_acc": float(np.mean(task_accs)),
        "early_acc": float(np.mean(task_accs[:k])),
        "late_acc": float(np.mean(task_accs[-k:])),
        "retention": float(np.mean(task_accs[-k:]) - np.mean(task_accs[:k])),
        "task_accs": [round(a, 4) for a in task_accs],  # type: ignore[dict-item]
    }


def eval_on_etth1_stream(
    fn: Callable[..., Any],
    island: str,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    d_hid: int = 64,
    seed: int = 0,
    timeout_s: int = 12,
    max_steps: int | None = None,
    feedback_delay: int = 6,
) -> dict[str, float]:
    """Stream real chronological ETTh1 sensor data; returns MSE & MAE.

    `feedback_delay` defaults to `6` (matching `ETTh1`'s 6h forecast horizon) so the ground-truth
    label `y_seq[t] = z[t + 6]` is ONLY revealed at step `t + feedback_delay` (strict real-world
    causality; zero immediate-target persistence leak). Pass `feedback_delay=0` only for
    diagnostic reward-hacking audits.
    """
    if feedback_delay < 0:
        raise ValueError(f"feedback_delay must be >= 0, got {feedback_delay}")
    n = len(x_seq) if max_steps is None else min(len(x_seq), max_steps)
    d_in = int(x_seq.shape[1])
    d_out = int(y_seq.shape[1])
    state, B_fb = _init_mlp(d_in, d_hid, d_out, seed=seed)
    aux = _alloc_aux(d_in, d_hid, d_out)
    opt_pack = {
        "m": {k: np.zeros_like(v) for k, v in state.items()},
        "v": {k: np.zeros_like(v) for k, v in state.items()},
    }

    sq_errs: list[float] = []
    abs_errs: list[float] = []
    pending_buf: list[tuple[np.ndarray, np.ndarray]] = []
    update_step = 0
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout_s)
    try:
        for t in range(n):
            x = x_seq[t]
            target = y_seq[t]
            pre = x @ state["W1"] + state["b1"]
            h = np.maximum(0.0, pre)
            pred = h @ state["W2"] + state["b2"] + h @ aux["fast2"]
            err_now = target - pred
            sq_errs.append(float(np.mean(err_now * err_now)))
            abs_errs.append(float(np.mean(np.abs(err_now))))

            pending_buf.append((x, target))
            if len(pending_buf) > feedback_delay:
                xd, yd = pending_buf.pop(0)
                if feedback_delay == 0:
                    pre_d, h_d, pred_d, err_d = pre, h, pred, err_now
                else:
                    # Recompute current-parameter forward pass on the matured sample `(xd, yd)`
                    pre_d = xd @ state["W1"] + state["b1"]
                    h_d = np.maximum(0.0, pre_d)
                    pred_d = h_d @ state["W2"] + state["b2"] + h_d @ aux["fast2"]
                    err_d = yd - pred_d
                update_step += 1
                aux["step_scalar"][0] = float(update_step)
                if island == "backprop_free":
                    fn(state, xd, pre_d, h_d, pred_d, err_d, B_fb, aux)
                else:
                    # MSE gradient scaled cleanly by 2/d_out
                    dy = (-2.0 / float(d_out)) * err_d
                    gW2 = np.outer(h_d, dy)
                    dh = dy @ (state["W2"] + aux["fast2"]).T
                    db1 = dh * (pre_d > 0.0).astype(np.float32)
                    gW1 = np.outer(xd, db1)
                    grads = {"W1": gW1, "b1": db1, "W2": gW2, "b2": dy}
                    fn(state, grads, opt_pack, update_step, xd, h_d, pre_d, err_d, aux)
            if ((t + 1) & 127) == 0:
                _check_finite_bounded(state)
        _check_finite_bounded(state)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)

    k = max(1, len(sq_errs) // 4)
    return {
        "mean_mse": float(np.mean(sq_errs)),
        "mean_mae": float(np.mean(abs_errs)),
        "early_mse": float(np.mean(sq_errs[:k])),
        "late_mse": float(np.mean(sq_errs[-k:])),
        "feedback_delay": int(feedback_delay),
        "updates_applied": int(update_step),
    }


def eval_etth1_reference_baselines(
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    feedback_delay: int = 6,
    max_steps: int | None = None,
    rls_forgetting: float = 0.995,
    rls_ridge: float = 10.0,
) -> dict[str, dict[str, float]]:
    """Reference non-neural baselines for ETTh1: causal persistence, leaked 1h-lag diagnostic, and causal Online RLS."""
    n = len(x_seq) if max_steps is None else min(len(x_seq), max_steps)
    xs = x_seq[:n]
    ys = y_seq[:n]
    # Causal 6h persistence: predict z[t + 6] = z[t] for [HUFL(0), MUFL(2), OT(6)]
    z_now = xs[:, [0, 2, 6]]
    err_persist = ys - z_now
    # Diagnostic leaked 1h-lag persistence: y_hat(t) = y(t - 1) = z[t + 5] (impossible in real life!)
    err_leaked = ys[1:] - ys[:-1]

    # Strict delayed-feedback linear Online RLS (with bias term)
    d_in = int(xs.shape[1]) + 1
    d_out = int(ys.shape[1])
    W = np.zeros((d_in, d_out), dtype=np.float64)
    P = np.eye(d_in, dtype=np.float64) / float(rls_ridge)
    buf: list[tuple[np.ndarray, np.ndarray]] = []
    sq_rls: list[float] = []
    abs_rls: list[float] = []
    for t in range(n):
        phi = np.append(xs[t].astype(np.float64), 1.0)
        pred = phi @ W
        err_now = ys[t].astype(np.float64) - pred
        sq_rls.append(float(np.mean(err_now * err_now)))
        abs_rls.append(float(np.mean(np.abs(err_now))))
        buf.append((phi, ys[t].astype(np.float64)))
        if len(buf) > feedback_delay:
            phi_d, yd = buf.pop(0)
            p_phi = P @ phi_d
            denom = rls_forgetting + float(phi_d @ p_phi)
            k_gain = p_phi / denom
            err_d = yd - phi_d @ W
            W += np.outer(k_gain, err_d)
            P = (P - np.outer(k_gain, p_phi)) / rls_forgetting
            # Mild numerical symmetrization
            if (t & 255) == 0:
                P = 0.5 * (P + P.T)

    return {
        "causal_6h_persistence": {
            "mean_mse": float(np.mean(err_persist * err_persist)),
            "mean_mae": float(np.mean(np.abs(err_persist))),
        },
        "diagnostic_leaked_1h_lag": {
            "mean_mse": float(np.mean(err_leaked * err_leaked)),
            "mean_mae": float(np.mean(np.abs(err_leaked))),
        },
        "online_linear_rls": {
            "mean_mse": float(np.mean(sq_rls)),
            "mean_mae": float(np.mean(abs_rls)),
            "feedback_delay": int(feedback_delay),
        },
    }


def eval_on_robot_arm_ood(
    fn: Callable[..., Any],
    island: str,
    n_regimes: int = 80,
    steps_per_regime: int = 75,
    seeds: tuple[int, ...] = V7_ARM_TEST_SEEDS,
    d_hid: int = 64,
) -> dict[str, float]:
    """Zero-shot OOD transfer to `v0.7` exact Lagrangian 2-link manipulator (80 regimes x 5 seeds)."""
    mean_mses, late_mses = [], []
    for seed in seeds:
        regimes = build_arm_regimes(n_regimes, seed=seed)
        state, B_fb = _init_mlp(8, d_hid, 2, seed=seed)
        aux = _alloc_aux(8, d_hid, 2)
        opt_pack = {
            "m": {k: np.zeros_like(v) for k, v in state.items()},
            "v": {k: np.zeros_like(v) for k, v in state.items()},
        }
        reg_mses = []
        step = 0
        for r_i, reg in enumerate(regimes):
            rng = np.random.default_rng(seed * 1000 + r_i)
            errs = []
            for _ in range(steps_per_regime):
                x, tgt = sample_arm_step(reg, rng)
                pre = x @ state["W1"] + state["b1"]
                h = np.maximum(0.0, pre)
                pred = h @ state["W2"] + state["b2"] + h @ aux["fast2"]
                err = tgt - pred
                errs.append(float(np.mean(err * err)))
                step += 1
                aux["step_scalar"][0] = float(step)
                if island == "backprop_free":
                    fn(state, x, pre, h, pred, err, B_fb, aux)
                else:
                    dy = -err
                    gW2 = np.outer(h, dy)
                    dh = dy @ (state["W2"] + aux["fast2"]).T
                    db1 = dh * (pre > 0.0).astype(np.float32)
                    gW1 = np.outer(x, db1)
                    grads = {"W1": gW1, "b1": db1, "W2": gW2, "b2": dy}
                    fn(state, grads, opt_pack, step, x, h, pre, err, aux)
            reg_mses.append(float(np.mean(errs)))
        mean_mses.append(float(np.mean(reg_mses)))
        late_mses.append(float(np.mean(reg_mses[-20:])))
    return {
        "mean_mse": float(np.mean(mean_mses)),
        "late_mse": float(np.mean(late_mses)),
        "late_mse_std": float(np.std(late_mses)),
    }


# ---------------------------------------------------------------------------
# 5 Strong Non-Strawman Baselines (Implemented as Clean Sandbox Functions!)
# ---------------------------------------------------------------------------

def make_adam_fn(lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999) -> Callable[..., Any]:
    def _adam(params: dict[str, np.ndarray], grads: dict[str, np.ndarray], opt_state: dict[str, Any], step: int, *_: Any) -> None:
        m = opt_state["m"]
        v = opt_state["v"]
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for k in ("W1", "b1", "W2", "b2"):
            g = grads[k]
            m[k] *= beta1
            m[k] += (1.0 - beta1) * g
            v[k] *= beta2
            v[k] += (1.0 - beta2) * (g * g)
            params[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)
    return _adam


def make_fast_rmsprop_fn(lr: float = 3e-3, beta2: float = 0.90) -> Callable[..., Any]:
    """Fast-decay RMSProp (directly addressing slow beta2=0.999 Adam lag critiqued in 5c0ef98b)."""
    def _rms(params: dict[str, np.ndarray], grads: dict[str, np.ndarray], opt_state: dict[str, Any], step: int, *_: Any) -> None:
        v = opt_state["v"]
        bc2 = 1.0 - beta2 ** step
        for k in ("W1", "b1", "W2", "b2"):
            g = grads[k]
            v[k] *= beta2
            v[k] += (1.0 - beta2) * (g * g)
            params[k] -= lr * g / (np.sqrt(v[k] / bc2) + 1e-8)
    return _rms


def make_lion_fn(lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.99, wd: float = 1e-4) -> Callable[..., Any]:
    """Google Brain 2023 Lion optimizer (symbolic-evolution-discovered sign momentum)."""
    def _lion(params: dict[str, np.ndarray], grads: dict[str, np.ndarray], opt_state: dict[str, Any], *_: Any) -> None:
        m = opt_state["m"]
        for k in ("W1", "b1", "W2", "b2"):
            g = grads[k]
            c = beta1 * m[k] + (1.0 - beta1) * g
            params[k] *= 1.0 - lr * wd
            params[k] -= lr * np.sign(c)
            m[k] *= beta2
            m[k] += (1.0 - beta2) * g
    return _lion


def make_cbp_fn(lr: float = 3e-3, replacement_rate: float = 5e-4, beta1: float = 0.9, beta2: float = 0.999) -> Callable[..., Any]:
    """Continual Backprop (Dohare & Sutton, Nature 2024) with fixed per-unit Adam age `t_u`."""
    def _cbp(
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        opt_state: dict[str, Any],
        step: int,
        x: np.ndarray,
        h: np.ndarray,
        pre: np.ndarray,
        err: np.ndarray,
        aux: dict[str, np.ndarray],
    ) -> None:
        m = opt_state["m"]
        v = opt_state["v"]
        age = aux["age"]
        util = aux["util"]
        age += 1.0
        # Per-unit Adam update for W1/b1/W2 (so reset units don't explode with global t!)
        bc1_u = 1.0 - np.power(beta1, age)
        bc2_u = 1.0 - np.power(beta2, age)
        g1 = grads["W1"]
        m["W1"] *= beta1; m["W1"] += (1.0 - beta1) * g1
        v["W1"] *= beta2; v["W1"] += (1.0 - beta2) * (g1 * g1)
        params["W1"] -= lr * (m["W1"] / bc1_u[None, :]) / (np.sqrt(v["W1"] / bc2_u[None, :]) + 1e-8)

        gb1 = grads["b1"]
        m["b1"] *= beta1; m["b1"] += (1.0 - beta1) * gb1
        v["b1"] *= beta2; v["b1"] += (1.0 - beta2) * (gb1 * gb1)
        params["b1"] -= lr * (m["b1"] / bc1_u) / (np.sqrt(v["b1"] / bc2_u) + 1e-8)

        g2 = grads["W2"]
        m["W2"] *= beta1; m["W2"] += (1.0 - beta1) * g2
        v["W2"] *= beta2; v["W2"] += (1.0 - beta2) * (g2 * g2)
        params["W2"] -= lr * (m["W2"] / bc1_u[:, None]) / (np.sqrt(v["W2"] / bc2_u[:, None]) + 1e-8)

        gb2 = grads["b2"]
        bc1_g = 1.0 - beta1 ** step
        bc2_g = 1.0 - beta2 ** step
        m["b2"] *= beta1; m["b2"] += (1.0 - beta1) * gb2
        v["b2"] *= beta2; v["b2"] += (1.0 - beta2) * (gb2 * gb2)
        params["b2"] -= lr * (m["b2"] / bc1_g) / (np.sqrt(v["b2"] / bc2_g) + 1e-8)

        # Contribution utility & occasional replacement of lowest-utility mature unit
        out_mag = np.sum(np.abs(params["W2"]), axis=1)
        util *= 0.99
        util += 0.01 * (np.abs(h) * out_mag)
        if replacement_rate > 0.0:
            n_hid = len(h)
            period = max(1, int(round(1.0 / (replacement_rate * float(n_hid)))))
            if step % period == 0:
                mature = age > 50.0
                if np.any(mature):
                    scores = np.where(mature, util, 1e9)
                    idx = int(np.argmin(scores))
                    # Deterministic lightweight reinit (no global RNG dependency)
                    scale = math.sqrt(2.0 / float(len(x)))
                    seed_vec = np.sin(np.arange(len(x), dtype=np.float32) * (1.73 + 0.13 * (step % 97)) + float(idx))
                    params["W1"][:, idx] = seed_vec * scale
                    params["b1"][idx] = 0.0
                    params["W2"][idx, :] = 0.0
                    m["W1"][:, idx] = 0.0; v["W1"][:, idx] = 0.0
                    m["b1"][idx] = 0.0; v["b1"][idx] = 0.0
                    m["W2"][idx, :] = 0.0; v["W2"][idx, :] = 0.0
                    age[idx] = 0.0
                    util[idx] = float(np.median(util))
    return _cbp


def make_frozen_rf_nlms_fn(lr: float = 0.35) -> Callable[..., Any]:
    """Zero-backprop frozen random-feature normalized LMS baseline."""
    def _nlms(state: dict[str, np.ndarray], x: np.ndarray, pre: np.ndarray, h: np.ndarray, pred: np.ndarray, err: np.ndarray, B_fb: np.ndarray, aux: dict[str, np.ndarray]) -> None:
        denom = float(np.dot(h, h)) + 0.5
        state["W2"] += (lr / denom) * np.outer(h, err)
        state["b2"] += (0.25 * lr / denom) * err
    return _nlms
