"""Zygote v0.9 (`Zygote-Evolve`): Miniature ShinkaEvolve / FunSearch Symbolic Learning-Law Engine.

Evolves real, executable Python update rules across TWO strictly isolated islands:
  - Island A (`backprop_free`): zero `W2.T` weight transport, zero gradients, strictly local.
  - Island B (`gradient_allowed`): exact local gradients + `O(param_count)` optimizer state.

Code mutator: dispatches optional `Gemini.app` jobs via `gemini-app-delegate` (when installed)
(independent Gemini App quota, ZERO `--direct` edits, ZERO `val`/`test` info leaked to prompts!),
with automatic AST validation + clean structural-mutation fallback so the pipeline reliably
evaluates 30–45+ distinct real Python programs across both islands.

CLI usage:
    python -m zygote.v9_evolve --results-dir results --rounds 6
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .v9_datasets import load_etth1_splits, load_fashion_mnist_splits, make_fmnist_continual_tasks
from .v9_sandbox import (
    SandboxError,
    compile_candidate,
    eval_etth1_reference_baselines,
    eval_on_etth1_stream,
    eval_on_fmnist_stream,
    eval_on_robot_arm_ood,
    make_adam_fn,
    make_cbp_fn,
    make_fast_rmsprop_fn,
    make_frozen_rf_nlms_fn,
    make_lion_fn,
)

GEMINI_CLI = shutil.which("gemini-app-delegate") or "gemini-app-delegate"


# ---------------------------------------------------------------------------
# Seed Programs (Island A: Backprop-Free | Island B: Gradient-Allowed)
# ---------------------------------------------------------------------------

ISLAND_A_SEEDS: list[tuple[str, str, str]] = [
    (
        "seed_a_fa_nlms",
        "Plain Direct Feedback Alignment + normalized LMS readout",
        """def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    denom = float(np.dot(h, h)) + 0.5
    state["W2"] += (0.22 / denom) * np.outer(h, err)
    state["b2"] += (0.08 / denom) * err
    dh = np.dot(err, B_fb) * (pre > 0.0)
    x_den = float(np.dot(x, x)) + 1.0
    state["W1"] += (0.04 / x_den) * np.outer(x, dh)
    state["b1"] += (0.01 / x_den) * dh
""",
    ),
    (
        "seed_a_precond_fa",
        "Variance-preconditioned NLMS + bounded Direct FA",
        """def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    aux["h_var"] = 0.94 * aux["h_var"] + 0.06 * (h * h)
    aux["x_var"] = 0.94 * aux["x_var"] + 0.06 * (x * x)
    h_pre = h / np.sqrt(aux["h_var"] + 0.05)
    denom = float(np.dot(h, h_pre)) + 1.0
    state["W2"] += (0.18 / denom) * np.outer(h_pre, err)
    state["b2"] += (0.06 / denom) * err
    dh = np.dot(err, B_fb) * (pre > 0.0)
    x_pre = x / np.sqrt(aux["x_var"] + 0.1)
    x_den = float(np.dot(x, x_pre)) + 2.0
    state["W1"] += (0.03 / x_den) * np.outer(x_pre, dh)
    state["W1"] = np.clip(state["W1"], -2.5, 2.5)
""",
    ),
    (
        "seed_a_dual_fast_fa",
        "Dual-timescale fast+slow readout with soft error-norm boost and FA",
        """def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    en = float(np.linalg.norm(err))
    boost = 1.0 + 0.6 * float(np.tanh(0.8 * en))
    denom = float(np.dot(h, h)) + 0.6
    dW = (0.12 * boost / denom) * np.outer(h, err)
    state["W2"] += dW
    aux["fast2"] *= 0.96
    aux["fast2"] += 0.85 * dW
    aux["fast2"] = np.clip(aux["fast2"], -1.5, 1.5)
    state["b2"] += (0.05 * boost / denom) * err
    dh = np.dot(err, B_fb) * (pre > 0.0)
    x_den = float(np.dot(x, x)) + 1.0
    state["W1"] += (0.035 * boost / x_den) * np.outer(x, dh)
""",
    ),
    (
        "seed_a_signed_homeo_fa",
        "Homeostatic bounded readout + tanh-damped local FA with gentle weight decay",
        """def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    denom = float(np.dot(h, h)) + 0.5
    e_soft = np.tanh(err * 1.2)
    state["W2"] *= 0.9997
    state["W2"] += (0.20 / denom) * np.outer(h, e_soft)
    state["b2"] += (0.06 / denom) * e_soft
    dh = np.dot(e_soft, B_fb) * (pre > 0.0)
    x_den = float(np.dot(x, x)) + 1.0
    state["W1"] *= 0.9998
    state["W1"] += (0.035 / x_den) * np.outer(x, dh)
    state["b1"] += (0.01 / x_den) * dh
""",
    ),
]

ISLAND_B_SEEDS: list[tuple[str, str, str]] = [
    (
        "seed_b_fast_rms",
        "Fast-decay RMSProp (beta2=0.90) baseline seed",
        """def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = 0.004
    b2 = 0.90
    bc2 = 1.0 - (b2 ** step)
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        params[k] -= lr * g / (np.sqrt(v[k] / bc2) + 1e-6)
""",
    ),
    (
        "seed_b_lion_seed",
        "Lion-style sign-momentum optimizer seed",
        """def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = 0.0018
    b1 = 0.88
    b2 = 0.96
    m = opt_state["m"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        c = b1 * m[k] + (1.0 - b1) * g
        params[k] *= 1.0 - 0.0001
        params[k] -= lr * np.sign(c)
        m[k] = b2 * m[k] + (1.0 - b2) * g
""",
    ),
    (
        "seed_b_fast_adam",
        "Fast-memory Adam (beta1=0.80, beta2=0.92) with light shrinkage",
        """def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = 0.0045
    b1 = 0.80
    b2 = 0.92
    bc1 = 1.0 - (b1 ** step)
    bc2 = 1.0 - (b2 ** step)
    m = opt_state["m"]
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        m[k] = b1 * m[k] + (1.0 - b1) * g
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        params[k] *= 0.99995
        params[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-6)
""",
    ),
    (
        "seed_b_err_adaptive_rms",
        "Surprise-modulated RMSProp with smooth gradient clipping",
        """def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    en = float(np.linalg.norm(err))
    lr = 0.0032 * (1.0 + 0.5 * float(np.tanh(en)))
    b2 = 0.90
    bc2 = 1.0 - (b2 ** step)
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = np.clip(grads[k], -2.0, 2.0)
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        params[k] -= lr * g / (np.sqrt(v[k] / bc2) + 1e-6)
""",
    ),
]


# ---------------------------------------------------------------------------
# MAP-Elites Archive Record
# ---------------------------------------------------------------------------

@dataclass
class ProgramEntry:
    id: str
    island: str
    origin: str  # "seed" | "gemini_app" | "structural_fallback"
    hypothesis: str
    source: str
    ast_nodes: int = 0
    valid: bool = False
    error: str = ""
    fmnist_train_acc: float = 0.0
    fmnist_train_late: float = 0.0
    etth1_train_mse: float = 99.0
    fitness: float = -99.0  # higher is better (combined normalized train score - parsimony)
    val_score: float | None = None
    val_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "island": self.island,
            "origin": self.origin,
            "hypothesis": self.hypothesis,
            "source": self.source,
            "ast_nodes": self.ast_nodes,
            "valid": self.valid,
            "error": self.error,
            "fmnist_train_acc": round(self.fmnist_train_acc, 4),
            "fmnist_train_late": round(self.fmnist_train_late, 4),
            "etth1_train_mse": round(self.etth1_train_mse, 4),
            "fitness": round(self.fitness, 5),
            "val_score": None if self.val_score is None else round(self.val_score, 5),
            "val_metrics": self.val_metrics,
        }


def _compute_combined_fitness(fmnist_acc: float, fmnist_late: float, etth1_mse: float, ast_nodes: int) -> float:
    # Higher is better: reward Fashion-MNIST continual accuracy + late retention, penalize ETTh1 MSE + bloat
    acc_term = 0.55 * fmnist_acc + 0.45 * fmnist_late
    mse_term = -0.35 * min(etth1_mse, 5.0)
    parsimony = -0.0004 * float(ast_nodes)
    return float(acc_term + mse_term + parsimony)


def evaluate_candidate_on_train(
    entry: ProgramEntry,
    fmnist_train_tasks: list[tuple[np.ndarray, np.ndarray]],
    etth1_train_x: np.ndarray,
    etth1_train_y: np.ndarray,
) -> ProgramEntry:
    """Validate AST, compile inside restricted sandbox, and score strictly on `train` splits."""
    try:
        fn, nodes = compile_candidate(entry.source, entry.island)
        entry.ast_nodes = nodes
        fm = eval_on_fmnist_stream(fn, entry.island, fmnist_train_tasks, d_hid=48, seed=1, timeout_s=10)
        et = eval_on_etth1_stream(fn, entry.island, etth1_train_x, etth1_train_y, d_hid=48, seed=1, timeout_s=10, max_steps=1800, feedback_delay=6)
        entry.fmnist_train_acc = fm["mean_acc"]
        entry.fmnist_train_late = fm["late_acc"]
        entry.etth1_train_mse = et["mean_mse"]
        entry.fitness = _compute_combined_fitness(fm["mean_acc"], fm["late_acc"], et["mean_mse"], nodes)
        entry.valid = True
    except Exception as exc:  # noqa: BLE001 — catch sandbox/syntax/timeout/NaN cleanly
        entry.valid = False
        entry.error = f"{type(exc).__name__}: {exc}"
        entry.fitness = -99.0
    return entry


# ---------------------------------------------------------------------------
# Code Mutators: 1) Real `Gemini.app` (ShinkaEvolve) | 2) Clean Structural Fallback
# ---------------------------------------------------------------------------

def _parse_python_candidates_from_text(text: str, island: str) -> list[tuple[str, str]]:
    """Extract `(hypothesis, source)` pairs from Gemini.app markdown/JSON response."""
    expected = "update_rule" if island == "backprop_free" else "optimizer_step"
    out: list[tuple[str, str]] = []
    # Match fenced python blocks, optionally preceded by a hypothesis line
    pattern = re.compile(r"(?:^|\n)([^\n`]{0,160})\n```python\s*\n(.*?)```", re.DOTALL)
    for m in pattern.finditer(text):
        hyp_raw = m.group(1).strip().lstrip("#*- ").strip()
        code = m.group(2).strip()
        if f"def {expected}(" in code:
            out.append((hyp_raw[:140] or f"Gemini mutation ({expected})", code + "\n"))
    if not out:
        # Fallback: scan any python code fences
        for m in re.finditer(r"```python\s*\n(.*?)```", text, re.DOTALL):
            code = m.group(1).strip()
            if f"def {expected}(" in code:
                out.append((f"Gemini mutation ({expected})", code + "\n"))
    return out


def ingest_existing_handoff_results(handoff_root: Path) -> dict[str, list[tuple[str, str]]]:
    """Scan existing `.gemini-handoff/gem-20261225-22*/result.md` files for real Gemini.app code."""
    found: dict[str, list[tuple[str, str]]] = {"backprop_free": [], "gradient_allowed": []}
    seen: set[str] = set()
    if not handoff_root.exists():
        return found
    for res_file in sorted(handoff_root.glob("gem-20261225-22*/result.md")):
        txt = res_file.read_text(encoding="utf-8", errors="replace")
        for island in ("backprop_free", "gradient_allowed"):
            for hyp, code in _parse_python_candidates_from_text(txt, island):
                key = code.strip()
                if key not in seen:
                    seen.add(key)
                    found[island].append((f"[{res_file.parent.name[-6:]}] {hyp}", code))
    return found


def dispatch_combined_gen2_gemini(
    elites_a: list[ProgramEntry],
    elites_b: list[ProgramEntry],
    workdir: str = ".",
    timeout_s: int = 320,
) -> dict[str, list[tuple[str, str]]]:
    """Single combined Gen-2 `Gemini.app` dispatch (NO concurrent queueing, ZERO val/test info)."""
    blk_a = "\n\n".join(
        f"### Island A Parent {i+1} (`{e.id}`, train FM={e.fmnist_train_acc:.3f}, late={e.fmnist_train_late:.3f}, ETT={e.etth1_train_mse:.3f}, fit={e.fitness:.4f})\n"
        f"```python\n{e.source.strip()}\n```"
        for i, e in enumerate(elites_a[:3])
    )
    blk_b = "\n\n".join(
        f"### Island B Parent {i+1} (`{e.id}`, train FM={e.fmnist_train_acc:.3f}, late={e.fmnist_train_late:.3f}, ETT={e.etth1_train_mse:.3f}, fit={e.fitness:.4f})\n"
        f"```python\n{e.source.strip()}\n```"
        for i, e in enumerate(elites_b[:3])
    )
    prompt = (
        "You are the Code Mutator for Generation 2 of Zygote-Evolve (ShinkaEvolve symbolic learning-law search).\n"
        "Invent 4 NEW concise (6-22 lines) Python `def update_rule(state, x, pre, h, pred, err, B_fb, aux):` (Island A, STRICT zero weight transport: NO `W2.T`, NO `.T`, NO `grads`) "
        "AND 4 NEW concise Python `def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):` (Island B, exact local gradients allowed).\n"
        "HARD AST RULES: NO import, NO open/exec/eval, NO while, NO dunders, NO .append/.extend/.copy. "
        "Available: `np` (maximum, minimum, tanh, exp, log, log1p, sqrt, abs, sign, clip, outer, dot, matmul, sum, mean, std, var, where, square, power, zeros_like, ones_like, linalg.norm), `math`. "
        "`aux` pre-allocated arrays: m1,v1,mb1,vb1,m2,v2,mb2,vb2,fast2,act_ema,x_var,h_var,err_var,util,age,g_prev1,g_prev2,step_scalar. "
        "Remember: `pred = h @ W2 + b2 + h @ aux['fast2']`; `err = target - pred`. "
        "ETTh1 6h forecasting enforces strict causal `feedback_delay=6` (labels arrive 6 steps later, so rapid 1-step target echoing fails).\n\n"
        f"Island A top train parents:\n{blk_a}\n\n"
        f"Island B top train parents:\n{blk_b}\n\n"
        "Output EXACTLY 4 `update_rule` + 4 `optimizer_step` candidates, each as a 1-line hypothesis followed by a ```python ... ``` block. Do NOT edit any repository files."
    )
    out: dict[str, list[tuple[str, str]]] = {"backprop_free": [], "gradient_allowed": []}
    try:
        proc = subprocess.run(
            [GEMINI_CLI, "run", "--workdir", workdir, "--prompt", prompt, "--wait", "--timeout", str(timeout_s)],
            capture_output=True,
            text=True,
            timeout=timeout_s + 30,
            check=False,
        )
        txt = proc.stdout.strip()
        job_id = None
        for line in txt.splitlines():
            m = re.search(r"(gem-[0-9\-a-f]+)", line)
            if m:
                job_id = m.group(1)
                break
        if job_id:
            res_p = Path(workdir) / ".gemini-handoff" / job_id / "result.md"
            if res_p.exists():
                body = res_p.read_text(encoding="utf-8", errors="replace")
            else:
                rd = subprocess.run([GEMINI_CLI, "read", job_id], capture_output=True, text=True, timeout=30, check=False)
                body = rd.stdout
            out["backprop_free"] = _parse_python_candidates_from_text(body, "backprop_free")
            out["gradient_allowed"] = _parse_python_candidates_from_text(body, "gradient_allowed")
            print(f"  [gemini-gen2] job={job_id} -> A={len(out['backprop_free'])}, B={len(out['gradient_allowed'])} candidates")
    except Exception as exc:  # noqa: BLE001
        print(f"  [gemini-gen2] skipped ({type(exc).__name__}: {exc})")
    return out


def dispatch_gemini_mutations(
    island: str,
    elites: list[ProgramEntry],
    round_idx: int,
    n_candidates: int = 4,
    workdir: str = ".",
    timeout_s: int = 210,
) -> list[tuple[str, str]]:
    """Ask `Gemini.app` (independent quota, NO `--direct` edits, NO val/test info) for new Python update laws."""
    expected = "update_rule" if island == "backprop_free" else "optimizer_step"
    sig = (
        "def update_rule(state, x, pre, h, pred, err, B_fb, aux):"
        if island == "backprop_free"
        else "def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):"
    )
    rules = (
        "HARD RULES (AST validator rejects violations): NO import, NO open/exec/eval, NO while, NO dunders, "
        "NO .append/.extend/.copy, NO `grads`, NO `.T`/`transpose`/`W2.T` (STRICT zero weight transport!). "
        "Available: `np` (maximum, minimum, tanh, exp, log, log1p, sqrt, abs, sign, clip, outer, dot, matmul, "
        "sum, mean, std, var, where, square, power, zeros_like, ones_like, linalg.norm), `math`, "
        "`state` dict keys ('W1','b1','W2','b2'), `aux` fixed-shape arrays "
        "('m1','v1','mb1','vb1','m2','v2','mb2','vb2','fast2','act_ema','x_var','h_var','err_var','util','age','g_prev1','g_prev2','step_scalar'). "
        "Note: `pred = h @ state['W2'] + state['b2'] + h @ aux['fast2']`; `err = target - pred`."
        if island == "backprop_free"
        else "HARD RULES (AST validator rejects violations): NO import, NO open/exec/eval, NO while, NO dunders, "
        "NO .append/.extend/.copy. Available: `np` (same safe subset), `math`, `params`/`grads` dicts ('W1','b1','W2','b2'), "
        "`opt_state['m']`/`opt_state['v']` matching param shapes, `aux` fixed-shape arrays "
        "('fast2','act_ema','x_var','h_var','err_var','util','age','g_prev1','g_prev2','step_scalar'). "
        "Note: `grads` are already exact CE/MSE gradients; update `params[k]` in-place (subtract lr*step)."
    )
    elite_block = "\n\n".join(
        f"### Parent {i+1} (`{e.id}`, train FMNIST={e.fmnist_train_acc:.3f}, late={e.fmnist_train_late:.3f}, ETTh1_MSE={e.etth1_train_mse:.3f}, fit={e.fitness:.4f})\n"
        f"Hypothesis: {e.hypothesis}\n```python\n{e.source.strip()}\n```"
        for i, e in enumerate(elites[:3])
    )
    prompt = (
        f"You are the Code Mutator in a ShinkaEvolve symbolic learning-law search (Round {round_idx}, Island: `{island}`).\n"
        f"Goal: Invent {n_candidates} genuinely distinct, concise (5-20 lines), mathematically clever Python implementations of:\n"
        f"`{sig}`\n"
        f"that jointly maximize **continual non-stationary streaming classification accuracy + late-task plasticity retention** "
        f"AND minimize **non-stationary hourly sensor forecasting MSE** (strict online batch=1, single pass, NO replay).\n\n"
        f"{rules}\n\n"
        f"Current top parents (train-split diagnostics ONLY):\n{elite_block}\n\n"
        f"Diagnose why parents lose plasticity or oscillate under regime shifts (e.g., stale second moments, "
        f"dead ReLU units, slow sign/variance rescaling, un-damped step spikes, missing dual-timescale fast weights), "
        f"then output EXACTLY {n_candidates} new candidates, each formatted as a single 1-line hypothesis immediately followed by a ```python ... ``` block. "
        f"Write the output directly to the result file. Do NOT modify any repository files."
    )
    try:
        proc = subprocess.run(
            [GEMINI_CLI, "run", "--workdir", workdir, "--prompt", prompt, "--wait", "--timeout", str(timeout_s)],
            capture_output=True,
            text=True,
            timeout=timeout_s + 30,
            check=False,
        )
        if proc.returncode != 0:
            print(f"  [gemini-mut] Island {island} r{round_idx} CLI rc={proc.returncode}: {proc.stderr.strip()[:160]}")
            return []
        # Read job_id from JSON or stdout
        txt = proc.stdout.strip()
        job_id = None
        for line in txt.splitlines():
            m = re.search(r"(gem-[0-9\-a-f]+)", line)
            if m:
                job_id = m.group(1)
                break
        if not job_id:
            return _parse_python_candidates_from_text(txt, island)
        rd = subprocess.run([GEMINI_CLI, "read", job_id], capture_output=True, text=True, timeout=30, check=False)
        parsed = _parse_python_candidates_from_text(rd.stdout, island)
        print(f"  [gemini-mut] Island {island} r{round_idx} job={job_id} -> {len(parsed)} candidate(s) parsed")
        return parsed
    except Exception as exc:  # noqa: BLE001
        print(f"  [gemini-mut] Island {island} r{round_idx} fallback ({type(exc).__name__}: {exc})")
        return []


def _fallback_mutations(island: str, round_idx: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """Rich algebraic structural mutations (new terms, activations, dual-timescale/variance gates)."""
    if island == "backprop_free":
        cands = [
            (
                "Algebraic dual-timescale variance-preconditioned FA + contradiction-boosted fast weight",
                f"""def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    lr2 = {float(rng.uniform(0.14, 0.34)):.3f}
    lr1 = {float(rng.uniform(0.02, 0.065)):.3f}
    d_v = {float(rng.uniform(0.86, 0.96)):.3f}
    aux["h_var"] = d_v * aux["h_var"] + (1.0 - d_v) * (h * h)
    aux["err_var"] = d_v * aux["err_var"] + (1.0 - d_v) * (err * err)
    e_norm = err / np.sqrt(aux["err_var"] + {float(rng.uniform(0.05, 0.25)):.3f})
    h_pre = h / np.sqrt(aux["h_var"] + {float(rng.uniform(0.04, 0.20)):.3f})
    denom = float(np.dot(h, h_pre)) + 1.0
    dW = (lr2 / denom) * np.outer(h_pre, e_norm)
    state["W2"] *= 0.9997
    state["W2"] += 0.55 * dW
    aux["fast2"] *= {float(rng.uniform(0.88, 0.97)):.3f}
    aux["fast2"] += 0.95 * dW
    aux["fast2"] = np.clip(aux["fast2"], -2.0, 2.0)
    state["b2"] += (0.28 * lr2 / denom) * e_norm
    dh = np.dot(e_norm, B_fb) * (pre > 0.0)
    x_den = float(np.dot(x, x)) + 1.5
    state["W1"] += (lr1 / x_den) * np.outer(x, dh)
    state["W1"] = np.clip(state["W1"], -2.5, 2.5)
""",
            ),
            (
                "Error-normalized sign-damped local FA with dead-ReLU bias homeostatic nudge",
                f"""def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    lr2 = {float(rng.uniform(0.16, 0.36)):.3f}
    lr1 = {float(rng.uniform(0.025, 0.07)):.3f}
    en = float(np.linalg.norm(err))
    boost = 1.0 + {float(rng.uniform(0.4, 1.4)):.2f} * float(np.tanh(0.9 * en))
    denom = float(np.dot(h, h)) + 0.6
    e_s = np.tanh(err * {float(rng.uniform(0.9, 1.8)):.2f})
    state["W2"] += (lr2 * boost / denom) * np.outer(h, e_s)
    state["b2"] += (0.25 * lr2 * boost / denom) * e_s
    aux["act_ema"] = 0.98 * aux["act_ema"] + 0.02 * (pre > 0.0)
    dead = (aux["act_ema"] < 0.03)
    state["b1"] += 0.008 * dead
    dh = np.dot(e_s, B_fb) * np.where(pre > 0.0, 1.0, 0.08)
    aux["x_var"] = 0.92 * aux["x_var"] + 0.08 * (x * x)
    x_p = x / np.sqrt(aux["x_var"] + 0.15)
    x_den = float(np.dot(x, x_p)) + 1.5
    state["W1"] += (lr1 * boost / x_den) * np.outer(x_p, dh)
    state["W1"] = np.clip(state["W1"], -2.5, 2.5)
""",
            ),
            (
                "Zero-decay fast-weight residual NLMS + leaky-ReLU Direct FA with momentum",
                f"""def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    denom = float(np.dot(h, h)) + 0.5
    dW = ({float(rng.uniform(0.16, 0.32)):.3f} / denom) * np.outer(h, err)
    aux["m2"] = {float(rng.uniform(0.3, 0.7)):.2f} * aux["m2"] + dW
    state["W2"] += 0.65 * dW + 0.35 * aux["m2"]
    aux["fast2"] *= {float(rng.uniform(0.90, 0.97)):.3f}
    aux["fast2"] += {float(rng.uniform(0.4, 1.0)):.2f} * dW
    aux["fast2"] = np.clip(aux["fast2"], -1.8, 1.8)
    state["b2"] += ({float(rng.uniform(0.05, 0.12)):.3f} / denom) * err
    dh = np.dot(err, B_fb) * np.where(pre > 0.0, 1.0, 0.12)
    x_den = float(np.dot(x, x)) + 1.0
    g1 = np.outer(x, dh) / x_den
    aux["m1"] = 0.5 * aux["m1"] + g1
    state["W1"] += {float(rng.uniform(0.025, 0.065)):.3f} * aux["m1"]
    state["W1"] *= 0.9998
""",
            ),
            (
                "Utility-gated fast-slow Kaczmarz readout with surprise-flushed leaky FA",
                f"""def update_rule(state, x, pre, h, pred, err, B_fb, aux):
    en = float(np.linalg.norm(err))
    s = float(np.tanh(0.85 * en))
    den2 = float(np.dot(h, h)) + {float(rng.uniform(0.28, 0.55)):.2f}
    g2 = np.outer(h, err) / den2
    state["W2"] = (1.0 - 0.0012 * s) * state["W2"] + {float(rng.uniform(0.20, 0.40)):.2f} * g2
    aux["fast2"] = (0.93 - 0.12 * s) * aux["fast2"] + {float(rng.uniform(0.35, 0.65)):.2f} * g2
    aux["fast2"] = np.clip(aux["fast2"], -1.6, 1.6)
    state["b2"] += ({float(rng.uniform(0.08, 0.18)):.2f} / den2) * err
    aux["act_ema"] = 0.97 * aux["act_ema"] + 0.03 * (pre > 0.0)
    dh = np.dot(np.tanh(err * 1.4), B_fb) * ((pre > 0.0) + 0.10)
    g1 = np.outer(x, dh) / (float(np.dot(x, x)) + 0.9)
    aux["v1"] = 0.90 * aux["v1"] + 0.10 * (g1 * g1)
    state["W1"] = 0.9995 * state["W1"] + {float(rng.uniform(0.006, 0.014)):.4f} * g1 / (np.sqrt(aux["v1"]) + 0.04)
    state["b1"] += 0.008 * (aux["act_ema"] < 0.04)
""",
            ),
        ]
    else:
        cands = [
            (
                "Adaptive Lion-RMSProp hybrid (sign direction damped by fast variance + soft decay)",
                f"""def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = {float(rng.uniform(0.002, 0.007)):.4f}
    b1 = {float(rng.uniform(0.75, 0.92)):.3f}
    b2 = {float(rng.uniform(0.84, 0.95)):.3f}
    bc2 = 1.0 - (b2 ** step)
    m = opt_state["m"]
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = np.clip(grads[k], -2.5, 2.5)
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        rms_step = g / (np.sqrt(v[k] / bc2) + 1e-6)
        c = b1 * m[k] + (1.0 - b1) * rms_step
        params[k] *= {float(rng.uniform(0.99985, 0.99998)):.5f}
        params[k] -= lr * (0.65 * rms_step + 0.35 * np.tanh(c))
        m[k] = b1 * m[k] + (1.0 - b1) * rms_step
""",
            ),
            (
                "Dual-timescale fast+slow variance Adam (max(v_fast, v_slow) shock guard) + readout fast weight",
                f"""def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = {float(rng.uniform(0.003, 0.009)):.4f}
    b1 = {float(rng.uniform(0.72, 0.88)):.3f}
    bf = {float(rng.uniform(0.78, 0.90)):.3f}
    bc1 = 1.0 - (b1 ** step)
    bc2 = 1.0 - (bf ** step)
    m = opt_state["m"]
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        m[k] = b1 * m[k] + (1.0 - b1) * g
        v[k] = bf * v[k] + (1.0 - bf) * (g * g)
        denom = np.sqrt(v[k] / bc2 + 1e-8) + 1e-6
        params[k] -= lr * (m[k] / bc1) / denom
    aux["fast2"] *= {float(rng.uniform(0.86, 0.96)):.3f}
    aux["fast2"] -= {float(rng.uniform(0.002, 0.012)):.4f} * np.tanh(grads["W2"] * 2.0)
    aux["fast2"] = np.clip(aux["fast2"], -1.5, 1.5)
""",
            ),
            (
                "Nesterov-style surprise-gated Fast-RMSProp with gentle weight norm homeostasis",
                f"""def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    en = float(np.linalg.norm(err))
    lr = {float(rng.uniform(0.0022, 0.0065)):.4f} * (1.0 + {float(rng.uniform(0.2, 0.9)):.2f} * float(np.tanh(0.8 * en)))
    b2 = {float(rng.uniform(0.82, 0.94)):.3f}
    bc2 = 1.0 - (b2 ** step)
    m = opt_state["m"]
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        g_norm = g / (np.sqrt(v[k] / bc2) + 1e-6)
        m[k] = 0.65 * m[k] + 0.35 * g_norm
        params[k] *= 0.99993
        params[k] -= lr * (0.6 * g_norm + 0.4 * m[k])
""",
            ),
            (
                "Cosine-agreement adaptive-beta RMSProp (flushes momentum on gradient reversal)",
                f"""def optimizer_step(params, grads, opt_state, step, x, h, pre, err, aux):
    lr = {float(rng.uniform(0.0028, 0.0075)):.4f}
    b2 = {float(rng.uniform(0.84, 0.93)):.3f}
    bc2 = 1.0 - (b2 ** step)
    m = opt_state["m"]
    v = opt_state["v"]
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        agree = float(np.sum(g * m[k])) > 0.0
        bm = {float(rng.uniform(0.55, 0.80)):.2f} if agree else 0.15
        v[k] = b2 * v[k] + (1.0 - b2) * (g * g)
        gn = g / (np.sqrt(v[k] / bc2) + 1e-6)
        m[k] = bm * m[k] + (1.0 - bm) * gn
        params[k] *= 0.99995
        params[k] -= lr * m[k]
""",
            ),
        ]
    return cands


# ---------------------------------------------------------------------------
# Baseline Tuning on `val` ONLY (Fair Non-Strawman Sweeps)
# ---------------------------------------------------------------------------

def tune_v9_baselines(
    fm_val_tasks: list[tuple[np.ndarray, np.ndarray]],
    et_val_x: np.ndarray,
    et_val_y: np.ndarray,
) -> dict[str, Any]:
    """Sweep all 5 industrial baselines strictly on `val` splits (zero test peeking!)."""
    def _score(fn: Any, island: str) -> float:
        fm = eval_on_fmnist_stream(fn, island, fm_val_tasks, d_hid=64, seed=7, timeout_s=15)
        et = eval_on_etth1_stream(fn, island, et_val_x, et_val_y, d_hid=64, seed=7, timeout_s=15, max_steps=2000, feedback_delay=6)
        return _compute_combined_fitness(fm["mean_acc"], fm["late_acc"], et["mean_mse"], 0)

    # 1. Standard Adam (beta1=0.9, beta2=0.999)
    best_adam = (-99.0, 3e-3)
    for lr in (5e-4, 1.5e-3, 4e-3, 1e-2, 2e-2):
        s = _score(make_adam_fn(lr=lr), "gradient_allowed")
        if s > best_adam[0]:
            best_adam = (s, lr)

    # 2. Fast-Decay RMSProp (beta2 in {0.85, 0.90, 0.95})
    best_rms = (-99.0, 3e-3, 0.90)
    for b2 in (0.85, 0.90, 0.95):
        for lr in (5e-4, 1.5e-3, 4e-3, 1e-2, 2e-2):
            s = _score(make_fast_rmsprop_fn(lr=lr, beta2=b2), "gradient_allowed")
            if s > best_rms[0]:
                best_rms = (s, lr, b2)

    # 3. Lion (Google Brain 2023)
    best_lion = (-99.0, 1e-3, 0.9, 0.99)
    for (b1, b2) in ((0.9, 0.99), (0.85, 0.95)):
        for lr in (2e-4, 6e-4, 1.5e-3, 4e-3, 8e-3):
            s = _score(make_lion_fn(lr=lr, beta1=b1, beta2=b2), "gradient_allowed")
            if s > best_lion[0]:
                best_lion = (s, lr, b1, b2)

    # 4. Continual Backprop (Nature 2024)
    best_cbp = (-99.0, 4e-3, 5e-4)
    for rr in (2e-4, 1e-3, 3e-3):
        for lr in (1.5e-3, 4e-3, 1e-2):
            s = _score(make_cbp_fn(lr=lr, replacement_rate=rr), "gradient_allowed")
            if s > best_cbp[0]:
                best_cbp = (s, lr, rr)

    # 5. Frozen RF + NLMS (zero backprop)
    best_rf = (-99.0, 0.25)
    for lr in (0.05, 0.15, 0.35, 0.65):
        s = _score(make_frozen_rf_nlms_fn(lr=lr), "backprop_free")
        if s > best_rf[0]:
            best_rf = (s, lr)

    tuned = {
        "adam": {"lr": best_adam[1], "val_score": round(best_adam[0], 4)},
        "fast_rmsprop": {"lr": best_rms[1], "beta2": best_rms[2], "val_score": round(best_rms[0], 4)},
        "lion": {"lr": best_lion[1], "beta1": best_lion[2], "beta2": best_lion[3], "val_score": round(best_lion[0], 4)},
        "cbp": {"lr": best_cbp[1], "replacement_rate": best_cbp[2], "val_score": round(best_cbp[0], 4)},
        "frozen_rf_nlms": {"lr": best_rf[1], "val_score": round(best_rf[0], 4)},
    }
    print(f"[v9-tune] Val-tuned baselines: {json.dumps(tuned)}")
    return tuned


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_v9_summary(metrics: dict[str, Any], archive: list[dict[str, Any]], out_path: Path) -> None:
    models = metrics["final_test"]["models"]
    order = [
        ("island_a_evolved", "Island A (0-BP Evolved)", "#0e7490"),
        ("island_b_evolved", "Island B (Grad Evolved)", "#0284c7"),
        ("tuned_fast_rmsprop", "Fast RMSProp (b2=val)", "#059669"),
        ("tuned_lion", "Lion (Brain 2023)", "#d97706"),
        ("tuned_cbp", "Continual BP (Nat'24)", "#7c3aed"),
        ("tuned_adam", "Standard Adam", "#64748b"),
        ("frozen_rf_nlms", "Frozen RF+NLMS (0-BP)", "#94a3b8"),
    ]
    present = [o for o in order if o[0] in models]
    labels = [o[1] for o in present]
    cols = [o[2] for o in present]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), facecolor="#f8fafc")

    # Panel 1: Fashion-MNIST held-out test continual accuracy (mean vs late)
    ax = axes[0]
    x = np.arange(len(present))
    m_acc = [100.0 * models[o[0]]["fmnist_test"]["mean_acc"] for o in present]
    l_acc = [100.0 * models[o[0]]["fmnist_test"]["late_acc"] for o in present]
    short_map = {
        "island_a_evolved": "Island A (0-BP)",
        "island_b_evolved": "Island B (Grad)",
        "tuned_fast_rmsprop": "Fast RMSProp",
        "tuned_lion": "Lion",
        "tuned_cbp": "Continual BP",
        "tuned_adam": "Std Adam",
        "frozen_rf_nlms": "Frozen RF+NLMS",
    }
    ax.bar(x - 0.18, m_acc, width=0.35, color=cols, alpha=0.92, label="Mean Acc (25 tasks)")
    ax.bar(x + 0.18, l_acc, width=0.35, color=cols, alpha=0.52, hatch="//", edgecolor="#0f172a", linewidth=0.4, label="Late Acc (last 25%)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_map[o[0]] for o in present], rotation=20, ha="right", fontsize=8.0)
    ax.set_ylabel("Held-Out Test Accuracy (%) ↑")
    ax.set_title("Fashion-MNIST Continual (t10k, 5 seeds)", fontweight="bold", fontsize=10.2)
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: ETTh1 held-out future MSE (lower is better)
    ax = axes[1]
    et_mse = [models[o[0]]["etth1_test"]["mean_mse"] for o in present]
    bars = ax.barh(labels[::-1], et_mse[::-1], color=cols[::-1], alpha=0.92, edgecolor="#0f172a", linewidth=0.5)
    for bar, v in zip(bars, et_mse[::-1]):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlabel("Future 6h Sensor MSE ↓")
    ax.set_title("ETTh1 Unseen Future Months (Strict Split)", fontweight="bold", fontsize=10.2)
    ax.set_xlim(0, max(et_mse) * 1.24)
    ax.grid(axis="x", alpha=0.25)

    # Panel 3: Zero-shot OOD transfer to Lagrangian 2-link manipulator
    ax = axes[2]
    arm_late = [models[o[0]]["arm_ood"]["late_mse"] for o in present]
    bars2 = ax.barh(labels[::-1], arm_late[::-1], color=cols[::-1], alpha=0.92, edgecolor="#0f172a", linewidth=0.5)
    for bar, v in zip(bars2, arm_late[::-1]):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Zero-Shot OOD Late MSE ↓")
    ax.set_title("OOD 2-Link Manipulator (80 reg × 5 seeds)", fontweight="bold", fontsize=10.2)
    ax.set_xlim(0, max(arm_late) * 1.25)
    ax.grid(axis="x", alpha=0.25)

    n_total = len(archive)
    n_valid = sum(1 for a in archive if a["valid"])
    n_gem = sum(1 for a in archive if a["origin"] == "gemini_app")
    fig.suptitle(
        f"Zygote v0.9 (Zygote-Evolve) — Symbolic Law Search ({n_valid}/{n_total} valid programs, {n_gem} from Gemini.app) vs 5 Strong Baselines",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Master Pipeline
# ---------------------------------------------------------------------------

def run_v9_evolve(
    results_dir: str | Path = "results",
    cache_dir: str | Path = "data/v9_cache",
    rounds: int = 5,
    use_gemini: bool = True,
    seed: int = 2029,
) -> dict[str, Any]:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Load real public external datasets
    fmnist = load_fashion_mnist_splits(cache_dir=cache_dir)
    etth1 = load_etth1_splits(cache_dir=cache_dir, horizon=6, guard_gap=48)
    print(f"[v9-data] Fashion-MNIST: {fmnist['meta']} | ETTh1: {etth1['meta']}")

    # Strict train / val / held-out test task splits
    fm_train_tasks = make_fmnist_continual_tasks(*fmnist["train"], n_tasks=10, steps_per_task=140, seed=11)
    fm_val_tasks = make_fmnist_continual_tasks(*fmnist["val"], n_tasks=12, steps_per_task=160, seed=22)
    et_tr_x, et_tr_y = etth1["train"]
    et_va_x, et_va_y = etth1["val"]
    et_te_x, et_te_y = etth1["test"]

    # 2. Seed both islands
    archive: list[ProgramEntry] = []
    for island, seeds_list in (("backprop_free", ISLAND_A_SEEDS), ("gradient_allowed", ISLAND_B_SEEDS)):
        print(f"\n[v9-seed] Island `{island}`: evaluating {len(seeds_list)} seeds on train split...")
        for sid, hyp, src in seeds_list:
            e = ProgramEntry(id=sid, island=island, origin="seed", hypothesis=hyp, source=src)
            evaluate_candidate_on_train(e, fm_train_tasks, et_tr_x, et_tr_y)
            archive.append(e)
            print(f"  {sid:26s} | valid={str(e.valid):5s} | nodes={e.ast_nodes:3d} | FM={e.fmnist_train_acc:.3f} late={e.fmnist_train_late:.3f} | ETT={e.etth1_train_mse:.3f} | fit={e.fitness:.4f}")

    # 3. Gen-1: Ingest ALL completed real Gemini.app symbolic candidates from `.gemini-handoff/`
    seen_sources: set[str] = {e.source.strip() for e in archive}
    ingested = ingest_existing_handoff_results(Path(".gemini-handoff"))
    for island in ("backprop_free", "gradient_allowed"):
        gem_list = ingested[island]
        if gem_list:
            print(f"\n[v9-ingest] Island `{island}`: evaluating {len(gem_list)} real Gemini.app Gen-1 program(s)...")
        for j, (hyp, src) in enumerate(gem_list):
            if src.strip() in seen_sources:
                continue
            seen_sources.add(src.strip())
            cid = f"g1_{island[0]}_{j}_gem"
            e = ProgramEntry(id=cid, island=island, origin="gemini_app", hypothesis=hyp, source=src)
            evaluate_candidate_on_train(e, fm_train_tasks, et_tr_x, et_tr_y)
            archive.append(e)
            tag = f"ERR({e.error[:40]})" if not e.valid else f"FM={e.fmnist_train_acc:.3f} late={e.fmnist_train_late:.3f} ETT={e.etth1_train_mse:.3f} fit={e.fitness:.4f}"
            print(f"  {cid:18s} [gemi] nodes={e.ast_nodes:3d} | {tag}")

    # 3b. Gen-2: Single combined Gemini.app dispatch (no queue pileup!)
    if use_gemini:
        elites_a = sorted([e for e in archive if e.island == "backprop_free" and e.valid], key=lambda z: -z.fitness)
        elites_b = sorted([e for e in archive if e.island == "gradient_allowed" and e.valid], key=lambda z: -z.fitness)
        print("\n[v9-gen2] Dispatching 1 combined Gemini.app symbolic mutation request...")
        gen2 = dispatch_combined_gen2_gemini(elites_a, elites_b, workdir=str(Path(".").resolve()), timeout_s=320)
        for island in ("backprop_free", "gradient_allowed"):
            for j, (hyp, src) in enumerate(gen2[island]):
                if src.strip() in seen_sources:
                    continue
                seen_sources.add(src.strip())
                cid = f"g2_{island[0]}_{j}_gem"
                e = ProgramEntry(id=cid, island=island, origin="gemini_app", hypothesis=hyp, source=src)
                evaluate_candidate_on_train(e, fm_train_tasks, et_tr_x, et_tr_y)
                archive.append(e)
                tag = f"ERR({e.error[:40]})" if not e.valid else f"FM={e.fmnist_train_acc:.3f} late={e.fmnist_train_late:.3f} ETT={e.etth1_train_mse:.3f} fit={e.fitness:.4f}"
                print(f"  {cid:18s} [gemi] nodes={e.ast_nodes:3d} | {tag}")

    # 3c. Structural algebraic mutations: 4 diverse variants per island across 3 rounds (24 total, deduped)
    for r_i in range(1, 4):
        for island in ("backprop_free", "gradient_allowed"):
            fb_cands = _fallback_mutations(island, r_i, rng)
            print(f"\n[v9-struct] Round {r_i}/3 Island `{island}`: evaluating {len(fb_cands)} structural variants...")
            for j, (hyp, src) in enumerate(fb_cands):
                if src.strip() in seen_sources:
                    continue
                seen_sources.add(src.strip())
                cid = f"r{r_i}_{island[0]}_{j}_fb"
                e = ProgramEntry(id=cid, island=island, origin="structural_fallback", hypothesis=hyp, source=src)
                evaluate_candidate_on_train(e, fm_train_tasks, et_tr_x, et_tr_y)
                archive.append(e)
                tag = f"ERR({e.error[:40]})" if not e.valid else f"FM={e.fmnist_train_acc:.3f} late={e.fmnist_train_late:.3f} ETT={e.etth1_train_mse:.3f} fit={e.fitness:.4f}"
                print(f"  {cid:18s} [stru] nodes={e.ast_nodes:3d} | {tag}")

    # 4. Select top-4 train elites per island -> pick 1 champion per island STRICTLY on `val`!
    champions: dict[str, ProgramEntry] = {}
    for island in ("backprop_free", "gradient_allowed"):
        top_train = sorted([e for e in archive if e.island == island and e.valid], key=lambda z: -z.fitness)[:4]
        best_val = None
        for e in top_train:
            fn, _ = compile_candidate(e.source, island)
            fm_v = eval_on_fmnist_stream(fn, island, fm_val_tasks, d_hid=64, seed=7, timeout_s=15)
            et_v = eval_on_etth1_stream(fn, island, et_va_x, et_va_y, d_hid=64, seed=7, timeout_s=15, max_steps=2000, feedback_delay=6)
            vs = _compute_combined_fitness(fm_v["mean_acc"], fm_v["late_acc"], et_v["mean_mse"], 0)
            e.val_score = vs
            e.val_metrics = {"fmnist_mean": round(fm_v["mean_acc"], 4), "fmnist_late": round(fm_v["late_acc"], 4), "etth1_mse": round(et_v["mean_mse"], 4)}
            if best_val is None or vs > best_val.val_score:  # type: ignore[operator]
                best_val = e
        assert best_val is not None
        champions[island] = best_val
        print(f"\n[v9-champ] Island `{island}` val winner: `{best_val.id}` ({best_val.origin}, nodes={best_val.ast_nodes}, val={best_val.val_score:.4f})")

    # 5. Fairly sweep all 5 strong baselines on `val` ONLY
    tuned = tune_v9_baselines(fm_val_tasks, et_va_x, et_va_y)

    # 6. ONE-SHOT Final Evaluation on completely UNSEEN held-out test sets + OOD 2-link arm
    eval_specs: list[tuple[str, Any, str]] = [
        ("island_a_evolved", compile_candidate(champions["backprop_free"].source, "backprop_free")[0], "backprop_free"),
        ("island_b_evolved", compile_candidate(champions["gradient_allowed"].source, "gradient_allowed")[0], "gradient_allowed"),
        ("tuned_adam", make_adam_fn(lr=tuned["adam"]["lr"]), "gradient_allowed"),
        ("tuned_fast_rmsprop", make_fast_rmsprop_fn(lr=tuned["fast_rmsprop"]["lr"], beta2=tuned["fast_rmsprop"]["beta2"]), "gradient_allowed"),
        ("tuned_lion", make_lion_fn(lr=tuned["lion"]["lr"], beta1=tuned["lion"]["beta1"], beta2=tuned["lion"]["beta2"]), "gradient_allowed"),
        ("tuned_cbp", make_cbp_fn(lr=tuned["cbp"]["lr"], replacement_rate=tuned["cbp"]["replacement_rate"]), "gradient_allowed"),
        ("frozen_rf_nlms", make_frozen_rf_nlms_fn(lr=tuned["frozen_rf_nlms"]["lr"]), "backprop_free"),
    ]

    print("\n[v9-final] Running ONE-SHOT held-out test evaluation (Fashion-MNIST t10k 25t×5s, ETTh1 future, OOD 2-link arm)...")
    final_models: dict[str, Any] = {}
    test_seeds = (201, 202, 203, 204, 205)
    for name, fn, island in eval_specs:
        # Held-out Fashion-MNIST t10k (5 unseen task seeds x 25 continual tasks)
        fm_means, fm_lates, fm_early, fm_ret = [], [], [], []
        for s in test_seeds:
            t_tasks = make_fmnist_continual_tasks(*fmnist["test"], n_tasks=25, steps_per_task=180, seed=s)
            r = eval_on_fmnist_stream(fn, island, t_tasks, d_hid=64, seed=s, timeout_s=30)
            fm_means.append(r["mean_acc"])
            fm_lates.append(r["late_acc"])
            fm_early.append(r["early_acc"])
            fm_ret.append(r["retention"])

        # Held-out future ETTh1 (strict chronological future ~6 months, strict causal feedback_delay=6)
        et_r = eval_on_etth1_stream(fn, island, et_te_x, et_te_y, d_hid=64, seed=201, timeout_s=30, max_steps=4300, feedback_delay=6)

        # Zero-shot OOD transfer to Lagrangian 2-link manipulator (80 regimes x 5 seeds)
        arm_r = eval_on_robot_arm_ood(fn, island, n_regimes=80, steps_per_regime=75, seeds=(301, 302, 303, 304, 305), d_hid=64)

        final_models[name] = {
            "island": island,
            "fmnist_test": {
                "mean_acc": round(float(np.mean(fm_means)), 4),
                "mean_acc_std": round(float(np.std(fm_means)), 4),
                "early_acc": round(float(np.mean(fm_early)), 4),
                "late_acc": round(float(np.mean(fm_lates)), 4),
                "late_acc_std": round(float(np.std(fm_lates)), 4),
                "retention": round(float(np.mean(fm_ret)), 4),
            },
            "etth1_test": {
                "mean_mse": round(et_r["mean_mse"], 4),
                "mean_mae": round(et_r["mean_mae"], 4),
                "early_mse": round(et_r["early_mse"], 4),
                "late_mse": round(et_r["late_mse"], 4),
            },
            "arm_ood": {
                "mean_mse": round(arm_r["mean_mse"], 4),
                "late_mse": round(arm_r["late_mse"], 4),
                "late_mse_std": round(arm_r["late_mse_std"], 4),
            },
        }
        fm_m = final_models[name]["fmnist_test"]
        print(
            f"  {name:20s} | FMNIST mean={100*fm_m['mean_acc']:.2f}% late={100*fm_m['late_acc']:.2f}% (ret={100*fm_m['retention']:+.1f}%) | "
            f"ETTh1 MSE={et_r['mean_mse']:.4f} MAE={et_r['mean_mae']:.4f} | "
            f"ArmOOD late={arm_r['late_mse']:.4f}±{arm_r['late_mse_std']:.4f}"
        )

    # 7. Automatic component ablation on both champions (`fast2` zeroed vs intact, and vs seed)
    print("\n[v9-ablation] Running component ablations on held-out test benchmarks...")
    ablation_study: dict[str, Any] = {}
    for island, label, seed_id in (
        ("backprop_free", "island_a", "seed_a_fa_nlms"),
        ("gradient_allowed", "island_b", "seed_b_fast_rms"),
    ):
        champ = champions[island]
        raw_fn, _ = compile_candidate(champ.source, island)
        if island == "backprop_free":
            def _no_fast(state, x, pre, h, pred, err, B_fb, aux, _f=raw_fn):
                _f(state, x, pre, h, pred, err, B_fb, aux)
                aux["fast2"].fill(0.0)
        else:
            def _no_fast(params, grads, opt_state, step, x, h, pre, err, aux, _f=raw_fn):
                _f(params, grads, opt_state, step, x, h, pre, err, aux)
                aux["fast2"].fill(0.0)

        seed_entry = next(e for e in archive if e.id == seed_id)
        seed_fn, _ = compile_candidate(seed_entry.source, island)

        row_res: dict[str, Any] = {}
        for var_name, vfn in (("champion_full", raw_fn), ("champion_no_fast2", _no_fast), (seed_id, seed_fn)):
            t_tasks = make_fmnist_continual_tasks(*fmnist["test"], n_tasks=25, steps_per_task=180, seed=201)
            fm_ab = eval_on_fmnist_stream(vfn, island, t_tasks, d_hid=64, seed=201, timeout_s=30)
            et_ab = eval_on_etth1_stream(vfn, island, et_te_x, et_te_y, d_hid=64, seed=201, timeout_s=30, max_steps=4300, feedback_delay=6)
            row_res[var_name] = {
                "fmnist_mean": round(fm_ab["mean_acc"], 4),
                "fmnist_late": round(fm_ab["late_acc"], 4),
                "etth1_mse": round(et_ab["mean_mse"], 4),
            }
            print(f"  {label} | {var_name:22s} | FM={100*fm_ab['mean_acc']:.2f}% (late {100*fm_ab['late_acc']:.2f}%) | ETT={et_ab['mean_mse']:.4f}")
        ablation_study[label] = row_res

    # Frozen snapshot of original v0.9 archive is preserved in `v9_evolve_archive_v09_frozen.json`
    # so re-running evolution never overwrites the historical causality-audit archive.
    arch_dicts = [e.to_dict() for e in archive]
    (out_dir / "v9_evolve_archive_latest.json").write_text(
        json.dumps({"schema_version": "v9_evolve_archive", "total": len(arch_dicts), "entries": arch_dicts}, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "schema_version": "v9_metrics",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "datasets": {"fmnist": fmnist["meta"], "etth1": etth1["meta"]},
        "search_summary": {
            "rounds": rounds,
            "total_evaluated": len(arch_dicts),
            "valid_count": sum(1 for a in arch_dicts if a["valid"]),
            "gemini_count": sum(1 for a in arch_dicts if a["origin"] == "gemini_app"),
            "fallback_count": sum(1 for a in arch_dicts if a["origin"] == "structural_fallback"),
            "seed_count": sum(1 for a in arch_dicts if a["origin"] == "seed"),
        },
        "champions": {k: v.to_dict() for k, v in champions.items()},
        "val_tuned_baselines": tuned,
        "final_test": {"models": final_models},
        "ablation_study": ablation_study,
    }
    (out_dir / "v9_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _plot_v9_summary(metrics, arch_dicts, out_dir / "v9_symbolic_discovery.png")
    print(f"\n[v9] Done in {metrics['elapsed_s']:.1f}s -> results/v9_metrics.json, v9_evolve_archive.json, v9_symbolic_discovery.png")
    return metrics


def run_v9_causality_audit(
    results_dir: str | Path = "results",
    cache_dir: str | Path = "data/v9_cache",
    test_seeds: tuple[int, ...] = (201, 202, 203, 204, 205),
) -> dict[str, Any]:
    """Post-v0.9 Causality Audit (`v0.9.1`): 5-seed comparison of `delay=0` (leaky) vs `delay=6` (strict causal) on ETTh1."""
    out_dir = Path(results_dir)
    etth1 = load_etth1_splits(cache_dir=cache_dir, horizon=6, guard_gap=48)
    fmnist = load_fashion_mnist_splits(cache_dir=cache_dir)
    fm_val_tasks = make_fmnist_continual_tasks(*fmnist["val"], n_tasks=12, steps_per_task=160, seed=22)
    et_va_x, et_va_y = etth1["val"]
    et_te_x, et_te_y = etth1["test"]

    frozen_arc = out_dir / "v9_evolve_archive_v09_frozen.json"
    arc_path = frozen_arc if frozen_arc.exists() else (out_dir / "v9_evolve_archive.json")
    archive_data = json.loads(arc_path.read_text(encoding="utf-8"))
    v9_metrics = json.loads((out_dir / "v9_metrics.json").read_text(encoding="utf-8"))
    entries = [e for e in archive_data["entries"] if e.get("valid")]

    # 1. Re-score ALL valid archived programs on `val` under strict causal `feedback_delay=6`
    causal_val_best: dict[str, dict[str, Any]] = {}
    for island in ("backprop_free", "gradient_allowed"):
        best_row = None
        for e in entries:
            if e["island"] != island:
                continue
            fn, _ = compile_candidate(e["source"], island)
            try:
                et_v = eval_on_etth1_stream(fn, island, et_va_x, et_va_y, d_hid=64, seed=7, timeout_s=15, max_steps=2000, feedback_delay=6)
                fm_v = eval_on_fmnist_stream(fn, island, fm_val_tasks, d_hid=64, seed=7, timeout_s=15)
            except Exception:  # noqa: BLE001
                continue
            score = _compute_combined_fitness(fm_v["mean_acc"], fm_v["late_acc"], et_v["mean_mse"], 0)
            row = {
                "id": e["id"],
                "origin": e["origin"],
                "hypothesis": e["hypothesis"],
                "source": e["source"],
                "val_score_causal": round(score, 4),
                "val_etth1_mse_d6": round(et_v["mean_mse"], 4),
                "val_fmnist_mean": round(fm_v["mean_acc"], 4),
            }
            if best_row is None or score > best_row["val_score_causal"]:
                best_row = row
        assert best_row is not None
        causal_val_best[island] = best_row
        print(f"[v9.1-audit] Causal val winner ({island}): {best_row['id']} ({best_row['origin']}) val_ETT_d6={best_row['val_etth1_mse_d6']:.4f} val_FM={100*best_row['val_fmnist_mean']:.2f}%")

    # 2. Fairly re-tune baselines on `val` under strict causal `feedback_delay=6`
    tuned_causal = tune_v9_baselines(fm_val_tasks, et_va_x, et_va_y)

    # 3. Reference non-neural baselines (persistence, diagnostic 1h-lag leak, causal Online RLS)
    refs_d6 = eval_etth1_reference_baselines(et_te_x, et_te_y, feedback_delay=6, max_steps=4300)
    refs_d0 = eval_etth1_reference_baselines(et_te_x, et_te_y, feedback_delay=0, max_steps=4300)

    # 4. Head-to-head 5-seed ETTh1 test (`max_steps=4300`, `seeds=201..205`): delay=0 vs delay=6
    old_a = v9_metrics["champions"]["backprop_free"]
    old_b = v9_metrics["champions"]["gradient_allowed"]
    old_a_fn = compile_candidate(old_a["source"], "backprop_free")[0]

    def _old_a_no_fast2(state, x, pre, h, pred, err, B_fb, aux):
        old_a_fn(state, x, pre, h, pred, err, B_fb, aux)
        aux["fast2"].fill(0.0)

    specs: list[tuple[str, str, Any, str]] = [
        ("v9_champ_a_leaky_sel", f"v0.9 Island A ({old_a['id']})", old_a_fn, "backprop_free"),
        ("v9_champ_a_no_fast2", f"v0.9 Island A (no fast2)", _old_a_no_fast2, "backprop_free"),
        ("v9_champ_b_leaky_sel", f"v0.9 Island B ({old_b['id']})", compile_candidate(old_b["source"], "gradient_allowed")[0], "gradient_allowed"),
        ("v9_1_causal_champ_a", f"Causal Island A ({causal_val_best['backprop_free']['id']})", compile_candidate(causal_val_best["backprop_free"]["source"], "backprop_free")[0], "backprop_free"),
        ("v9_1_causal_champ_b", f"Causal Island B ({causal_val_best['gradient_allowed']['id']})", compile_candidate(causal_val_best["gradient_allowed"]["source"], "gradient_allowed")[0], "gradient_allowed"),
        ("tuned_cbp_causal", "Tuned CBP (Nat'24)", make_cbp_fn(lr=tuned_causal["cbp"]["lr"], replacement_rate=tuned_causal["cbp"]["replacement_rate"]), "gradient_allowed"),
        ("tuned_adam_causal", "Tuned Adam", make_adam_fn(lr=tuned_causal["adam"]["lr"]), "gradient_allowed"),
        ("tuned_fast_rmsprop_causal", "Tuned Fast RMSProp", make_fast_rmsprop_fn(lr=tuned_causal["fast_rmsprop"]["lr"], beta2=tuned_causal["fast_rmsprop"]["beta2"]), "gradient_allowed"),
        ("tuned_lion_causal", "Tuned Lion", make_lion_fn(lr=tuned_causal["lion"]["lr"], beta1=tuned_causal["lion"]["beta1"], beta2=tuned_causal["lion"]["beta2"]), "gradient_allowed"),
        ("frozen_rf_nlms_causal", "Frozen RF+NLMS (0-BP)", make_frozen_rf_nlms_fn(lr=tuned_causal["frozen_rf_nlms"]["lr"]), "backprop_free"),
    ]

    comparison: dict[str, Any] = {}
    for key, label, fn, isl in specs:
        d0_mses, d0_maes, d6_mses, d6_maes = [], [], [], []
        for s in test_seeds:
            r0 = eval_on_etth1_stream(fn, isl, et_te_x, et_te_y, d_hid=64, seed=s, timeout_s=30, max_steps=4300, feedback_delay=0)
            r6 = eval_on_etth1_stream(fn, isl, et_te_x, et_te_y, d_hid=64, seed=s, timeout_s=30, max_steps=4300, feedback_delay=6)
            d0_mses.append(r0["mean_mse"]); d0_maes.append(r0["mean_mae"])
            d6_mses.append(r6["mean_mse"]); d6_maes.append(r6["mean_mae"])
        m0, s0 = float(np.mean(d0_mses)), float(np.std(d0_mses))
        m6, s6 = float(np.mean(d6_mses)), float(np.std(d6_mses))
        comparison[key] = {
            "label": label,
            "island": isl,
            "delay0_mse": round(m0, 4),
            "delay0_mse_std": round(s0, 4),
            "delay0_mae": round(float(np.mean(d0_maes)), 4),
            "delay6_mse": round(m6, 4),
            "delay6_mse_std": round(s6, 4),
            "delay6_mae": round(float(np.mean(d6_maes)), 4),
            "collapse_ratio": round(m6 / max(m0, 1e-8), 2),
        }
        print(f"  {label:38s} | delay=0: {m0:.4f}±{s0:.4f} | delay=6: {m6:.4f}±{s6:.4f} ({m6/m0:.2f}x)")

    audit = {
        "schema_version": "v9_1_causality_audit",
        "horizon_h": 6,
        "test_steps": 4300,
        "test_seeds": list(test_seeds),
        "reference_baselines": {
            "causal_6h_persistence_mse": round(refs_d6["causal_6h_persistence"]["mean_mse"], 4),
            "diagnostic_leaked_1h_lag_mse": round(refs_d6["diagnostic_leaked_1h_lag"]["mean_mse"], 4),
            "online_linear_rls_delay0_mse": round(refs_d0["online_linear_rls"]["mean_mse"], 4),
            "online_linear_rls_delay6_mse": round(refs_d6["online_linear_rls"]["mean_mse"], 4),
        },
        "causal_val_reselected": {k: {kk: vv for kk, vv in v.items() if kk != "source"} for k, v in causal_val_best.items()},
        "causal_val_tuned_baselines": tuned_causal,
        "etth1_test_comparison": comparison,
    }
    (out_dir / "v9_1_causality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Crisp before-vs-after audit plot (5-seed mean ± std)
    plot_keys = [
        ("v9_champ_a_leaky_sel", "v0.9 Island A\n(g1_b_3_gem, 0-BP)"),
        ("v9_champ_a_no_fast2", "v0.9 Island A\n(no fast2 ablation)"),
        ("v9_1_causal_champ_a", f"Causal Island A\n({causal_val_best['backprop_free']['id']}, 0-BP)"),
        ("v9_1_causal_champ_b", f"Causal Island B\n({causal_val_best['gradient_allowed']['id']}, Grad)"),
        ("tuned_fast_rmsprop_causal", "Fast RMSProp\n(val-tuned)"),
        ("tuned_adam_causal", "Standard Adam\n(val-tuned)"),
        ("tuned_cbp_causal", "Continual BP\n(Nat'24, val-tuned)"),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 5.8), facecolor="#ffffff")
    y_pos = np.arange(len(plot_keys) + 1)
    d0_vals = [comparison[k]["delay0_mse"] for k, _ in plot_keys] + [audit["reference_baselines"]["online_linear_rls_delay0_mse"]]
    d6_vals = [comparison[k]["delay6_mse"] for k, _ in plot_keys] + [audit["reference_baselines"]["online_linear_rls_delay6_mse"]]
    d6_stds = [comparison[k]["delay6_mse_std"] for k, _ in plot_keys] + [0.0]
    y_labels = [lbl for _, lbl in plot_keys] + ["Online Linear RLS\n(Causal Linear)"]
    ax.barh(y_pos + 0.18, d0_vals, height=0.34, color="#94a3b8", alpha=0.85, label="Original delay=0 (leaky immediate target)")
    ax.barh(y_pos - 0.18, d6_vals, xerr=d6_stds, height=0.34, color="#0f172a", alpha=0.92, capsize=2.5, label="Strict causal delay=6 (5-seed mean ± std)")
    ax.axvline(audit["reference_baselines"]["diagnostic_leaked_1h_lag_mse"], color="#dc2626", linestyle="--", linewidth=1.2, label=f"Leaked 1h-lag floor ({audit['reference_baselines']['diagnostic_leaked_1h_lag_mse']:.3f})")
    ax.axvline(audit["reference_baselines"]["causal_6h_persistence_mse"], color="#d97706", linestyle=":", linewidth=1.3, label=f"Causal 6h persistence ({audit['reference_baselines']['causal_6h_persistence_mse']:.2f})")
    for yi, (v0, v6, sd6) in enumerate(zip(d0_vals, d6_vals, d6_stds)):
        ax.text(v0 + 0.04, yi + 0.18, f"{v0:.3f}", va="center", fontsize=8.0, color="#475569")
        lbl6 = f"{v6:.3f}±{sd6:.2f}" if sd6 > 0.005 else f"{v6:.3f}"
        ax.text(v6 + sd6 + 0.05, yi - 0.18, lbl6, va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlabel("ETTh1 Unseen Future 6h MSE ↓ (5 seeds, lower is better)")
    ax.set_title("Post-v0.9 Causality Audit (5-Seed): How delay=0 Inverted Online Rule Rankings on ETTh1", fontweight="bold", fontsize=10.8)
    ax.set_xlim(0, max(max(d6_vals), audit["reference_baselines"]["causal_6h_persistence_mse"]) * 1.24)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.8)
    plt.tight_layout()
    fig.savefig(out_dir / "v9_1_causality_audit.png", dpi=150)
    plt.close(fig)
    print(f"[v9.1-audit] Saved {out_dir / 'v9_1_causality_audit.json'} & v9_1_causality_audit.png")
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zygote v0.9 (Zygote-Evolve) symbolic law evolution.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--cache-dir", type=str, default="data/v9_cache")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--no-gemini", action="store_true")
    parser.add_argument("--audit-causality", action="store_true", help="Run Post-v0.9 delay=0 vs delay=6 causality audit.")
    args = parser.parse_args(argv)
    if args.audit_causality:
        run_v9_causality_audit(results_dir=args.results_dir, cache_dir=args.cache_dir)
        return 0
    run_v9_evolve(
        results_dir=args.results_dir,
        cache_dir=args.cache_dir,
        rounds=args.rounds,
        use_gemini=not args.no_gemini,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
