"""Zygote v0.8 (`ZygoteSeq`) end-to-end runner, Sep-CMA-ES DNA evolution & plotting.

CLI usage:
    python -m zygote.v8_runner --results-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .v7_real_stream import CTX_LEN as V7_CTX_LEN, D_CTX as V7_D_CTX, VOCAB, _ZygoteV7ByteModel, _encode_ctx_hash
from .v8_baselines import AdaptivePPMByteLM, OnlineAdamSharedMLP, OnlineBackpropGRU
from .v8_seq import (
    D_V8_SEQ,
    ZygoteSeq,
    _build_fixed_assoc_projections,
    build_multidomain_stream,
    decode_v8_dna,
    default_v8_genome_z,
    dna_byte_size,
    format_v8_dna_equation,
    load_v8_corpora,
    mine_binding_mutation_cases,
    mine_real_induction_cases,
    split_disjoint_corpora,
)


class _V7ShortWindowAdapter:
    """Exact `v0.7` 4-byte short-window model wrapped into the `v0.8` streaming API."""

    def __init__(self, proj_table: np.ndarray, seed: int = 0) -> None:
        self.proj_table = proj_table
        self.m = _ZygoteV7ByteModel(lr_out=1.8, lr_fast=1.5, fast_decay=0.04, lr_fa=0.10, seed=seed)
        self.reset_state()

    def reset_state(self) -> None:
        self.win = [0, 0, 0, 0]

    def state_memory_bytes(self) -> int:
        return int(self.m.W_in.nbytes + self.m.b_in.nbytes + self.m.W_slow.nbytes + self.m.W_fast.nbytes)

    def step_byte(self, prev_b: int, target_b: int, learn: bool = True) -> tuple[float, int, np.ndarray]:
        self.win.pop(0)
        self.win.append(int(prev_b))
        x = _encode_ctx_hash((self.win[0], self.win[1], self.win[2], self.win[3]), self.proj_table)
        h = np.maximum(0.0, x @ self.m.W_in + self.m.b_in)
        hn = float(np.linalg.norm(h))
        if hn > 1e-6:
            h = h / hn
        logits = h @ (self.m.W_slow + self.m.W_fast)
        lg = logits - float(np.max(logits))
        ex = np.exp(lg)
        probs = (ex / (float(np.sum(ex)) + 1e-12)).astype(np.float32)
        pred_b = int(np.argmax(probs))
        bpb = self.m.step(x, target_b, learn=learn)
        return bpb, pred_b, probs


def _eval_stream(
    model: Any,
    segs: list[tuple[str, bytes]],
    learn: bool = True,
    record_switch: bool = False,
) -> dict[str, Any]:
    """Run streaming byte-by-byte prediction over `segs` and return BPB / curves / latency."""
    all_bpb: list[float] = []
    by_dom: dict[str, list[float]] = {}
    rec256: list[np.ndarray] = []
    t_start = time.perf_counter()
    n_bytes = 0

    for s_idx, (dom, chunk) in enumerate(segs):
        by_dom.setdefault(dom, [])
        seq_b: list[float] = []
        for t in range(1, len(chunk)):
            bpb, _, _ = model.step_byte(chunk[t - 1], chunk[t], learn=learn)
            seq_b.append(bpb)
            all_bpb.append(bpb)
            by_dom[dom].append(bpb)
            n_bytes += 1
        if record_switch and s_idx > 0 and len(seq_b) >= 256:
            rec256.append(np.asarray(seq_b[:256], dtype=np.float32))

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    out: dict[str, Any] = {
        "overall_bpb": float(np.mean(all_bpb)),
        "by_domain_bpb": {d: float(np.mean(v)) for d, v in by_dom.items()},
        "step_ms": float(elapsed_ms / max(n_bytes, 1)),
        "n_bytes": n_bytes,
        "mem_bytes": int(model.state_memory_bytes()),
    }
    if rec256:
        rc = np.stack(rec256, axis=0).mean(axis=0)
        out["recovery_256b"] = rc
    return out


def _evolve_zygote_seq_dna(
    train_corpora: dict[str, bytes],
    val_corpora: dict[str, bytes],
    assoc_basis: dict[str, Any],
    pop_size: int = 12,
    generations: int = 10,
    seed: int = 2028,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Sep-CMA-ES outer evolution of `ZygoteSeq` `128 B` DNA strictly on `train` split."""
    z_mean = default_v8_genome_z().copy()
    z_std = np.full(D_V8_SEQ, 0.55, dtype=np.float32)
    rng = np.random.default_rng(seed)

    # Compact fast multi-domain train slices (strictly inside train split!)
    tr_segs = build_multidomain_stream(train_corpora, seg_len=480, offset_idx=0, n_rounds=1)
    tr_segs_2 = build_multidomain_stream(train_corpora, seg_len=480, offset_idx=1, n_rounds=1)

    def _fitness(z: np.ndarray) -> float:
        dna = decode_v8_dna(z)
        m1 = ZygoteSeq(dna=dna, use_assoc=True, seed=0, shared_assoc_basis=assoc_basis)
        r1 = _eval_stream(m1, tr_segs, learn=True, record_switch=False)
        m2 = ZygoteSeq(dna=dna, use_assoc=True, seed=1, shared_assoc_basis=assoc_basis)
        r2 = _eval_stream(m2, tr_segs_2, learn=True, record_switch=False)
        return -0.5 * (r1["overall_bpb"] + r2["overall_bpb"])

    # Baseline default DNA
    best_z = z_mean.copy()
    best_fit = _fitness(best_z)
    history: list[dict[str, float]] = []
    print(f"[v8-evo] Starting Sep-CMA-ES ({D_V8_SEQ} genes = {dna_byte_size()} B), default train BPB={-best_fit:.3f}")

    mu = max(2, pop_size // 3)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = (weights / weights.sum()).astype(np.float32)

    for gen in range(generations):
        t0 = time.perf_counter()
        eps = rng.normal(0.0, 1.0, size=(pop_size, D_V8_SEQ)).astype(np.float32)
        cands = z_mean[None, :] + z_std[None, :] * eps
        cands[0] = best_z  # elitism
        fits = np.array([_fitness(cands[i]) for i in range(pop_size)], dtype=np.float32)
        order = np.argsort(-fits)
        elites = cands[order[:mu]]
        new_mean = (weights[:, None] * elites).sum(axis=0)
        # Rank-mu diagonal variance update (damped Sep-CMA-ES)
        diff = elites - z_mean[None, :]
        new_var = (weights[:, None] * (diff * diff)).sum(axis=0)
        z_std = np.clip(0.75 * z_std + 0.25 * np.sqrt(new_var + 1e-4), 0.12, 1.25).astype(np.float32)
        z_mean = (0.30 * z_mean + 0.70 * new_mean).astype(np.float32)

        if float(fits[order[0]]) > best_fit:
            best_fit = float(fits[order[0]])
            best_z = cands[order[0]].copy()

        dt = time.perf_counter() - t0
        history.append(
            {
                "gen": gen,
                "best_bpb": round(float(-best_fit), 4),
                "mean_bpb": round(float(-fits.mean()), 4),
                "elapsed_s": round(dt, 2),
            }
        )
        print(f"  gen {gen:02d} | best train BPB={-best_fit:.3f} | mean={-fits.mean():.3f} | {dt:.1f}s")

    # Select between best elite and ES mean strictly on `val` split
    val_segs = build_multidomain_stream(val_corpora, seg_len=768, offset_idx=0, n_rounds=1)
    b_best = _eval_stream(ZygoteSeq(dna=decode_v8_dna(best_z), use_assoc=True, seed=7, shared_assoc_basis=assoc_basis), val_segs)["overall_bpb"]
    b_mean = _eval_stream(ZygoteSeq(dna=decode_v8_dna(z_mean), use_assoc=True, seed=7, shared_assoc_basis=assoc_basis), val_segs)["overall_bpb"]
    chosen_z = best_z if b_best <= b_mean else z_mean
    print(f"[v8-evo] Val selection: best_elite={b_best:.3f} vs es_mean={b_mean:.3f} -> {'best_elite' if b_best <= b_mean else 'es_mean'}")
    return chosen_z, history


def _tune_baselines_on_val(
    val_corpora: dict[str, bytes],
    taus: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Fair hyperparameter sweeps for `OnlineBackpropGRU`, `OnlineAdamSharedMLP`, `AdaptivePPMByteLM` on `val`."""
    val_segs = build_multidomain_stream(val_corpora, seg_len=768, offset_idx=0, n_rounds=1)

    # 1. OnlineAdamSharedMLP lr
    best_mlp_lr, best_mlp_bpb = 0.008, 99.0
    for lr in (0.003, 0.006, 0.012, 0.025):
        m = OnlineAdamSharedMLP(lr=lr, taus=taus, seed=0)
        b = _eval_stream(m, val_segs, learn=True)["overall_bpb"]
        if b < best_mlp_bpb:
            best_mlp_bpb, best_mlp_lr = b, lr

    # 2. OnlineBackpropGRU lr (real truncated BPTT=12, update_every=4)
    best_gru_lr, best_gru_bpb = 0.008, 99.0
    for lr in (0.004, 0.008, 0.016, 0.03):
        m = OnlineBackpropGRU(d_emb=32, d_hid=96, lr=lr, bptt_len=12, update_every=4, seed=0)
        b = _eval_stream(m, val_segs, learn=True)["overall_bpb"]
        if b < best_gru_bpb:
            best_gru_bpb, best_gru_lr = b, lr

    # 3. AdaptivePPMByteLM decay
    best_ppm_decay, best_ppm_bpb = 0.999, 99.0
    for dec in (0.985, 0.995, 0.999, 1.0):
        m = AdaptivePPMByteLM(max_order=5, decay=dec)
        b = _eval_stream(m, val_segs, learn=True)["overall_bpb"]
        if b < best_ppm_bpb:
            best_ppm_bpb, best_ppm_decay = b, dec

    print(
        f"[v8-tune] Val-tuned: MLP lr={best_mlp_lr} ({best_mlp_bpb:.3f}) | "
        f"GRU lr={best_gru_lr} ({best_gru_bpb:.3f}) | PPM5 decay={best_ppm_decay} ({best_ppm_bpb:.3f})"
    )
    return {
        "mlp_lr": best_mlp_lr,
        "mlp_val_bpb": round(best_mlp_bpb, 4),
        "gru_lr": best_gru_lr,
        "gru_val_bpb": round(best_gru_bpb, 4),
        "ppm_decay": best_ppm_decay,
        "ppm_val_bpb": round(best_ppm_bpb, 4),
    }


def _eval_induction_cases(
    cases: list[dict[str, Any]],
    dna: dict[str, float],
    assoc_basis: dict[str, Any],
    tuned: dict[str, Any],
    v7_proj: np.ndarray,
    spans: tuple[int, ...] = (64, 256, 512),
) -> dict[str, Any]:
    """Eval B: long-range real identifier/phrase repetition (`L = 64, 256, 512` bytes)."""
    taus = (dna["tau_0"], dna["tau_1"], dna["tau_2"], dna["tau_3"])
    model_keys = (
        "zygote_v8_seq",
        "zygote_v8_no_assoc",
        "online_backprop_gru",
        "online_adam_mlp",
        "adaptive_ppm5",
        "zygote_v7_short4b",
    )
    stats: dict[str, dict[int, dict[str, list[float]]]] = {
        k: {sp: {"bpb": [], "hit": []} for sp in spans} for k in model_keys
    }

    for idx, c in enumerate(cases):
        stream: bytes = c["stream"]
        eval_set = set(c["eval_positions"])
        sp = int(c["target_span"])
        mods = {
            "zygote_v8_seq": ZygoteSeq(dna=dna, use_assoc=True, seed=idx, shared_assoc_basis=assoc_basis),
            "zygote_v8_no_assoc": ZygoteSeq(dna=dna, use_assoc=False, seed=idx, shared_assoc_basis=assoc_basis),
            # Fair 1-shot rebind: update_every=1 so GRU always gets to step on the mutation byte before learn=False probe
            "online_backprop_gru": OnlineBackpropGRU(d_emb=32, d_hid=96, lr=tuned["gru_lr"], bptt_len=12, update_every=1, seed=idx),
            "online_adam_mlp": OnlineAdamSharedMLP(lr=tuned["mlp_lr"], taus=taus, seed=idx),
            "adaptive_ppm5": AdaptivePPMByteLM(max_order=5, decay=tuned["ppm_decay"]),
            "zygote_v7_short4b": _V7ShortWindowAdapter(v7_proj, seed=idx),
        }
        for t in range(1, len(stream)):
            prev_b, target_b = stream[t - 1], stream[t]
            is_eval = t in eval_set
            for k, mod in mods.items():
                bpb, pred_b, _ = mod.step_byte(prev_b, target_b, learn=True)
                if is_eval:
                    stats[k][sp]["bpb"].append(bpb)
                    stats[k][sp]["hit"].append(1.0 if pred_b == target_b else 0.0)

    out: dict[str, Any] = {"n_cases": len(cases), "spans": list(spans), "models": {}}
    for k in model_keys:
        out["models"][k] = {}
        for sp in spans:
            bs = stats[k][sp]["bpb"]
            hs = stats[k][sp]["hit"]
            out["models"][k][str(sp)] = {
                "cond_bpb": round(float(np.mean(bs)) if bs else 0.0, 4),
                "top1_acc": round(float(np.mean(hs)) if hs else 0.0, 4),
                "n_bytes": len(bs),
            }
        # Aggregate overall across all spans
        all_b = [v for sp in spans for v in stats[k][sp]["bpb"]]
        all_h = [v for sp in spans for v in stats[k][sp]["hit"]]
        out["models"][k]["all"] = {
            "cond_bpb": round(float(np.mean(all_b)) if all_b else 0.0, 4),
            "top1_acc": round(float(np.mean(all_h)) if all_h else 0.0, 4),
        }
    return out


def _eval_mutation_cases(
    cases: list[dict[str, Any]],
    dna: dict[str, float],
    assoc_basis: dict[str, Any],
    tuned: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate surprise (`mut_bpb`) and genuine 1-shot post-mutation rebinding on real 4B cues."""
    taus = (dna["tau_0"], dna["tau_1"], dna["tau_2"], dna["tau_3"])
    model_keys = ("zygote_v8_seq", "zygote_v8_no_assoc", "online_backprop_gru", "online_adam_mlp", "adaptive_ppm5")
    acc: dict[str, dict[str, list[float]]] = {
        k: {
            "mut_bpb": [],
            "rebind_bpb": [],
            "rebind_p_new": [],
            "rebind_p_old": [],
            "rebind_win": [],
        }
        for k in model_keys
    }
    for idx, c in enumerate(cases):
        stream: bytes = c["stream"]
        m_pos = int(c["mut_pos"])
        b_old = int(c["old_byte"])
        b_new = int(c["new_byte"])
        cue_bytes = stream[m_pos - 4 : m_pos]
        mods = {
            "zygote_v8_seq": ZygoteSeq(dna=dna, use_assoc=True, seed=idx, shared_assoc_basis=assoc_basis),
            "zygote_v8_no_assoc": ZygoteSeq(dna=dna, use_assoc=False, seed=idx, shared_assoc_basis=assoc_basis),
            # Fair 1-shot rebind: update_every=1 so GRU always gets to step on the mutation byte before learn=False probe
            "online_backprop_gru": OnlineBackpropGRU(d_emb=32, d_hid=96, lr=tuned["gru_lr"], bptt_len=12, update_every=1, seed=idx),
            "online_adam_mlp": OnlineAdamSharedMLP(lr=tuned["mlp_lr"], taus=taus, seed=idx),
            "adaptive_ppm5": AdaptivePPMByteLM(max_order=5, decay=tuned["ppm_decay"]),
        }
        for t in range(1, m_pos + 1):
            prev_b, target_b = stream[t - 1], stream[t]
            for k, mod in mods.items():
                bpb, _, _ = mod.step_byte(prev_b, target_b, learn=True)
                if t == m_pos:
                    acc[k]["mut_bpb"].append(bpb)
        # Immediately probe the 4-byte cue again with learn=False to measure 1-shot rebinding
        for k, mod in mods.items():
            for j in range(3):
                mod.step_byte(cue_bytes[j], cue_bytes[j + 1], learn=False)
            rebind_bpb, _, probs_after = mod.step_byte(cue_bytes[3], b_new, learn=False)
            p_new = float(probs_after[b_new])
            p_old = float(probs_after[b_old])
            acc[k]["rebind_bpb"].append(rebind_bpb)
            acc[k]["rebind_p_new"].append(p_new)
            acc[k]["rebind_p_old"].append(p_old)
            acc[k]["rebind_win"].append(1.0 if p_new > p_old else 0.0)
    out = {}
    for k in model_keys:
        out[k] = {
            "mut_bpb": round(float(np.mean(acc[k]["mut_bpb"])), 4),
            "rebind_bpb": round(float(np.mean(acc[k]["rebind_bpb"])), 4),
            "rebind_p_new": round(float(np.mean(acc[k]["rebind_p_new"])), 4),
            "rebind_p_old": round(float(np.mean(acc[k]["rebind_p_old"])), 4),
            "rebind_win_rate": round(float(np.mean(acc[k]["rebind_win"])), 4),
        }
    return {"n_cases": len(cases), "models": out}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_eval_a(eval_a: dict[str, Any], out_path: Path) -> None:
    models = eval_a["models"]
    order = [
        ("zygote_v8_seq", "ZygoteSeq v0.8 (0-BP)", "#0e7490", "-", 2.4),
        ("zygote_v8_no_assoc", "ZygoteSeq (No W_assoc)", "#38bdf8", "--", 1.7),
        ("zygote_v7_short4b", "Zygote v0.7 (4B win)", "#94a3b8", ":", 1.8),
        ("online_backprop_gru", "Online GRU (BPTT)", "#d97706", "-", 2.0),
        ("online_adam_mlp", "Online Adam MLP (256D)", "#7c3aed", "-.", 1.8),
        ("adaptive_ppm5", "Adaptive PPM-5 (O(T))", "#059669", "-", 2.0),
        ("frozen_pretrained_gru", "Frozen GRU (Py only)", "#dc2626", ":", 1.7),
    ]
    present = [o for o in order if o[0] in models]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor="#f8fafc")

    # Panel 1: Overall BPB horizontal bar
    ax = axes[0]
    labels = [o[1] for o in present][::-1]
    vals = [models[o[0]]["overall_bpb"] for o in present][::-1]
    cols = [o[2] for o in present][::-1]
    bars = ax.barh(labels, vals, color=cols, alpha=0.92, edgecolor="#0f172a", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.06, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(4.718, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(
        4.78,
        len(vals) - 0.65,
        "v0.7 (640B)\n4.718",
        fontsize=7.3,
        color="#475569",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc="#f8fafc", ec="none", alpha=0.88),
    )
    ax.set_xlabel("Overall BPB (lower is better)")
    ax.set_title("Eval A: Multi-Domain Stream BPB", fontweight="bold", fontsize=10.5)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="x", alpha=0.25)

    # Panel 2: Per-domain BPB grouped bar (key contenders)
    ax = axes[1]
    doms = ["Python", "Markdown_EN", "JSON", "Chinese_Prose"]
    show = [o for o in present if o[0] in ("zygote_v8_seq", "zygote_v7_short4b", "online_backprop_gru", "online_adam_mlp", "adaptive_ppm5")]
    x = np.arange(len(doms))
    w = 0.8 / max(len(show), 1)
    for i, (k, lbl, col, _, _) in enumerate(show):
        dvals = [models[k]["by_domain_bpb"][d] for d in doms]
        ax.bar(x + (i - (len(show) - 1) / 2) * w, dvals, width=w, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["Python", "MD (EN)", "JSON", "Chinese"], fontsize=8.5)
    ax.set_ylabel("Domain BPB ↓")
    ax.set_title("Per-Domain Breakdown (Test Split)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.0, loc="upper left", ncol=1)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: 256-Byte Post-Switch Recovery Curve (smoothed 12-byte window)
    ax = axes[2]
    kern = np.ones(12) / 12.0
    for k, lbl, col, ls, lw in present:
        rc = np.asarray(models[k]["recovery_256b"], dtype=np.float32)
        if len(rc) >= 12:
            sm = np.convolve(np.pad(rc, (6, 5), mode="edge"), kern, mode="valid")
        else:
            sm = rc
        ax.plot(np.arange(1, len(sm) + 1), sm, color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_xlabel("Bytes After Domain Switch")
    ax.set_ylabel("BPB (12B smoothed) ↓")
    ax.set_title("Post-Switch Rapid Recovery (0 → 256 B)", fontweight="bold", fontsize=10.5)
    ax.set_ylim(1.5, min(9.5, max(models[k]["post_switch_first16_bpb"] for k in models if k != "frozen_pretrained_gru") + 2.0))
    ax.legend(fontsize=6.8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Zygote v0.8 (ZygoteSeq) — Real Non-Stationary Byte Stream (seg={eval_a['seg_len']}B × 8 segs × {eval_a['n_test_offsets']} disjoint test slices)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_eval_b(eval_b: dict[str, Any], mut_eval: dict[str, Any], out_path: Path) -> None:
    spans = [str(s) for s in eval_b["spans"]]
    models = eval_b["models"]
    order = [
        ("zygote_v8_seq", "ZygoteSeq v0.8 (W_assoc)", "#0e7490", "-o", 2.2),
        ("zygote_v8_no_assoc", "ZygoteSeq (No W_assoc)", "#38bdf8", "--s", 1.7),
        ("online_backprop_gru", "Online GRU (BPTT)", "#d97706", "-^", 2.0),
        ("online_adam_mlp", "Online Adam MLP (256D)", "#7c3aed", "-.d", 1.7),
        ("adaptive_ppm5", "Adaptive PPM-5 (O(T))", "#059669", "-v", 2.0),
        ("zygote_v7_short4b", "Zygote v0.7 (4B win)", "#94a3b8", ":x", 1.6),
    ]
    present = [o for o in order if o[0] in models]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), facecolor="#f8fafc")
    xs = np.arange(len(spans))

    # Panel 1: Conditional BPB vs Lag Span L
    ax = axes[0]
    for k, lbl, col, fmt, lw in present:
        ys = [models[k][sp]["cond_bpb"] for sp in spans]
        ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=6.5, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"L={sp}B" for sp in spans])
    ax.set_ylabel("Repeated Suffix Cond. BPB ↓")
    ax.set_title("Eval B: Real Long-Range Induction (BPB)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.2, loc="best")
    ax.grid(alpha=0.25)

    # Panel 2: Top-1 Exact Byte Hit Rate vs Lag Span L
    ax = axes[1]
    for k, lbl, col, fmt, lw in present:
        ys = [100.0 * models[k][sp]["top1_acc"] for sp in spans]
        ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=6.5, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"L={sp}B" for sp in spans])
    ax.set_ylabel("Top-1 Exact Next-Byte Hit (%) ↑")
    ax.set_title("Real Identifier / Phrase Induction Hit %", fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.2, loc="best")
    ax.grid(alpha=0.25)

    # Panel 3: Genuine 1-Shot Post-Mutation Rebinding (real conflicting 4B continuation)
    ax = axes[2]
    m_mod = mut_eval["models"]
    short_names = {
        "zygote_v8_seq": "ZygoteSeq v0.8",
        "zygote_v8_no_assoc": "No W_assoc",
        "online_backprop_gru": "Online GRU",
        "online_adam_mlp": "Online MLP",
        "adaptive_ppm5": "PPM-5",
    }
    m_keys = [k for k in ("zygote_v8_seq", "zygote_v8_no_assoc", "online_backprop_gru", "online_adam_mlp", "adaptive_ppm5") if k in m_mod]
    m_lbls = [short_names[k] for k in m_keys]
    x2 = np.arange(len(m_keys))
    p_old = [100.0 * m_mod[k]["rebind_p_old"] for k in m_keys]
    p_new = [100.0 * m_mod[k]["rebind_p_new"] for k in m_keys]
    ax.bar(x2 - 0.18, p_old, width=0.35, color="#ef4444", alpha=0.85, label="Stale P(old) ↓")
    ax.bar(x2 + 0.18, p_new, width=0.35, color="#0ea5e9", alpha=0.90, label="Rebound P(new) ↑")
    ax.set_xticks(x2)
    ax.set_xticklabels(m_lbls, rotation=16, ha="right", fontsize=8.0)
    ax.set_ylabel("Post-Mutation Probability (%)")
    ax.set_title(f"1-Shot Post-Mutation Rebind (n={mut_eval['n_cases']})", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Zygote v0.8 — Real Long-Range Identifier Induction (n={eval_b['n_cases']} mined test patterns) & Binding Mutation",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_v8_all(
    results_dir: str | Path = "results",
    repo_root: str | Path = ".",
    evo_pop: int = 12,
    evo_gens: int = 10,
    seg_len: int = 1536,
) -> dict[str, Any]:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    # 1. Load & strictly split real corpora
    corpora = load_v8_corpora(repo_root)
    train_c, val_c, test_c, ranges = split_disjoint_corpora(corpora)
    print(
        "[v8-data] Disjoint splits (guard=256B): "
        + ", ".join(f"{d}(tr={len(train_c[d]):,}, va={len(val_c[d]):,}, te={len(test_c[d]):,})" for d in corpora)
    )

    assoc_basis = _build_fixed_assoc_projections(seed=2029)
    rng_v7 = np.random.default_rng(2027)
    v7_proj = rng_v7.normal(0.0, 1.0, size=(V7_CTX_LEN, VOCAB, V7_D_CTX)).astype(np.float32)

    # 2. Evolve 128 B ZygoteSeq DNA strictly on train (selected on val)
    best_z, evo_history = _evolve_zygote_seq_dna(
        train_c, val_c, assoc_basis, pop_size=evo_pop, generations=evo_gens, seed=2028
    )
    dna = decode_v8_dna(best_z)
    eq = format_v8_dna_equation(dna)
    taus = (dna["tau_0"], dna["tau_1"], dna["tau_2"], dna["tau_3"])
    print(f"[v8-dna] Evolved 128 B law:\n{eq}")

    # 3. Fairly tune baselines strictly on val split
    tuned = _tune_baselines_on_val(val_c, taus=taus)

    # 4. Pretrain FrozenPretrainedGRU on Python `train` ONLY
    py_pre = train_c["Python"][:12000]
    frozen_gru = OnlineBackpropGRU(d_emb=32, d_hid=96, lr=tuned["gru_lr"], bptt_len=12, update_every=4, seed=42)
    t_pre = time.perf_counter()
    for t in range(1, len(py_pre)):
        frozen_gru.step_byte(py_pre[t - 1], py_pre[t], learn=True)
    frozen_gru_eval = frozen_gru.clone_frozen()
    print(f"[v8-pre] FrozenPretrainedGRU pretrained on {len(py_pre):,}B Python train ({time.perf_counter()-t_pre:.1f}s)")

    # 5. Eval A: Long real non-stationary multi-domain stream (3 disjoint test slices x 8 x seg_len)
    model_keys = (
        "zygote_v8_seq",
        "zygote_v8_no_assoc",
        "zygote_v7_short4b",
        "online_backprop_gru",
        "online_adam_mlp",
        "adaptive_ppm5",
        "frozen_pretrained_gru",
    )
    agg_bpb: dict[str, list[float]] = {k: [] for k in model_keys}
    agg_dom: dict[str, dict[str, list[float]]] = {k: {d: [] for d in corpora} for k in model_keys}
    agg_rec: dict[str, list[np.ndarray]] = {k: [] for k in model_keys}
    agg_ms: dict[str, list[float]] = {k: [] for k in model_keys}
    agg_mem: dict[str, list[int]] = {k: [] for k in model_keys}

    print(f"\n[v8-evalA] Running 3 disjoint test offsets x 8 segs x {seg_len} B = {3 * 8 * seg_len:,} test bytes...")
    for off in (0, 1, 2):
        segs = build_multidomain_stream(test_c, seg_len=seg_len, offset_idx=off, n_rounds=2)
        frozen_gru_eval.reset_state()
        mods = {
            "zygote_v8_seq": ZygoteSeq(dna=dna, use_assoc=True, seed=off, shared_assoc_basis=assoc_basis),
            "zygote_v8_no_assoc": ZygoteSeq(dna=dna, use_assoc=False, seed=off, shared_assoc_basis=assoc_basis),
            "zygote_v7_short4b": _V7ShortWindowAdapter(v7_proj, seed=off),
            "online_backprop_gru": OnlineBackpropGRU(d_emb=32, d_hid=96, lr=tuned["gru_lr"], bptt_len=12, update_every=4, seed=off),
            "online_adam_mlp": OnlineAdamSharedMLP(lr=tuned["mlp_lr"], taus=taus, seed=off),
            "adaptive_ppm5": AdaptivePPMByteLM(max_order=5, decay=tuned["ppm_decay"]),
            "frozen_pretrained_gru": frozen_gru_eval,
        }
        for k, mod in mods.items():
            res = _eval_stream(mod, segs, learn=(k != "frozen_pretrained_gru"), record_switch=True)
            agg_bpb[k].append(res["overall_bpb"])
            for d in corpora:
                agg_dom[k][d].append(res["by_domain_bpb"][d])
            if "recovery_256b" in res:
                agg_rec[k].append(res["recovery_256b"])
            agg_ms[k].append(res["step_ms"])
            agg_mem[k].append(res["mem_bytes"])

    eval_a_models: dict[str, Any] = {}
    for k in model_keys:
        rc = np.stack(agg_rec[k], axis=0).mean(axis=0)
        eval_a_models[k] = {
            "overall_bpb": round(float(np.mean(agg_bpb[k])), 4),
            "overall_bpb_std": round(float(np.std(agg_bpb[k])), 4),
            "by_domain_bpb": {d: round(float(np.mean(agg_dom[k][d])), 4) for d in corpora},
            "post_switch_first16_bpb": round(float(rc[:16].mean()), 4),
            "post_switch_first64_bpb": round(float(rc[:64].mean()), 4),
            "post_switch_last64_bpb": round(float(rc[-64:].mean()), 4),
            "recovery_256b": [round(float(v), 4) for v in rc],
            "step_ms": round(float(np.mean(agg_ms[k])), 4),
            "mem_kb": round(float(np.mean(agg_mem[k])) / 1024.0, 1),
            "mem_complexity": "O(T)" if k == "adaptive_ppm5" else "O(1)",
        }
        r = eval_a_models[k]
        print(
            f"  {k:23s} | BPB={r['overall_bpb']:.3f}±{r['overall_bpb_std']:.3f} | "
            f"sw64={r['post_switch_first64_bpb']:.3f}->{r['post_switch_last64_bpb']:.3f} | "
            f"{r['step_ms']:.3f}ms/B | {r['mem_kb']:.1f}KB ({r['mem_complexity']}) | {r['by_domain_bpb']}"
        )

    eval_a = {
        "seg_len": seg_len,
        "n_segs_per_offset": 8,
        "n_test_offsets": 3,
        "total_test_bytes": 3 * 8 * (seg_len - 1),
        "models": eval_a_models,
    }

    # 6. Eval B: Real long-range identifier/phrase induction (`L = 64, 256, 512`) & mutation
    ind_cases = mine_real_induction_cases(test_c, target_spans=(64, 256, 512), max_per_span_domain=4, min_match_len=6)
    mut_cases = mine_binding_mutation_cases(test_c, max_per_domain=5, cue_len=4)
    print(f"\n[v8-evalB] Mined {len(ind_cases)} real induction cases & {len(mut_cases)} real mutation cases from test split.")
    eval_b = _eval_induction_cases(ind_cases, dna, assoc_basis, tuned, v7_proj, spans=(64, 256, 512))
    mut_eval = _eval_mutation_cases(mut_cases, dna, assoc_basis, tuned)
    for k, vals in eval_b["models"].items():
        print(
            f"  {k:23s} | all={vals['all']['cond_bpb']:.3f} ({100*vals['all']['top1_acc']:.1f}%) | "
            f"L64={vals['64']['cond_bpb']:.3f}({100*vals['64']['top1_acc']:.1f}%) | "
            f"L256={vals['256']['cond_bpb']:.3f}({100*vals['256']['top1_acc']:.1f}%) | "
            f"L512={vals['512']['cond_bpb']:.3f}({100*vals['512']['top1_acc']:.1f}%)"
        )

    # Save JSON & plots
    metrics = {
        "schema_version": "v8_metrics",
        "elapsed_s": round(time.perf_counter() - t_total, 2),
        "corpus_ranges": ranges,
        "dna_bytes": dna_byte_size(),
        "dna": dna,
        "dna_equation": eq,
        "evo_history": evo_history,
        "val_tuned": tuned,
        "eval_a_stream": eval_a,
        "eval_b_induction": eval_b,
        "eval_b_mutation": mut_eval,
        "sample_induction_patterns": [
            {
                "domain": c["domain"],
                "target_span": c["target_span"],
                "actual_lag": c["actual_lag"],
                "preview": c["pattern_preview"],
            }
            for c in ind_cases[:12]
        ],
    }
    json_path = out_dir / "v8_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_eval_a(eval_a, out_dir / "v8_seq_bpb.png")
    _plot_eval_b(eval_b, mut_eval, out_dir / "v8_induction_longrange.png")
    print(f"\n[v8] Done in {metrics['elapsed_s']:.1f}s -> {json_path}, v8_seq_bpb.png, v8_induction_longrange.png")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zygote v0.8 (ZygoteSeq) evolution & benchmarks.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--evo-pop", type=int, default=12)
    parser.add_argument("--evo-gens", type=int, default=10)
    parser.add_argument("--seg-len", type=int, default=1536)
    args = parser.parse_args(argv)
    run_v8_all(
        results_dir=args.results_dir,
        evo_pop=args.evo_pop,
        evo_gens=args.evo_gens,
        seg_len=args.seg_len,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
