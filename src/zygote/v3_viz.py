"""Publication-grade plots for Zygote v0.3 Wake-Sleep CLS & 150-Regime Sutton Marathon."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_MODEL_LABELS = {
    "zygote_v3": "Zygote v0.3\n(Wake-Sleep, 920 B)",
    "no_sleep": "Zygote v0.2\n(No-Sleep)",
    "stream_ttt": "Stream Online-TTT\n(no oracle gate)",
    "ttt_linear": "Oracle-Gated\nTTT-Linear",
    "online_adam_mlp": "Oracle-Gated\nOnline Adam MLP",
}
_MODEL_COLORS = {
    "zygote_v3": "#0f766e",
    "no_sleep": "#64748b",
    "stream_ttt": "#b45309",
    "ttt_linear": "#2563eb",
    "online_adam_mlp": "#be123c",
}


def plot_v3_continual(continual: dict, out_path: str | Path) -> None:
    """Plot 6-domain sequential retention + Phase 7 Task 1 reversal."""
    models = continual["models"]
    order = [m for m in ("zygote_v3", "no_sleep", "ttt_linear", "online_adam_mlp", "stream_ttt") if m in models]
    task_labels = continual.get("task_labels", [f"T{i+1}" for i in range(6)])
    short_labels = [t.split(" ")[0] + t.split(" ")[1] if " " in t else t for t in task_labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    x = np.arange(len(short_labels))
    w = 0.80 / max(len(order), 1)
    for i, m in enumerate(order):
        vals = [v * 100.0 for v in models[m]["task_retained_acc"]]
        offset = (i - (len(order) - 1) / 2.0) * w
        ax1.bar(
            x + offset,
            vals,
            width=w * 0.92,
            color=_MODEL_COLORS.get(m, "#475569"),
            label=_MODEL_LABELS.get(m, m).replace("\n", " "),
            alpha=0.92,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Post-Wipe Retained Accuracy (%)", fontsize=10.5)
    ax1.set_title("6 Disjoint Sequential Domains (60 Keys, Zero Revisit)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.0))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Mean 6-Task Retention vs Phase 7 Task 1 Reversal
    y_pos = np.arange(len(order))
    mean6 = [models[m]["mean_retained_acc"] * 100.0 for m in order]
    rev7 = [models[m]["phase7_t1_reversal_acc"] * 100.0 for m in order]
    bh = 0.34
    ax2.barh(y_pos - bh / 2, mean6, height=bh, color="#0f766e", alpha=0.9, label="Mean 6-Task Retention")
    ax2.barh(y_pos + bh / 2, rev7, height=bh, color="#7c3aed", alpha=0.88, label="Phase 7 Task-1 Reversal")
    for idx, (m6, r7) in enumerate(zip(mean6, rev7)):
        ax2.text(m6 + 1.2, idx - bh / 2, f"{m6:.1f}%", va="center", fontsize=8.3, color="#0f172a")
        ax2.text(r7 + 1.2, idx + bh / 2, f"{r7:.1f}%", va="center", fontsize=8.3, color="#4c1d95")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([_MODEL_LABELS.get(m, m) for m in order], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Accuracy (%)", fontsize=10.5)
    ax2.set_title("Stability (Retained) vs Plasticity (Reversal)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=8.2, loc="lower right", frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Zygote v0.3 Wake-Sleep CLS Continual Learning (Zero Backprop, Zero Replay Buffer)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v3_sutton_marathon(marathon: dict, out_path: str | Path) -> None:
    """Plot 150-regime Sutton (Nature 2024) loss-of-plasticity marathon."""
    models = marathon["models"]
    regs = np.asarray(marathon.get("regime_indices", list(range(1, marathon["n_regimes"] + 1))))

    def _smooth(arr: list[float], win: int = 5) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32) * 100.0
        if len(a) < win:
            return a
        pad = win // 2
        padded = np.pad(a, (pad, pad), mode="edge")
        k = np.ones(win, dtype=np.float32) / float(win)
        return np.convolve(padded, k, mode="valid")[: len(a)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.65, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    for m, label, color, ls in (
        ("zygote_v3", "Zygote v0.3 (Sleep + 3% Turnover)", "#0f766e", "-"),
        ("online_adam_mlp", "Online Adam ReLU-MLP (30 steps/reg)", "#be123c", "-"),
        ("stream_ttt", "Stream Online-TTT (no oracle gate)", "#b45309", "--"),
    ):
        if m not in models:
            continue
        raw = np.asarray(models[m]["acc_curve"], dtype=np.float32) * 100.0
        sm = _smooth(models[m]["acc_curve"], win=5)
        ax1.plot(regs, raw, color=color, alpha=0.18, linewidth=1.0)
        ax1.plot(regs, sm, color=color, linestyle=ls, linewidth=2.2, label=label)

    ax1.set_xlim(1, len(regs))
    ax1.set_ylim(-2, 105)
    ax1.set_xlabel("Non-Stationary Regime (1..150)", fontsize=10.5)
    ax1.set_ylabel("Post-Wipe Regime Accuracy (%)", fontsize=10.5)
    ax1.set_title("Accuracy Across 150 Consecutive Key Rebindings", fontsize=11.5, fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Dead-ReLU collapse curve for Online Adam MLP
    if "online_adam_mlp" in models and "dead_relu_curve" in models["online_adam_mlp"]:
        dead_pct = np.asarray(models["online_adam_mlp"]["dead_relu_curve"], dtype=np.float32) * 100.0
        ax2.fill_between(regs, 0, dead_pct, color="#be123c", alpha=0.18)
        ax2.plot(regs, dead_pct, color="#be123c", linewidth=2.0, label="Online Adam Dead ReLUs (%)")
        ax2.axhline(85.0, color="#64748b", linestyle=":", linewidth=1.2, label="85% Collapse Threshold")
        ax2.set_ylim(0, 105)
        ax2.set_xlim(1, len(regs))
        ax2.set_xlabel("Non-Stationary Regime (1..150)", fontsize=10.5)
        ax2.set_ylabel("Dead Hidden Neurons (%)", fontsize=10.5)
        ax2.set_title("Online Adam ReLU-MLP Plasticity Collapse", fontsize=11.5, fontweight="bold")
        ax2.grid(alpha=0.25, linestyle="--")
        ax2.legend(fontsize=8.5, loc="lower right", frameon=True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    fig.suptitle("Dohare & Sutton (Nature 2024) Style Loss-of-Plasticity Marathon (Apple M5 Pro MLX)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
