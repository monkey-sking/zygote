"""Zygote v0.5 publication-grade plots: Scaling Law, 2-Hop Latent World, and 120-Regime Control."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_v5_scaling_and_multihop(metrics: dict, out_path: str | Path) -> None:
    """Plot `N=512..4096` block-sparse scaling law + 2-hop compositional graph showdown."""
    scaling = metrics["scaling_law"]
    mh = metrics["multihop_battlefield"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.35]})

    # Panel 1: Scaling Law across N=512..4096 (single 960 B DNA!)
    ns = [str(r["n_neurons"]) for r in scaling]
    xs = np.arange(len(ns))
    a1 = [r["acc_1hop"] * 100.0 for r in scaling]
    a2 = [r["acc_2hop"] * 100.0 for r in scaling]
    am = [r["acc_2hop_mutated"] * 100.0 for r in scaling]
    sp = [r["speedup_vs_masked"] for r in scaling]

    ax1.plot(xs, a1, marker="o", linewidth=2.0, color="#64748b", linestyle=":", label="1-Hop Accuracy (%)")
    ax1.plot(xs, a2, marker="o", linewidth=2.4, color="#0f766e", label="2-Hop Latent (A→B→C)")
    ax1.plot(xs, am, marker="^", linewidth=2.1, color="#7c3aed", linestyle="--", label="2-Hop Mutated (Silent Flip)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"N={n}" for n in ns])
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Scaling Law from Same 960 B DNA (87.5% Block Pruned)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)

    ax1b = ax1.twinx()
    ax1b.plot(xs, sp, marker="s", linewidth=1.8, color="#d97706", label="block_masked_mm Speedup")
    ax1b.set_ylabel("Speedup vs w*mask (×)", color="#b45309")
    ax1b.set_ylim(0.5, max(sp) + 1.0)
    ax1b.tick_params(axis="y", labelcolor="#b45309")
    ax1b.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7.6, loc="lower right", frameon=True)

    # Panel 2: Battlefield A — 2-Hop Latent Graph Showdown
    order = [m for m in ("zygote_v5", "online_rls", "continual_backprop", "standard_adam_mlp") if m in mh]
    names = {
        "zygote_v5": "Zygote v0.5\n(Block-Sparse, 960 B)",
        "online_rls": "Online RLS\n(Sherman-Morrison)",
        "continual_backprop": "Continual Backprop\n(Nature 2024)",
        "standard_adam_mlp": "Standard Adam\nReLU-MLP",
    }
    x2 = np.arange(len(order))
    w = 0.25
    ax2.bar(x2 - w, [mh[m]["acc_1hop"] * 100.0 for m in order], width=w * 0.92, color="#64748b", label="1-Hop (A→B)")
    ax2.bar(x2, [mh[m]["acc_2hop"] * 100.0 for m in order], width=w * 0.92, color="#0f766e", label="2-Hop (A→B→C)")
    ax2.bar(x2 + w, [mh[m]["acc_2hop_mutated"] * 100.0 for m in order], width=w * 0.92, color="#7c3aed", label="2-Hop Mutated")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([names.get(m, m) for m in order], fontsize=8.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Post-Wipe Accuracy (%)")
    ax2.set_title(
        f"Battlefield A: 2-Hop Compositional Graph ({metrics['multihop_battlefield']['n_chains']} Chains)",
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=8.2, loc="upper center", ncol=3, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Zygote v0.5 Native COL_DIM=32 Block-Sparse Cortex (Zero Backprop, Zero Slots, Zero RAG)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v5_control_marathon(metrics: dict, out_path: str | Path) -> None:
    """Plot Battlefield B: 120-regime non-stationary continuous sensorimotor control marathon."""
    cm = metrics["control_marathon"]
    models = cm["models"]
    regs = np.asarray(cm.get("regime_indices", list(range(1, cm["n_regimes"] + 1))))

    def _smooth(vals: list[float], win: int = 5) -> np.ndarray:
        a = np.asarray(vals, dtype=np.float32)
        if len(a) < win:
            return a
        pad = win // 2
        return np.convolve(np.pad(a, (pad, pad), mode="edge"), np.ones(win, dtype=np.float32) / float(win), mode="valid")[: len(a)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.6, 1.0]})

    specs = [
        ("zygote_v5", "Zygote v0.5 (0-Backprop Block-Sparse)", "#0f766e", "-"),
        ("online_rls", "Online RLS (Sherman-Morrison)", "#2563eb", "-"),
        ("continual_backprop", "Continual Backprop (Nature 2024)", "#d97706", "--"),
        ("standard_adam_mlp", "Standard Adam ReLU-MLP", "#be123c", "-."),
    ]
    for k, lbl, color, ls in specs:
        if k not in models:
            continue
        raw = np.asarray(models[k]["mse_curve"], dtype=np.float32)
        ax1.plot(regs, raw, color=color, alpha=0.18, linewidth=0.9)
        ax1.plot(regs, _smooth(models[k]["mse_curve"], 5), color=color, linestyle=ls, linewidth=2.1, label=lbl)

    ax1.set_xlim(1, len(regs))
    ax1.set_xlabel("Unannounced Control Regime (1..120)")
    ax1.set_ylabel("Mean Tracking MSE (↓ better)")
    ax1.set_title("120-Regime Nonlinear Control Shifts (Polarity / Rotation / Gain)", fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    order = [k for k, *_ in specs if k in models]
    y = np.arange(len(order))
    late_mse = [models[k]["late_mse"] for k in order]
    rec_steps = [models[k]["recovery_steps"] for k in order]
    ax2.barh(y, late_mse, color=[c for k, _, c, _ in specs if k in models], alpha=0.90)
    for i, (lm, rs) in enumerate(zip(late_mse, rec_steps)):
        ax2.text(lm + max(late_mse) * 0.02, i, f"MSE={lm:.3f} | rec={rs:.1f}st", va="center", fontsize=8.3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl.split(" (")[0] for k, lbl, *_ in specs if k in models], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(late_mse) * 1.48)
    ax2.set_xlabel("Late Regimes (R101..120) Mean MSE (↓)")
    ax2.set_title("Late-Stage Control MSE & Recovery Speed", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Battlefield B: Non-Stationary Continuous Sensorimotor Control (No Oracle Boundaries, No RAG)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
