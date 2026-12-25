"""Publication-grade matplotlib figures for Zygote benchmarks & twin topologies."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

from .genome import N_H_FAST, N_H_MEM, N_MOTOR, N_SENSORY, N_TOTAL


def _smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return x
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad = window // 2
    padded = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_benchmark(
    path: str | Path,
    acc_zyg: np.ndarray,
    acc_tf: np.ndarray,
    acc_rnn: np.ndarray,
    reversal_times: list[int],
    session_len: int,
    metrics: dict,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    t = np.arange(len(acc_zyg))
    ax1.plot(t, _smooth(acc_zyg, 5) * 100, color="#0f766e", lw=2.3, label="Zygote (0 backprop, DNA < 1 KB)")
    ax1.plot(t, _smooth(acc_tf, 5) * 100, color="#ea580c", lw=1.8, alpha=0.88, label="MiniTransformer (frozen, AdamW ICL)")
    ax1.plot(t, _smooth(acc_rnn, 5) * 100, color="#6366f1", lw=1.6, alpha=0.82, linestyle="-.", label="StaticRNN (frozen, AdamW ICL)")
    ax1.axhline(50, color="#94a3b8", ls=":", lw=1.0, label="Chance (50%)")

    for rs in range(session_len, len(acc_zyg), session_len):
        if rs not in reversal_times:
            ax1.axvline(rs, color="#cbd5e1", ls="--", lw=0.7, zorder=0)
    for i, rt in enumerate(reversal_times):
        ax1.axvline(rt, color="#dc2626", ls="--", lw=1.3, alpha=0.75, label="Rule reversal" if i == 0 else None)

    ax1.set_title("A. Continual Adaptation Across Secret Reversals & Session Resets", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Interaction Step (t)", fontsize=10)
    ax1.set_ylabel("Rolling Accuracy (%)", fontsize=10)
    ax1.set_ylim(30, 105)
    ax1.set_xlim(0, len(acc_zyg) - 1)
    ax1.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.1)

    # Panel B: Bar summary (Overall vs Post-Reset Step 1)
    labels = ["Overall\nAccuracy", "Post-Reset Step 1\n(Context Wiped)"]
    x = np.arange(len(labels))
    w = 0.25
    vals_z = [
        metrics["zygote"]["overall_accuracy"] * 100,
        metrics["zygote"]["post_session_reset_step1_accuracy"] * 100,
    ]
    vals_tf = [
        metrics["mini_transformer"]["overall_accuracy"] * 100,
        metrics["mini_transformer"]["post_session_reset_step1_accuracy"] * 100,
    ]
    vals_rn = [
        metrics["static_rnn"]["overall_accuracy"] * 100,
        metrics["static_rnn"]["post_session_reset_step1_accuracy"] * 100,
    ]

    b1 = ax2.bar(x - w, vals_z, width=w, color="#0f766e", label=f"Zygote ({metrics['zygote']['genome_bytes']} B DNA)")
    b2 = ax2.bar(x, vals_tf, width=w, color="#ea580c", label=f"Transformer ({metrics['mini_transformer']['params']} p)")
    b3 = ax2.bar(x + w, vals_rn, width=w, color="#6366f1", label=f"StaticRNN ({metrics['static_rnn']['params']} p)")
    ax2.axhline(50, color="#94a3b8", ls=":", lw=1.0)
    ax2.axhline(75, color="#0f766e", ls=":", lw=0.8, alpha=0.55)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1e293b",
            )

    ax2.set_title("B. Synaptic Persistence vs. Frozen Context", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.2)

    fig.suptitle("Zygote v0.1 — Zero-Backprop Continual Learning Benchmark (Apple M5 Pro / MLX)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _node_positions() -> np.ndarray:
    """Layered biological layout: S (left), H_fast (top-mid), H_mem (bot-mid), M (right)."""
    pos = np.zeros((N_TOTAL, 2), dtype=np.float32)
    # Sensory block (x=0.08)
    ys = np.linspace(0.88, 0.12, N_SENSORY)
    pos[:N_SENSORY, 0] = 0.08
    pos[:N_SENSORY, 1] = ys

    # H_fast (upper circle/grid cluster)
    s_hf = N_SENSORY
    for k in range(N_H_FAST):
        col = k % 6
        row = k // 6
        pos[s_hf + k, 0] = 0.30 + col * 0.082
        pos[s_hf + k, 1] = 0.86 - row * 0.11

    # H_mem (lower cluster)
    s_hm = N_SENSORY + N_H_FAST
    for k in range(N_H_MEM):
        col = k % 6
        row = k // 6
        pos[s_hm + k, 0] = 0.30 + col * 0.082
        pos[s_hm + k, 1] = 0.38 - row * 0.11

    # Motor block (x=0.92)
    pos[-N_MOTOR, 0] = 0.92
    pos[-N_MOTOR, 1] = 0.64
    pos[-1, 0] = 0.92
    pos[-1, 1] = 0.36
    return pos


def _draw_circuit(ax: plt.Axes, mask: np.ndarray, dale_sign: np.ndarray, title: str, subtitle: str) -> None:
    pos = _node_positions()
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 0.98)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#e2e8f0")
        sp.set_linewidth(0.9)

    rows, cols = np.nonzero(mask > 0.5)
    # Limit extreme clutter only visually for the overgrown infant panel while reporting exact count
    alpha = 0.06 if len(rows) > 850 else 0.14
    lw = 0.35 if len(rows) > 850 else 0.55
    for r, c in zip(rows, cols):
        color = "#2563eb" if dale_sign[r] > 0 else "#ef4444"
        if r == c:
            ax.scatter(pos[r, 0], pos[r, 1], s=140, facecolors="none", edgecolors=color, linewidths=0.7, alpha=0.35)
        else:
            ax.plot([pos[r, 0], pos[c, 0]], [pos[r, 1], pos[c, 1]], color=color, alpha=alpha, lw=lw, zorder=1)

    # Node colors by block
    s_end = N_SENSORY
    hf_end = N_SENSORY + N_H_FAST
    hm_end = N_SENSORY + N_H_FAST + N_H_MEM
    ax.scatter(pos[:s_end, 0], pos[:s_end, 1], s=60, color="#0f766e", edgecolor="white", lw=0.7, zorder=4)
    ax.scatter(pos[s_end:hf_end, 0], pos[s_end:hf_end, 1], s=48, color="#3b82f6", edgecolor="white", lw=0.6, zorder=4)
    ax.scatter(pos[hf_end:hm_end, 0], pos[hf_end:hm_end, 1], s=48, color="#8b5cf6", edgecolor="white", lw=0.6, zorder=4)
    ax.scatter(pos[hm_end:, 0], pos[hm_end:, 1], s=105, color="#ea580c", edgecolor="white", lw=0.9, zorder=5)

    # Block annotations
    ax.text(0.08, 0.94, "S", ha="center", va="center", fontsize=8, fontweight="bold", color="#0f766e")
    ax.text(0.505, 0.94, "H_fast (reflex)", ha="center", va="center", fontsize=8, fontweight="bold", color="#2563eb")
    ax.text(0.505, 0.08, "H_mem (recurrent memory)", ha="center", va="center", fontsize=8, fontweight="bold", color="#7c3aed")
    ax.text(0.92, 0.74, "M0/M1", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#ea580c")

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=16)
    ax.text(0.5, 1.015, subtitle, ha="center", va="bottom", transform=ax.transAxes, fontsize=8.0, color="#475569")


def plot_twins(
    path: str | Path,
    infant_mask: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    dale_sign: np.ndarray,
    metrics: dict,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
    })
    fig = plt.figure(figsize=(14.0, 8.6))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.92], hspace=0.44, wspace=0.28, bottom=0.13, top=0.90)

    ax_inf = fig.add_subplot(gs[0, 0])
    ax_ta = fig.add_subplot(gs[0, 1])
    ax_tb = fig.add_subplot(gs[0, 2])
    ax_div = fig.add_subplot(gs[1, :2])
    ax_swap = fig.add_subplot(gs[1, 2])

    n_inf = int(infant_mask.sum())
    n_ta = int(mask_a.sum())
    n_tb = int(mask_b.sum())
    _draw_circuit(ax_inf, infant_mask, dale_sign, "Infant Embryo (Shared DNA)", f"{n_inf} active edges (overgrown)")
    _draw_circuit(ax_ta, mask_a, dale_sign, "Adult Twin A (Habitat A: Volatile)", f"{n_ta} edges (pruned {(1-n_ta/max(n_inf,1))*100:.1f}%)")
    _draw_circuit(ax_tb, mask_b, dale_sign, "Adult Twin B (Habitat B: Delayed)", f"{n_tb} edges (pruned {(1-n_tb/max(n_inf,1))*100:.1f}%)")

    # Panel B: Structural & Epigenetic divergence bars (16 twin pairs)
    ta = metrics["twin_a_stats"]
    tb = metrics["twin_b_stats"]
    cats = ["Edge\nDensity", "Recurrent\nH→H Ratio", "H_mem→H_mem\nRatio", "Reflex\nRatio", "Inhibitory\nEdge Ratio", "Epigenetic\nPlast. Gain"]
    va = [
        ta["edge_density_mean"],
        ta["recurrent_hh_ratio_mean"],
        ta["hmem_rec_ratio_mean"],
        ta["reflex_ratio_mean"],
        ta["inhibitory_edge_ratio_mean"],
        ta["epigenetic_plasticity_gain_mean"],
    ]
    vb = [
        tb["edge_density_mean"],
        tb["recurrent_hh_ratio_mean"],
        tb["hmem_rec_ratio_mean"],
        tb["reflex_ratio_mean"],
        tb["inhibitory_edge_ratio_mean"],
        tb["epigenetic_plasticity_gain_mean"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_div.bar(x - w / 2, va, width=w, color="#0f766e", label="Twin A (Volatile Reversals)")
    b2 = ax_div.bar(x + w / 2, vb, width=w, color="#7c3aed", label="Twin B (Calm Delayed Memory)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_div.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1e293b")
    ax_div.set_xticks(x)
    ax_div.set_xticklabels(cats, fontsize=8.8)
    ax_div.set_ylim(0, max(max(va), max(vb)) + 0.18)
    ax_div.set_ylabel("Ratio / Gain", fontsize=9.5)
    ax_div.set_title(
        f"B. Structural & Epigenetic Divergence (n={metrics['n_pairs']} pairs | Pure-Exp Jaccard={metrics['pure_experience_jaccard_divergence']:.3f})",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_div.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax_div.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.4)

    # Panel C: Cross-Habitat Swap Specialization
    cs = metrics["cross_swap"]
    s_labels = ["Test:\nHabitat A\n(Volatile)", "Test:\nHabitat B\n(Delayed)"]
    sx = np.arange(2)
    sw = 0.32
    sa = [cs["twin_a_on_habitat_a"] * 100, cs["twin_a_on_habitat_b"] * 100]
    sb = [cs["twin_b_on_habitat_a"] * 100, cs["twin_b_on_habitat_b"] * 100]
    ba = ax_swap.bar(sx - sw / 2, sa, width=sw, color="#0f766e", label="Adult Twin A")
    bb = ax_swap.bar(sx + sw / 2, sb, width=sw, color="#7c3aed", label="Adult Twin B")
    ax_swap.axhline(50, color="#94a3b8", ls=":", lw=1.0)
    for bars in (ba, bb):
        for bar in bars:
            h = bar.get_height()
            ax_swap.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_swap.set_xticks(sx)
    ax_swap.set_xticklabels(s_labels, fontsize=8.8)
    ax_swap.set_ylim(0, 108)
    ax_swap.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax_swap.set_title("C. Cross-Habitat Swap\n(Frozen Adult Mask)", fontsize=10.5, fontweight="bold", pad=8)
    ax_swap.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax_swap.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle("Zygote v0.1 — Identical-DNA Twin Differentiation (Experience Shapes Physical Topology)", fontsize=13.2, fontweight="bold", y=0.97)
    fig.text(0.5, 0.015, "Blue edges = excitatory (+1) | Coral edges = inhibitory (−1) | Both twins cloned from the exact same seed_genome.npz", ha="center", fontsize=8.2, color="#64748b")
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)
