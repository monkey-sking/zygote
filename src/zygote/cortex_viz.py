"""Publication-grade visualizations for Zygote v0.2 (256-byte benchmark & 24-microcolumn twins)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cortex_genome import COL_DIM, N_MICROCOLS, N_TARGET_COLS


def plot_cortex_benchmark(path: str | Path, bench: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.35, 1.05]})
    fig.patch.set_facecolor("#ffffff")

    z = bench["zygote_v2"]
    tf = bench["byte_transformer"]
    gr = bench["byte_gru"]

    # Panel A: Accuracy across In-Session (S0) vs Post-Wipe Exam Sessions (S1, S2, S3)
    sess_labels = ["Session 0\n(In-Session)", "Session 1\n(Post-Wipe)", "Session 2\n(Post-Wipe)", "Session 3\n(Post-Wipe)"]
    x = np.arange(4)
    ax1.plot(x, [v * 100 for v in z["by_session_acc"]], marker="o", ms=7, lw=2.5, color="#0f766e", label=f"Zygote v0.2 ({z['genome_bytes']} B DNA → {z['adult_active_synapses_mean']/1e3:.1f}K syn)")
    ax1.plot(x, [v * 100 for v in tf["by_session_acc"]], marker="s", ms=6, lw=2.0, color="#ea580c", label=f"ByteTransformer ({tf['params']/1e3:.1f}K params, frozen ICL)")
    ax1.plot(x, [v * 100 for v in gr["by_session_acc"]], marker="^", ms=6.5, lw=2.0, ls="-.", color="#6366f1", label=f"ByteGRU ({gr['params']/1e3:.1f}K params, frozen ICL)")
    ax1.axhline(100.0 / 256.0, color="#94a3b8", ls=":", lw=1.0, label="256-byte chance (0.39%)")
    ax1.axvline(0.5, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
    ax1.text(0.54, 96, "Context\nWiped", color="#dc2626", fontsize=8.0, fontweight="bold", va="top")

    for xi, zv in enumerate(z["by_session_acc"]):
        ax1.text(xi, zv * 100 + 3.2, f"{zv*100:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f766e")

    ax1.set_xticks(x)
    ax1.set_xticklabels(sess_labels, fontsize=9.0)
    ax1.set_ylabel("256-Way Exact-Byte Accuracy (%)", fontsize=10)
    ax1.set_ylim(-2, 114)
    ax1.set_title("A. In-Session ICL vs. Post-Wipe Exam Retention (256-Way)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.0)

    # Panel B: Post-wipe survival across 4 consecutive live rebinding regimes
    n_reg = len(z["post_wipe_by_regime_acc"])
    rx = np.arange(n_reg)
    w = 0.25
    b1 = ax2.bar(rx - w, [v * 100 for v in z["post_wipe_by_regime_acc"]], width=w, color="#0f766e", label="Zygote v0.2 (0 backprop)")
    b2 = ax2.bar(rx, [v * 100 for v in tf["post_wipe_by_regime_acc"]], width=w, color="#ea580c", label="ByteTransformer (frozen)")
    b3 = ax2.bar(rx + w, [v * 100 for v in gr["post_wipe_by_regime_acc"]], width=w, color="#6366f1", label="ByteGRU (frozen)")
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"Regime {i+1}" for i in range(n_reg)], fontsize=9.0)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Post-Wipe 256-Way Acc (%)", fontsize=10)
    ax2.set_title(f"B. Live Rebinding Across {n_reg} Regimes (Hab B={z['hab_b_delayed_acc']*100:.1f}%)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False, fontsize=8.0)

    fig.suptitle("Zygote v0.2 — 256-Byte Continual Stream Benchmark (Cortical Microcolumns, Apple M5 Pro / MLX)", fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _tract_matrix(mask_ctx: np.ndarray) -> np.ndarray:
    """Aggregate [384, 256] binary mask into [24, 16] microcolumn-to-microcolumn edge density."""
    mat = mask_ctx.reshape(N_MICROCOLS, COL_DIM, N_TARGET_COLS, COL_DIM)
    return mat.mean(axis=(1, 3))


def plot_cortex_twins(
    path: str | Path,
    mask_ctx_inf: np.ndarray,
    mask_ctx_a: np.ndarray,
    mask_ctx_b: np.ndarray,
    metrics: dict,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
    })
    fig = plt.figure(figsize=(14.4, 8.6))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.92], hspace=0.46, wspace=0.30, bottom=0.13, top=0.90)

    ax_inf = fig.add_subplot(gs[0, 0])
    ax_ta = fig.add_subplot(gs[0, 1])
    ax_tb = fig.add_subplot(gs[0, 2])
    ax_div = fig.add_subplot(gs[1, :2])
    ax_swap = fig.add_subplot(gs[1, 2])

    for ax, mat, title, sub in [
        (ax_inf, _tract_matrix(mask_ctx_inf), "Infant Embryo (Shared DNA)", f"~{int(mask_ctx_inf.sum()):,} ctx synapses"),
        (ax_ta, _tract_matrix(mask_ctx_a), "Adult Twin A (Volatile KV)", f"{int(mask_ctx_a.sum()):,} ctx synapses"),
        (ax_tb, _tract_matrix(mask_ctx_b), "Adult Twin B (Delayed Frames)", f"{int(mask_ctx_b.sum()):,} ctx synapses"),
    ]:
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="magma", aspect="auto")
        # Draw block boundaries: rows [0..3 Scur, 4..7 Slag, 8..15 Hf, 16..23 Hm], cols [0..7 Hf, 8..15 Hm]
        for y in (3.5, 7.5, 15.5):
            ax.axhline(y, color="#ffffff", lw=0.9, alpha=0.85)
        ax.axvline(7.5, color="#ffffff", lw=0.9, alpha=0.85)
        ax.set_yticks([1.5, 5.5, 11.5, 19.5])
        ax.set_yticklabels(["S_cur", "S_lag", "H_fast", "H_mem"], fontsize=8.0)
        ax.set_xticks([3.5, 11.5])
        ax.set_xticklabels(["H_fast", "H_mem"], fontsize=8.5)
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=15)
        ax.text(0.5, 1.015, sub, ha="center", va="bottom", transform=ax.transAxes, fontsize=8.0, color="#475569")

    # Colorbar on the right of Twin B heatmap
    cbar = fig.colorbar(im, ax=[ax_inf, ax_ta, ax_tb], fraction=0.018, pad=0.02)
    cbar.set_label("Tract Synapse Density", fontsize=8.5)

    # Panel B: Pathway density & epigenetic state comparison
    ta = metrics["twin_a_stats"]
    tb = metrics["twin_b_stats"]
    cats = ["S_lag→H_fast", "S_cur→H_mem", "H_mem→H_mem", "H_fast→Out256", "H_mem→Out256", "WM Usage\n(Epigenetic)"]
    va = [
        ta["slag_hf_density"],
        ta["scur_hm_density"],
        ta["hm_rec_density"],
        ta["hf_out_density"],
        ta["hm_out_density"],
        ta["wm_usage_ema"],
    ]
    vb = [
        tb["slag_hf_density"],
        tb["scur_hm_density"],
        tb["hm_rec_density"],
        tb["hf_out_density"],
        tb["hm_out_density"],
        tb["wm_usage_ema"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_div.bar(x - w / 2, va, width=w, color="#0f766e", label="Twin A (Volatile 256B KV)")
    b2 = ax_div.bar(x + w / 2, vb, width=w, color="#7c3aed", label="Twin B (Delayed 256B Frames)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_div.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax_div.set_xticks(x)
    ax_div.set_xticklabels(cats, fontsize=8.6)
    ax_div.set_ylim(0, max(max(va), max(vb)) * 1.30 + 0.08)
    ax_div.set_ylabel("Density / Activity", fontsize=9.5)
    ax_div.set_title(
        f"B. Microcolumn Tract Divergence (n={metrics['n_pairs']} pairs | Pure-Exp Jaccard={metrics['pure_experience_jaccard_combined']:.3f})",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_div.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax_div.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.3)

    # Panel C: Cross-Habitat Swap on 256-way exact-byte prediction
    cs = metrics["cross_swap_256byte"]
    sx = np.arange(2)
    sw = 0.32
    ba = ax_swap.bar(sx - sw / 2, [cs["twin_a_on_habitat_a"] * 100, cs["twin_a_on_habitat_b"] * 100], width=sw, color="#0f766e", label="Adult Twin A")
    bb = ax_swap.bar(sx + sw / 2, [cs["twin_b_on_habitat_a"] * 100, cs["twin_b_on_habitat_b"] * 100], width=sw, color="#7c3aed", label="Adult Twin B")
    for bars in (ba, bb):
        for bar in bars:
            h = bar.get_height()
            ax_swap.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_swap.set_xticks(sx)
    ax_swap.set_xticklabels(["Test: Hab A\n(Volatile KV)", "Test: Hab B\n(Delayed Frames)"], fontsize=8.8)
    ax_swap.set_ylim(0, 112)
    ax_swap.set_ylabel("256-Way Exact-Byte Acc (%)", fontsize=9.5)
    ax_swap.set_title("C. Cross-Habitat Swap\n(Frozen Adult Mask)", fontsize=10.5, fontweight="bold", pad=8)
    ax_swap.grid(axis="y", color="#f1f5f9", lw=0.8)
    ax_swap.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle("Zygote v0.2 — Identical-DNA Microcolumnar Twin Differentiation (24 Columns, ~164K Candidate Synapses)", fontsize=12.8, fontweight="bold", y=0.97)
    fig.text(0.5, 0.015, "Both twins cloned from the exact same cortex_seed_genome.npz (< 1 KB DNA) | 256-byte chance = 0.39%", ha="center", fontsize=8.2, color="#64748b")
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)
