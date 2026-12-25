"""Publication-grade plots for Zygote v0.4 hardware block sparsity & LLM/RAG showdown."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_v4_sparse_speedup(sparse_data: dict, out_path: str | Path) -> None:
    """Plot `COL_DIM=32` `mx.block_masked_mm` wall-clock latency & speedup at 75% sparsity."""
    rows = [r for r in sparse_data["results"] if abs(r["sparsity"] - 0.75) < 1e-3]
    if not rows:
        rows = sparse_data["results"]
    ns = [str(r["n"]) for r in rows]
    sp_ms = [r["sparse_ms"] for r in rows]
    md_ms = [r["masked_dense_ms"] for r in rows]
    dn_ms = [r["dense_ms"] for r in rows]
    su_md = [r["speedup_vs_masked"] for r in rows]
    su_dn = [r["speedup_vs_dense"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(ns))
    w = 0.25
    ax1.bar(x - w, md_ms, width=w, color="#94a3b8", label="Fake Sparse (w * mask)")
    ax1.bar(x, dn_ms, width=w, color="#3b82f6", label="Unmasked Dense")
    ax1.bar(x + w, sp_ms, width=w, color="#0f766e", label="block_masked_mm (COL_DIM=32)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"N={n}" for n in ns])
    ax1.set_ylabel("Forward Latency (ms, B=64)")
    ax1.set_title("Metal GPU Latency @ 75% Block Sparsity", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(x, su_md, marker="o", linewidth=2.2, color="#0f766e", label="Speedup vs w * mask")
    ax2.plot(x, su_dn, marker="s", linewidth=2.2, color="#7c3aed", label="Speedup vs Dense")
    ax2.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.1)
    for i, (m, d) in enumerate(zip(su_md, su_dn)):
        ax2.text(i, m + 0.14, f"{m:.2f}×", ha="center", fontsize=8.5, color="#0f766e", fontweight="bold")
        ax2.text(i, d - 0.24, f"{d:.2f}×", ha="center", fontsize=8.0, color="#5b21b6")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"N={n}" for n in ns])
    ax2.set_ylim(0, max(su_md) + 0.85)
    ax2.set_ylabel("Wall-Clock Speedup (×)")
    ax2.set_title("Real Hardware Speedup (M5 Pro GPU)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Zygote v0.4 True Block-Sparse Kernel (MLX {sparse_data.get('mlx_version', '')}, block_size=32)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v4_showdown(metrics: dict, out_path: str | Path) -> None:
    """Plot bilingual dynamic QA showdown + capacity probe (v0.3 vs v0.4)."""
    b_models = metrics["bilingual_suite"]["models"]
    order = [m for m in ("zygote_v4", "rag_recency_hybrid", "rag_cosine", "rolling_summary", "frozen_context") if m in b_models]
    labels_map = {
        "zygote_v4": "Zygote v0.4\n(Block-Sparse)",
        "rag_recency_hybrid": "RAG\n(Recency+BM25)",
        "rag_cosine": "RAG\n(Cosine)",
        "rolling_summary": "Rolling\nSummary",
        "frozen_context": "Frozen LLM\n(No Memory)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(order))
    w = 0.20
    metrics_spec = [
        ("paraphrase_acc", "Paraphrase Recall", "#2563eb"),
        ("update_override_acc", "Update Override", "#0f766e"),
        ("retained_acc", "Long-Term Retained", "#7c3aed"),
        ("stale_rate", "Stale Halluc. (↓)", "#be123c"),
    ]
    for i, (key, lbl, color) in enumerate(metrics_spec):
        vals = [b_models[m].get(key, 0.0) * 100.0 for m in order]
        offset = (i - 1.5) * w
        ax1.bar(x + offset, vals, width=w * 0.92, color=color, label=lbl, alpha=0.90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([labels_map.get(m, m) for m in order], fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate / Accuracy (%)")
    ax1.set_title("Dynamic Bilingual QA Showdown (Same Frozen Qwen3-4B-4bit)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.0, loc="upper center", ncol=4, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Capacity Probe M=30..500 (v0.3 char-only vs v0.4 semantic block-sparse)
    cap = metrics.get("capacity_probe", [])
    if cap:
        ms = [str(r["m"]) for r in cap]
        xc = np.arange(len(ms))
        v3_ex = [r["v3_exact_acc"] * 100.0 for r in cap]
        v4_ex = [r["v4_exact_acc"] * 100.0 for r in cap]
        v4_sl = [r["v4_post_sleep_acc"] * 100.0 for r in cap]
        ax2.plot(xc, v4_ex, marker="o", linewidth=2.3, color="#0f766e", label="Zygote v0.4 (Wake)")
        ax2.plot(xc, v4_sl, marker="^", linewidth=1.8, linestyle="--", color="#2563eb", label="Zygote v0.4 (Post-Sleep)")
        ax2.plot(xc, v3_ex, marker="s", linewidth=2.0, color="#be123c", label="Zygote v0.3 (Char-Only)")
        ax2.set_xticks(xc)
        ax2.set_xticklabels([f"M={m}" for m in ms])
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("Exact Recall After 33% Updates (%)")
        ax2.set_title("Capacity & Crosstalk Scaling (M=30→500)", fontweight="bold")
        ax2.grid(axis="y", alpha=0.25, linestyle="--")
        ax2.legend(fontsize=8.0, loc="lower left", frameon=True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Zygote v0.4 Head-to-Head vs RAG & Rolling Summary ({metrics.get('llm_model', 'Qwen3-4B-4bit')})",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
