"""Zygote v0.7 master runner & publication plots (`v7_ood_pareto.png`, `v7_robot_arm.png`, `v7_real_stream.png`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .v7_graph_law import run_v7_graph_study
from .v7_real_stream import run_v7_real_stream_study
from .v7_robot_arm import run_v7_robot_arm_study


def plot_v7_ood_pareto(graph_data: dict[str, Any], out_path: Path) -> None:
    ev = graph_data["eval"]
    tags = ["6dom_1024", "10dom_1024", "10dom_2048", "10dom_4096"]
    labels = ["6-Dom\nN=1024", "10-Dom\nN=1024", "10-Dom\nN=2048", "10-Dom\nN=4096"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
    x = np.arange(len(tags))
    w = 0.34
    for i, (m, lbl, col) in enumerate((("zygote_v7", "Zygote v0.7 Bounded (88 B)", "#0f766e"), ("plain_sparse_delta", "plain_sparse_delta (origin)", "#64748b"))):
        ret = [ev[t][m]["mean_retained_2hop"] * 100.0 for t in tags]
        mut = [ev[t][m]["mutated_2hop_acc"] * 100.0 for t in tags]
        ax1.bar(x + (i - 0.5) * w, ret, width=w * 0.92, color=col, label=lbl, alpha=0.92)
        ax2.bar(x + (i - 0.5) * w, mut, width=w * 0.92, color=col, label=lbl, alpha=0.92)

    # Mark v0.6's old over-consolidation failure point on N=2048 mutation for direct comparison!
    ax2.axhline(25.0, color="#be123c", linestyle="--", linewidth=1.3, label="v0.6 OOD N=2048 mut (25.0%)")

    for ax, title, yl in (
        (ax1, "Mean 2-Hop Retention Across Scales (%)", "Mean Retained 2-Hop (%)"),
        (ax2, "Silent Mutation B→C_new Across Scales (%)", "Mutated 2-Hop Accuracy (%)"),
    ):
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.0)
        ax.set_ylim(0, 118); ax.set_ylabel(yl); ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--"); ax.legend(fontsize=8.0, loc="upper left", frameon=True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    sp4k = ev["10dom_4096"]["zygote_v7"].get("speedup_vs_masked", 0.0)
    fig.suptitle(f"Zygote v0.7 Bounded Plasticity Law (88 B DNA, N=4096 Block-Sparse Speedup={sp4k:.2f}×)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v7_robot_arm(arm_data: dict[str, Any], out_path: Path) -> None:
    models = arm_data["models"]
    regs = np.arange(1, arm_data["n_regimes"] + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    specs = [
        ("zygote_v7", "Zygote v0.7 FA+NLMS (0-BP)", "#0f766e", "-"),
        ("tuned_continual_backprop", "Tuned CBP (Nature 2024)", "#d97706", "--"),
        ("tuned_adam_mlp", "Tuned Adam MLP", "#be123c", "-."),
        ("online_rls", "Online RLS (Linear)", "#2563eb", ":"),
        ("frozen_pretrained_mlp", "Frozen Pretrained MLP", "#94a3b8", "-"),
    ]
    for k, lbl, col, ls in specs:
        arr = np.asarray(models[k]["mse_curve"], dtype=np.float32)
        sm = np.convolve(np.pad(arr, (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")[: len(arr)]
        ax1.plot(regs, sm, color=col, linestyle=ls, linewidth=2.1, label=f"{lbl} (late={models[k]['late_mse']:.3f})")
    ax1.set_xlim(1, len(regs)); ax1.set_ylim(0, min(1.5, max(models["tuned_adam_mlp"]["mean_mse"] * 3.0, 0.8)))
    ax1.set_xlabel("Unannounced 2-Link Arm Regime (1..80)")
    ax1.set_ylabel("Inverse-Dynamics Torque MSE (↓)")
    ax1.set_title("80-Regime Real Lagrangian 2-Link Arm (Payload 0.25–3.5×)", fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--"); ax1.legend(fontsize=7.7, loc="upper right", frameon=True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    order = [k for k, *_ in specs]
    y = np.arange(len(order))
    vals = [models[k]["late_mse"] for k in order]
    ax2.barh(y, vals, color=[c for _, _, c, _ in specs], alpha=0.9)
    for i, k in enumerate(order):
        ax2.text(vals[i] + max(vals) * 0.02, i, f"{vals[i]:.3f} | {models[k]['control_hz']:,.0f}Hz", va="center", fontsize=8.0)
    ax2.set_yticks(y); ax2.set_yticklabels([lbl.split(" (")[0] for _, lbl, *_ in specs], fontsize=8.6)
    ax2.invert_yaxis(); ax2.set_xlim(0, max(vals) * 1.48)
    ax2.set_xlabel("Held-Out Late MSE (R61..80, 5 Seeds ↓)")
    ax2.set_title("Late MSE & Real-Time Control Frequency", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Zygote v0.7 Goal 2 — Real Rigid-Body Inverse Dynamics (M(q)q̈ + C(q,q̇)q̇ + G(q) = τ)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v7_real_stream(stream_data: dict[str, Any], out_path: Path) -> None:
    models = stream_data["models"]
    doms = ["Python", "Markdown_EN", "JSON", "Chinese_Prose"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.3, 1.1]})
    specs = [
        ("zygote_v7_byte", "Zygote v0.7 (0-BP FA+Dual)", "#0f766e", "-"),
        ("online_adam_byte_mlp", "Online Adam MLP (Backprop)", "#be123c", "--"),
        ("online_linear_delta", "Online Linear Delta", "#2563eb", ":"),
        ("frozen_pretrained_byte_mlp", "Frozen Python-Only MLP", "#94a3b8", "-."),
    ]
    xb = np.arange(1, 65)
    for k, lbl, col, ls in specs:
        arr = np.asarray(models[k]["recovery_64b_curve"], dtype=np.float32)
        sm = np.convolve(np.pad(arr, (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")[:64]
        ax1.plot(xb, sm, color=col, linestyle=ls, linewidth=2.1, label=f"{lbl} (BPB={models[k]['overall_bpb']:.2f})")
    ax1.set_xlim(1, 64); ax1.set_xlabel("Bytes After Sudden Domain Switch")
    ax1.set_ylabel("Bits-Per-Byte (BPB, ↓ better)")
    ax1.set_title("Post-Switch Online Recovery (First 64 Bytes)", fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--"); ax1.legend(fontsize=7.7, loc="upper right", frameon=True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    xd = np.arange(len(doms)); w = 0.20
    for i, (k, lbl, col, _) in enumerate(specs):
        vals = [models[k]["by_domain_bpb"][d] for d in doms]
        ax2.bar(xd + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=lbl.split(" (")[0], alpha=0.9)
    ax2.set_xticks(xd); ax2.set_xticklabels(["Python", "Markdown\n(EN)", "JSON", "Chinese\nProse"], fontsize=8.8)
    ax2.set_ylabel("Bits-Per-Byte (↓ better)")
    ax2.set_title("Per-Domain Streaming BPB (Zero Pretraining)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--"); ax2.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Zygote v0.7 Goal 3 — Real Multi-Domain Non-Stationary Byte Stream (Repo Corpora)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Zygote v0.7 suite.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--graph-pop", type=int, default=16)
    parser.add_argument("--graph-gens", type=int, default=20)
    parser.add_argument("--arm-pop", type=int, default=18)
    parser.add_argument("--arm-gens", type=int, default=24)
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    graph_res = run_v7_graph_study(pop_size=args.graph_pop, generations=args.graph_gens)
    arm_res = run_v7_robot_arm_study(pop_size=args.arm_pop, generations=args.arm_gens)
    stream_res = run_v7_real_stream_study(repo_root=".")

    payload = {
        "schema_version": "v7_metrics",
        "graph_study": graph_res,
        "robot_arm_study": arm_res,
        "real_stream_study": stream_res,
    }
    out_json = args.results_dir / "v7_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_v7_ood_pareto(graph_res, args.results_dir / "v7_ood_pareto.png")
    plot_v7_robot_arm(arm_res, args.results_dir / "v7_robot_arm.png")
    plot_v7_real_stream(stream_res, args.results_dir / "v7_real_stream.png")
    print(f"[v7] Saved -> {out_json}, v7_ood_pareto.png, v7_robot_arm.png, v7_real_stream.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
