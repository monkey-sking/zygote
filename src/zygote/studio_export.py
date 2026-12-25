"""Export Zygote v0.1 & v0.2 structural snapshots, 256-byte traces, lesion ablations,
and a zero-dependency standalone interactive HTML5 laboratory (`studio/zygote_studio.html`).

CLI usage:
    python -m zygote.studio_export --results-dir results --out-html studio/zygote_studio.html
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .cortex_envs import (
    ByteStreamEpisode,
    VOCAB_BYTES,
    build_delayed_frame_episode,
    build_kv_rebind_episode,
)
from .cortex_genome import (
    COL_DIM,
    D_CORTEX_GENOME,
    N_CANDIDATE_CTX,
    N_CANDIDATE_OUT,
    N_CANDIDATE_TOTAL,
    N_CORTEX,
    N_H,
    N_HF,
    N_HM,
    N_MICROCOLS,
    N_SCUR,
    N_SLAG,
    N_TARGET_COLS,
    SLICE_HF as CTX_SLICE_HF,
    SLICE_HM as CTX_SLICE_HM,
    SLICE_SCUR,
    SLICE_SLAG,
    T_SLICE_HF,
    T_SLICE_HM,
    cortex_genome_bytes,
    decode_cortex_genomes,
    default_cortex_genome,
    load_cortex_genome,
)
from .cortex_organism import BatchedCortex
from .envs import DelayedRhythmEnv, ForagingPoisonEnv
from .genome import (
    D_GENOME,
    N_H_FAST,
    N_H_MEM,
    N_MOTOR,
    N_SENSORY,
    N_TOTAL,
    decode_genomes,
    default_genome,
    genome_byte_size,
    load_genome,
)
from .organism import BatchedPopulation


def _byte_to_char(byte_id: int) -> str:
    """Convert raw byte 0..255 into printable single-char/escaped label."""
    if 32 <= byte_id <= 126:
        return chr(byte_id)
    return f"0x{byte_id:02X}"


def _binary_mask_list(mask_2d: np.ndarray) -> list[list[int]]:
    return (np.asarray(mask_2d) > 0.5).astype(int).tolist()


def _tract_matrix_list(mask_ctx_2d: np.ndarray, decimals: int = 4) -> list[list[float]]:
    """Aggregate [384, 256] binary mask into [24, 16] microcolumn tract density matrix."""
    mat = np.asarray(mask_ctx_2d, dtype=np.float32).reshape(
        N_MICROCOLS, COL_DIM, N_TARGET_COLS, COL_DIM
    )
    dens = mat.mean(axis=(1, 3))
    return np.round(dens, decimals).tolist()


def _jaccard_distance_2d(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = np.asarray(m1) > 0.5
    b2 = np.asarray(m2) > 0.5
    inter = float(np.logical_and(b1, b2).sum())
    union = float(np.logical_or(b1, b2).sum())
    return float(1.0 - inter / max(union, 1.0))


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_v01_snapshot(theta_v01: np.ndarray, used_default: bool) -> dict[str, Any]:
    """Run deterministic v0.1 twin development + Habitat A trajectory snapshot."""
    dev_steps = 200
    morph_interval = 25
    snapshot_steps = {0, 50, 100, 150, 200}

    dna_a = decode_genomes(theta_v01[None, :], embryo_noise_std=0.0, embryo_seed=314, per_individual_noise=False)
    dna_b = decode_genomes(theta_v01[None, :], embryo_noise_std=0.0, embryo_seed=314, per_individual_noise=False)

    twin_a = BatchedPopulation(dna_a, seed=324)
    twin_b = BatchedPopulation(dna_b, seed=324)

    env_a = ForagingPoisonEnv(1, reversal_interval=40, session_len=12, seed=334)
    env_b = DelayedRhythmEnv(1, delay_steps=2, reversal_interval=200, seed=344)

    s_a, i_a = env_a.reset(seed=334)
    s_b, i_b = env_b.reset(seed=344)

    infant_mask_np = np.array(twin_a.infant_mask[0])
    dale_sign_list = [int(round(float(x))) for x in np.array(dna_a.dale_sign[0])]

    dev_snapshots: list[dict[str, Any]] = [
        {
            "step": 0,
            "stage_label": "Infant Overgrowth (Step 0)",
            "twin_a_active_edges": int((infant_mask_np > 0.5).sum()),
            "twin_b_active_edges": int((infant_mask_np > 0.5).sum()),
            "jaccard_divergence": 0.0,
            "twin_a_mask": _binary_mask_list(infant_mask_np),
            "twin_b_mask": _binary_mask_list(infant_mask_np),
        }
    ]

    for t in range(dev_steps):
        if i_a["reset_transient"]:
            twin_a.reset_transient()
        act_a, _, _ = twin_a.forward_step(s_a, sample_actions=False, deterministic_eval=True)
        ns_a, rew_a, _, ni_a = env_a.step(act_a)
        twin_a.plasticity_step(act_a, rew_a, i_a["scored"], i_a["is_delay"])
        s_a, i_a = ns_a, ni_a

        if i_b["reset_transient"]:
            twin_b.reset_transient()
        act_b, _, _ = twin_b.forward_step(s_b, sample_actions=False, deterministic_eval=True)
        ns_b, rew_b, _, ni_b = env_b.step(act_b)
        twin_b.plasticity_step(act_b, rew_b, i_b["scored"], i_b["is_delay"])
        s_b, i_b = ns_b, ni_b

        step_num = t + 1
        if step_num % morph_interval == 0:
            twin_a.developmental_remodel()
            twin_b.developmental_remodel()
            twin_a.eval_state()
            twin_b.eval_state()

        if step_num in snapshot_steps:
            ma = np.array(twin_a.mask[0])
            mb = np.array(twin_b.mask[0])
            dev_snapshots.append(
                {
                    "step": step_num,
                    "stage_label": (
                        f"Adult Stage (Step {step_num})"
                        if step_num == dev_steps
                        else f"Remodel Stage (Step {step_num})"
                    ),
                    "twin_a_active_edges": int((ma > 0.5).sum()),
                    "twin_b_active_edges": int((mb > 0.5).sum()),
                    "jaccard_divergence": round(_jaccard_distance_2d(ma, mb), 4),
                    "twin_a_mask": _binary_mask_list(ma),
                    "twin_b_mask": _binary_mask_list(mb),
                }
            )

    twin_a.eval_state()
    twin_b.eval_state()
    adult_a_mask = np.array(twin_a.mask[0])
    adult_b_mask = np.array(twin_b.mask[0])
    st_a = {k: round(float(v[0]), 4) for k, v in twin_a.topology_stats().items()}
    st_b = {k: round(float(v[0]), 4) for k, v in twin_b.topology_stats().items()}

    # Short deterministic Habitat A reversal + context-wipe trajectory (120 steps)
    traj_steps = 120
    dna_traj = decode_genomes(theta_v01[None, :], embryo_noise_std=0.0, embryo_seed=501, per_individual_noise=False)
    pop_traj = BatchedPopulation(dna_traj, seed=511)
    env_traj = ForagingPoisonEnv(1, reversal_interval=40, session_len=12, seed=521)
    s_t, info_t = env_traj.reset(seed=521)
    recent_hits: list[float] = []
    trajectory: list[dict[str, Any]] = []

    for t in range(traj_steps):
        rst = bool(info_t["reset_transient"])
        rev = bool(info_t["is_reversal"])
        if rst:
            pop_traj.reset_transient()
        act_t, _, _ = pop_traj.forward_step(s_t, sample_actions=False, deterministic_eval=True)
        ns_t, rew_t, corr_t, ninfo_t = env_traj.step(act_t)
        pop_traj.plasticity_step(act_t, rew_t, info_t["scored"], info_t["is_delay"])
        if (t + 1) <= 75 and (t + 1) % 25 == 0:
            pop_traj.developmental_remodel()
            pop_traj.eval_state()

        hit = float(corr_t[0])
        recent_hits.append(hit)
        win = recent_hits[-12:]
        acc_rolling = float(sum(win) / len(win))
        active_edges = int((np.array(pop_traj.mask[0]) > 0.5).sum())
        trajectory.append(
            {
                "t": int(t),
                "acc_rolling": round(acc_rolling, 4),
                "correct": bool(corr_t[0]),
                "reset_transient": rst,
                "is_reversal": rev,
                "active_edges": active_edges,
            }
        )
        s_t, info_t = ns_t, ninfo_t

    return {
        "used_default_genome": used_default,
        "genome_genes": int(D_GENOME),
        "genome_bytes": int(genome_byte_size(theta_v01)),
        "n_total_neurons": int(N_TOTAL),
        "block_sizes": {
            "sensory": int(N_SENSORY),
            "h_fast": int(N_H_FAST),
            "h_mem": int(N_H_MEM),
            "motor": int(N_MOTOR),
        },
        "dale_sign": dale_sign_list,
        "infant_mask": _binary_mask_list(infant_mask_np),
        "twin_a_mask": _binary_mask_list(adult_a_mask),
        "twin_b_mask": _binary_mask_list(adult_b_mask),
        "twin_jaccard_divergence": round(_jaccard_distance_2d(adult_a_mask, adult_b_mask), 4),
        "twin_a_stats": st_a,
        "twin_b_stats": st_b,
        "dev_snapshots": dev_snapshots,
        "habitat_a_trajectory": trajectory,
    }


def _record_byte_stream(pop: BatchedCortex, ep: ByteStreamEpisode) -> list[dict[str, Any]]:
    """Step through a 256-byte episode with `return_preds=True` and record per-byte telemetry."""
    records: list[dict[str, Any]] = []
    T = len(ep.bytes_seq)
    for t in range(T):
        rst = bool(ep.reset_mask[t])
        if rst:
            pop.reset_transient()
        b_id = int(ep.bytes_seq[t])
        nb_id = int(ep.next_bytes[t])
        tgt_id = int(ep.target_bytes[t])
        is_sc = bool(ep.scored_mask[t])
        is_pw = bool(ep.post_wipe_mask[t])

        preds, _ = pop.forward_byte(b_id, return_preds=True)
        assert preds is not None
        pred_id = int(preds[0])
        g_wm_val = float(np.array(pop.last_g_wm)[0])
        hf_norm = float(np.linalg.norm(np.array(pop.h_hf[0])))
        hm_norm = float(np.linalg.norm(np.array(pop.h_hm[0])))

        pop.plasticity_byte(nb_id)
        g_ach_val = float(np.array(pop.last_g_ach)[0])

        if (t + 1) % 40 == 0:
            pop.eval_state()

        records.append(
            {
                "t": int(t),
                "byte_id": b_id,
                "char": _byte_to_char(b_id),
                "next_byte_id": nb_id,
                "next_char": _byte_to_char(nb_id),
                "target_byte_id": tgt_id,
                "target_char": _byte_to_char(tgt_id),
                "pred_byte_id": pred_id,
                "pred_char": _byte_to_char(pred_id),
                "scored": is_sc,
                "post_wipe": is_pw,
                "reset_transient": rst,
                "g_ach": round(g_ach_val, 4),
                "g_wm": round(g_wm_val, 4),
                "h_hf_norm": round(hf_norm, 4),
                "h_hm_norm": round(hm_norm, 4),
                "correct": bool(pred_id == tgt_id),
            }
        )
    pop.eval_state()
    return records


def _clone_adult_with_lesion(template: BatchedCortex, mode: str, seed: int) -> BatchedCortex:
    """Clone developed adult cortex and optionally apply targeted H_mem or H_fast lesion."""
    p = BatchedCortex(template.dna, seed=seed)
    mc = np.array(template.mask_ctx, copy=True)
    mo = np.array(template.mask_out, copy=True)

    if mode == "lesion_hmem":
        mc[:, CTX_SLICE_HM, T_SLICE_HM] = 0.0
        mc[:, SLICE_SCUR, T_SLICE_HM] = 0.0
        mo[:, T_SLICE_HM, :] = 0.0
    elif mode == "lesion_hfast":
        mc[:, :, T_SLICE_HF] = 0.0
        mo[:, T_SLICE_HF, :] = 0.0
    elif mode != "intact":
        raise ValueError(f"Unknown lesion mode: {mode}")

    p.mask_ctx = mx.array(mc)
    p.infant_mask_ctx = mx.array(template.infant_mask_ctx)
    p.mask_out = mx.array(mo)
    p.infant_mask_out = mx.array(template.infant_mask_out)
    p.w_ctx = mx.array(np.array(template.w_ctx) * mc)
    p.w_out_fast = mx.zeros_like(template.w_out_fast)
    p.w_out_slow = mx.zeros_like(template.w_out_slow)
    p.surprise_ema = mx.array(template.surprise_ema)
    p.wm_usage_ema = mx.array(template.wm_usage_ema)
    p.epigenetic_locked = True
    p.eval_state()
    return p


def _eval_lesioned_episode(
    pop: BatchedCortex,
    ep: ByteStreamEpisode,
    use_post_wipe_mask: bool,
) -> tuple[float, int, int]:
    """Evaluate exact-byte accuracy on post-wipe (Hab A) or scored delayed queries (Hab B)."""
    hits = 0
    total = 0
    for t in range(len(ep.bytes_seq)):
        if ep.reset_mask[t]:
            pop.reset_transient()
        eval_here = bool(ep.post_wipe_mask[t]) if use_post_wipe_mask else bool(ep.scored_mask[t])
        preds, _ = pop.forward_byte(int(ep.bytes_seq[t]), return_preds=eval_here)
        if eval_here:
            assert preds is not None
            total += 1
            if int(preds[0]) == int(ep.target_bytes[t]):
                hits += 1
        pop.plasticity_byte(int(ep.next_bytes[t]))
        if (t + 1) % 40 == 0:
            pop.eval_state()
    pop.eval_state()
    acc = float(hits / max(total, 1))
    return acc, hits, total


def _build_v02_snapshot(theta_v02: np.ndarray, used_default: bool) -> dict[str, Any]:
    """Run deterministic v0.2 microcolumnar twins, 256-byte streams, and lesion ablations."""
    dna_a = decode_cortex_genomes(theta_v02[None, :], embryo_noise_std=0.0, embryo_seed=777, per_individual_noise=False)
    dna_b = decode_cortex_genomes(theta_v02[None, :], embryo_noise_std=0.0, embryo_seed=777, per_individual_noise=False)

    twin_a = BatchedCortex(dna_a, seed=787)
    twin_b = BatchedCortex(dna_b, seed=787)

    dev_ep_a = build_kv_rebind_episode(
        n_regimes=2, n_post_wipe_sessions=2, exposure_passes=2, queries_per_session=6, seed=797
    )
    dev_ep_b = build_delayed_frame_episode(
        n_regimes=2, exposure_passes=2, queries_per_regime=8, delay_range=(5, 7), seed=807
    )

    morph_interval = 55
    for t in range(len(dev_ep_a.bytes_seq)):
        if dev_ep_a.reset_mask[t]:
            twin_a.reset_transient()
        twin_a.forward_byte(int(dev_ep_a.bytes_seq[t]), return_preds=False)
        twin_a.plasticity_byte(int(dev_ep_a.next_bytes[t]))
        if (t + 1) % morph_interval == 0:
            twin_a.developmental_remodel()
        if (t + 1) % 40 == 0:
            twin_a.eval_state()

    for t in range(len(dev_ep_b.bytes_seq)):
        if dev_ep_b.reset_mask[t]:
            twin_b.reset_transient()
        twin_b.forward_byte(int(dev_ep_b.bytes_seq[t]), return_preds=False)
        twin_b.plasticity_byte(int(dev_ep_b.next_bytes[t]))
        if (t + 1) % morph_interval == 0:
            twin_b.developmental_remodel()
        if (t + 1) % 40 == 0:
            twin_b.eval_state()

    twin_a.eval_state()
    twin_b.eval_state()

    inf_ctx = np.array(twin_a.infant_mask_ctx[0])
    ta_ctx = np.array(twin_a.mask_ctx[0])
    tb_ctx = np.array(twin_b.mask_ctx[0])
    ta_stats = {k: round(float(v[0]), 4) for k, v in twin_a.topology_stats().items()}
    tb_stats = {k: round(float(v[0]), 4) for k, v in twin_b.topology_stats().items()}

    # Byte-by-byte inspection streams (`stream_a` and `stream_b`)
    ep_stream_a = build_kv_rebind_episode(
        n_regimes=1,
        n_post_wipe_sessions=2,
        exposure_passes=1,
        queries_per_session=6,
        seed=101,
    )
    ep_stream_b = build_delayed_frame_episode(
        n_regimes=1,
        exposure_passes=1,
        queries_per_regime=6,
        delay_range=(5, 7),
        seed=202,
    )

    probe_a = _clone_adult_with_lesion(twin_a, "intact", seed=901)
    probe_b = _clone_adult_with_lesion(twin_b, "intact", seed=902)
    stream_a = _record_byte_stream(probe_a, ep_stream_a)
    stream_b = _record_byte_stream(probe_b, ep_stream_b)

    # Lesion ablation experiments across Habitat A and Habitat B
    ep_ablate_a = build_kv_rebind_episode(
        n_regimes=2,
        n_post_wipe_sessions=2,
        exposure_passes=2,
        queries_per_session=8,
        seed=303,
    )
    ep_ablate_b = build_delayed_frame_episode(
        n_regimes=2,
        exposure_passes=1,
        queries_per_regime=10,
        delay_range=(5, 7),
        seed=404,
    )

    lesion_ablation: dict[str, Any] = {}
    for mode in ("intact", "lesion_hmem", "lesion_hfast"):
        org_a = _clone_adult_with_lesion(twin_a, mode, seed=950)
        org_b = _clone_adult_with_lesion(twin_b, mode, seed=960)

        st_la = org_a.topology_stats()
        st_lb = org_b.topology_stats()

        acc_a, hits_a, tot_a = _eval_lesioned_episode(org_a, ep_ablate_a, use_post_wipe_mask=True)
        acc_b, hits_b, tot_b = _eval_lesioned_episode(org_b, ep_ablate_b, use_post_wipe_mask=False)

        lesion_ablation[mode] = {
            "mode": mode,
            "habitat_a_post_wipe_acc": round(acc_a, 4),
            "habitat_a_hits": int(hits_a),
            "habitat_a_queries": int(tot_a),
            "habitat_a_active_synapses": int(round(float(st_la["active_total_synapses"][0]))),
            "habitat_a_ctx_synapses": int(round(float(st_la["active_ctx_synapses"][0]))),
            "habitat_a_out_synapses": int(round(float(st_la["active_out_synapses"][0]))),
            "habitat_a_tract": _tract_matrix_list(np.array(org_a.mask_ctx[0])),
            "habitat_b_delayed_acc": round(acc_b, 4),
            "habitat_b_hits": int(hits_b),
            "habitat_b_queries": int(tot_b),
            "habitat_b_active_synapses": int(round(float(st_lb["active_total_synapses"][0]))),
            "habitat_b_ctx_synapses": int(round(float(st_lb["active_ctx_synapses"][0]))),
            "habitat_b_out_synapses": int(round(float(st_lb["active_out_synapses"][0]))),
            "habitat_b_tract": _tract_matrix_list(np.array(org_b.mask_ctx[0])),
        }

    return {
        "used_default_genome": used_default,
        "genome_genes": int(D_CORTEX_GENOME),
        "genome_bytes": int(cortex_genome_bytes(theta_v02)),
        "vocab_bytes": int(VOCAB_BYTES),
        "n_microcols": int(N_MICROCOLS),
        "col_dim": int(COL_DIM),
        "n_target_cols": int(N_TARGET_COLS),
        "n_cortex_neurons": int(N_CORTEX),
        "n_projection_neurons": int(N_H),
        "candidate_synapses": {
            "ctx": int(N_CANDIDATE_CTX),
            "out": int(N_CANDIDATE_OUT),
            "total": int(N_CANDIDATE_TOTAL),
        },
        "microcolumn_groups": {
            "rows": [
                {"name": "S_cur", "cols": [0, 3], "neurons": int(N_SCUR)},
                {"name": "S_lag", "cols": [4, 7], "neurons": int(N_SLAG)},
                {"name": "H_fast", "cols": [8, 15], "neurons": int(N_HF)},
                {"name": "H_mem", "cols": [16, 23], "neurons": int(N_HM)},
            ],
            "target_cols": [
                {"name": "H_fast", "cols": [0, 7], "neurons": int(N_HF)},
                {"name": "H_mem", "cols": [8, 15], "neurons": int(N_HM)},
            ],
        },
        "infant_tract": _tract_matrix_list(inf_ctx),
        "twin_a_tract": _tract_matrix_list(ta_ctx),
        "twin_b_tract": _tract_matrix_list(tb_ctx),
        "twin_ctx_jaccard_divergence": round(_jaccard_distance_2d(ta_ctx, tb_ctx), 4),
        "twin_a_stats": ta_stats,
        "twin_b_stats": tb_stats,
        "stream_a": stream_a,
        "stream_b": stream_b,
        "lesion_ablation": lesion_ablation,
    }


def build_studio_data(results_dir: str | Path = "results") -> dict[str, Any]:
    """Build complete `studio_data` dictionary with graceful fallback when artifacts are absent."""
    res_path = Path(results_dir)

    seed_v01_path = res_path / "seed_genome.npz"
    if seed_v01_path.exists():
        theta_v01, _ = load_genome(seed_v01_path)
        used_def_v01 = False
    else:
        theta_v01 = default_genome()
        used_def_v01 = True

    seed_v02_path = res_path / "cortex_seed_genome.npz"
    if seed_v02_path.exists():
        theta_v02, _ = load_cortex_genome(seed_v02_path)
        used_def_v02 = False
    else:
        theta_v02 = default_cortex_genome()
        used_def_v02 = True

    metrics_v01 = _load_optional_json(res_path / "metrics.json")
    metrics_v02 = _load_optional_json(res_path / "cortex_metrics.json")
    v3_metrics = _load_optional_json(res_path / "v3_metrics.json")
    sidecar_metrics = _load_optional_json(res_path / "sidecar_metrics.json")
    v4_sparse_bench = _load_optional_json(res_path / "v4_sparse_bench.json")
    v4_showdown_metrics = _load_optional_json(res_path / "v4_showdown_metrics.json")
    v5_metrics = _load_optional_json(res_path / "v5_metrics.json")
    v6_metrics = _load_optional_json(res_path / "v6_metrics.json")
    v7_metrics = _load_optional_json(res_path / "v7_metrics.json")
    v8_metrics = _load_optional_json(res_path / "v8_metrics.json")
    v9_metrics = _load_optional_json(res_path / "v9_metrics.json")

    v01_data = _build_v01_snapshot(theta_v01, used_default=used_def_v01)
    v02_data = _build_v02_snapshot(theta_v02, used_default=used_def_v02)

    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "used_default_genome": bool(used_def_v01 or used_def_v02),
        "used_default_genome_v01": bool(used_def_v01),
        "used_default_genome_v02": bool(used_def_v02),
        "meta": {
            "project": "Zygote Bio-Developmental Neural Architecture",
            "runtime": "Apple MLX Unified Memory",
            "v01_dimensions": {
                "genes": int(D_GENOME),
                "dna_bytes": int(genome_byte_size(theta_v01)),
                "neurons": int(N_TOTAL),
                "candidate_synapses": int(N_TOTAL * N_TOTAL),
            },
            "v02_dimensions": {
                "genes": int(D_CORTEX_GENOME),
                "dna_bytes": int(cortex_genome_bytes(theta_v02)),
                "microcolumns": int(N_MICROCOLS),
                "neurons_per_column": int(COL_DIM),
                "cortical_neurons": int(N_CORTEX),
                "vocab_bytes": int(VOCAB_BYTES),
                "candidate_synapses": int(N_CANDIDATE_TOTAL),
            },
        },
        "metrics_v01": metrics_v01,
        "metrics_v02": metrics_v02,
        "v3_metrics": v3_metrics,
        "sidecar_metrics": sidecar_metrics,
        "v4_sparse_bench": v4_sparse_bench,
        "v4_showdown_metrics": v4_showdown_metrics,
        "v5_metrics": v5_metrics,
        "v6_metrics": v6_metrics,
        "v7_metrics": v7_metrics,
        "v8_metrics": v8_metrics,
        "v9_metrics": v9_metrics,
        "v01": v01_data,
        "v02": v02_data,
    }


def _safe_inline_json(payload: dict[str, Any]) -> str:
    """Serialize JSON and escape `</` -> `<\\/` so inline `<script>` never terminates early."""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/")


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Zygote Studio — Bio-Developmental Cortical Laboratory</title>
<style>
:root {
  --bg-0: #060913;
  --bg-1: #0c1222;
  --bg-2: #131c33;
  --bg-3: #1b2746;
  --border: #243356;
  --text-0: #f1f5f9;
  --text-1: #94a3b8;
  --text-2: #64748b;
  --teal: #14b8a6;
  --teal-dim: rgba(20, 184, 166, 0.16);
  --violet: #8b5cf6;
  --violet-dim: rgba(139, 92, 246, 0.16);
  --coral: #f97316;
  --rose: #fb7185;
  --rose-dim: rgba(251, 113, 133, 0.16);
  --emerald: #10b981;
  --amber: #f59e0b;
  --mono: "SFMono-Regular", ui-monospace, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: radial-gradient(circle at 15% 0%, #101a36 0%, var(--bg-0) 55%);
  color: var(--text-0);
  font-family: var(--sans);
  line-height: 1.5;
  min-height: 100vh;
}
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 18px 28px;
  background: rgba(12, 18, 34, 0.9);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 50;
  backdrop-filter: blur(10px);
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-dot {
  width: 12px; height: 12px; border-radius: 50%;
  background: linear-gradient(135deg, var(--teal), var(--violet));
  box-shadow: 0 0 12px var(--teal);
}
.brand h1 { font-size: 18px; font-weight: 700; letter-spacing: 0.3px; }
.brand span {
  font-size: 12px; font-family: var(--mono); color: var(--teal);
  background: var(--teal-dim); padding: 2px 8px; border-radius: 999px;
  border: 1px solid rgba(20, 184, 166, 0.35);
}
.meta-pills { display: flex; gap: 10px; flex-wrap: wrap; font-size: 12px; font-family: var(--mono); color: var(--text-1); }
.pill {
  padding: 4px 10px; border-radius: 6px; background: var(--bg-2); border: 1px solid var(--border);
}
.pill.warn { color: var(--amber); border-color: rgba(245, 158, 11, 0.4); }
.nav-tabs {
  display: flex; gap: 8px; padding: 14px 28px 0; border-bottom: 1px solid var(--border);
  background: var(--bg-1); overflow-x: auto;
}
.tab-btn {
  background: transparent; color: var(--text-1); border: none;
  padding: 10px 18px; font-size: 13.5px; font-weight: 600; cursor: pointer;
  border-bottom: 2px solid transparent; transition: all 0.16s ease; white-space: nowrap;
}
.tab-btn:hover { color: var(--text-0); }
.tab-btn.active {
  color: var(--teal); border-bottom-color: var(--teal);
  background: linear-gradient(180deg, transparent, rgba(20, 184, 166, 0.08));
}
.container { max-width: 1440px; margin: 0 auto; padding: 24px 28px 48px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 22px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-bottom: 22px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; margin-bottom: 22px; }
.card {
  background: rgba(19, 28, 51, 0.82); border: 1px solid var(--border);
  border-radius: 12px; padding: 18px 20px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
.card h2 { font-size: 15px; font-weight: 700; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; }
.card h3 { font-size: 13px; color: var(--text-1); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
.kpi-val { font-size: 28px; font-weight: 800; font-family: var(--mono); letter-spacing: -0.5px; }
.kpi-sub { font-size: 12px; color: var(--text-1); margin-top: 4px; }
.c-teal { color: var(--teal); }
.c-violet { color: var(--violet); }
.c-coral { color: var(--coral); }
.c-rose { color: var(--rose); }
.controls-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 14px;
}
.seg-group {
  display: inline-flex; background: var(--bg-0); padding: 3px; border-radius: 8px; border: 1px solid var(--border);
}
.seg-btn {
  background: transparent; color: var(--text-1); border: none; padding: 6px 13px;
  font-size: 12.5px; font-weight: 600; border-radius: 6px; cursor: pointer; transition: 0.15s;
}
.seg-btn.active { background: var(--bg-3); color: var(--text-0); box-shadow: 0 1px 4px rgba(0,0,0,0.4); }
.seg-btn.active.teal { background: rgba(20, 184, 166, 0.22); color: var(--teal); border: 1px solid rgba(20,184,166,0.4); }
.seg-btn.active.violet { background: rgba(139, 92, 246, 0.22); color: #c4b5fd; border: 1px solid rgba(139,92,246,0.45); }
.seg-btn.active.rose { background: rgba(251, 113, 133, 0.22); color: var(--rose); border: 1px solid rgba(251,113,133,0.45); }
.btn {
  background: var(--bg-3); color: var(--text-0); border: 1px solid var(--border);
  padding: 6px 13px; border-radius: 7px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.btn:hover { border-color: var(--teal); color: var(--teal); }
input[type="range"] {
  accent-color: var(--teal); cursor: pointer; height: 6px;
}
canvas {
  display: block; width: 100%; border-radius: 8px; background: var(--bg-0);
  border: 1px solid rgba(36, 51, 86, 0.8);
}
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--text-1); margin-top: 10px; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.table-cmp { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
.table-cmp th, .table-cmp td {
  padding: 9px 10px; text-align: left; border-bottom: 1px solid rgba(36, 51, 86, 0.6);
}
.table-cmp th { color: var(--text-1); font-weight: 600; font-size: 12px; text-transform: uppercase; }
.table-cmp td.mono { font-family: var(--mono); }
.tape-wrap {
  display: flex; flex-wrap: wrap; gap: 4px; padding: 12px; background: var(--bg-0);
  border: 1px solid var(--border); border-radius: 8px; max-height: 170px; overflow-y: auto;
  margin-bottom: 14px;
}
.byte-cell {
  font-family: var(--mono); font-size: 12.5px; min-width: 24px; height: 26px;
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: 4px; background: var(--bg-2); color: var(--text-1);
  border: 1px solid transparent; cursor: pointer; user-select: none; position: relative;
}
.byte-cell.reset { border-left: 2px solid var(--coral); }
.byte-cell.scored-ok { background: rgba(20, 184, 166, 0.18); color: var(--teal); border-color: rgba(20,184,166,0.45); font-weight: 700; }
.byte-cell.scored-err { background: rgba(251, 113, 133, 0.2); color: var(--rose); border-color: rgba(251,113,133,0.45); font-weight: 700; }
.byte-cell.current {
  outline: 2px solid #ffffff; background: var(--bg-3); color: #ffffff; z-index: 2;
  transform: scale(1.1);
}
.meter-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
.meter-box { background: var(--bg-0); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.meter-head { display: flex; justify-content: space-between; font-size: 12px; font-family: var(--mono); margin-bottom: 6px; }
.bar-track { width: 100%; height: 9px; background: var(--bg-2); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.12s ease; }
.pred-banner {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  padding: 12px 14px; border-radius: 8px; background: var(--bg-0); border: 1px solid var(--border);
  font-family: var(--mono); font-size: 13px; margin-bottom: 12px;
}
.badge {
  padding: 2px 8px; border-radius: 5px; font-size: 11.5px; font-family: var(--mono); font-weight: 700;
}
.badge-teal { background: var(--teal-dim); color: var(--teal); border: 1px solid rgba(20,184,166,0.4); }
.badge-violet { background: var(--violet-dim); color: #c4b5fd; border: 1px solid rgba(139,92,246,0.4); }
.badge-rose { background: var(--rose-dim); color: var(--rose); border: 1px solid rgba(251,113,133,0.4); }
@media (max-width: 768px) {
  .grid-2 { grid-template-columns: 1fr; }
  .topbar, .container { padding-left: 16px; padding-right: 16px; }
}
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <div class="brand-dot"></div>
    <h1>Zygote Interactive Studio</h1>
    <span>v0.1 · v0.2 · v0.3 · v0.4 Cortical Lab</span>
  </div>
  <div class="meta-pills" id="headerPills"></div>
</header>

<nav class="nav-tabs" id="mainTabs">
  <button class="tab-btn active" data-tab="tab-overview">1. 总览与核心指标</button>
  <button class="tab-btn" data-tab="tab-v01">2. v0.1 发育与双胞胎图谱</button>
  <button class="tab-btn" data-tab="tab-v02">3. v0.2 24微柱热力图与 256-Byte 透视</button>
  <button class="tab-btn" data-tab="tab-lesion">4. 脑区切除 (Lesion Ablation) 实验室</button>
  <button class="tab-btn" data-tab="tab-v03">5. v0.3 Wake-Sleep · 抗遗忘马拉松 · Sidecar</button>
  <button class="tab-btn" data-tab="tab-v04">6. v0.4 硬件真稀疏 · LLM 活体外挂 · RAG 对决</button>
  <button class="tab-btn" data-tab="tab-v05">7. v0.5 块稀疏扩容 · 多跳世界 · 连续控制</button>
  <button class="tab-btn" data-tab="tab-v06">8. v0.6 演化可塑性定律结案</button>
  <button class="tab-btn" data-tab="tab-v07">9. v0.7 有界OOD · 二连杆机械臂 · 真实字节流</button>
  <button class="tab-btn" data-tab="tab-v08">10. v0.8 ZygoteSeq 多尺度序列 · 长程归纳</button>
  <button class="tab-btn" data-tab="tab-v09">11. v0.9 Zygote-Evolve 符号演化 · 外部公开基准</button>
</nav>

<main class="container">
  <!-- TAB 1: OVERVIEW -->
  <section class="tab-panel active" id="tab-overview">
    <div class="grid-4" id="kpiCards"></div>
    <div class="grid-2">
      <div class="card">
        <h2>基因组瓶颈 → 成年突触膨胀比 <span class="badge badge-teal">Genomic Bottleneck</span></h2>
        <canvas id="expansionCanvas" width="600" height="230"></canvas>
        <div class="legend">
          <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>紧凑 DNA 种子 (&lt; 1 KB)</span>
          <span class="legend-item"><i class="swatch" style="background:#8b5cf6"></i>胚胎过生长候选/活跃突触</span>
          <span class="legend-item"><i class="swatch" style="background:#f97316"></i>BDNF 营养修剪后成年活跃突触</span>
        </div>
      </div>
      <div class="card">
        <h2>v0.1 神经回路 vs v0.2 微柱皮层架构对照 <span class="badge badge-violet">0 Backprop</span></h2>
        <table class="table-cmp" id="archCompareTable"></table>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>v0.1 持续适应基准 (48 神经元 / 清空上下文保持)</h2>
        <table class="table-cmp" id="v01BenchTable"></table>
      </div>
      <div class="card">
        <h2>v0.2 256-Byte 原始字节流基准 (24 微柱 / 163,840 候选突触)</h2>
        <table class="table-cmp" id="v02BenchTable"></table>
      </div>
    </div>
  </section>

  <!-- TAB 2: V0.1 -->
  <section class="tab-panel" id="tab-v01">
    <div class="grid-2">
      <div class="card">
        <h2>48 节点生物分层回路图 <span id="v01EdgeBadge" class="badge badge-teal"></span></h2>
        <div class="controls-row">
          <div class="seg-group" id="v01ModeSeg">
            <button class="seg-btn" data-mode="infant">Infant (胚胎过生长)</button>
            <button class="seg-btn active teal" data-mode="twin_a">Twin A (Habitat A 波动反转)</button>
            <button class="seg-btn" data-mode="twin_b">Twin B (Habitat B 延迟记忆)</button>
          </div>
        </div>
        <div class="controls-row">
          <label style="font-size:12.5px;color:var(--text-1);font-family:var(--mono);">发育阶段滑块:</label>
          <input type="range" id="v01StageSlider" min="0" max="4" value="4" style="flex:1;">
          <span id="v01StageLabel" style="font-size:12.5px;font-family:var(--mono);color:var(--teal);min-width:175px;text-align:right;"></span>
        </div>
        <canvas id="v01CircuitCanvas" width="640" height="420"></canvas>
        <div class="legend">
          <span class="legend-item"><i class="swatch" style="background:#38bdf8"></i>Sensory (0..9)</span>
          <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>H_fast 速记中间层 (10..27)</span>
          <span class="legend-item"><i class="swatch" style="background:#8b5cf6"></i>H_mem 工作记忆自环层 (28..45)</span>
          <span class="legend-item"><i class="swatch" style="background:#f97316"></i>Dale 抑制性投射 (-1) / Motor (46..47)</span>
        </div>
      </div>

      <div class="card">
        <h2>48×48 突触掩码矩阵 &amp; Habitat A 规则反转轨迹</h2>
        <canvas id="v01MatrixCanvas" width="580" height="225" style="margin-bottom:16px;"></canvas>
        <h3>Habitat A 实时规则反转 + 周期清空上下文 (reset_transient)</h3>
        <canvas id="v01TrajCanvas" width="580" height="190"></canvas>
        <div class="legend">
          <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>12 步滚动准确率</span>
          <span class="legend-item"><i class="swatch" style="background:#fb7185"></i>规则秘密反转 (is_reversal)</span>
          <span class="legend-item"><i class="swatch" style="background:#f97316"></i>清空瞬态活动 (reset_transient)</span>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: V0.2 -->
  <section class="tab-panel" id="tab-v02">
    <div class="card" style="margin-bottom:20px;">
      <h2>24×16 微柱连接密度热力图 (Infant → Twin A 速记强化 vs Twin B 工作记忆强化)
        <span class="badge badge-violet" id="v02JaccardBadge"></span>
      </h2>
      <div class="grid-3" style="margin-bottom:6px;">
        <div>
          <h3>Infant 胚胎共享初始微柱束</h3>
          <canvas id="tractInfantCanvas" width="380" height="260"></canvas>
        </div>
        <div>
          <h3 class="c-teal">Adult Twin A (Volatile KV Rebind)</h3>
          <canvas id="tractTwinACanvas" width="380" height="260"></canvas>
        </div>
        <div>
          <h3 class="c-violet">Adult Twin B (Delayed Distractor Frames)</h3>
          <canvas id="tractTwinBCanvas" width="380" height="260"></canvas>
        </div>
      </div>
      <div class="legend">
        <span class="legend-item">行 (源微柱 0..23): 0..3 S_cur | 4..7 S_lag | 8..15 H_fast | 16..23 H_mem</span>
        <span class="legend-item">列 (目标微柱 0..15): 0..7 H_fast | 8..15 H_mem</span>
      </div>
    </div>

    <div class="card">
      <h2>256-Byte 原始字节流单步神经透视仪 (Zero Hardcoded Byte IDs)</h2>
      <div class="controls-row">
        <div class="seg-group" id="streamSelectSeg">
          <button class="seg-btn active teal" data-stream="stream_a">Stream A: 键值重绑定 + 清空上下文考题 (=K:V; / ?K:;)</button>
          <button class="seg-btn" data-stream="stream_b">Stream B: 5..7 干扰字节延迟工作记忆帧 ([Tag...=]:V; / [Tag...?]:;)</button>
        </div>
        <button class="btn" id="btnPrevStep">◀ 上一字节</button>
        <button class="btn" id="btnPlayPause">▶ 播放</button>
        <button class="btn" id="btnNextStep">下一字节 ▶</button>
        <input type="range" id="streamStepSlider" min="0" max="100" value="0" style="flex:1;min-width:160px;">
        <span id="streamStepText" style="font-family:var(--mono);font-size:12.5px;color:var(--teal);min-width:95px;text-align:right;"></span>
      </div>

      <div class="tape-wrap" id="byteTape"></div>

      <div class="pred-banner" id="stepBanner"></div>

      <div class="grid-2" style="margin-bottom:0;">
        <div class="meter-grid">
          <div class="meter-box">
            <div class="meter-head"><span>g_ach (胆碱能编码门控)</span><strong id="valGach" class="c-teal">0.000</strong></div>
            <div class="bar-track"><div id="barGach" class="bar-fill" style="background:var(--teal);width:0%"></div></div>
          </div>
          <div class="meter-box">
            <div class="meter-head"><span>g_wm (基底节 PBWM 写入门控)</span><strong id="valGwm" class="c-violet">0.000</strong></div>
            <div class="bar-track"><div id="barGwm" class="bar-fill" style="background:var(--violet);width:0%"></div></div>
          </div>
          <div class="meter-box">
            <div class="meter-head"><span>||h_hf|| (H_fast 速记微柱能量)</span><strong id="valHhf" class="c-teal">0.000</strong></div>
            <div class="bar-track"><div id="barHhf" class="bar-fill" style="background:var(--teal);width:0%"></div></div>
          </div>
          <div class="meter-box">
            <div class="meter-head"><span>||h_hm|| (H_mem 工作记忆能量)</span><strong id="valHhm" class="c-violet">0.000</strong></div>
            <div class="bar-track"><div id="barHhm" class="bar-fill" style="background:var(--violet);width:0%"></div></div>
          </div>
        </div>
        <div>
          <canvas id="streamTimelineCanvas" width="580" height="135"></canvas>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: LESION ABLATION -->
  <section class="tab-panel" id="tab-lesion">
    <div class="card" style="margin-bottom:20px;">
      <h2>实时脑区切除实验室 (Functional Double Dissociation)</h2>
      <div class="controls-row">
        <div class="seg-group" id="lesionModeSeg">
          <button class="seg-btn active teal" data-lesion="intact">完整微柱皮层 (Intact)</button>
          <button class="seg-btn" data-lesion="lesion_hmem">切除 H_mem (Lesion Prefrontal WM)</button>
          <button class="seg-btn" data-lesion="lesion_hfast">切除 H_fast (Lesion Fast Associative)</button>
        </div>
        <span id="lesionDesc" style="font-size:13px;color:var(--text-1);"></span>
      </div>

      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <h3>微柱束存活与切除暗化状态 (Twin A / Twin B 皮层投射)</h3>
          <canvas id="lesionTractCanvas" width="580" height="310"></canvas>
        </div>
        <div>
          <h3>Habitat A (清空上下文考题) vs Habitat B (抗干扰延迟帧) 256-Way 准确率</h3>
          <canvas id="lesionBarCanvas" width="580" height="310"></canvas>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: V0.3 WAKE-SLEEP, SUTTON MARATHON & LIVING SIDECAR -->
  <section class="tab-panel" id="tab-v03">
    <div class="grid-4" id="v03KpiCards"></div>

    <div id="v03ContinualPlaceholder" class="card" style="display:none;margin-bottom:20px;"></div>
    <div id="v03ContinualWrap">
      <div class="grid-2">
        <div class="card">
          <h2>6-Domain 连续学习保留率与遗忘对比 <span id="v03ReversalBadge" class="badge badge-teal"></span></h2>
          <canvas id="v03ContinualCanvas" width="620" height="300"></canvas>
          <div class="legend" id="v03ContinualLegend"></div>
        </div>
        <div class="card">
          <h2>150-Regime Sutton 丧失可塑性抗遗忘马拉松 <span id="v03MarathonBadge" class="badge badge-violet"></span></h2>
          <canvas id="v03MarathonCanvas" width="620" height="300"></canvas>
          <div class="legend" id="v03MarathonLegend"></div>
        </div>
      </div>
      <div class="card" style="margin-bottom:20px;">
        <h2>v0.3 Wake-Sleep 连续学习与马拉松指标明细</h2>
        <table class="table-cmp" id="v03MetricsTable"></table>
      </div>
    </div>

    <div id="v03SidecarPlaceholder" class="card" style="display:none;margin-bottom:20px;"></div>
    <div id="v03SidecarWrap">
      <div class="grid-2" style="margin-bottom:0;">
        <div class="card">
          <h2>Gate 1 Living Sidecar 海马体伴生记忆对照 <span class="badge badge-teal">Dentate-Gyrus k-WTA + SWS</span></h2>
          <canvas id="v03SidecarCanvas" width="620" height="290"></canvas>
          <div class="legend">
            <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>ZygoteSidecar (双时间尺度 + 解耦擦写 + 睡眠固化)</span>
            <span class="legend-item"><i class="swatch" style="background:#8b5cf6"></i>ExactDictStore (精确键值字典)</span>
            <span class="legend-item"><i class="swatch" style="background:#f97316"></i>FrozenWindowStore (冻结滑动窗口)</span>
          </div>
        </div>
        <div class="card">
          <h2>多会话持久化 · 冲突覆盖 · 拼写容错 · 睡眠稳态明细</h2>
          <table class="table-cmp" id="v03SidecarTable"></table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 6: V0.4 HARDWARE BLOCK SPARSITY & LLM/RAG SHOWDOWN -->
  <section class="tab-panel" id="tab-v04">
    <div class="grid-4" id="v04KpiCards"></div>

    <div id="v04SparsePlaceholder" class="card" style="display:none;margin-bottom:20px;"></div>
    <div id="v04SparseWrap" class="card" style="margin-bottom:20px;">
      <h2>硬件真块稀疏核加速比 (COL_DIM=32 · mx.block_masked_mm)
        <span id="v04SparseBadges" style="display:inline-flex;gap:8px;flex-wrap:wrap;"></span>
      </h2>
      <div class="controls-row">
        <span style="font-size:12.5px;color:var(--text-1);font-family:var(--mono);">稀疏度档位:</span>
        <div class="seg-group" id="v04SparsitySeg"></div>
        <span id="v04SparseMeta" style="font-size:12px;color:var(--text-1);font-family:var(--mono);"></span>
      </div>
      <div class="grid-2" style="margin-bottom:6px;">
        <div>
          <h3>前向延迟对比 (ms): block_masked_mm vs w*mask vs Dense</h3>
          <canvas id="v04SparseCanvas" width="620" height="270"></canvas>
          <div class="legend">
            <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>block_masked_mm (COL_DIM=32 真跳块)</span>
            <span class="legend-item"><i class="swatch" style="background:#94a3b8"></i>w * mask (伪稀疏掩码乘)</span>
            <span class="legend-item"><i class="swatch" style="background:#38bdf8"></i>Unmasked Dense (稠密基线)</span>
          </div>
        </div>
        <div>
          <h3>N=512..4096 实测延迟 · 加速比 · 数值误差明细</h3>
          <table class="table-cmp" id="v04SparseTable"></table>
        </div>
      </div>
    </div>

    <div id="v04ShowdownPlaceholder" class="card" style="display:none;margin-bottom:20px;"></div>
    <div id="v04ShowdownWrap">
      <div class="grid-2">
        <div class="card">
          <h2>动态中英双语 QA 对决 (同源冻结 LLM 语义感知) <span id="v04LlmBadge" class="badge badge-teal"></span></h2>
          <canvas id="v04ShowdownCanvas" width="620" height="305"></canvas>
          <div class="legend">
            <span class="legend-item"><i class="swatch" style="background:#38bdf8"></i>Paraphrase Recall (零字面重叠改写)</span>
            <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>Update Override (矛盾覆写最新率)</span>
            <span class="legend-item"><i class="swatch" style="background:#8b5cf6"></i>Long-Term Retained (跨会话抗遗忘)</span>
            <span class="legend-item"><i class="swatch" style="background:#fb7185"></i>Stale Hallucination ↓ (过期旧值幻觉率，越低越好)</span>
          </div>
        </div>
        <div class="card">
          <h2>容量扩展探针 (M=30..500 · 33% 覆写串扰测试) <span class="badge badge-violet">v0.3 Char vs v0.4 Semantic</span></h2>
          <canvas id="v04CapacityCanvas" width="620" height="305"></canvas>
          <div class="legend">
            <span class="legend-item"><i class="swatch" style="background:#14b8a6"></i>Zygote v0.4 (Wake Block-Sparse)</span>
            <span class="legend-item"><i class="swatch" style="background:#38bdf8"></i>Zygote v0.4 (Post-Sleep SWS 固化)</span>
            <span class="legend-item"><i class="swatch" style="background:#fb7185"></i>Zygote v0.3 (Char-Only 基线)</span>
          </div>
        </div>
      </div>

      <div class="grid-2" style="margin-bottom:0;">
        <div class="card">
          <h2>双语矛盾+改写对决全量指标 (准确率 · 旧值率 · 读写延迟 · 内存)</h2>
          <table class="table-cmp" id="v04BilingualTable"></table>
        </div>
        <div class="card">
          <h2>真实公开基准 LongMemEval (Knowledge-Update) &amp; 容量明细 <span id="v04LmeBadge" class="badge badge-violet"></span></h2>
          <div id="v04LmeWrap"></div>
          <div id="v04CapTableWrap" style="margin-top:12px;"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 7: v0.5 NATIVE BLOCK-SPARSE SCALING, 2-HOP WORLD & 120-REGIME CONTROL -->
  <section class="tab-panel" id="tab-v05">
    <div class="grid-4" id="v05KpiCards"></div>
    <div id="v05Content">
      <div class="grid-2">
        <div class="card">
          <h3>规模律：同一颗 960 B DNA 展开至 N=512..4,096（87.5% 块剪枝）</h3>
          <canvas id="v05ScaleCanvas" width="560" height="270" style="width:100%;height:auto;"></canvas>
          <div id="v05ScaleTableWrap" style="margin-top:10px;"></div>
        </div>
        <div class="card">
          <h3>战场 A：2-Hop 潜状态组合图谱世界（A→B→C，零文本槽位）</h3>
          <canvas id="v05HopCanvas" width="560" height="270" style="width:100%;height:auto;"></canvas>
          <div id="v05HopTableWrap" style="margin-top:10px;"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>战场 B：120-Regime 非平稳连续感知-运动控制（无边界提示 · vs Continual Backprop / Online RLS）</h3>
        <canvas id="v05CtrlCanvas" width="1140" height="260" style="width:100%;height:auto;"></canvas>
        <div id="v05CtrlTableWrap" style="margin-top:10px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 8: v0.6 EVOLVED LOCAL PLASTICITY LAWS -->
  <section class="tab-panel" id="tab-v06">
    <div class="grid-4" id="v06KpiCards"></div>
    <div id="v06Content">
      <div class="grid-2">
        <div class="card">
          <h3>演化发现的局部可塑性方程（72 B 图定律 / 60 B 控制定律）</h3>
          <pre id="v06GraphEq" style="background:rgba(15,23,42,0.7);padding:12px;border-radius:8px;font-size:12px;color:#5eead4;overflow-x:auto;"></pre>
          <pre id="v06CtrlEq" style="background:rgba(15,23,42,0.7);padding:12px;border-radius:8px;font-size:12px;color:#93c5fd;overflow-x:auto;margin-top:10px;"></pre>
        </div>
        <div class="card">
          <h3>Held-Out 5 种子 2-Hop 持续学习 & OOD 10 域泛化</h3>
          <div id="v06GraphTableWrap"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>Held-Out 5 种子强非线性 120 轮控制（锁定 4→128 ReLU→2）</h3>
        <div id="v06CtrlTableWrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 9: v0.7 BOUNDED OOD LAW, REAL LAGRANGIAN ARM & REAL BYTE STREAM -->
  <section class="tab-panel" id="tab-v07">
    <div class="grid-4" id="v07KpiCards"></div>
    <div id="v07Content">
      <div class="grid-2">
        <div class="card">
          <h3>攻关 1：88 B 有界巩固律多尺度 OOD（6/10 域 · N=1024..4096）</h3>
          <pre id="v07GraphEq" style="background:rgba(15,23,42,0.7);padding:10px;border-radius:8px;font-size:11.5px;color:#5eead4;overflow-x:auto;"></pre>
          <div id="v07GraphTableWrap" style="margin-top:10px;"></div>
        </div>
        <div class="card">
          <h3>攻关 2：80-Regime 真实拉格朗日二连杆机械臂（5 未见种子）</h3>
          <div id="v07ArmTableWrap"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>攻关 3：真实多域非平稳字节流（Python / Markdown EN / JSON / 中文散文）</h3>
        <div id="v07StreamTableWrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 10: v0.8 ZYGOTESEQ MULTI-TIMESCALE SEQUENCE & LONG-RANGE INDUCTION -->
  <section class="tab-panel" id="tab-v08">
    <div class="grid-4" id="v08KpiCards"></div>
    <div id="v08Content">
      <div class="grid-2">
        <div class="card">
          <h3>演化 128 B 序列可塑性 DNA（多时间尺度 + W_assoc DeltaNet-2）</h3>
          <pre id="v08DnaEq" style="background:rgba(15,23,42,0.7);padding:10px;border-radius:8px;font-size:11.5px;color:#5eead4;overflow-x:auto;"></pre>
          <div id="v08EvalBTableWrap" style="margin-top:10px;"></div>
        </div>
        <div class="card">
          <h3>真实 4B 前缀突变（Stale P(old) vs New P(new)）</h3>
          <div id="v08MutTableWrap"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>评测 A：长程真实多域非平稳字节流（严格不重叠 train/val/test · BPB / 恢复 / 内存 / 延迟）</h3>
        <div id="v08EvalATableWrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 11: v0.9 ZYGOTE-EVOLVE SYMBOLIC LAW DISCOVERY ON PUBLIC BENCHMARKS -->
  <section class="tab-panel" id="tab-v09">
    <div class="grid-4" id="v09KpiCards"></div>
    <div id="v09Content">
      <div class="grid-2">
        <div class="card">
          <h3>岛 A 冠军（严格零反传 · 禁止 W2.T）</h3>
          <pre id="v09ChampACode" style="background:rgba(15,23,42,0.7);padding:10px;border-radius:8px;font-size:11.0px;color:#5eead4;overflow-x:auto;"></pre>
        </div>
        <div class="card">
          <h3>岛 B 冠军（广义持续学习优化器）</h3>
          <pre id="v09ChampBCode" style="background:rgba(15,23,42,0.7);padding:10px;border-radius:8px;font-size:11.0px;color:#7dd3fc;overflow-x:auto;"></pre>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>外部公开基准终评（Fashion-MNIST t10k · ETTh1 未来月份 · OOD 二连杆机械臂）vs 5 大最强基线</h3>
        <div id="v09TableWrap"></div>
      </div>
    </div>
  </section>
</main>

<script>window.ZYGOTE_DATA = __ZYGOTE_JSON_PAYLOAD__;</script>
<script>
(function() {
  const D = window.ZYGOTE_DATA;
  const V1 = D.v01;
  const V2 = D.v02;
  const V3 = D.v3_metrics ?? null;
  const SC = D.sidecar_metrics ?? null;
  const V4S = D.v4_sparse_bench ?? null;
  const V4M = D.v4_showdown_metrics ?? null;
  const V5 = D.v5_metrics ?? null;
  const V6 = D.v6_metrics ?? null;
  const V7 = D.v7_metrics ?? null;
  const V8 = D.v8_metrics ?? null;
  const V9 = D.v9_metrics ?? null;

  function pct(v) { return ((Number(v) || 0) * 100).toFixed(1) + "%"; }
  function fmtInt(n) { return Number(n || 0).toLocaleString("en-US"); }

  // Header pills
  const pillsEl = document.getElementById("headerPills");
  const pills = [
    `<span class="pill">v0.1 DNA: ${V1.genome_bytes} B (${V1.genome_genes} genes)</span>`,
    `<span class="pill">v0.2 DNA: ${V2.genome_bytes} B (${V2.genome_genes} genes)</span>`
  ];
  if (V3?.genome_bytes) {
    pills.push(`<span class="pill" style="color:var(--teal)">v0.3 DNA: ${V3.genome_bytes} B (${V3.d_genome ?? '?'} genes)</span>`);
  }
  if (V4S?.block_size || V4M?.llm_model) {
    const blk = V4S?.block_size ?? V4M?.sparse_block_size ?? 32;
    const llmShort = (V4M?.llm_model ?? "Block-Sparse").split("/").pop();
    pills.push(`<span class="pill" style="color:var(--violet)">v0.4 COL_DIM=${blk} · ${llmShort}</span>`);
  }
  pills.push(`<span class="pill">256-Byte Vocab (0.39% chance)</span>`);
  if (D.used_default_genome) {
    pills.push(`<span class="pill warn">Fallback: Pluripotent Default DNA</span>`);
  } else {
    pills.push(`<span class="pill" style="color:var(--teal)">Evolved Seed Genomes Loaded</span>`);
  }
  pillsEl.innerHTML = pills.join("");

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      renderAllActive();
    });
  });

  // ---------------- TAB 1: OVERVIEW ----------------
  function initOverview() {
    const adultSynV2 = Math.round(V2.twin_a_stats.active_total_synapses || 0);
    const expansionRatio = (V2.candidate_synapses.total * 4 / Math.max(V2.genome_bytes, 1)).toFixed(0);
    const m1 = D.metrics_v01 && D.metrics_v01.benchmark ? D.metrics_v01.benchmark.zygote : null;
    const m2 = D.metrics_v02 && D.metrics_v02.benchmark ? D.metrics_v02.benchmark.zygote_v2 : null;

    const v1RstAcc = m1 ? pct(m1.post_session_reset_step1_accuracy) : pct(
      V1.habitat_a_trajectory.slice(-40).reduce((s, r) => s + (r.correct ? 1 : 0), 0) / 40
    );
    const v2PwAcc = m2 ? pct(m2.post_wipe_acc) : pct(V2.lesion_ablation.intact.habitat_a_post_wipe_acc);
    const v2DelayAcc = m2 ? pct(m2.hab_b_delayed_acc) : pct(V2.lesion_ablation.intact.habitat_b_delayed_acc);

    document.getElementById("kpiCards").innerHTML = `
      <div class="card">
        <h3>v0.2 基因组种子体积</h3>
        <div class="kpi-val c-teal">${V2.genome_bytes} Bytes</div>
        <div class="kpi-sub">${V2.genome_genes} float32 基因 → 发育控制 ${fmtInt(V2.candidate_synapses.total)} 候选突触 (${expansionRatio}× 参数压缩比)</div>
      </div>
      <div class="card">
        <h3>成年活跃突触 (BDNF 修剪后)</h3>
        <div class="kpi-val c-violet">${fmtInt(adultSynV2)}</div>
        <div class="kpi-sub">胚胎突触修剪率 ${pct(V2.twin_a_stats.pruning_ratio || 0)} · 严格零掩码泄漏</div>
      </div>
      <div class="card">
        <h3>清空上下文保持率 (Post-Wipe)</h3>
        <div class="kpi-val c-teal">${v2PwAcc}</div>
        <div class="kpi-sub">v0.1 Post-Reset Step 1: ${v1RstAcc} · 256-Byte 随机基线仅 0.39%</div>
      </div>
      <div class="card">
        <h3>同基因双胞胎结构分化 &amp; 延迟记忆</h3>
        <div class="kpi-val c-coral">${V1.twin_jaccard_divergence.toFixed(3)} / ${V2.twin_ctx_jaccard_divergence.toFixed(3)}</div>
        <div class="kpi-sub">v0.1 / v0.2 纯经验 Jaccard 分化度 · Hab B 延迟帧准确率 ${v2DelayAcc}</div>
      </div>
    `;

    document.getElementById("archCompareTable").innerHTML = `
      <thead><tr><th>维度</th><th>Zygote v0.1 (48N Circuit)</th><th>Zygote v0.2 (24-Microcolumn Cortex)</th></tr></thead>
      <tbody>
        <tr><td>DNA 基因组大小</td><td class="mono c-teal">${V1.genome_bytes} B (${V1.genome_genes} genes)</td><td class="mono c-teal">${V2.genome_bytes} B (${V2.genome_genes} genes)</td></tr>
        <tr><td>输入/输出空间</td><td>10D 感觉向量 → 2 动作</td><td>256 原始字节 (162D Walsh + k-WTA) → 256 字节</td></tr>
        <tr><td>拓扑规模</td><td class="mono">48 神经元 (2,304 矩阵位点)</td><td class="mono">24 微柱 / 384 皮层神经元 / 163,840 候选突触</td></tr>
        <tr><td>门控与时钟</td><td>H_fast 多步沉降 + H_mem 自环</td><td>演化胆碱能 g_ach + 基底节 PBWM g_wm 双门控</td></tr>
        <tr><td>终身学习法则</td><td>三因子 RPE 神经调质 Oja</td><td>Rao-Ballard 局部预测误差 + 活跃行 Oja + 慢固化</td></tr>
      </tbody>
    `;

    if (D.metrics_v01 && D.metrics_v01.benchmark) {
      const b = D.metrics_v01.benchmark;
      document.getElementById("v01BenchTable").innerHTML = `
        <thead><tr><th>模型</th><th>参数/DNA</th><th>Overall Acc</th><th>Post-Reset Step 1</th></tr></thead>
        <tbody>
          <tr><td><strong class="c-teal">Zygote v0.1</strong></td><td class="mono">${b.zygote.genome_bytes} B DNA</td><td class="mono c-teal">${pct(b.zygote.overall_accuracy)}</td><td class="mono c-teal">${pct(b.zygote.post_session_reset_step1_accuracy)}</td></tr>
          <tr><td>MiniTransformer (Frozen ICL)</td><td class="mono">${fmtInt(b.mini_transformer.params)} params</td><td class="mono">${pct(b.mini_transformer.overall_accuracy)}</td><td class="mono c-rose">${pct(b.mini_transformer.post_session_reset_step1_accuracy)}</td></tr>
          <tr><td>StaticRNN / GRU (Frozen ICL)</td><td class="mono">${fmtInt(b.static_rnn.params)} params</td><td class="mono">${pct(b.static_rnn.overall_accuracy)}</td><td class="mono c-rose">${pct(b.static_rnn.post_session_reset_step1_accuracy)}</td></tr>
        </tbody>
      `;
    } else {
      document.getElementById("v01BenchTable").innerHTML = `
        <tbody><tr><td>当前使用轻量确定性快照：Twin A 活跃突触 <strong class="mono c-teal">${V1.twin_a_stats.active_edges}</strong>，Twin B 活跃突触 <strong class="mono c-violet">${V1.twin_b_stats.active_edges}</strong>，Jaccard 结构分化 <strong class="mono">${V1.twin_jaccard_divergence}</strong>。</td></tr></tbody>
      `;
    }

    if (D.metrics_v02 && D.metrics_v02.benchmark) {
      const b2 = D.metrics_v02.benchmark;
      document.getElementById("v02BenchTable").innerHTML = `
        <thead><tr><th>模型</th><th>参数/DNA</th><th>In-Session</th><th>Post-Wipe Exam</th></tr></thead>
        <tbody>
          <tr><td><strong class="c-teal">Zygote v0.2</strong></td><td class="mono">${b2.zygote_v2.genome_bytes} B DNA</td><td class="mono c-teal">${pct(b2.zygote_v2.in_session_acc)}</td><td class="mono c-teal">${pct(b2.zygote_v2.post_wipe_acc)}</td></tr>
          <tr><td>ByteTransformer (Frozen ICL)</td><td class="mono">${fmtInt(b2.byte_transformer.params)} params</td><td class="mono">${pct(b2.byte_transformer.in_session_acc)}</td><td class="mono c-rose">${pct(b2.byte_transformer.post_wipe_acc)}</td></tr>
          <tr><td>ByteGRU (Frozen ICL)</td><td class="mono">${fmtInt(b2.byte_gru.params)} params</td><td class="mono">${pct(b2.byte_gru.in_session_acc)}</td><td class="mono c-rose">${pct(b2.byte_gru.post_wipe_acc)}</td></tr>
        </tbody>
      `;
    } else {
      const la = V2.lesion_ablation.intact;
      document.getElementById("v02BenchTable").innerHTML = `
        <thead><tr><th>评估项 (实时快照)</th><th>成年活跃突触</th><th>Habitat A (Post-Wipe)</th><th>Habitat B (Delayed)</th></tr></thead>
        <tbody>
          <tr><td><strong class="c-teal">Intact 24-Microcolumn Cortex</strong></td><td class="mono">${fmtInt(la.habitat_a_active_synapses)}</td><td class="mono c-teal">${pct(la.habitat_a_post_wipe_acc)}</td><td class="mono c-violet">${pct(la.habitat_b_delayed_acc)}</td></tr>
          <tr><td>Lesion H_mem (切除前额叶记忆区)</td><td class="mono">${fmtInt(V2.lesion_ablation.lesion_hmem.habitat_b_active_synapses)}</td><td class="mono">${pct(V2.lesion_ablation.lesion_hmem.habitat_a_post_wipe_acc)}</td><td class="mono c-rose">${pct(V2.lesion_ablation.lesion_hmem.habitat_b_delayed_acc)}</td></tr>
          <tr><td>Lesion H_fast (切除快速关联区)</td><td class="mono">${fmtInt(V2.lesion_ablation.lesion_hfast.habitat_a_active_synapses)}</td><td class="mono c-rose">${pct(V2.lesion_ablation.lesion_hfast.habitat_a_post_wipe_acc)}</td><td class="mono">${pct(V2.lesion_ablation.lesion_hfast.habitat_b_delayed_acc)}</td></tr>
        </tbody>
      `;
    }
  }

  function drawExpansionChart() {
    const cv = document.getElementById("expansionCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);

    const items = [
      { label: "DNA 种子 (Float32 参数等效数)", val: V2.genome_genes, text: `${V2.genome_genes} genes (${V2.genome_bytes} B)`, color: "#14b8a6" },
      { label: "胚胎过生长活跃突触 (Infant)", val: Math.round(V2.twin_a_stats.infant_total_synapses || 110000), text: `${fmtInt(Math.round(V2.twin_a_stats.infant_total_synapses || 110000))} synapses`, color: "#8b5cf6" },
      { label: "成年修剪后活跃突触 (Adult)", val: Math.round(V2.twin_a_stats.active_total_synapses || 58000), text: `${fmtInt(Math.round(V2.twin_a_stats.active_total_synapses || 58000))} synapses`, color: "#f97316" },
      { label: "总候选皮层+读出突触池", val: V2.candidate_synapses.total, text: `${fmtInt(V2.candidate_synapses.total)} potential`, color: "#38bdf8" }
    ];
    const maxLog = Math.log10(V2.candidate_synapses.total * 1.3);
    items.forEach((it, idx) => {
      const y = 26 + idx * 48;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px -apple-system, sans-serif";
      ctx.fillText(it.label, 18, y);

      const barW = Math.max(14, (Math.log10(Math.max(it.val, 2)) / maxLog) * (W - 210));
      ctx.fillStyle = "#131c33";
      ctx.fillRect(18, y + 7, W - 200, 16);
      ctx.fillStyle = it.color;
      ctx.fillRect(18, y + 7, barW, 16);

      ctx.fillStyle = "#f1f5f9";
      ctx.font = "bold 12px ui-monospace, monospace";
      ctx.fillText(it.text, W - 172, y + 19);
    });
  }

  // ---------------- TAB 2: V0.1 CIRCUIT & TRAJECTORY ----------------
  let v01Mode = "twin_a";
  let v01StageIdx = V1.dev_snapshots.length - 1;

  const v01Slider = document.getElementById("v01StageSlider");
  v01Slider.max = String(Math.max(0, V1.dev_snapshots.length - 1));
  v01Slider.value = String(v01StageIdx);

  function getActiveV01Mask() {
    const snap = V1.dev_snapshots[v01StageIdx] || V1.dev_snapshots[0];
    if (v01Mode === "infant") return V1.infant_mask;
    return v01Mode === "twin_a" ? snap.twin_a_mask : snap.twin_b_mask;
  }

  function drawV01() {
    const snap = V1.dev_snapshots[v01StageIdx] || V1.dev_snapshots[0];
    const mask = getActiveV01Mask();
    let edgeCount = 0;
    for (let i = 0; i < 48; i++) for (let j = 0; j < 48; j++) if (mask[i][j]) edgeCount++;

    document.getElementById("v01StageLabel").textContent = v01Mode === "infant"
      ? "Infant Stage (Step 0)"
      : `${snap.stage_label} · J=${snap.jaccard_divergence.toFixed(2)}`;
    document.getElementById("v01EdgeBadge").textContent = `${edgeCount} Active Synapses`;

    // 1. Layered biological circuit canvas
    const cv = document.getElementById("v01CircuitCanvas");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);

    const coords = [];
    // Sensory 0..9 (left column)
    for (let i = 0; i < 10; i++) {
      coords.push({ x: 64, y: 42 + i * 36, color: "#38bdf8", group: "S" });
    }
    // H_fast 10..27 (upper middle arc/grid, 2 cols x 9)
    for (let k = 0; k < 18; k++) {
      const col = k % 2, row = Math.floor(k / 2);
      coords.push({ x: 245 + col * 68, y: 34 + row * 19, color: "#14b8a6", group: "HF" });
    }
    // H_mem 28..45 (lower middle arc/grid, 2 cols x 9)
    for (let k = 0; k < 18; k++) {
      const col = k % 2, row = Math.floor(k / 2);
      coords.push({ x: 245 + col * 68, y: 232 + row * 19, color: "#8b5cf6", group: "HM" });
    }
    // Motor 46..47 (right column)
    for (let m = 0; m < 2; m++) {
      coords.push({ x: 560, y: 155 + m * 110, color: "#f97316", group: "M" });
    }

    // Group labels
    ctx.font = "bold 11.5px ui-monospace, monospace";
    ctx.fillStyle = "#38bdf8"; ctx.fillText("Sensory (10)", 24, 22);
    ctx.fillStyle = "#14b8a6"; ctx.fillText("H_fast Reflex/Assoc (18)", 215, 18);
    ctx.fillStyle = "#8b5cf6"; ctx.fillText("H_mem Working Memory (18)", 212, 218);
    ctx.fillStyle = "#f97316"; ctx.fillText("Motor (2)", 528, 125);

    // Draw edges
    for (let i = 0; i < 48; i++) {
      const dale = V1.dale_sign[i];
      for (let j = 0; j < 48; j++) {
        if (!mask[i][j]) continue;
        const p1 = coords[i], p2 = coords[j];
        if (i === j) {
          // Reverberant working-memory autapse loop!
          ctx.beginPath();
          ctx.arc(p1.x + 9, p1.y, 7, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(139, 92, 246, 0.85)";
          ctx.lineWidth = 1.6;
          ctx.stroke();
          continue;
        }
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        if (dale < 0) {
          ctx.strokeStyle = "rgba(249, 115, 22, 0.24)";
        } else if (i >= 28 && i < 46 && j >= 28 && j < 46) {
          ctx.strokeStyle = "rgba(139, 92, 246, 0.34)";
        } else {
          ctx.strokeStyle = "rgba(20, 184, 166, 0.20)";
        }
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    }

    // Draw neuron somas
    coords.forEach((p, idx) => {
      const dale = V1.dale_sign[idx];
      ctx.beginPath();
      ctx.arc(p.x, p.y, idx >= 46 ? 8 : 5, 0, Math.PI * 2);
      ctx.fillStyle = dale < 0 ? "#fb7185" : p.color;
      ctx.fill();
      ctx.strokeStyle = "#060913";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    });

    // 2. 48x48 Adjacency matrix canvas
    const mcv = document.getElementById("v01MatrixCanvas");
    const mctx = mcv.getContext("2d");
    mctx.clearRect(0, 0, mcv.width, mcv.height);
    const cell = 4.1, ox = 36, oy = 16;
    for (let r = 0; r < 48; r++) {
      for (let c = 0; c < 48; c++) {
        if (mask[r][c]) {
          mctx.fillStyle = V1.dale_sign[r] < 0 ? "#f97316" : (r >= 28 && c >= 28 && r < 46 && c < 46 ? "#8b5cf6" : "#14b8a6");
        } else {
          mctx.fillStyle = "#0f172a";
        }
        mctx.fillRect(ox + c * cell, oy + r * cell, cell - 0.4, cell - 0.4);
      }
    }
    // Block dividers at 10, 28, 46
    mctx.strokeStyle = "rgba(255,255,255,0.35)";
    mctx.lineWidth = 0.8;
    [10, 28, 46].forEach(b => {
      mctx.beginPath();
      mctx.moveTo(ox + b * cell, oy); mctx.lineTo(ox + b * cell, oy + 48 * cell);
      mctx.moveTo(ox, oy + b * cell); mctx.lineTo(ox + 48 * cell, oy + b * cell);
      mctx.stroke();
    });
    // Quick stats panel on right of matrix
    const rx = ox + 48 * cell + 26;
    mctx.fillStyle = "#e2e8f0";
    mctx.font = "bold 12.5px ui-monospace, monospace";
    mctx.fillText("同卵双胞胎拓扑指标对比", rx, 34);
    mctx.font = "12px ui-monospace, monospace";
    const lines = [
      [`Twin A H_mem 自环占比:`, pct(V1.twin_a_stats.hmem_rec_ratio || 0), "#14b8a6"],
      [`Twin B H_mem 自环占比:`, pct(V1.twin_b_stats.hmem_rec_ratio || 0), "#8b5cf6"],
      [`Twin A 反射通路占比:`, pct(V1.twin_a_stats.reflex_ratio || 0), "#14b8a6"],
      [`Twin B 反射通路占比:`, pct(V1.twin_b_stats.reflex_ratio || 0), "#8b5cf6"],
      [`Twin A 抑制性突触占比:`, pct(V1.twin_a_stats.inhibitory_edge_ratio || 0), "#f97316"],
      [`Twin B 抑制性突触占比:`, pct(V1.twin_b_stats.inhibitory_edge_ratio || 0), "#c4b5fd"],
      [`纯经验 Jaccard 分化:`, V1.twin_jaccard_divergence.toFixed(4), "#38bdf8"]
    ];
    lines.forEach((ln, idx) => {
      mctx.fillStyle = "#94a3b8";
      mctx.fillText(ln[0], rx, 62 + idx * 21);
      mctx.fillStyle = ln[2];
      mctx.fillText(ln[1], rx + 185, 62 + idx * 21);
    });

    // 3. Habitat A reversal trajectory
    const tcv = document.getElementById("v01TrajCanvas");
    const tctx = tcv.getContext("2d");
    tctx.clearRect(0, 0, tcv.width, tcv.height);
    const padL = 42, padR = 16, padT = 16, padB = 26;
    const pw = tcv.width - padL - padR, ph = tcv.height - padT - padB;
    const traj = V1.habitat_a_trajectory;

    tctx.strokeStyle = "#1e293b";
    [0, 0.5, 1.0].forEach(yv => {
      const yy = padT + (1 - yv) * ph;
      tctx.beginPath(); tctx.moveTo(padL, yy); tctx.lineTo(padL + pw, yy); tctx.stroke();
      tctx.fillStyle = "#64748b"; tctx.font = "11px ui-monospace, monospace";
      tctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
    });

    traj.forEach((pt, idx) => {
      const xx = padL + (idx / Math.max(traj.length - 1, 1)) * pw;
      if (pt.is_reversal) {
        tctx.strokeStyle = "rgba(251, 113, 133, 0.85)";
        tctx.lineWidth = 1.5;
        tctx.beginPath(); tctx.moveTo(xx, padT); tctx.lineTo(xx, padT + ph); tctx.stroke();
      } else if (pt.reset_transient && idx > 0) {
        tctx.strokeStyle = "rgba(249, 115, 22, 0.30)";
        tctx.lineWidth = 1.0;
        tctx.beginPath(); tctx.moveTo(xx, padT); tctx.lineTo(xx, padT + ph); tctx.stroke();
      }
    });

    tctx.beginPath();
    traj.forEach((pt, idx) => {
      const xx = padL + (idx / Math.max(traj.length - 1, 1)) * pw;
      const yy = padT + (1 - pt.acc_rolling) * ph;
      if (idx === 0) tctx.moveTo(xx, yy); else tctx.lineTo(xx, yy);
    });
    tctx.strokeStyle = "#14b8a6";
    tctx.lineWidth = 2.2;
    tctx.stroke();
  }

  document.querySelectorAll("#v01ModeSeg .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#v01ModeSeg .seg-btn").forEach(b => b.classList.remove("active", "teal", "violet"));
      v01Mode = btn.dataset.mode;
      btn.classList.add("active", v01Mode === "twin_b" ? "violet" : "teal");
      drawV01();
    });
  });
  v01Slider.addEventListener("input", () => {
    v01StageIdx = Number(v01Slider.value);
    if (v01Mode === "infant") {
      v01Mode = "twin_a";
      document.querySelectorAll("#v01ModeSeg .seg-btn").forEach(b => {
        b.classList.toggle("active", b.dataset.mode === "twin_a");
        b.classList.toggle("teal", b.dataset.mode === "twin_a");
      });
    }
    drawV01();
  });

  // ---------------- TAB 3: V0.2 HEATMAPS & 256-BYTE STEPPER ----------------
  function heatColor(v) {
    const x = Math.max(0, Math.min(1, v));
    // Deep navy -> violet -> teal -> bright cyan-amber
    const r = Math.round(12 + 225 * Math.pow(x, 1.5));
    const g = Math.round(18 + 185 * Math.pow(x, 0.95));
    const b = Math.round(42 + 190 * (1 - Math.pow(x - 0.45, 2)));
    return `rgb(${Math.min(255,r)},${Math.min(255,g)},${Math.min(255,b)})`;
  }

  function drawTractHeatmap(canvasId, tract, dimFactorCols) {
    const cv = document.getElementById(canvasId);
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const ox = 58, oy = 14, cw = (W - ox - 14) / 16, ch = (H - oy - 28) / 24;

    for (let r = 0; r < 24; r++) {
      for (let c = 0; c < 16; c++) {
        let val = tract[r][c];
        ctx.fillStyle = heatColor(val);
        ctx.fillRect(ox + c * cw, oy + r * ch, cw - 0.6, ch - 0.6);
        if (dimFactorCols && dimFactorCols(r, c)) {
          ctx.fillStyle = "rgba(6, 9, 19, 0.78)";
          ctx.fillRect(ox + c * cw, oy + r * ch, cw - 0.6, ch - 0.6);
        }
      }
    }
    // Block boundaries: rows 4, 8, 16; col 8
    ctx.strokeStyle = "rgba(255,255,255,0.65)";
    ctx.lineWidth = 1.1;
    [4, 8, 16].forEach(rb => {
      ctx.beginPath(); ctx.moveTo(ox, oy + rb * ch); ctx.lineTo(ox + 16 * cw, oy + rb * ch); ctx.stroke();
    });
    ctx.beginPath(); ctx.moveTo(ox + 8 * cw, oy); ctx.lineTo(ox + 8 * cw, oy + 24 * ch); ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText("S_cur", 8, oy + 2.2 * ch);
    ctx.fillText("S_lag", 8, oy + 6.2 * ch);
    ctx.fillStyle = "#14b8a6";
    ctx.fillText("H_fast", 8, oy + 12.3 * ch);
    ctx.fillText("H_fast (0..7)", ox + 1.4 * cw, H - 8);
    ctx.fillStyle = "#c4b5fd";
    ctx.fillText("H_mem", 8, oy + 20.3 * ch);
    ctx.fillText("H_mem (8..15)", ox + 9.2 * cw, H - 8);
  }

  let currentStreamKey = "stream_a";
  let currentStep = 0;
  let playTimer = null;

  function getStream() { return V2[currentStreamKey] || []; }

  function buildTape() {
    const stream = getStream();
    const tape = document.getElementById("byteTape");
    tape.innerHTML = "";
    stream.forEach((st, idx) => {
      const el = document.createElement("span");
      let cls = "byte-cell";
      if (st.reset_transient) cls += " reset";
      if (st.scored) cls += st.correct ? " scored-ok" : " scored-err";
      if (idx === currentStep) cls += " current";
      el.className = cls;
      el.textContent = st.char;
      el.title = `t=${st.t} byte=${st.byte_id} ('${st.char}')`;
      el.addEventListener("click", () => {
        currentStep = idx;
        updateStepperUI();
      });
      tape.appendChild(el);
    });
    const slider = document.getElementById("streamStepSlider");
    slider.max = String(Math.max(0, stream.length - 1));
    slider.value = String(currentStep);
  }

  function updateStepperUI() {
    const stream = getStream();
    if (!stream.length) return;
    currentStep = Math.max(0, Math.min(stream.length - 1, currentStep));
    document.getElementById("streamStepSlider").value = String(currentStep);
    document.getElementById("streamStepText").textContent = `t = ${currentStep} / ${stream.length - 1}`;

    const cells = document.querySelectorAll("#byteTape .byte-cell");
    cells.forEach((c, idx) => c.classList.toggle("current", idx === currentStep));

    const st = stream[currentStep];
    const statusBadge = st.scored
      ? (st.correct
          ? `<span class="badge badge-teal">EXAM QUERY HIT ✓</span>`
          : `<span class="badge badge-rose">EXAM QUERY MISS ✗</span>`)
      : (st.reset_transient
          ? `<span class="badge badge-rose">CONTEXT WIPED (reset_transient)</span>`
          : `<span class="badge badge-violet">STREAM / ENCODING STEP</span>`);

    document.getElementById("stepBanner").innerHTML = `
      <div>当前输入字节: <strong class="c-teal">'${st.char}'</strong> (0x${st.byte_id.toString(16).toUpperCase().padStart(2,"0")})</div>
      <div>预测字节: <strong style="color:${st.scored ? (st.correct ? 'var(--teal)' : 'var(--rose)') : 'var(--text-0)'}">'${st.pred_char}'</strong> (${st.pred_byte_id}) vs 目标: <strong>'${st.target_char}'</strong> (${st.target_byte_id})</div>
      <div>${statusBadge}</div>
    `;

    document.getElementById("valGach").textContent = st.g_ach.toFixed(3);
    document.getElementById("barGach").style.width = Math.min(100, st.g_ach * 100).toFixed(1) + "%";
    document.getElementById("valGwm").textContent = st.g_wm.toFixed(3);
    document.getElementById("barGwm").style.width = Math.min(100, st.g_wm * 100).toFixed(1) + "%";

    document.getElementById("valHhf").textContent = st.h_hf_norm.toFixed(3);
    document.getElementById("barHhf").style.width = Math.min(100, (st.h_hf_norm / 1.15) * 100).toFixed(1) + "%";
    document.getElementById("valHhm").textContent = st.h_hm_norm.toFixed(3);
    document.getElementById("barHhm").style.width = Math.min(100, (st.h_hm_norm / 1.15) * 100).toFixed(1) + "%";

    drawStreamTimeline(stream);
  }

  function drawStreamTimeline(stream) {
    const cv = document.getElementById("streamTimelineCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const padL = 36, padR = 12, padT = 12, padB = 22;
    const pw = W - padL - padR, ph = H - padT - padB;

    // Reset markers
    stream.forEach((s, idx) => {
      const xx = padL + (idx / Math.max(stream.length - 1, 1)) * pw;
      if (s.reset_transient) {
        ctx.strokeStyle = "rgba(249, 115, 22, 0.35)";
        ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + ph); ctx.stroke();
      }
    });

    function plotLine(key, color) {
      ctx.beginPath();
      stream.forEach((s, idx) => {
        const xx = padL + (idx / Math.max(stream.length - 1, 1)) * pw;
        const yy = padT + (1 - Math.min(1.05, s[key])) * ph;
        if (idx === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.stroke();
    }
    plotLine("g_ach", "#14b8a6");
    plotLine("g_wm", "#f59e0b");
    plotLine("h_hm_norm", "#8b5cf6");

    // Current cursor
    const cx = padL + (currentStep / Math.max(stream.length - 1, 1)) * pw;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke();

    ctx.font = "10.5px ui-monospace, monospace";
    ctx.fillStyle = "#14b8a6"; ctx.fillText("— g_ach", padL, H - 5);
    ctx.fillStyle = "#f59e0b"; ctx.fillText("— g_wm", padL + 75, H - 5);
    ctx.fillStyle = "#c4b5fd"; ctx.fillText("— ||h_hm||", padL + 145, H - 5);
    ctx.fillStyle = "#f97316"; ctx.fillText("| reset_transient", padL + 235, H - 5);
  }

  document.querySelectorAll("#streamSelectSeg .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#streamSelectSeg .seg-btn").forEach(b => b.classList.remove("active", "teal", "violet"));
      currentStreamKey = btn.dataset.stream;
      btn.classList.add("active", currentStreamKey === "stream_b" ? "violet" : "teal");
      currentStep = 0;
      buildTape();
      updateStepperUI();
    });
  });

  document.getElementById("streamStepSlider").addEventListener("input", e => {
    currentStep = Number(e.target.value);
    updateStepperUI();
  });
  document.getElementById("btnPrevStep").addEventListener("click", () => { currentStep--; updateStepperUI(); });
  document.getElementById("btnNextStep").addEventListener("click", () => { currentStep++; updateStepperUI(); });
  document.getElementById("btnPlayPause").addEventListener("click", e => {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      e.target.textContent = "▶ 播放";
    } else {
      e.target.textContent = "⏸ 暂停";
      playTimer = setInterval(() => {
        const s = getStream();
        currentStep = (currentStep + 1) % Math.max(s.length, 1);
        updateStepperUI();
      }, 180);
    }
  });

  // ---------------- TAB 4: LESION ABLATION ----------------
  let lesionMode = "intact";
  const lesionTextMap = {
    intact: "完整 24 微柱皮层：H_fast 负责快速双字节关联绑定，H_mem 负责跨越干扰字节维持前额叶工作记忆。",
    lesion_hmem: "切除 H_mem (阻断 S_cur→H_mem, H_mem→H_mem, H_mem→Readout)：Habitat A 几乎不受损，Habitat B 延迟帧记忆崩溃！",
    lesion_hfast: "切除 H_fast (阻断 *→H_fast 及 H_fast→Readout)：Habitat A 快速键值绑定断崖下跌！"
  };

  function drawLesionLab() {
    const rec = V2.lesion_ablation[lesionMode];
    document.getElementById("lesionDesc").textContent = lesionTextMap[lesionMode] || "";

    // Left canvas: side-by-side microcolumn visual diagram showing dimmed lesioned zones
    const cv = document.getElementById("lesionTractCanvas");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);

    function drawMiniTract(ox, title, tract, synCount) {
      const oy = 38, cw = 13.5, ch = 9.2;
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 12px ui-monospace, monospace";
      ctx.fillText(title, ox, 20);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(`Active Synapses: ${fmtInt(synCount)}`, ox, 33);

      for (let r = 0; r < 24; r++) {
        for (let c = 0; c < 16; c++) {
          const val = tract[r][c];
          const isLesioned =
            (lesionMode === "lesion_hmem" && c >= 8 && (r < 4 || r >= 16)) ||
            (lesionMode === "lesion_hfast" && c < 8);
          ctx.fillStyle = isLesioned ? "#161021" : heatColor(val);
          ctx.fillRect(ox + c * cw, oy + 8 + r * ch, cw - 0.6, ch - 0.6);
          if (isLesioned) {
            ctx.fillStyle = "rgba(251, 113, 133, 0.20)";
            ctx.fillRect(ox + c * cw, oy + 8 + r * ch, cw - 0.6, ch - 0.6);
          }
        }
      }
      ctx.strokeStyle = "rgba(255,255,255,0.5)";
      [4, 8, 16].forEach(rb => {
        ctx.beginPath(); ctx.moveTo(ox, oy + 8 + rb * ch); ctx.lineTo(ox + 16 * cw, oy + 8 + rb * ch); ctx.stroke();
      });
      ctx.beginPath(); ctx.moveTo(ox + 8 * cw, oy + 8); ctx.lineTo(ox + 8 * cw, oy + 8 + 24 * ch); ctx.stroke();
      ctx.fillStyle = lesionMode === "lesion_hfast" ? "#fb7185" : "#14b8a6";
      ctx.fillText(lesionMode === "lesion_hfast" ? "H_fast [LESIONED]" : "H_fast [ACTIVE]", ox + 4, oy + 24 * ch + 26);
      ctx.fillStyle = lesionMode === "lesion_hmem" ? "#fb7185" : "#c4b5fd";
      ctx.fillText(lesionMode === "lesion_hmem" ? "H_mem [LESIONED]" : "H_mem [ACTIVE]", ox + 8 * cw + 4, oy + 24 * ch + 26);
    }

    drawMiniTract(28, "Habitat A 皮层束 (Volatile KV)", rec.habitat_a_tract, rec.habitat_a_active_synapses);
    drawMiniTract(312, "Habitat B 皮层束 (Delayed Frames)", rec.habitat_b_tract, rec.habitat_b_active_synapses);

    // Right canvas: grouped bar comparison across all 3 modes with active mode highlighted
    const bcv = document.getElementById("lesionBarCanvas");
    const bctx = bcv.getContext("2d");
    bctx.clearRect(0, 0, bcv.width, bcv.height);

    const modes = [
      { key: "intact", label: "Intact (完整)", colorA: "#14b8a6", colorB: "#8b5cf6" },
      { key: "lesion_hmem", label: "切除 H_mem", colorA: "#14b8a6", colorB: "#fb7185" },
      { key: "lesion_hfast", label: "切除 H_fast", colorA: "#fb7185", colorB: "#8b5cf6" }
    ];
    const padL = 52, padB = 46, padT = 28, ph = bcv.height - padT - padB;
    const pw = bcv.width - padL - 24;

    [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
      const yy = padT + (1 - yv) * ph;
      bctx.strokeStyle = "#1e293b";
      bctx.beginPath(); bctx.moveTo(padL, yy); bctx.lineTo(padL + pw, yy); bctx.stroke();
      bctx.fillStyle = "#64748b"; bctx.font = "11px ui-monospace, monospace";
      bctx.fillText(Math.round(yv * 100) + "%", 10, yy + 4);
    });

    const groupW = pw / 3;
    modes.forEach((m, idx) => {
      const d = V2.lesion_ablation[m.key];
      const gx = padL + idx * groupW + 24;
      const bw = 44;
      const isSel = m.key === lesionMode;

      if (isSel) {
        bctx.fillStyle = "rgba(255, 255, 255, 0.05)";
        bctx.fillRect(padL + idx * groupW + 6, padT - 10, groupW - 12, ph + 16);
      }

      const hA = d.habitat_a_post_wipe_acc * ph;
      const hB = d.habitat_b_delayed_acc * ph;

      bctx.globalAlpha = isSel ? 1.0 : 0.45;
      bctx.fillStyle = m.colorA;
      bctx.fillRect(gx, padT + ph - hA, bw, Math.max(2, hA));
      bctx.fillStyle = m.colorB;
      bctx.fillRect(gx + bw + 12, padT + ph - hB, bw, Math.max(2, hB));

      bctx.fillStyle = "#f1f5f9";
      bctx.font = "bold 11.5px ui-monospace, monospace";
      bctx.fillText(pct(d.habitat_a_post_wipe_acc), gx, padT + ph - hA - 6);
      bctx.fillText(pct(d.habitat_b_delayed_acc), gx + bw + 12, padT + ph - hB - 6);
      bctx.globalAlpha = 1.0;

      bctx.fillStyle = isSel ? "#ffffff" : "#94a3b8";
      bctx.font = (isSel ? "bold " : "") + "12px -apple-system, sans-serif";
      bctx.fillText(m.label, gx + 4, bcv.height - 20);
    });

    bctx.font = "11.5px ui-monospace, monospace";
    bctx.fillStyle = "#14b8a6"; bctx.fillText("■ Hab A (Post-Wipe KV)", padL + 10, 16);
    bctx.fillStyle = "#8b5cf6"; bctx.fillText("■ Hab B (Delayed Frame)", padL + 205, 16);
    bctx.fillStyle = "#fb7185"; bctx.fillText("■ 切除导致功能丧失区", padL + 395, 16);
  }

  document.querySelectorAll("#lesionModeSeg .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#lesionModeSeg .seg-btn").forEach(b => b.classList.remove("active", "teal", "rose"));
      lesionMode = btn.dataset.lesion;
      btn.classList.add("active", lesionMode === "intact" ? "teal" : "rose");
      drawLesionLab();
    });
  });

  // ---------------- TAB 5: V0.3 WAKE-SLEEP, MARATHON & SIDECAR ----------------
  const MODEL_PALETTE = {
    zygote_v3: "#14b8a6",
    no_sleep: "#f59e0b",
    stream_ttt: "#8b5cf6",
    ttt_linear: "#38bdf8",
    online_adam_mlp: "#fb7185",
    zygote_sidecar: "#14b8a6",
    exact_dict: "#8b5cf6",
    frozen_window: "#f97316"
  };
  const FALLBACK_COLORS = ["#14b8a6", "#8b5cf6", "#f59e0b", "#38bdf8", "#fb7185", "#10b981"];
  function modelColor(name, idx) {
    return MODEL_PALETTE[name] ?? FALLBACK_COLORS[idx % FALLBACK_COLORS.length];
  }

  function initV03() {
    const kpiEl = document.getElementById("v03KpiCards");
    if (!kpiEl) return;

    const zv3 = V3?.continual_benchmark?.models?.zygote_v3 ?? null;
    const mZv3 = V3?.sutton_marathon?.models?.zygote_v3 ?? null;
    const scZ = SC?.models?.zygote_sidecar ?? null;
    const dnaText = V3?.genome_bytes ? `${V3.genome_bytes} Bytes` : "Pending v3_metrics.json";
    const dnaSub = V3?.d_genome ? `${V3.d_genome} float32 基因 · 零反向传播 Wake-Sleep` : "等待运行 v3_experiments 生成指标";
    const retText = zv3?.mean_retained_acc != null ? pct(zv3.mean_retained_acc) : "—";
    const revSub = zv3?.phase7_t1_reversal_acc != null
      ? `Phase-7 Reversal: ${pct(zv3.phase7_t1_reversal_acc)} · T1 Forgetting: ${pct(zv3.task1_forgetting ?? 0)}`
      : "6-Domain 连续保留率与重绑定";
    const lateText = mZv3?.late_mean != null ? pct(mZv3.late_mean) : "—";
    const nRegimes = V3?.sutton_marathon?.n_regimes ?? 150;
    const scTypoText = scZ?.typo_1char_acc != null ? pct(scZ.typo_1char_acc) : "—";
    const scSub = scZ
      ? `Exact Retained: ${pct(scZ.exact_retained_acc ?? 0)} · Update Override: ${pct(scZ.update_override_acc ?? 0)}`
      : "等待运行 python -m zygote.sidecar 生成指标";

    kpiEl.innerHTML = `
      <div class="card">
        <h3>v0.3 Wake-Sleep 基因组体积</h3>
        <div class="kpi-val c-teal">${dnaText}</div>
        <div class="kpi-sub">${dnaSub}</div>
      </div>
      <div class="card">
        <h3>6-Domain 平均保留准确率</h3>
        <div class="kpi-val c-violet">${retText}</div>
        <div class="kpi-sub">${revSub}</div>
      </div>
      <div class="card">
        <h3>${nRegimes}-Regime 马拉松后期准确率</h3>
        <div class="kpi-val c-coral">${lateText}</div>
        <div class="kpi-sub">Early: ${mZv3?.early_mean != null ? pct(mZv3.early_mean) : '—'} → Late: ${lateText} (抗可塑性丧失)</div>
      </div>
      <div class="card">
        <h3>Sidecar 1-Char 拼写容错召回</h3>
        <div class="kpi-val c-teal">${scTypoText}</div>
        <div class="kpi-sub">${scSub}</div>
      </div>
    `;
  }

  function drawV03ContinualAndMarathon() {
    const phEl = document.getElementById("v03ContinualPlaceholder");
    const wrapEl = document.getElementById("v03ContinualWrap");
    if (!phEl || !wrapEl) return;

    if (!V3 || (!V3?.continual_benchmark?.models && !V3?.sutton_marathon?.models)) {
      phEl.style.display = "block";
      wrapEl.style.display = "none";
      phEl.innerHTML = `
        <h2>v0.3 Wake-Sleep &amp; Sutton 150-Regime 马拉松 <span class="badge badge-violet">Artifact Pending</span></h2>
        <p style="color:var(--text-1);font-size:13.5px;">当前目录尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v3_metrics.json</code>。运行 v0.3 实验并重新导出 Studio 后，此处将自动渲染 6-Domain 连续保留率分组柱状图与 150-Regime 丧失可塑性马拉松曲线。</p>
      `;
      return;
    }
    phEl.style.display = "none";
    wrapEl.style.display = "block";

    // 1. 6-Domain Sequential Continual Retention Grouped Bar Chart
    const cModelsObj = V3?.continual_benchmark?.models ?? {};
    const cModelNames = Object.keys(cModelsObj);
    const zv3Rec = cModelsObj?.zygote_v3 ?? cModelsObj[cModelNames[0]] ?? {};
    const revBadge = document.getElementById("v03ReversalBadge");
    if (revBadge) {
      revBadge.textContent = zv3Rec?.phase7_t1_reversal_acc != null
        ? `Phase-7 T1 Reversal: ${pct(zv3Rec.phase7_t1_reversal_acc)}`
        : "6-Domain Sequential Retention";
    }

    const ccv = document.getElementById("v03ContinualCanvas");
    if (ccv && cModelNames.length > 0) {
      const ctx = ccv.getContext("2d");
      const W = ccv.width, H = ccv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 46, padR = 16, padT = 22, padB = 42;
      const pw = W - padL - padR, ph = H - padT - padB;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
        const yy = padT + (1 - yv) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
      });

      const firstArr = cModelsObj[cModelNames[0]]?.task_retained_acc ?? [];
      const nDomains = Math.max(firstArr.length || 6, 1);
      const labels = V3?.continual_benchmark?.task_labels
        ?? zv3Rec?.task_labels
        ?? Array.from({ length: nDomains }, (_, i) => `Domain ${i + 1}`);

      const groupW = pw / nDomains;
      const barGap = 2;
      const innerPad = 10;
      const barW = Math.max(4, (groupW - innerPad * 2 - barGap * Math.max(0, cModelNames.length - 1)) / Math.max(cModelNames.length, 1));

      for (let dIdx = 0; dIdx < nDomains; dIdx++) {
        const gx = padL + dIdx * groupW + innerPad;
        cModelNames.forEach((mName, mIdx) => {
          const arr = cModelsObj[mName]?.task_retained_acc ?? [];
          const val = Math.max(0, Math.min(1, Number(arr[dIdx] ?? 0)));
          const bh = val * ph;
          const bx = gx + mIdx * (barW + barGap);
          ctx.fillStyle = modelColor(mName, mIdx);
          ctx.fillRect(bx, padT + ph - bh, barW, Math.max(1.5, bh));
        });
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px ui-monospace, monospace";
        const lbl = String(labels[dIdx] ?? `T${dIdx + 1}`).slice(0, 10);
        ctx.fillText(lbl, gx, H - 16);
      }

      const legEl = document.getElementById("v03ContinualLegend");
      if (legEl) {
        legEl.innerHTML = cModelNames.map((mName, mIdx) => {
          const meanVal = cModelsObj[mName]?.mean_retained_acc;
          const tag = meanVal != null ? ` (${pct(meanVal)})` : "";
          return `<span class="legend-item"><i class="swatch" style="background:${modelColor(mName, mIdx)}"></i>${mName}${tag}</span>`;
        }).join("");
      }
    }

    // 2. 150-Regime Sutton Loss-of-Plasticity Marathon Line Chart (+ Dead ReLU overlay)
    const mModelsObj = V3?.sutton_marathon?.models ?? {};
    const mModelNames = Object.keys(mModelsObj);
    const nReg = V3?.sutton_marathon?.n_regimes ?? 150;
    const mBadge = document.getElementById("v03MarathonBadge");
    if (mBadge) {
      mBadge.textContent = `${nReg} Regimes · Plasticity Retention`;
    }

    const mcv = document.getElementById("v03MarathonCanvas");
    if (mcv && mModelNames.length > 0) {
      const ctx = mcv.getContext("2d");
      const W = mcv.width, H = mcv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 46, padR = 16, padT = 22, padB = 42;
      const pw = W - padL - padR, ph = H - padT - padB;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
        const yy = padT + (1 - yv) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
      });

      let hasDeadRelu = false;
      mModelNames.forEach((mName, mIdx) => {
        const curve = mModelsObj[mName]?.acc_curve ?? [];
        if (curve.length > 0) {
          ctx.beginPath();
          curve.forEach((val, idx) => {
            const xx = padL + (idx / Math.max(curve.length - 1, 1)) * pw;
            const yy = padT + (1 - Math.max(0, Math.min(1, Number(val) || 0))) * ph;
            if (idx === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
          });
          ctx.strokeStyle = modelColor(mName, mIdx);
          ctx.lineWidth = mName === "zygote_v3" ? 2.5 : 1.7;
          ctx.setLineDash([]);
          ctx.stroke();
        }

        const deadCurve = mModelsObj[mName]?.dead_relu_curve ?? null;
        if (Array.isArray(deadCurve) && deadCurve.length > 0) {
          hasDeadRelu = true;
          ctx.beginPath();
          deadCurve.forEach((val, idx) => {
            const xx = padL + (idx / Math.max(deadCurve.length - 1, 1)) * pw;
            const yy = padT + (1 - Math.max(0, Math.min(1, Number(val) || 0))) * ph;
            if (idx === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
          });
          ctx.strokeStyle = modelColor(mName, mIdx);
          ctx.lineWidth = 1.4;
          ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      });

      // X-axis regime ticks
      ctx.fillStyle = "#64748b";
      ctx.font = "11px ui-monospace, monospace";
      [1, Math.round(nReg / 2), nReg].forEach((rTick, tIdx) => {
        const frac = tIdx === 0 ? 0 : (tIdx === 1 ? 0.5 : 1.0);
        const xx = padL + frac * pw;
        ctx.fillText(`Regime ${rTick}`, Math.min(W - 76, Math.max(padL, xx - 26)), H - 14);
      });

      const mLeg = document.getElementById("v03MarathonLegend");
      if (mLeg) {
        const items = mModelNames.map((mName, mIdx) => {
          const lt = mModelsObj[mName]?.late_mean;
          const tag = lt != null ? ` (Late ${pct(lt)})` : "";
          return `<span class="legend-item"><i class="swatch" style="background:${modelColor(mName, mIdx)}"></i>${mName}${tag}</span>`;
        });
        if (hasDeadRelu) {
          items.push(`<span class="legend-item" style="color:var(--rose)">- - - Dead-ReLU Fraction Overlay</span>`);
        }
        mLeg.innerHTML = items.join("");
      }
    }

    // 3. Combined summary table
    const tbl = document.getElementById("v03MetricsTable");
    if (tbl) {
      const allModels = Array.from(new Set([...cModelNames, ...mModelNames]));
      const rowsHtml = allModels.map((mName, idx) => {
        const cm = cModelsObj[mName] ?? {};
        const mm = mModelsObj[mName] ?? {};
        const col = modelColor(mName, idx);
        return `<tr>
          <td><strong style="color:${col}">${mName}</strong></td>
          <td class="mono">${cm.mean_retained_acc != null ? pct(cm.mean_retained_acc) : '—'}</td>
          <td class="mono">${cm.task1_forgetting != null ? pct(cm.task1_forgetting) : '—'}</td>
          <td class="mono">${cm.phase7_t1_reversal_acc != null ? pct(cm.phase7_t1_reversal_acc) : '—'}</td>
          <td class="mono">${mm.early_mean != null ? pct(mm.early_mean) : '—'}</td>
          <td class="mono">${mm.mid_mean != null ? pct(mm.mid_mean) : '—'}</td>
          <td class="mono">${mm.late_mean != null ? pct(mm.late_mean) : '—'}</td>
        </tr>`;
      }).join("");
      tbl.innerHTML = `
        <thead><tr><th>Model</th><th>Mean Retained</th><th>Task-1 Forgetting</th><th>Phase-7 Reversal</th><th>Marathon Early</th><th>Marathon Mid</th><th>Marathon Late</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      `;
    }
  }

  function drawV03Sidecar() {
    const phEl = document.getElementById("v03SidecarPlaceholder");
    const wrapEl = document.getElementById("v03SidecarWrap");
    if (!phEl || !wrapEl) return;

    if (!SC || !SC?.models) {
      phEl.style.display = "block";
      wrapEl.style.display = "none";
      phEl.innerHTML = `
        <h2>Gate 1 Living Sidecar 海马体伴生记忆 <span class="badge badge-teal">Artifact Pending</span></h2>
        <p style="color:var(--text-1);font-size:13.5px;">当前目录尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/sidecar_metrics.json</code>。执行 <code style="font-family:var(--mono);">python -m zygote.sidecar --out results/sidecar_metrics.json</code> 并重新导出后，此处将渲染多会话保持率、冲突覆盖、1-2 字符拼写容错与睡眠固化对比图表。</p>
      `;
      return;
    }
    phEl.style.display = "none";
    wrapEl.style.display = "block";

    const scModels = SC.models ?? {};
    const modelOrder = ["zygote_sidecar", "exact_dict", "frozen_window"].filter(k => scModels[k] != null);
    Object.keys(scModels).forEach(k => { if (!modelOrder.includes(k)) modelOrder.push(k); });

    const metricsMeta = [
      { key: "exact_retained_acc", label: "Exact Retained" },
      { key: "update_override_acc", label: "Update Override" },
      { key: "typo_1char_acc", label: "Typo 1-Char" },
      { key: "typo_2char_acc", label: "Typo 2-Char" },
      { key: "post_sleep_exact_acc", label: "Post-Sleep Exact" }
    ];

    const cv = document.getElementById("v03SidecarCanvas");
    if (cv && modelOrder.length > 0) {
      const ctx = cv.getContext("2d");
      const W = cv.width, H = cv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 46, padR = 16, padT = 22, padB = 44;
      const pw = W - padL - padR, ph = H - padT - padB;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
        const yy = padT + (1 - yv) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
      });

      const groupW = pw / metricsMeta.length;
      const innerPad = 12;
      const barGap = 4;
      const barW = Math.max(8, (groupW - innerPad * 2 - barGap * Math.max(0, modelOrder.length - 1)) / modelOrder.length);

      metricsMeta.forEach((mm, gIdx) => {
        const gx = padL + gIdx * groupW + innerPad;
        modelOrder.forEach((mName, mIdx) => {
          const val = Math.max(0, Math.min(1, Number(scModels[mName]?.[mm.key] ?? 0)));
          const bh = val * ph;
          const bx = gx + mIdx * (barW + barGap);
          ctx.fillStyle = modelColor(mName, mIdx);
          ctx.fillRect(bx, padT + ph - bh, barW, Math.max(2, bh));
        });
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(mm.label, gx - 4, H - 16);
      });
    }

    const tbl = document.getElementById("v03SidecarTable");
    if (tbl) {
      const rows = modelOrder.map((mName, idx) => {
        const st = scModels[mName] ?? {};
        const col = modelColor(mName, idx);
        return `<tr>
          <td><strong style="color:${col}">${mName}</strong></td>
          <td class="mono">${pct(st.exact_retained_acc ?? 0)}</td>
          <td class="mono">${pct(st.update_override_acc ?? 0)}</td>
          <td class="mono">${pct(st.typo_1char_acc ?? 0)}</td>
          <td class="mono">${pct(st.typo_2char_acc ?? 0)}</td>
          <td class="mono">${pct(st.post_sleep_exact_acc ?? 0)} / ${pct(st.post_sleep_typo_acc ?? 0)}</td>
          <td class="mono">${fmtInt(st.memory_bytes ?? 0)} B</td>
        </tr>`;
      }).join("");
      tbl.innerHTML = `
        <thead><tr><th>Store</th><th>Exact Ret</th><th>Update Ovr</th><th>Typo 1c</th><th>Typo 2c</th><th>Post-Sleep (Ex/Typ)</th><th>Footprint</th></tr></thead>
        <tbody>${rows}</tbody>
      `;
    }
  }

  function drawV03() {
    initV03();
    drawV03ContinualAndMarathon();
    drawV03Sidecar();
  }

  // ---------------- TAB 6: V0.4 HARDWARE BLOCK SPARSITY & LLM/RAG SHOWDOWN ----------------
  let selectedV04Sparsity = null;
  let v04SegBuilt = false;

  const V4_MODEL_LABELS = {
    zygote_v4: "Zygote v0.4",
    rag_recency_hybrid: "RAG-RecencyHybrid",
    rag_cosine: "RAG-Cosine",
    rolling_summary: "RollingSummary",
    frozen_context: "FrozenContext"
  };

  function initV04Kpis() {
    const kpiEl = document.getElementById("v04KpiCards");
    if (!kpiEl) return;

    const spRows = V4S?.results ?? [];
    let peakMasked = null, peakDense = null, peakN = null, maxDiff = 0;
    spRows.forEach(r => {
      const sm = Number(r?.speedup_vs_masked ?? 0);
      if (peakMasked === null || sm > peakMasked) {
        peakMasked = sm;
        peakDense = Number(r?.speedup_vs_dense ?? 0);
        peakN = r?.n;
      }
      maxDiff = Math.max(maxDiff, Number(r?.max_abs_diff ?? 0));
    });

    const z4m = V4M?.bilingual_suite?.models?.zygote_v4 ?? null;
    const ragCosM = V4M?.bilingual_suite?.models?.rag_cosine ?? null;
    const capArr = V4M?.capacity_probe ?? [];
    const capLast = capArr.length > 0 ? capArr[capArr.length - 1] : null;
    const lmeZ4 = V4M?.longmemeval_ku?.models?.zygote_v4 ?? null;

    const spText = peakMasked != null ? `${peakMasked.toFixed(2)}×` : "Pending v4_sparse_bench";
    const spSub = peakMasked != null
      ? `vs Dense ${peakDense?.toFixed(2) ?? '—'}× (N=${peakN ?? '?'}) · MaxDiff=${maxDiff.toExponential(1)}`
      : "等待运行 python -m zygote.v4_sparse_kernel";

    const ovText = z4m?.overall_acc != null ? pct(z4m.overall_acc) : "Pending Showdown";
    const ovSub = z4m
      ? `Paraphrase: ${pct(z4m.paraphrase_acc ?? 0)} · Update: ${pct(z4m.update_override_acc ?? 0)}`
      : "等待运行 python -m zygote.v4_showdown";

    const staleText = z4m?.stale_rate != null ? pct(z4m.stale_rate) : "—";
    const staleSub = z4m
      ? `RAG-Cosine 旧值幻觉: ${ragCosM?.stale_rate != null ? pct(ragCosM.stale_rate) : '—'} · Retained: ${pct(z4m.retained_acc ?? 0)}`
      : "矛盾覆写后过期事实幻觉抑制率";

    const capText = capLast?.v4_exact_acc != null
      ? `${pct(capLast.v4_exact_acc)} @ M=${capLast.m}`
      : (lmeZ4?.acc != null ? `LME ${pct(lmeZ4.acc)}` : "—");
    const capSub = capLast
      ? `v0.3 Char @ M=${capLast.m}: ${pct(capLast.v3_exact_acc ?? 0)} · Post-Sleep: ${pct(capLast.v4_post_sleep_acc ?? 0)}`
      : "M=30..500 容量抗串扰探针与 LongMemEval";

    kpiEl.innerHTML = `
      <div class="card">
        <h3>硬件真稀疏峰值加速 (vs w*mask)</h3>
        <div class="kpi-val c-teal">${spText}</div>
        <div class="kpi-sub">${spSub}</div>
      </div>
      <div class="card">
        <h3>Zygote v0.4 双语综合召回率</h3>
        <div class="kpi-val c-violet">${ovText}</div>
        <div class="kpi-sub">${ovSub}</div>
      </div>
      <div class="card">
        <h3>Zygote v0.4 过期旧值幻觉率 ↓</h3>
        <div class="kpi-val c-coral">${staleText}</div>
        <div class="kpi-sub">${staleSub}</div>
      </div>
      <div class="card">
        <h3>高容量精确保持 (33% 覆写后)</h3>
        <div class="kpi-val c-teal">${capText}</div>
        <div class="kpi-sub">${capSub}</div>
      </div>
    `;
  }

  function drawV04SparseBench() {
    const phEl = document.getElementById("v04SparsePlaceholder");
    const wrapEl = document.getElementById("v04SparseWrap");
    if (!phEl || !wrapEl) return;

    const allRows = V4S?.results ?? [];
    if (!V4S || allRows.length === 0) {
      phEl.style.display = "block";
      wrapEl.style.display = "none";
      phEl.innerHTML = `
        <h2>v0.4 硬件真块稀疏核 (COL_DIM=32 · mx.block_masked_mm) <span class="badge badge-teal">Artifact Pending</span></h2>
        <p style="color:var(--text-1);font-size:13.5px;">当前目录尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v4_sparse_bench.json</code>。运行 <code style="font-family:var(--mono);">python -m zygote.v4_sparse_kernel --out results/v4_sparse_bench.json</code> 并重新导出 Studio 后，此处将渲染 N=512..4096 Metal GPU 实测延迟与加速比分组柱状图。</p>
      `;
      return;
    }
    phEl.style.display = "none";
    wrapEl.style.display = "block";

    const uniqSp = Array.from(new Set(allRows.map(r => Number(r?.sparsity ?? 0.75)))).sort((a, b) => a - b);
    if (selectedV04Sparsity === null) {
      const has75 = uniqSp.find(s => Math.abs(s - 0.75) < 1e-3);
      selectedV04Sparsity = has75 != null ? has75 : uniqSp[uniqSp.length - 1];
    }

    const segEl = document.getElementById("v04SparsitySeg");
    if (segEl && !v04SegBuilt) {
      segEl.innerHTML = uniqSp.map(sp => {
        const isAct = Math.abs(sp - selectedV04Sparsity) < 1e-4;
        return `<button class="seg-btn ${isAct ? 'active teal' : ''}" data-sp="${sp}">${(sp * 100).toFixed(1)}% Sparsity</button>`;
      }).join("");
      segEl.querySelectorAll(".seg-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          selectedV04Sparsity = Number(btn.dataset.sp);
          segEl.querySelectorAll(".seg-btn").forEach(b => b.classList.remove("active", "teal"));
          btn.classList.add("active", "teal");
          drawV04SparseBench();
        });
      });
      v04SegBuilt = true;
    }

    const rows = allRows.filter(r => Math.abs(Number(r?.sparsity ?? 0) - selectedV04Sparsity) < 1e-3);
    const activeRows = rows.length > 0 ? rows : allRows;

    const metaEl = document.getElementById("v04SparseMeta");
    if (metaEl) {
      metaEl.textContent = `${V4S?.device ?? 'Apple Metal GPU'} · MLX ${V4S?.mlx_version ?? '?'} · block_size=${V4S?.block_size ?? 32} · B=${V4S?.batch_size ?? 64}`;
    }

    const badgesEl = document.getElementById("v04SparseBadges");
    if (badgesEl && activeRows.length > 0) {
      const bestRow = activeRows.reduce((acc, r) => (Number(r?.speedup_vs_masked ?? 0) > Number(acc?.speedup_vs_masked ?? 0) ? r : acc), activeRows[0]);
      badgesEl.innerHTML = `
        <span class="badge badge-teal">Peak ${Number(bestRow?.speedup_vs_masked ?? 0).toFixed(2)}× vs w*mask</span>
        <span class="badge badge-violet">Peak ${Number(bestRow?.speedup_vs_dense ?? 0).toFixed(2)}× vs Dense</span>
      `;
    }

    const cv = document.getElementById("v04SparseCanvas");
    if (cv && activeRows.length > 0) {
      const ctx = cv.getContext("2d");
      const W = cv.width, H = cv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 52, padR = 16, padT = 30, padB = 40;
      const pw = W - padL - padR, ph = H - padT - padB;

      let maxMs = 0.01;
      activeRows.forEach(r => {
        maxMs = Math.max(maxMs, Number(r?.sparse_ms ?? 0), Number(r?.masked_dense_ms ?? 0), Number(r?.dense_ms ?? 0));
      });
      maxMs *= 1.18;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(frac => {
        const yy = padT + (1 - frac) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "10.5px ui-monospace, monospace";
        const valLbl = maxMs >= 5 ? (frac * maxMs).toFixed(1) : (frac * maxMs).toFixed(2);
        ctx.fillText(valLbl + "ms", 4, yy + 4);
      });

      const groupW = pw / activeRows.length;
      const innerPad = 14;
      const barGap = 4;
      const barW = Math.max(8, (groupW - innerPad * 2 - barGap * 2) / 3);

      activeRows.forEach((r, idx) => {
        const gx = padL + idx * groupW + innerPad;
        const bars = [
          { val: Number(r?.masked_dense_ms ?? 0), color: "#94a3b8" },
          { val: Number(r?.dense_ms ?? 0), color: "#38bdf8" },
          { val: Number(r?.sparse_ms ?? 0), color: "#14b8a6" }
        ];
        bars.forEach((b, bIdx) => {
          const bh = Math.max(2, (b.val / maxMs) * ph);
          const bx = gx + bIdx * (barW + barGap);
          ctx.fillStyle = b.color;
          ctx.fillRect(bx, padT + ph - bh, barW, bh);
        });

        // Speedup badge label above sparse bar
        const spH = Math.max(2, (Number(r?.sparse_ms ?? 0) / maxMs) * ph);
        const suM = Number(r?.speedup_vs_masked ?? 0).toFixed(2) + "×";
        ctx.fillStyle = "#14b8a6";
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.fillText(suM, gx + 2 * (barW + barGap) - 2, Math.max(14, padT + ph - spH - 6));

        ctx.fillStyle = "#e2e8f0";
        ctx.font = "11.5px ui-monospace, monospace";
        ctx.fillText(`N=${r?.n ?? '?'}`, gx + 6, H - 15);
      });
    }

    const tbl = document.getElementById("v04SparseTable");
    if (tbl) {
      const rowsHtml = activeRows.map(r => `
        <tr>
          <td class="mono"><strong>N=${r?.n ?? '?'}</strong></td>
          <td class="mono">${fmtInt(r?.active_synapses ?? 0)}</td>
          <td class="mono c-teal"><strong>${Number(r?.sparse_ms ?? 0).toFixed(3)} ms</strong></td>
          <td class="mono">${Number(r?.masked_dense_ms ?? 0).toFixed(3)} ms</td>
          <td class="mono">${Number(r?.dense_ms ?? 0).toFixed(3)} ms</td>
          <td class="mono c-teal">${Number(r?.speedup_vs_masked ?? 0).toFixed(2)}× / ${Number(r?.speedup_vs_dense ?? 0).toFixed(2)}×</td>
          <td class="mono">${Number(r?.max_abs_diff ?? 0).toExponential(1)}</td>
        </tr>
      `).join("");
      tbl.innerHTML = `
        <thead><tr><th>Dim</th><th>Active Syn</th><th>Sparse</th><th>w*mask</th><th>Dense</th><th>Speedup (M/D)</th><th>MaxDiff</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      `;
    }
  }

  function drawV04Showdown() {
    const phEl = document.getElementById("v04ShowdownPlaceholder");
    const wrapEl = document.getElementById("v04ShowdownWrap");
    if (!phEl || !wrapEl) return;

    const bModels = V4M?.bilingual_suite?.models ?? null;
    const capArr = V4M?.capacity_probe ?? [];
    const lmeObj = V4M?.longmemeval_ku ?? null;

    if (!V4M || (!bModels && capArr.length === 0 && !lmeObj)) {
      phEl.style.display = "block";
      wrapEl.style.display = "none";
      phEl.innerHTML = `
        <h2>v0.4 冻结 LLM 活体记忆外挂 vs RAG / RollingSummary 对决 <span class="badge badge-violet">Artifact Pending</span></h2>
        <p style="color:var(--text-1);font-size:13.5px;">当前目录尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v4_showdown_metrics.json</code>。运行 <code style="font-family:var(--mono);">python -m zygote.v4_showdown --results-dir results</code> 并重新导出 Studio 后，此处将渲染中英双语矛盾+改写对决柱状图、M=30..500 容量扩展曲线及真实 LongMemEval Knowledge-Update 榜单。</p>
      `;
      return;
    }
    phEl.style.display = "none";
    wrapEl.style.display = "block";

    const llmBadge = document.getElementById("v04LlmBadge");
    if (llmBadge) {
      llmBadge.textContent = V4M?.llm_model ?? "Frozen Qwen3-4B-4bit";
    }

    // 1. Dynamic Bilingual QA Showdown Grouped Bar Chart
    const preferredOrder = ["zygote_v4", "rag_recency_hybrid", "rag_cosine", "rolling_summary", "frozen_context"];
    const mKeys = bModels
      ? [...preferredOrder.filter(k => bModels[k] != null), ...Object.keys(bModels).filter(k => !preferredOrder.includes(k))]
      : [];

    const scv = document.getElementById("v04ShowdownCanvas");
    if (scv && bModels && mKeys.length > 0) {
      const ctx = scv.getContext("2d");
      const W = scv.width, H = scv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 46, padR = 14, padT = 22, padB = 46;
      const pw = W - padL - padR, ph = H - padT - padB;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
        const yy = padT + (1 - yv) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
      });

      const barMetrics = [
        { key: "paraphrase_acc", color: "#38bdf8" },
        { key: "update_override_acc", color: "#14b8a6" },
        { key: "retained_acc", color: "#8b5cf6" },
        { key: "stale_rate", color: "#fb7185" }
      ];

      const groupW = pw / mKeys.length;
      const innerPad = 10;
      const barGap = 3;
      const barW = Math.max(6, (groupW - innerPad * 2 - barGap * (barMetrics.length - 1)) / barMetrics.length);

      mKeys.forEach((mKey, gIdx) => {
        const gx = padL + gIdx * groupW + innerPad;
        const rec = bModels[mKey] ?? {};
        barMetrics.forEach((bm, bIdx) => {
          const val = Math.max(0, Math.min(1, Number(rec[bm.key] ?? 0)));
          const bh = val * ph;
          const bx = gx + bIdx * (barW + barGap);
          ctx.fillStyle = bm.color;
          ctx.fillRect(bx, padT + ph - bh, barW, Math.max(2, bh));
        });

        ctx.fillStyle = mKey === "zygote_v4" ? "#14b8a6" : "#cbd5e1";
        ctx.font = (mKey === "zygote_v4" ? "bold " : "") + "10.5px ui-monospace, monospace";
        const disp = V4_MODEL_LABELS[mKey] ?? mKey;
        ctx.fillText(disp.slice(0, 15), gx - 2, H - 18);
      });
    }

    // 2. Capacity Probe Line Chart (M=30..500)
    const ccv = document.getElementById("v04CapacityCanvas");
    if (ccv) {
      const ctx = ccv.getContext("2d");
      const W = ccv.width, H = ccv.height;
      ctx.clearRect(0, 0, W, H);
      const padL = 46, padR = 20, padT = 22, padB = 46;
      const pw = W - padL - padR, ph = H - padT - padB;

      [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
        const yy = padT + (1 - yv) * ph;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pw, yy); ctx.stroke();
        ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(yv * 100) + "%", 6, yy + 4);
      });

      if (capArr.length > 0) {
        const series = [
          { key: "v4_exact_acc", color: "#14b8a6", dash: [], width: 2.5 },
          { key: "v4_post_sleep_acc", color: "#38bdf8", dash: [5, 4], width: 2.0 },
          { key: "v3_exact_acc", color: "#fb7185", dash: [], width: 2.0 }
        ];
        series.forEach(sr => {
          ctx.beginPath();
          capArr.forEach((row, idx) => {
            const xx = padL + (idx / Math.max(capArr.length - 1, 1)) * pw;
            const val = Math.max(0, Math.min(1, Number(row?.[sr.key] ?? 0)));
            const yy = padT + (1 - val) * ph;
            if (idx === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
          });
          ctx.strokeStyle = sr.color;
          ctx.lineWidth = sr.width;
          ctx.setLineDash(sr.dash);
          ctx.stroke();
          ctx.setLineDash([]);

          capArr.forEach((row, idx) => {
            const xx = padL + (idx / Math.max(capArr.length - 1, 1)) * pw;
            const val = Math.max(0, Math.min(1, Number(row?.[sr.key] ?? 0)));
            const yy = padT + (1 - val) * ph;
            ctx.beginPath();
            ctx.arc(xx, yy, 3.6, 0, Math.PI * 2);
            ctx.fillStyle = sr.color;
            ctx.fill();
          });
        });

        capArr.forEach((row, idx) => {
          const xx = padL + (idx / Math.max(capArr.length - 1, 1)) * pw;
          ctx.fillStyle = "#cbd5e1";
          ctx.font = "11px ui-monospace, monospace";
          ctx.fillText(`M=${row?.m ?? '?'}`, Math.max(padL, Math.min(W - 54, xx - 18)), H - 18);
        });
      } else {
        ctx.fillStyle = "#64748b";
        ctx.font = "12.5px -apple-system, sans-serif";
        ctx.fillText("No capacity_probe entries present in payload.", padL + 20, padT + ph / 2);
      }
    }

    // 3. Bilingual Showdown Table
    const bTbl = document.getElementById("v04BilingualTable");
    if (bTbl && bModels) {
      const rowsHtml = mKeys.map(mKey => {
        const m = bModels[mKey] ?? {};
        const isZ4 = mKey === "zygote_v4";
        const nameCol = isZ4 ? "var(--teal)" : "var(--text-0)";
        return `
          <tr>
            <td><strong style="color:${nameCol}">${V4_MODEL_LABELS[mKey] ?? mKey}</strong></td>
            <td class="mono ${isZ4 ? 'c-teal' : ''}">${pct(m.overall_acc ?? 0)}</td>
            <td class="mono">${pct(m.paraphrase_acc ?? 0)}</td>
            <td class="mono">${pct(m.update_override_acc ?? 0)}</td>
            <td class="mono">${pct(m.retained_acc ?? 0)}</td>
            <td class="mono c-rose">${pct(m.stale_rate ?? 0)}</td>
            <td class="mono">${Number(m.avg_write_ms ?? 0).toFixed(2)} / ${Number(m.avg_query_ms ?? 0).toFixed(2)} ms</td>
            <td class="mono">${Number(m.memory_kb ?? 0).toFixed(1)} KB</td>
          </tr>
        `;
      }).join("");
      bTbl.innerHTML = `
        <thead><tr><th>System</th><th>Overall</th><th>Paraphrase</th><th>Update Ovr</th><th>Retained</th><th>Stale ↓</th><th>W / Q (ms)</th><th>Mem</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      `;
    }

    // 4. Real LongMemEval Knowledge-Update Table + Capacity Summary Table
    const lmeBadge = document.getElementById("v04LmeBadge");
    const lmeWrap = document.getElementById("v04LmeWrap");
    if (lmeWrap) {
      if (lmeObj && lmeObj.models && Object.keys(lmeObj.models).length > 0) {
        if (lmeBadge) lmeBadge.textContent = `LongMemEval n=${lmeObj.n_items ?? '?'}`;
        const lmeModels = lmeObj.models;
        const lKeys = [
          ...preferredOrder.filter(k => lmeModels[k] != null),
          ...Object.keys(lmeModels).filter(k => !preferredOrder.includes(k))
        ];
        const lRows = lKeys.map(k => {
          const st = lmeModels[k] ?? {};
          const isZ4 = k === "zygote_v4";
          return `
            <tr>
              <td><strong style="color:${isZ4 ? 'var(--teal)' : 'var(--text-0)'}">${V4_MODEL_LABELS[k] ?? k}</strong></td>
              <td class="mono ${isZ4 ? 'c-teal' : ''}">${pct(st.acc ?? 0)}</td>
              <td class="mono">${pct(st.stale_rate ?? 0)}</td>
              <td class="mono">${Number(st.avg_latency_ms ?? 0).toFixed(1)} ms</td>
            </tr>
          `;
        }).join("");
        lmeWrap.innerHTML = `
          <table class="table-cmp">
            <thead><tr><th>LongMemEval (KU)</th><th>Accuracy</th><th>Stale ↓</th><th>Avg Latency</th></tr></thead>
            <tbody>${lRows}</tbody>
          </table>
        `;
      } else {
        if (lmeBadge) lmeBadge.textContent = "Capacity Scaling";
        lmeWrap.innerHTML = `<p style="font-size:12.5px;color:var(--text-1);">LongMemEval Knowledge-Update 子集未启用或本地缓存不存在。</p>`;
      }
    }

    const capTblWrap = document.getElementById("v04CapTableWrap");
    if (capTblWrap && capArr.length > 0) {
      const cRows = capArr.map(r => `
        <tr>
          <td class="mono"><strong>M=${r?.m ?? '?'}</strong></td>
          <td class="mono c-rose">${pct(r?.v3_exact_acc ?? 0)}</td>
          <td class="mono c-teal"><strong>${pct(r?.v4_exact_acc ?? 0)}</strong></td>
          <td class="mono">${pct(r?.v4_update_acc ?? 0)}</td>
          <td class="mono c-violet">${pct(r?.v4_post_sleep_acc ?? 0)}</td>
          <td class="mono">${Number(r?.v4_mem_kb ?? 0).toFixed(0)} KB</td>
        </tr>
      `).join("");
      capTblWrap.innerHTML = `
        <table class="table-cmp">
          <thead><tr><th>Slots</th><th>v0.3 Exact</th><th>v0.4 Exact</th><th>v0.4 Update</th><th>v0.4 Sleep</th><th>Mem</th></tr></thead>
          <tbody>${cRows}</tbody>
        </table>
      `;
    }
  }

  function drawV04() {
    initV04Kpis();
    drawV04SparseBench();
    drawV04Showdown();
  }

  function drawV05() {
    const kpi = document.getElementById("v05KpiCards");
    const box = document.getElementById("v05Content");
    if (!kpi || !box) return;
    if (!V5) {
      kpi.innerHTML = `<div class="card"><div class="kpi-label">v0.5 状态</div><div class="kpi-value">待运行</div></div>`;
      box.innerHTML = `<div class="card"><p style="color:var(--text-1);font-size:13.5px;">尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v5_metrics.json</code>。运行 <code style="font-family:var(--mono);">uv run zygote v5-all</code> 后重新导出即可查看。</p></div>`;
      return;
    }
    const sc = V5?.scaling_law ?? [];
    const scTop = sc[sc.length - 1] ?? {};
    const mh = V5?.multihop_battlefield?.models ?? {};
    const cm = V5?.control_marathon?.models ?? {};
    const zMh = mh?.zygote_v5 ?? {};
    const zCm = cm?.zygote_v5 ?? {};
    const cbpCm = cm?.continual_backprop ?? {};
    kpi.innerHTML = `
      <div class="card"><div class="kpi-label">单一胚胎 DNA 体量</div><div class="kpi-value">${V5?.genome_bytes ?? 960} B</div><div class="kpi-sub">${V5?.d_genome ?? 240} 基因 → N=4,096</div></div>
      <div class="card"><div class="kpi-label">N=4,096 块稀疏提速</div><div class="kpi-value" style="color:var(--teal);">${(scTop?.speedup_vs_masked ?? 0).toFixed(2)}×</div><div class="kpi-sub">vs w*mask (${fmtInt(scTop?.active_synapses ?? 0)} 活跃突触)</div></div>
      <div class="card"><div class="kpi-label">2-Hop 组合 / 突变</div><div class="kpi-value" style="color:var(--teal);">${pct(zMh?.acc_2hop)} / ${pct(zMh?.acc_2hop_mutated)}</div><div class="kpi-sub">${V5?.multihop_battlefield?.n_chains ?? 100} 条潜链 · 0 反传</div></div>
      <div class="card"><div class="kpi-label">120 轮控制晚期 MSE</div><div class="kpi-value" style="color:var(--teal);">${(zCm?.late_mse ?? 0).toFixed(3)}</div><div class="kpi-sub">CBP ${(cbpCm?.late_mse ?? 0).toFixed(3)} · 恢复 ${(zCm?.recovery_steps ?? 0).toFixed(1)} 步</div></div>
    `;

    // 1. Scaling Law Canvas
    const cv1 = document.getElementById("v05ScaleCanvas");
    if (cv1 && sc.length > 0) {
      const ctx = cv1.getContext("2d");
      const W = cv1.width, H = cv1.height, pL = 44, pR = 44, pT = 22, pB = 34;
      ctx.clearRect(0, 0, W, H);
      const pw = W - pL - pR, ph = H - pT - pB;
      ctx.strokeStyle = "rgba(148,163,184,0.2)";
      [0, 0.5, 1.0].forEach(f => {
        const y = pT + ph * (1 - f);
        ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
        ctx.fillStyle = "#94a3b8"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(Math.round(f * 100) + "%", 6, y + 4);
      });
      const drawLine = (vals, maxV, color, dash) => {
        ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.4; ctx.setLineDash(dash || []);
        ctx.beginPath();
        vals.forEach((v, i) => {
          const x = pL + (sc.length === 1 ? pw / 2 : (i / (sc.length - 1)) * pw);
          const y = pT + ph * (1 - Math.min(1, Math.max(0, v / maxV)));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke(); ctx.restore();
      };
      drawLine(sc.map(r => r.acc_2hop ?? 0), 1.05, "#14b8a6");
      drawLine(sc.map(r => r.acc_2hop_mutated ?? 0), 1.05, "#8b5cf6", [5, 4]);
      const maxSp = Math.max(2, ...sc.map(r => r.speedup_vs_masked ?? 1));
      drawLine(sc.map(r => r.speedup_vs_masked ?? 1), maxSp * 1.1, "#f59e0b");
      sc.forEach((r, i) => {
        const x = pL + (sc.length === 1 ? pw / 2 : (i / (sc.length - 1)) * pw);
        ctx.fillStyle = "#cbd5e1"; ctx.font = "11px ui-monospace, monospace";
        ctx.fillText("N=" + r.n_neurons, x - 20, H - 10);
      });
      ctx.fillStyle = "#14b8a6"; ctx.fillText("— 2-Hop", pL + 4, 14);
      ctx.fillStyle = "#8b5cf6"; ctx.fillText("-- Mutated", pL + 74, 14);
      ctx.fillStyle = "#f59e0b"; ctx.fillText("— Speedup", pL + 162, 14);
    }
    const stWrap = document.getElementById("v05ScaleTableWrap");
    if (stWrap) {
      stWrap.innerHTML = `<table class="data-table"><thead><tr><th>N</th><th>活跃/候选突触</th><th>1-Hop</th><th>2-Hop</th><th>突变</th><th>提速</th></tr></thead><tbody>` +
        sc.map(r => `<tr><td>${r.n_neurons}</td><td>${fmtInt(r.active_synapses)} / ${fmtInt(r.candidate_synapses)}</td><td>${pct(r.acc_1hop)}</td><td>${pct(r.acc_2hop)}</td><td>${pct(r.acc_2hop_mutated)}</td><td>${(r.speedup_vs_masked ?? 0).toFixed(2)}×</td></tr>`).join("") +
        `</tbody></table>`;
    }

    // 2. Battlefield A Canvas
    const cv2 = document.getElementById("v05HopCanvas");
    const mOrder = ["zygote_v5", "online_rls", "continual_backprop", "standard_adam_mlp"].filter(k => mh[k]);
    const mNames = { zygote_v5: "Zygote v0.5", online_rls: "Online RLS", continual_backprop: "CBP (2024)", standard_adam_mlp: "Adam MLP" };
    if (cv2 && mOrder.length > 0) {
      const ctx = cv2.getContext("2d");
      const W = cv2.width, H = cv2.height, pL = 44, pR = 16, pT = 24, pB = 38;
      ctx.clearRect(0, 0, W, H);
      const pw = W - pL - pR, ph = H - pT - pB;
      const gw = pw / mOrder.length, bw = Math.min(24, gw * 0.24);
      mOrder.forEach((k, i) => {
        const cx = pL + i * gw + gw / 2;
        [["acc_1hop", "#64748b", -bw], ["acc_2hop", "#14b8a6", 0], ["acc_2hop_mutated", "#8b5cf6", bw]].forEach(([f, col, ox]) => {
          const val = mh[k]?.[f] ?? 0;
          const bh = ph * Math.min(1, val);
          ctx.fillStyle = col;
          ctx.fillRect(cx + ox - bw / 2, pT + ph - bh, bw - 2, bh);
        });
        ctx.fillStyle = "#cbd5e1"; ctx.font = "11px sans-serif";
        ctx.fillText(mNames[k] || k, cx - 32, H - 14);
      });
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillStyle = "#64748b"; ctx.fillText("■ 1-Hop", pL + 4, 14);
      ctx.fillStyle = "#14b8a6"; ctx.fillText("■ 2-Hop", pL + 74, 14);
      ctx.fillStyle = "#8b5cf6"; ctx.fillText("■ Mutated", pL + 144, 14);
    }
    const htWrap = document.getElementById("v05HopTableWrap");
    if (htWrap) {
      htWrap.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>1-Hop</th><th>2-Hop</th><th>突变</th><th>延迟</th><th>内存</th></tr></thead><tbody>` +
        mOrder.map(k => `<tr><td>${mNames[k] || k}</td><td>${pct(mh[k].acc_1hop)}</td><td>${pct(mh[k].acc_2hop)}</td><td>${pct(mh[k].acc_2hop_mutated)}</td><td>${(mh[k].step_ms ?? 0).toFixed(3)} ms</td><td>${(mh[k].footprint_kb ?? 0).toFixed(0)} KB</td></tr>`).join("") +
        `</tbody></table>`;
    }

    // 3. Battlefield B Control Marathon Canvas
    const cv3 = document.getElementById("v05CtrlCanvas");
    const cOrder = ["zygote_v5", "online_rls", "continual_backprop", "standard_adam_mlp"].filter(k => cm[k]);
    const cColors = { zygote_v5: "#14b8a6", online_rls: "#38bdf8", continual_backprop: "#f59e0b", standard_adam_mlp: "#fb7185" };
    if (cv3 && cOrder.length > 0) {
      const ctx = cv3.getContext("2d");
      const W = cv3.width, H = cv3.height, pL = 52, pR = 20, pT = 26, pB = 34;
      ctx.clearRect(0, 0, W, H);
      const pw = W - pL - pR, ph = H - pT - pB;
      const maxMse = Math.min(1.2, Math.max(0.4, ...cOrder.flatMap(k => cm[k]?.mse_curve ?? [0.4])));
      cOrder.forEach(k => {
        const arr = cm[k]?.mse_curve ?? [];
        ctx.strokeStyle = cColors[k] || "#94a3b8";
        ctx.lineWidth = k === "zygote_v5" ? 2.6 : 1.9;
        ctx.beginPath();
        arr.forEach((v, i) => {
          const x = pL + (i / Math.max(arr.length - 1, 1)) * pw;
          const y = pT + ph * (1 - Math.min(1, v / maxMse));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });
      ctx.font = "11.5px ui-monospace, monospace";
      let lx = pL + 6;
      cOrder.forEach(k => {
        ctx.fillStyle = cColors[k];
        const lbl = mNames[k] || k;
        ctx.fillText("— " + lbl, lx, 15);
        lx += lbl.length * 8 + 42;
      });
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("0.0", 12, pT + ph);
      ctx.fillText(maxMse.toFixed(1), 12, pT + 10);
      ctx.fillText("Regime 1", pL, H - 10);
      ctx.fillText("Regime " + (V5?.control_marathon?.n_regimes ?? 120), W - pR - 72, H - 10);
    }
    const ctWrap = document.getElementById("v05CtrlTableWrap");
    if (ctWrap) {
      ctWrap.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>早期 MSE</th><th>晚期 MSE (R101..120)</th><th>恢复步数</th><th>单步延迟</th><th>内存</th></tr></thead><tbody>` +
        cOrder.map(k => `<tr><td>${mNames[k] || k}</td><td>${(cm[k].early_mse ?? 0).toFixed(4)}</td><td>${(cm[k].late_mse ?? 0).toFixed(4)}</td><td>${(cm[k].recovery_steps ?? 0).toFixed(1)}</td><td>${(cm[k].step_ms ?? 0).toFixed(3)} ms</td><td>${(cm[k].footprint_kb ?? 0).toFixed(1)} KB</td></tr>`).join("") +
        `</tbody></table>`;
    }
  }

  function renderAllActive() {
    drawExpansionChart();
    drawV01();
    document.getElementById("v02JaccardBadge").textContent = `Pure-Exp Tract Jaccard = ${V2.twin_ctx_jaccard_divergence.toFixed(3)}`;
    drawTractHeatmap("tractInfantCanvas", V2.infant_tract);
    drawTractHeatmap("tractTwinACanvas", V2.twin_a_tract);
    drawTractHeatmap("tractTwinBCanvas", V2.twin_b_tract);
    updateStepperUI();
    drawLesionLab();
    drawV03();
    drawV04();
    drawV05();
    drawV06();
    drawV07();
    drawV08();
    drawV09();
  }

  function drawV09() {
    const kpi = document.getElementById("v09KpiCards");
    const box = document.getElementById("v09Content");
    if (!kpi || !box) return;
    if (!V9) {
      kpi.innerHTML = `<div class="card"><div class="kpi-label">v0.9 状态</div><div class="kpi-value">待运行</div></div>`;
      box.innerHTML = `<div class="card"><p style="color:var(--text-1);font-size:13.5px;">尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v9_metrics.json</code>。</p></div>`;
      return;
    }
    const ss = V9.search_summary ?? {};
    const fm = V9.final_test?.models ?? {};
    const ia = fm.island_a_evolved ?? {};
    const ib = fm.island_b_evolved ?? {};
    const rms = fm.tuned_fast_rmsprop ?? {};
    const cA = V9.champions?.backprop_free ?? {};
    const cB = V9.champions?.gradient_allowed ?? {};
    kpi.innerHTML = `
      <div class="card"><div class="kpi-label">符号演化程序库</div><div class="kpi-value" style="color:var(--teal);">${ss.valid_count ?? 0} / ${ss.total_evaluated ?? 0}</div><div class="kpi-sub">Gemini.app 产出 ${ss.gemini_count ?? 0} 个</div></div>
      <div class="card"><div class="kpi-label">Fashion-MNIST 晚期精度</div><div class="kpi-value" style="color:var(--teal);">${pct(ib.fmnist_test?.late_acc)}</div><div class="kpi-sub">岛A ${pct(ia.fmnist_test?.late_acc)} · FastRMS ${pct(rms.fmnist_test?.late_acc)}</div></div>
      <div class="card"><div class="kpi-label">ETTh1 未来 6h MSE ↓</div><div class="kpi-value" style="color:var(--teal);">${(ib.etth1_test?.mean_mse ?? 0).toFixed(4)}</div><div class="kpi-sub">岛A ${(ia.etth1_test?.mean_mse ?? 0).toFixed(4)} · FastRMS ${(rms.etth1_test?.mean_mse ?? 0).toFixed(4)}</div></div>
      <div class="card"><div class="kpi-label">OOD 机械臂晚期 MSE ↓</div><div class="kpi-value" style="color:var(--teal);">${(ib.arm_ood?.late_mse ?? 0).toFixed(4)}</div><div class="kpi-sub">岛A ${(ia.arm_ood?.late_mse ?? 0).toFixed(4)} · 零样本迁移</div></div>
    `;
    const elA = document.getElementById("v09ChampACode");
    if (elA) elA.textContent = `# ${cA.id ?? ""} (${cA.origin ?? ""}, nodes=${cA.ast_nodes ?? 0})\n${cA.source ?? ""}`;
    const elB = document.getElementById("v09ChampBCode");
    if (elB) elB.textContent = `# ${cB.id ?? ""} (${cB.origin ?? ""}, nodes=${cB.ast_nodes ?? 0})\n${cB.source ?? ""}`;
    const tw = document.getElementById("v09TableWrap");
    if (tw) {
      const ord = ["island_a_evolved", "island_b_evolved", "tuned_fast_rmsprop", "tuned_lion", "tuned_cbp", "tuned_adam", "frozen_rf_nlms"].filter(k => fm[k]);
      tw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>FMNIST 均值 / 晚期 ↑</th><th>保持率</th><th>ETTh1 MSE / MAE ↓</th><th>OOD 机械臂晚期 MSE ↓</th></tr></thead><tbody>` +
        ord.map(k => {
          const r = fm[k];
          return `<tr><td>${k}</td><td>${pct(r.fmnist_test?.mean_acc)} / ${pct(r.fmnist_test?.late_acc)}</td><td>${((r.fmnist_test?.retention ?? 0) * 100 >= 0 ? "+" : "")}${((r.fmnist_test?.retention ?? 0) * 100).toFixed(1)}%</td><td>${(r.etth1_test?.mean_mse ?? 0).toFixed(4)} / ${(r.etth1_test?.mean_mae ?? 0).toFixed(4)}</td><td>${(r.arm_ood?.late_mse ?? 0).toFixed(4)} ± ${(r.arm_ood?.late_mse_std ?? 0).toFixed(4)}</td></tr>`;
        }).join("") + `</tbody></table>`;
    }
  }

  function drawV08() {
    const kpi = document.getElementById("v08KpiCards");
    const box = document.getElementById("v08Content");
    if (!kpi || !box) return;
    if (!V8) {
      kpi.innerHTML = `<div class="card"><div class="kpi-label">v0.8 状态</div><div class="kpi-value">待运行</div></div>`;
      box.innerHTML = `<div class="card"><p style="color:var(--text-1);font-size:13.5px;">尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v8_metrics.json</code>。</p></div>`;
      return;
    }
    const am = V8?.eval_a_stream?.models ?? {};
    const bm = V8?.eval_b_induction?.models ?? {};
    const mm = V8?.eval_b_mutation?.models ?? {};
    const zv = am?.zygote_v8_seq ?? {};
    const v7 = am?.zygote_v7_short4b ?? {};
    const gru = am?.online_backprop_gru ?? {};
    const ppm = am?.adaptive_ppm5 ?? {};
    const zb = bm?.zygote_v8_seq?.all ?? {};
    kpi.innerHTML = `
      <div class="card"><div class="kpi-label">ZygoteSeq 总 BPB ↓</div><div class="kpi-value" style="color:var(--teal);">${(zv.overall_bpb ?? 0).toFixed(3)}</div><div class="kpi-sub">v0.7 ${(v7.overall_bpb ?? 0).toFixed(3)} · GRU ${(gru.overall_bpb ?? 0).toFixed(3)}</div></div>
      <div class="card"><div class="kpi-label">长程归纳 Top-1 (64..512B)</div><div class="kpi-value" style="color:var(--teal);">${pct(zb.top1_acc)}</div><div class="kpi-sub">条件 BPB ${(zb.cond_bpb ?? 0).toFixed(3)}</div></div>
      <div class="card"><div class="kpi-label">恒定状态内存 (${zv.mem_complexity ?? "O(1)"})</div><div class="kpi-value" style="color:var(--teal);">${((zv.mem_kb ?? 0) / 1024).toFixed(2)} MB</div><div class="kpi-sub">PPM-5 ${(ppm.mem_kb ?? 0).toFixed(1)} KB (${ppm.mem_complexity ?? "O(T)"})</div></div>
      <div class="card"><div class="kpi-label">单字节流式延迟</div><div class="kpi-value" style="color:var(--teal);">${(zv.step_ms ?? 0).toFixed(3)} ms</div><div class="kpi-sub">零反传 · 零权重传输</div></div>
    `;
    const eq = document.getElementById("v08DnaEq"); if (eq) eq.textContent = V8?.dna_equation ?? "";
    const aw = document.getElementById("v08EvalATableWrap");
    if (aw) {
      const ord = ["zygote_v8_seq", "zygote_v8_no_assoc", "adaptive_ppm5", "online_backprop_gru", "online_adam_mlp", "zygote_v7_short4b", "frozen_pretrained_gru"].filter(k => am[k]);
      aw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>总 BPB ± std ↓</th><th>Python</th><th>MD EN</th><th>JSON</th><th>中文</th><th>切域64B</th><th>延迟</th><th>内存</th></tr></thead><tbody>` +
        ord.map(k => {
          const r = am[k];
          return `<tr><td>${k}</td><td>${(r.overall_bpb ?? 0).toFixed(3)} ± ${(r.overall_bpb_std ?? 0).toFixed(3)}</td><td>${(r.by_domain_bpb?.Python ?? 0).toFixed(3)}</td><td>${(r.by_domain_bpb?.Markdown_EN ?? 0).toFixed(3)}</td><td>${(r.by_domain_bpb?.JSON ?? 0).toFixed(3)}</td><td>${(r.by_domain_bpb?.Chinese_Prose ?? 0).toFixed(3)}</td><td>${(r.post_switch_first64_bpb ?? 0).toFixed(3)}→${(r.post_switch_last64_bpb ?? 0).toFixed(3)}</td><td>${(r.step_ms ?? 0).toFixed(3)}ms</td><td>${(r.mem_kb ?? 0).toFixed(1)}KB (${r.mem_complexity})</td></tr>`;
        }).join("") + `</tbody></table>`;
    }
    const bw = document.getElementById("v08EvalBTableWrap");
    if (bw) {
      const ord = ["zygote_v8_seq", "zygote_v8_no_assoc", "adaptive_ppm5", "online_backprop_gru", "online_adam_mlp", "zygote_v7_short4b"].filter(k => bm[k]);
      bw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>L=64B</th><th>L=256B</th><th>L=512B</th><th>总 BPB (Hit%)</th></tr></thead><tbody>` +
        ord.map(k => {
          const r = bm[k];
          return `<tr><td>${k}</td><td>${(r["64"]?.cond_bpb ?? 0).toFixed(2)} (${pct(r["64"]?.top1_acc)})</td><td>${(r["256"]?.cond_bpb ?? 0).toFixed(2)} (${pct(r["256"]?.top1_acc)})</td><td>${(r["512"]?.cond_bpb ?? 0).toFixed(2)} (${pct(r["512"]?.top1_acc)})</td><td>${(r.all?.cond_bpb ?? 0).toFixed(2)} (${pct(r.all?.top1_acc)})</td></tr>`;
        }).join("") + `</tbody></table>`;
    }
    const mw = document.getElementById("v08MutTableWrap");
    if (mw) {
      const ord = ["zygote_v8_seq", "zygote_v8_no_assoc", "adaptive_ppm5", "online_backprop_gru", "online_adam_mlp"].filter(k => mm[k]);
      mw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>突变 BPB</th><th>重绑 BPB</th><th>旧 P(old) ↓</th><th>新 P(new) ↑</th><th>胜率</th></tr></thead><tbody>` +
        ord.map(k => `<tr><td>${k}</td><td>${(mm[k].mut_bpb ?? 0).toFixed(3)}</td><td>${(mm[k].rebind_bpb ?? 0).toFixed(3)}</td><td>${pct(mm[k].rebind_p_old)}</td><td>${pct(mm[k].rebind_p_new)}</td><td>${pct(mm[k].rebind_win_rate)}</td></tr>`).join("") +
        `</tbody></table>`;
    }
  }

  function drawV07() {
    const kpi = document.getElementById("v07KpiCards");
    const box = document.getElementById("v07Content");
    if (!kpi || !box) return;
    if (!V7) {
      kpi.innerHTML = `<div class="card"><div class="kpi-label">v0.7 状态</div><div class="kpi-value">待运行</div></div>`;
      box.innerHTML = `<div class="card"><p style="color:var(--text-1);font-size:13.5px;">尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v7_metrics.json</code>。</p></div>`;
      return;
    }
    const ge = V7?.graph_study?.eval ?? {};
    const am = V7?.robot_arm_study?.models ?? {};
    const sm = V7?.real_stream_study?.models ?? {};
    const g2k = ge?.["10dom_2048"]?.zygote_v7 ?? {};
    const g4k = ge?.["10dom_4096"]?.zygote_v7 ?? {};
    const za = am?.zygote_v7 ?? {};
    const zs = sm?.zygote_v7_byte ?? {};
    const ads = sm?.online_adam_byte_mlp ?? {};
    kpi.innerHTML = `
      <div class="card"><div class="kpi-label">OOD 10D N=2048 保持/突变</div><div class="kpi-value" style="color:var(--teal);">${pct(g2k.mean_retained_2hop)} / ${pct(g2k.mutated_2hop_acc)}</div><div class="kpi-sub">v0.6 突变 25.0% → 88.9%</div></div>
      <div class="card"><div class="kpi-label">N=4096 块稀疏提速</div><div class="kpi-value" style="color:var(--teal);">${(g4k.speedup_vs_masked ?? 0).toFixed(2)}×</div><div class="kpi-sub">16.78M 候选 · 保持 ${pct(g4k.mean_retained_2hop)}</div></div>
      <div class="card"><div class="kpi-label">二连杆机械臂晚期 MSE</div><div class="kpi-value" style="color:var(--teal);">${(za.late_mse ?? 0).toFixed(4)}</div><div class="kpi-sub">${fmtInt(za.control_hz ?? 0)} Hz · 恢复 ${(za.recovery_steps ?? 0).toFixed(1)} 步</div></div>
      <div class="card"><div class="kpi-label">真实多域字节流 BPB</div><div class="kpi-value" style="color:var(--teal);">${(zs.overall_bpb ?? 0).toFixed(3)}</div><div class="kpi-sub">vs Online Adam ${(ads.overall_bpb ?? 0).toFixed(3)}</div></div>
    `;
    const eq = document.getElementById("v07GraphEq"); if (eq) eq.textContent = V7?.graph_study?.equation ?? "";
    const gw = document.getElementById("v07GraphTableWrap");
    if (gw) {
      const tags = ["6dom_1024", "10dom_1024", "10dom_2048", "10dom_4096"];
      gw.innerHTML = `<table class="data-table"><thead><tr><th>尺度</th><th>v0.7 保持/突变</th><th>Ghost</th><th>origin 保持/突变</th><th>提速</th></tr></thead><tbody>` +
        tags.map(t => {
          const z = ge[t]?.zygote_v7 ?? {}; const p = ge[t]?.plain_sparse_delta ?? {};
          return `<tr><td>${t}</td><td>${pct(z.mean_retained_2hop)} / ${pct(z.mutated_2hop_acc)}</td><td>${pct(z.ghost_rate)}</td><td>${pct(p.mean_retained_2hop)} / ${pct(p.mutated_2hop_acc)}</td><td>${z.speedup_vs_masked ? z.speedup_vs_masked.toFixed(2) + "×" : "—"}</td></tr>`;
        }).join("") + `</tbody></table>`;
    }
    const aw = document.getElementById("v07ArmTableWrap");
    if (aw) {
      const ord = ["zygote_v7", "online_rls", "tuned_continual_backprop", "tuned_adam_mlp", "frozen_pretrained_mlp"].filter(k => am[k]);
      aw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>晚期 MSE ± std</th><th>RMSE</th><th>恢复步</th><th>频率</th><th>内存</th></tr></thead><tbody>` +
        ord.map(k => `<tr><td>${k}</td><td>${(am[k].late_mse ?? 0).toFixed(4)} ± ${(am[k].late_mse_std ?? 0).toFixed(4)}</td><td>${(am[k].torque_rmse_nm ?? 0).toFixed(2)} N·m</td><td>${(am[k].recovery_steps ?? 0).toFixed(1)}</td><td>${fmtInt(am[k].control_hz ?? 0)} Hz</td><td>${(am[k].footprint_kb ?? 0).toFixed(1)} KB</td></tr>`).join("") +
        `</tbody></table>`;
    }
    const sw = document.getElementById("v07StreamTableWrap");
    if (sw) {
      const ord = ["zygote_v7_byte", "online_linear_delta", "online_adam_byte_mlp", "frozen_pretrained_byte_mlp"].filter(k => sm[k]);
      sw.innerHTML = `<table class="data-table"><thead><tr><th>模型</th><th>总 BPB ↓</th><th>Python</th><th>Markdown EN</th><th>JSON</th><th>中文散文</th><th>延迟</th></tr></thead><tbody>` +
        ord.map(k => `<tr><td>${k}</td><td>${(sm[k].overall_bpb ?? 0).toFixed(3)}</td><td>${(sm[k].by_domain_bpb?.Python ?? 0).toFixed(3)}</td><td>${(sm[k].by_domain_bpb?.Markdown_EN ?? 0).toFixed(3)}</td><td>${(sm[k].by_domain_bpb?.JSON ?? 0).toFixed(3)}</td><td>${(sm[k].by_domain_bpb?.Chinese_Prose ?? 0).toFixed(3)}</td><td>${(sm[k].step_ms ?? 0).toFixed(3)} ms/B</td></tr>`).join("") +
        `</tbody></table>`;
    }
  }

  function drawV06() {
    const kpi = document.getElementById("v06KpiCards");
    const box = document.getElementById("v06Content");
    if (!kpi || !box) return;
    if (!V6) {
      kpi.innerHTML = `<div class="card"><div class="kpi-label">v0.6 状态</div><div class="kpi-value">待运行</div></div>`;
      box.innerHTML = `<div class="card"><p style="color:var(--text-1);font-size:13.5px;">尚未检测到 <code style="font-family:var(--mono);color:var(--teal);">results/v6_metrics.json</code>。</p></div>`;
      return;
    }
    const gt = V6?.eval?.graph_test ?? {};
    const ct = V6?.eval?.ctrl_test ?? {};
    const ood = V6?.eval?.graph_ood ?? {};
    const zg = gt?.zygote_v6_evolved ?? {};
    const pg = gt?.plain_sparse_delta ?? {};
    const zc = ct?.zygote_v6_evolved_ctrl ?? {};
    const ac = ct?.standard_adam_mlp ?? {};
    const cc = ct?.tuned_continual_backprop ?? {};
    kpi.innerHTML = `
      <div class="card"><div class="kpi-label">图定律 Mean6 (5 未见种子)</div><div class="kpi-value" style="color:var(--teal);">${pct(zg.mean6_retained_2hop)}</div><div class="kpi-sub">vs plain ${pct(pg.mean6_retained_2hop)} (+${((zg.mean6_retained_2hop - pg.mean6_retained_2hop)*100).toFixed(1)} pp)</div></div>
      <div class="card"><div class="kpi-label">图定律 D1 保留</div><div class="kpi-value" style="color:var(--teal);">${pct(zg.d1_retained_2hop)}</div><div class="kpi-sub">vs plain ${pct(pg.d1_retained_2hop)} · 72 B DNA</div></div>
      <div class="card"><div class="kpi-label">控制晚期 MSE (5 未见种子)</div><div class="kpi-value" style="color:var(--teal);">${(zc.late_mse ?? 0).toFixed(4)}</div><div class="kpi-sub">CBP ${(cc.late_mse ?? 0).toFixed(4)} · Adam ${(ac.late_mse ?? 0).toFixed(4)}</div></div>
      <div class="card"><div class="kpi-label">控制单步延迟</div><div class="kpi-value">${(zc.step_ms ?? 0).toFixed(3)} ms</div><div class="kpi-sub">CBP ${(cc.step_ms ?? 0).toFixed(3)} ms · 60 B DNA</div></div>
    `;
    const gEq = document.getElementById("v06GraphEq"); if (gEq) gEq.textContent = V6.graph_equation ?? "";
    const cEq = document.getElementById("v06CtrlEq"); if (cEq) cEq.textContent = V6.ctrl_equation ?? "";
    const gw = document.getElementById("v06GraphTableWrap");
    if (gw) {
      const o1 = ood?.ood_10dom_1024 ?? {};
      const o2 = ood?.ood_10dom_2048 ?? {};
      gw.innerHTML = `<table class="data-table"><thead><tr><th>评测集</th><th>模型</th><th>均值 2-Hop</th><th>D1 保留</th><th>突变</th><th>Ghost</th></tr></thead><tbody>` +
        `<tr><td>6-Dom Test (5s)</td><td>Zygote v0.6</td><td>${pct(zg.mean6_retained_2hop)}</td><td>${pct(zg.d1_retained_2hop)}</td><td>${pct(zg.mutated_2hop_acc)}</td><td>${pct(zg.ghost_rate)}</td></tr>` +
        `<tr><td>6-Dom Test (5s)</td><td>plain_sparse_delta</td><td>${pct(pg.mean6_retained_2hop)}</td><td>${pct(pg.d1_retained_2hop)}</td><td>${pct(pg.mutated_2hop_acc)}</td><td>${pct(pg.ghost_rate)}</td></tr>` +
        `<tr><td>OOD 10D N=1024</td><td>Zygote v0.6</td><td>${pct(o1.zygote_v6_evolved?.mean6_retained_2hop)}</td><td>${pct(o1.zygote_v6_evolved?.d1_retained_2hop)}</td><td>${pct(o1.zygote_v6_evolved?.mutated_2hop_acc)}</td><td>${pct(o1.zygote_v6_evolved?.ghost_rate)}</td></tr>` +
        `<tr><td>OOD 10D N=1024</td><td>plain_sparse_delta</td><td>${pct(o1.plain_sparse_delta?.mean6_retained_2hop)}</td><td>${pct(o1.plain_sparse_delta?.d1_retained_2hop)}</td><td>${pct(o1.plain_sparse_delta?.mutated_2hop_acc)}</td><td>${pct(o1.plain_sparse_delta?.ghost_rate)}</td></tr>` +
        `<tr><td>OOD 10D N=2048</td><td>Zygote v0.6</td><td>${pct(o2.zygote_v6_evolved?.mean6_retained_2hop)}</td><td>${pct(o2.zygote_v6_evolved?.d1_retained_2hop)}</td><td>${pct(o2.zygote_v6_evolved?.mutated_2hop_acc)}</td><td>${pct(o2.zygote_v6_evolved?.ghost_rate)}</td></tr>` +
        `<tr><td>OOD 10D N=2048</td><td>plain_sparse_delta</td><td>${pct(o2.plain_sparse_delta?.mean6_retained_2hop)}</td><td>${pct(o2.plain_sparse_delta?.d1_retained_2hop)}</td><td>${pct(o2.plain_sparse_delta?.mutated_2hop_acc)}</td><td>${pct(o2.plain_sparse_delta?.ghost_rate)}</td></tr>` +
        `</tbody></table>`;
    }
    const cw = document.getElementById("v06CtrlTableWrap");
    if (cw) {
      const ord = ["zygote_v6_evolved_ctrl", "tuned_continual_backprop", "standard_adam_mlp", "frozen_rf_nlms", "online_rls"].filter(k => ct[k]);
      cw.innerHTML = `<table class="data-table"><thead><tr><th>模型 (锁定 4→128 ReLU→2)</th><th>早期 MSE</th><th>晚期 MSE ± std</th><th>单步延迟</th><th>替换次数</th></tr></thead><tbody>` +
        ord.map(k => `<tr><td>${k}</td><td>${(ct[k].early_mse ?? 0).toFixed(4)}</td><td>${(ct[k].late_mse ?? 0).toFixed(4)} ± ${(ct[k].late_mse_std ?? 0).toFixed(4)}</td><td>${(ct[k].step_ms ?? 0).toFixed(3)} ms</td><td>${ct[k].total_replacements ?? 0}</td></tr>`).join("") +
        `</tbody></table>`;
    }
  }

  initOverview();
  buildTape();
  renderAllActive();
})();
</script>
</body>
</html>
"""


def render_studio_html(studio_data: dict[str, Any]) -> str:
    """Embed serialized `studio_data` inline into self-contained offline HTML5 file."""
    safe_json = _safe_inline_json(studio_data)
    return _HTML_TEMPLATE.replace("__ZYGOTE_JSON_PAYLOAD__", safe_json)


def export_studio(
    results_dir: str | Path = "results",
    out_html: str | Path = "studio/zygote_studio.html",
) -> tuple[Path, Path]:
    """Generate `<results_dir>/studio_data.json` and `<out_html>` standalone studio HTML."""
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    html_path = Path(out_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    studio_data = build_studio_data(res_dir)

    json_path = res_dir / "studio_data.json"
    json_path.write_text(json.dumps(studio_data, indent=2, ensure_ascii=False), encoding="utf-8")

    html_content = render_studio_html(studio_data)
    html_path.write_text(html_content, encoding="utf-8")
    return json_path, html_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Zygote v0.1 & v0.2 snapshots and standalone interactive HTML5 studio."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing genome/metrics artifacts and target for studio_data.json",
    )
    parser.add_argument(
        "--out-html",
        type=Path,
        default=Path("studio/zygote_studio.html"),
        help="Output path for standalone offline HTML5 laboratory",
    )
    args = parser.parse_args(argv)
    json_path, html_path = export_studio(results_dir=args.results_dir, out_html=args.out_html)
    print(f"[studio_export] JSON snapshot written to: {json_path}")
    print(f"[studio_export] Standalone HTML5 studio written to: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
