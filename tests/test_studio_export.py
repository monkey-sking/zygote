"""Unit tests for `zygote.studio_export` (fallback genomes, JSON schema, offline HTML, Tab 5 v0.3 & Tab 6 v0.4)."""

from __future__ import annotations

import json
from pathlib import Path

from zygote.studio_export import export_studio, main


def test_studio_export_fallback_on_empty_dir(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty_results"
    out_html = tmp_path / "studio_out" / "zygote_studio.html"

    json_path, html_path = export_studio(results_dir=results_dir, out_html=out_html)

    assert json_path == results_dir / "studio_data.json"
    assert html_path == out_html
    assert json_path.exists() and json_path.stat().st_size > 0
    assert html_path.exists() and html_path.stat().st_size > 0

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["used_default_genome"] is True
    assert data["used_default_genome_v01"] is True
    assert data["used_default_genome_v02"] is True
    assert data["metrics_v01"] is None
    assert data["metrics_v02"] is None
    assert data["v3_metrics"] is None
    assert data["sidecar_metrics"] is None
    assert data["v4_sparse_bench"] is None
    assert data["v4_showdown_metrics"] is None

    # Validate v0.1 section
    v01 = data["v01"]
    assert v01["used_default_genome"] is True
    for key in ("infant_mask", "twin_a_mask", "twin_b_mask"):
        mask = v01[key]
        assert len(mask) == 48
        assert all(len(row) == 48 for row in mask)
        assert all(cell in (0, 1) for row in mask for cell in row)
    assert len(v01["dale_sign"]) == 48
    assert all(s in (-1, 1) for s in v01["dale_sign"])
    assert len(v01["dev_snapshots"]) >= 4
    traj = v01["habitat_a_trajectory"]
    assert len(traj) > 30
    for field in ("t", "acc_rolling", "reset_transient", "is_reversal", "active_edges"):
        assert field in traj[0]

    # Validate v0.2 section
    v02 = data["v02"]
    assert v02["used_default_genome"] is True
    for tract_key in ("infant_tract", "twin_a_tract", "twin_b_tract"):
        tract = v02[tract_key]
        assert len(tract) == 24
        assert all(len(row) == 16 for row in tract)
        assert all(0.0 <= float(val) <= 1.0 for row in tract for val in row)

    required_step_fields = {
        "t",
        "byte_id",
        "char",
        "next_byte_id",
        "target_byte_id",
        "pred_byte_id",
        "scored",
        "post_wipe",
        "reset_transient",
        "g_ach",
        "g_wm",
        "h_hf_norm",
        "h_hm_norm",
        "correct",
    }
    for s_name in ("stream_a", "stream_b"):
        stream = v02[s_name]
        assert len(stream) > 20
        assert required_step_fields.issubset(stream[0].keys())
        assert any(step["scored"] for step in stream)
        assert any(step["reset_transient"] for step in stream)

    # Validate lesion ablation modes
    lesion = v02["lesion_ablation"]
    for mode in ("intact", "lesion_hmem", "lesion_hfast"):
        assert mode in lesion
        entry = lesion[mode]
        assert 0.0 <= entry["habitat_a_post_wipe_acc"] <= 1.0
        assert 0.0 <= entry["habitat_b_delayed_acc"] <= 1.0
        assert entry["habitat_a_active_synapses"] >= 0
        assert entry["habitat_b_active_synapses"] >= 0

    assert (
        lesion["lesion_hmem"]["habitat_b_active_synapses"]
        < lesion["intact"]["habitat_b_active_synapses"]
    )
    assert (
        lesion["lesion_hfast"]["habitat_a_active_synapses"]
        < lesion["intact"]["habitat_a_active_synapses"]
    )

    # Validate standalone offline HTML constraints & Tab 5 + Tab 6 presence
    html = html_path.read_text(encoding="utf-8")
    assert "window.ZYGOTE_DATA" in html
    assert "tab-v03" in html
    assert "5. v0.3 Wake-Sleep · 抗遗忘马拉松 · Sidecar" in html
    assert "tab-v04" in html
    assert "6. v0.4 硬件真稀疏 · LLM 活体外挂 · RAG 对决" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "fetch(" not in html


def test_studio_export_embeds_v3_and_sidecar_metrics(tmp_path: Path) -> None:
    results_dir = tmp_path / "mock_v3_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_html = tmp_path / "studio_v3" / "zygote_studio.html"

    mock_v3 = {
        "genome_bytes": 920,
        "d_genome": 230,
        "continual_benchmark": {
            "task_labels": ["D1", "D2", "D3", "D4", "D5", "D6"],
            "models": {
                "zygote_v3": {
                    "task_retained_acc": [0.94, 0.91, 0.90, 0.89, 0.92, 0.95],
                    "mean_retained_acc": 0.9183,
                    "task1_forgetting": 0.03,
                    "phase7_t1_reversal_acc": 0.96,
                },
                "no_sleep": {
                    "task_retained_acc": [0.58, 0.62, 0.65, 0.70, 0.78, 0.90],
                    "mean_retained_acc": 0.705,
                    "task1_forgetting": 0.36,
                    "phase7_t1_reversal_acc": 0.68,
                },
                "online_adam_mlp": {
                    "task_retained_acc": [0.22, 0.25, 0.30, 0.35, 0.48, 0.84],
                    "mean_retained_acc": 0.4067,
                    "task1_forgetting": 0.71,
                    "phase7_t1_reversal_acc": 0.32,
                },
            },
        },
        "sutton_marathon": {
            "n_regimes": 150,
            "models": {
                "zygote_v3": {
                    "acc_curve": [0.88 + 0.02 * (i % 3) for i in range(150)],
                    "early_mean": 0.89,
                    "mid_mean": 0.90,
                    "late_mean": 0.90,
                },
                "online_adam_mlp": {
                    "acc_curve": [max(0.18, 0.85 - 0.0045 * i) for i in range(150)],
                    "dead_relu_curve": [min(0.92, 0.05 + 0.006 * i) for i in range(150)],
                    "early_mean": 0.78,
                    "mid_mean": 0.50,
                    "late_mean": 0.22,
                },
            },
        },
    }

    mock_sidecar = {
        "schema_version": "sidecar_v03",
        "n_seeds": 5,
        "n_facts": 30,
        "n_updates": 10,
        "models": {
            "zygote_sidecar": {
                "exact_retained_acc": 1.0,
                "update_override_acc": 1.0,
                "typo_1char_acc": 0.98,
                "typo_2char_acc": 0.91,
                "post_sleep_exact_acc": 1.0,
                "post_sleep_typo_acc": 0.97,
                "avg_query_ms": 0.12,
                "memory_bytes": 567800,
            },
            "exact_dict": {
                "exact_retained_acc": 1.0,
                "update_override_acc": 1.0,
                "typo_1char_acc": 0.0,
                "typo_2char_acc": 0.0,
                "post_sleep_exact_acc": 1.0,
                "post_sleep_typo_acc": 0.0,
                "avg_query_ms": 0.002,
                "memory_bytes": 3200,
            },
            "frozen_window": {
                "exact_retained_acc": 0.25,
                "update_override_acc": 0.50,
                "typo_1char_acc": 0.0,
                "typo_2char_acc": 0.0,
                "post_sleep_exact_acc": 0.0,
                "post_sleep_typo_acc": 0.0,
                "avg_query_ms": 0.003,
                "memory_bytes": 960,
            },
        },
    }

    (results_dir / "v3_metrics.json").write_text(
        json.dumps(mock_v3, indent=2), encoding="utf-8"
    )
    (results_dir / "sidecar_metrics.json").write_text(
        json.dumps(mock_sidecar, indent=2), encoding="utf-8"
    )

    json_path, html_path = export_studio(results_dir=results_dir, out_html=out_html)
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["v3_metrics"] is not None
    assert data["v3_metrics"]["genome_bytes"] == 920
    assert (
        data["v3_metrics"]["continual_benchmark"]["models"]["zygote_v3"][
            "phase7_t1_reversal_acc"
        ]
        == 0.96
    )
    assert data["sidecar_metrics"] is not None
    assert data["sidecar_metrics"]["schema_version"] == "sidecar_v03"
    assert (
        data["sidecar_metrics"]["models"]["zygote_sidecar"]["typo_1char_acc"] == 0.98
    )

    html = html_path.read_text(encoding="utf-8")
    assert "tab-v03" in html
    assert '"schema_version":"sidecar_v03"' in html
    assert '"phase7_t1_reversal_acc":0.96' in html
    assert "http://" not in html
    assert "https://" not in html
    assert "fetch(" not in html


def test_studio_export_embeds_v4_sparse_and_showdown_metrics(tmp_path: Path) -> None:
    results_dir = tmp_path / "mock_v4_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_html = tmp_path / "studio_v4" / "zygote_studio.html"

    mock_v4_sparse = {
        "schema_version": "v4_sparse_bench",
        "device": "Device(gpu, 0)",
        "mlx_version": "0.33.0",
        "block_size": 32,
        "batch_size": 64,
        "results": [
            {
                "n": 512,
                "sparsity": 0.75,
                "active_synapses": 65536,
                "sparse_ms": 0.042,
                "masked_dense_ms": 0.089,
                "dense_ms": 0.068,
                "speedup_vs_masked": 2.119,
                "speedup_vs_dense": 1.619,
                "max_abs_diff": 0.0,
            },
            {
                "n": 4096,
                "sparsity": 0.75,
                "active_synapses": 4194304,
                "sparse_ms": 0.612,
                "masked_dense_ms": 2.310,
                "dense_ms": 1.840,
                "speedup_vs_masked": 3.775,
                "speedup_vs_dense": 3.007,
                "max_abs_diff": 0.000002,
            },
        ],
    }

    mock_v4_showdown = {
        "schema_version": "v4_showdown_metrics",
        "llm_model": "mlx-community/Qwen3-4B-4bit",
        "sparse_block_size": 32,
        "capacity_probe": [
            {
                "m": 30,
                "v3_exact_acc": 0.9667,
                "v4_exact_acc": 1.0,
                "v4_update_acc": 1.0,
                "v4_post_sleep_acc": 1.0,
                "v4_mem_kb": 420.5,
            },
            {
                "m": 500,
                "v3_exact_acc": 0.284,
                "v4_exact_acc": 0.996,
                "v4_update_acc": 0.994,
                "v4_post_sleep_acc": 0.996,
                "v4_mem_kb": 8112.0,
            },
        ],
        "bilingual_suite": {
            "models": {
                "zygote_v4": {
                    "overall_acc": 0.95,
                    "paraphrase_acc": 0.9333,
                    "update_override_acc": 0.9667,
                    "stale_rate": 0.0167,
                    "retained_acc": 0.95,
                    "avg_write_ms": 0.35,
                    "avg_query_ms": 0.19,
                    "memory_kb": 3420.0,
                },
                "rag_recency_hybrid": {
                    "overall_acc": 0.85,
                    "paraphrase_acc": 0.90,
                    "update_override_acc": 0.78,
                    "stale_rate": 0.18,
                    "retained_acc": 0.88,
                    "avg_write_ms": 0.04,
                    "avg_query_ms": 0.08,
                    "memory_kb": 1820.0,
                },
                "rag_cosine": {
                    "overall_acc": 0.7333,
                    "paraphrase_acc": 0.88,
                    "update_override_acc": 0.52,
                    "stale_rate": 0.42,
                    "retained_acc": 0.90,
                    "avg_write_ms": 0.03,
                    "avg_query_ms": 0.05,
                    "memory_kb": 1820.0,
                },
                "rolling_summary": {
                    "overall_acc": 0.3167,
                    "paraphrase_acc": 0.25,
                    "update_override_acc": 0.55,
                    "stale_rate": 0.05,
                    "retained_acc": 0.05,
                    "avg_write_ms": 0.01,
                    "avg_query_ms": 0.02,
                    "memory_kb": 165.0,
                },
                "frozen_context": {
                    "overall_acc": 0.0,
                    "paraphrase_acc": 0.0,
                    "update_override_acc": 0.0,
                    "stale_rate": 0.0,
                    "retained_acc": 0.0,
                    "avg_write_ms": 0.0,
                    "avg_query_ms": 0.0,
                    "memory_kb": 0.0,
                },
            }
        },
        "longmemeval_ku": {
            "n_items": 12,
            "models": {
                "zygote_v4": {"acc": 0.8333, "stale_rate": 0.0, "avg_latency_ms": 142.5},
                "rag_recency_hybrid": {"acc": 0.75, "stale_rate": 0.0833, "avg_latency_ms": 139.2},
                "rag_cosine": {"acc": 0.5833, "stale_rate": 0.25, "avg_latency_ms": 138.0},
            },
        },
    }

    (results_dir / "v4_sparse_bench.json").write_text(
        json.dumps(mock_v4_sparse, indent=2), encoding="utf-8"
    )
    (results_dir / "v4_showdown_metrics.json").write_text(
        json.dumps(mock_v4_showdown, indent=2), encoding="utf-8"
    )

    json_path, html_path = export_studio(results_dir=results_dir, out_html=out_html)
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["v4_sparse_bench"] is not None
    assert data["v4_sparse_bench"]["block_size"] == 32
    assert data["v4_sparse_bench"]["results"][1]["speedup_vs_masked"] == 3.775

    assert data["v4_showdown_metrics"] is not None
    assert data["v4_showdown_metrics"]["llm_model"] == "mlx-community/Qwen3-4B-4bit"
    assert (
        data["v4_showdown_metrics"]["bilingual_suite"]["models"]["zygote_v4"][
            "update_override_acc"
        ]
        == 0.9667
    )
    assert data["v4_showdown_metrics"]["longmemeval_ku"]["n_items"] == 12

    html = html_path.read_text(encoding="utf-8")
    assert "tab-v04" in html
    assert "6. v0.4 硬件真稀疏 · LLM 活体外挂 · RAG 对决" in html
    assert '"schema_version":"v4_sparse_bench"' in html
    assert '"schema_version":"v4_showdown_metrics"' in html
    assert '"speedup_vs_masked":3.775' in html
    assert '"mlx-community/Qwen3-4B-4bit"' in html
    assert "http://" not in html
    assert "https://" not in html
    assert "fetch(" not in html


def test_studio_export_cli_entrypoint(tmp_path: Path) -> None:
    res_dir = tmp_path / "cli_res"
    html_file = tmp_path / "cli_html" / "lab.html"
    rc = main(["--results-dir", str(res_dir), "--out-html", str(html_file)])
    assert rc == 0
    assert (res_dir / "studio_data.json").exists()
    assert html_file.exists()
