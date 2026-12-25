"""Unit tests for `zygote.studio_export` (fallback genomes, JSON schema, offline HTML)."""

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

    # Validate standalone offline HTML constraints
    html = html_path.read_text(encoding="utf-8")
    assert "window.ZYGOTE_DATA" in html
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
