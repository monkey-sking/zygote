"""Unit tests for `zygote.sidecar` (Gate 1 Living Hippocampus Sidecar & baselines)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from zygote.sidecar import (
    ExactDictStore,
    FrozenWindowStore,
    ZygoteSidecar,
    main,
    perturb_key_1char,
    run_sidecar_benchmark,
)


def test_exact_teach_query_and_wipe_persistence() -> None:
    sidecar = ZygoteSidecar(d_cortex=256, k_active=24)
    frozen = FrozenWindowStore(max_entries=8)

    pairs = [
        ("project_http_port", "port_8080"),
        ("staging_api_host", "stg-west-01.internal"),
        ("service_owner_email", "alice.chen@acme.dev"),
        ("release_deploy_branch", "release/v2.4"),
        ("primary_cloud_region", "us-west-2"),
    ]
    for k, v in pairs:
        sidecar.teach(k, v)
        frozen.teach(k, v)

    assert len(sidecar.session_history) == len(pairs)

    # Wipe transient session context
    sidecar.wipe_session()
    frozen.wipe_session()
    assert len(sidecar.session_history) == 0

    for k, expected in pairs:
        res_sc = sidecar.query(k, top_k=2)
        assert res_sc["source"] == "sidecar"
        assert res_sc["answer"] == expected
        assert 0.5 <= res_sc["confidence"] <= 1.0
        assert len(res_sc["top_k"]) >= 1
        assert res_sc["top_k"][0][0] == expected

        # Frozen context window loses facts once transient window is wiped
        res_fw = frozen.query(k)
        assert res_fw["answer"] == ""
        assert res_fw["confidence"] == 0.0


def test_contradiction_overwrite_unlocks_stiffness_and_returns_latest() -> None:
    sidecar = ZygoteSidecar(d_cortex=256, k_active=24)

    sidecar.teach("deploy_target_branch", "release/v1.0")
    sidecar.teach("redis_cache_ttl_sec", "ttl_300s")

    # Consolidate into slow high-stiffness synapses first
    sleep_info = sidecar.sleep_consolidate(n_ripples=48, seed=11)
    assert sleep_info["slow_norm_after"] > 0.0

    # Contradict the consolidated key twice sequentially
    t1 = sidecar.teach("deploy_target_branch", "release/v2.0")
    assert t1["contradiction"] is True
    q_mid = sidecar.query("deploy_target_branch")
    assert q_mid["answer"] == "release/v2.0"
    assert q_mid["confidence"] >= 0.70

    t2 = sidecar.teach("deploy_target_branch", "release/v3.5-hotfix")
    assert t2["contradiction"] is True
    q_final = sidecar.query("deploy_target_branch", top_k=3)
    assert q_final["answer"] == "release/v3.5-hotfix"
    assert q_final["confidence"] >= 0.70

    # Unrelated consolidated memory remains intact
    assert sidecar.query("redis_cache_ttl_sec")["answer"] == "ttl_300s"


def test_query_immutability_under_noisy_probes() -> None:
    sidecar = ZygoteSidecar(d_cortex=256, k_active=24)
    facts = {
        "postgres_pool_limit": "pool_64_conns",
        "oncall_slack_channel": "#sre-incident-warroom",
        "artifact_s3_bucket": "s3://zygote-prod-artifacts",
        "ssh_bastion_jumpbox": "zero-trust.corp.net",
    }
    for k, v in facts.items():
        sidecar.teach(k, v)

    w_fast_before = sidecar.w_fast.copy()
    w_slow_before = sidecar.w_slow.copy()
    stiff_before = sidecar.stiffness.copy()

    rng = np.random.default_rng(123)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_-:/#"
    for i in range(100):
        noise_key = "".join(
            alphabet[int(rng.integers(0, len(alphabet)))] for _ in range(14)
        )
        _ = sidecar.query(noise_key, top_k=2)
        if i % 10 == 0:
            _ = sidecar.query("postgres_pool_limit")

    assert np.array_equal(sidecar.w_fast, w_fast_before)
    assert np.array_equal(sidecar.w_slow, w_slow_before)
    assert np.array_equal(sidecar.stiffness, stiff_before)

    for k, v in facts.items():
        assert sidecar.query(k)["answer"] == v


def test_typo_resilience_beats_exact_dict() -> None:
    sidecar = ZygoteSidecar(d_cortex=256, k_active=24)
    exact = ExactDictStore()

    facts = [
        ("project_http_port", "port_8080"),
        ("staging_api_host", "stg-west-01.internal"),
        ("service_owner_email", "alice.chen@acme.dev"),
        ("release_deploy_branch", "release/v2.4"),
        ("redis_cache_ttl_sec", "ttl_300s"),
        ("postgres_pool_limit", "pool_32_conns"),
        ("primary_cloud_region", "us-west-2"),
        ("oncall_slack_channel", "#ops-platform-triage"),
        ("metrics_scrape_interval", "scrape_15s"),
        ("kafka_consumer_group", "cg_telemetry_v1"),
    ]
    for k, v in facts:
        sidecar.teach(k, v)
        exact.teach(k, v)

    # Explicit deterministic 1-char substitution, deletion, and transposition queries
    explicit_typos = [
        ("project_htxp_port", "port_8080"),         # substitution
        ("staging_ai_host", "stg-west-01.internal"), # deletion
        ("service_owenr_email", "alice.chen@acme.dev"),  # adjacent transposition
        ("release_deplyo_branch", "release/v2.4"),   # adjacent transposition
        ("redis_cahce_ttl_sec", "ttl_300s"),         # adjacent transposition
    ]
    sc_explicit_hits = sum(
        1 for qk, exp in explicit_typos if sidecar.query(qk)["answer"] == exp
    )
    ex_explicit_hits = sum(
        1 for qk, exp in explicit_typos if exact.query(qk)["answer"] == exp
    )
    assert ex_explicit_hits == 0
    assert sc_explicit_hits >= 4

    rng = np.random.default_rng(77)
    sc_hits = 0
    ex_hits = 0
    for k, v in facts:
        tk = perturb_key_1char(k, rng)
        if sidecar.query(tk)["answer"] == v:
            sc_hits += 1
        if exact.query(tk)["answer"] == v:
            ex_hits += 1

    assert ex_hits == 0
    assert sc_hits >= 8


def test_sleep_consolidate_shrinks_fast_norm_and_preserves_recall() -> None:
    sidecar = ZygoteSidecar(d_cortex=256, k_active=24)
    facts = [
        ("project_http_port", "port_8080"),
        ("staging_api_host", "stg-west-01.internal"),
        ("service_owner_email", "alice.chen@acme.dev"),
        ("release_deploy_branch", "release/v2.4"),
        ("primary_cloud_region", "us-west-2"),
        ("vector_index_metric", "cosine_l2"),
        ("docker_base_image_tag", "python:3.12-slim"),
        ("weekly_sync_timeslot", "tue_10am_pst"),
    ]
    for k, v in facts:
        sidecar.teach(k, v)

    summary = sidecar.sleep_consolidate(n_ripples=64, seed=99)
    assert summary["n_ripples"] == 64
    assert summary["fast_norm_before"] > 0.0
    assert summary["fast_norm_after"] < summary["fast_norm_before"] * 0.5
    assert summary["slow_norm_after"] > 0.0
    assert sidecar.memory_footprint_bytes() > 0

    rng = np.random.default_rng(55)
    typo_hits = 0
    for k, v in facts:
        assert sidecar.query(k)["answer"] == v
        if sidecar.query(perturb_key_1char(k, rng))["answer"] == v:
            typo_hits += 1

    assert typo_hits >= 7


def test_run_sidecar_benchmark_schema_and_rankings(tmp_path: Path) -> None:
    report = run_sidecar_benchmark(seed=42, n_seeds=2)

    assert report["schema_version"] == "sidecar_v03"
    assert report["n_seeds"] == 2
    assert report["n_facts"] == 30
    assert report["n_updates"] == 10

    models = report["models"]
    for m_key in ("zygote_sidecar", "exact_dict", "frozen_window"):
        assert m_key in models
        m = models[m_key]
        for field in (
            "exact_retained_acc",
            "update_override_acc",
            "typo_1char_acc",
            "typo_2char_acc",
            "post_sleep_exact_acc",
            "post_sleep_typo_acc",
            "avg_query_ms",
            "memory_bytes",
        ):
            assert field in m

    sc = models["zygote_sidecar"]
    ed = models["exact_dict"]
    fw = models["frozen_window"]

    assert sc["exact_retained_acc"] >= 0.90
    assert sc["update_override_acc"] >= 0.90
    assert sc["post_sleep_exact_acc"] >= 0.90
    assert sc["typo_1char_acc"] > ed["typo_1char_acc"] + 0.70
    assert sc["typo_2char_acc"] > ed["typo_2char_acc"] + 0.50
    assert sc["exact_retained_acc"] > fw["exact_retained_acc"]

    # CLI check
    out_json = tmp_path / "sidecar_metrics.json"
    rc = main(["--n-seeds", "1", "--out", str(out_json)])
    assert rc == 0
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "sidecar_v03"
