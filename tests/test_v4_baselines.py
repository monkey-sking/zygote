"""Fast offline unit tests for `zygote.v4_dataset` and `zygote.v4_baselines` (< 5s, zero network, zero `mlx_lm`)."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from zygote.v4_baselines import (
    FrozenContextBaseline,
    RollingSummaryBaseline,
    SemanticRAGBaseline,
    score_answer_text,
)
from zygote.v4_dataset import (
    DynamicQASuite,
    FactEvent,
    QAQuery,
    VALID_QUERY_TYPES,
    build_dynamic_bilingual_suite,
    load_longmemeval_knowledge_updates,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def test_dynamic_bilingual_suite_balance_and_contradictions() -> None:
    suite = build_dynamic_bilingual_suite(
        n_entities=120,
        n_updated_entities=50,
        n_sessions=6,
        seed=2026,
    )
    assert isinstance(suite, DynamicQASuite)
    assert suite.unique_entities == 120
    assert len({ev.entity for ev in suite.events}) == 120
    assert suite.n_updates >= 50
    assert len(suite.events) == 120 + suite.n_updates

    # Check chronological session & step ordering
    steps = [ev.step for ev in suite.events]
    assert steps == list(range(len(suite.events)))
    sessions = [ev.session_id for ev in suite.events]
    assert sessions == sorted(sessions)
    assert set(sessions) == set(range(6))

    # Language balance >= 40% ZH and >= 40% EN across entities and queries
    entity_first_event: dict[str, FactEvent] = {}
    entity_events: dict[str, list[FactEvent]] = {}
    for ev in suite.events:
        entity_first_event.setdefault(ev.entity, ev)
        entity_events.setdefault(ev.entity, []).append(ev)

    zh_entities = sum(1 for ev in entity_first_event.values() if _CJK_RE.search(ev.text))
    en_entities = suite.unique_entities - zh_entities
    assert zh_entities >= int(0.40 * 120)
    assert en_entities >= int(0.40 * 120)

    zh_queries = sum(1 for q in suite.queries if q.lang == "zh")
    en_queries = sum(1 for q in suite.queries if q.lang == "en")
    assert zh_queries >= int(0.40 * len(suite.queries))
    assert en_queries >= int(0.40 * len(suite.queries))

    # Verify exact updated entity count (50), some having 2 overwrites, and non-empty stale_answers
    updated_entities = [ent for ent, evs in entity_events.items() if len(evs) > 1]
    assert len(updated_entities) == 50
    assert any(len(entity_events[ent]) == 3 for ent in updated_entities)

    for ent in updated_entities:
        evs = entity_events[ent]
        assert evs[0].is_update is False
        for i in range(1, len(evs)):
            assert evs[i].is_update is True
            assert evs[i].superseded_value == evs[i - 1].value
            assert evs[i].session_id > evs[i - 1].session_id

    # Verify all 4 query_type buckets are populated and updated_overwrite carries all superseded values
    by_qtype: dict[str, list[QAQuery]] = {}
    for q in suite.queries:
        assert isinstance(q, QAQuery)
        by_qtype.setdefault(q.query_type, []).append(q)

    assert set(by_qtype.keys()) == set(VALID_QUERY_TYPES)
    for qt in VALID_QUERY_TYPES:
        assert len(by_qtype[qt]) > 0

    assert len(by_qtype["updated_overwrite"]) == 50
    for q in by_qtype["updated_overwrite"]:
        evs = entity_events[q.entity]
        expected_stales = [e.value for e in evs[:-1]]
        assert q.expected_answer == evs[-1].value
        assert q.stale_answers == expected_stales
        assert len(q.stale_answers) >= 1
        assert q.expected_answer not in q.stale_answers

    # Long-term retained queries must target untouched early-session (Session 0 or 1) facts
    for q in by_qtype["long_term_retained"]:
        evs = entity_events[q.entity]
        assert len(evs) == 1
        assert evs[0].session_id in (0, 1)
        assert q.stale_answers == []


def test_frozen_context_baseline_returns_empty() -> None:
    base = FrozenContextBaseline()
    vec = np.ones(64, dtype=np.float32)
    ms = base.ingest("I moved to Zurich.", vec, step=0, session_id=0, value="Zurich", entity="user.city")
    assert ms == 0.0
    assert base.retrieve("Where do I live?", vec, top_k=4) == []
    assert base.memory_footprint_bytes() == 0


def test_semantic_rag_cosine_vs_recency_hybrid() -> None:
    dim = 32
    q_emb = np.zeros(dim, dtype=np.float32)
    q_emb[0] = 1.0

    # Older chunk has slightly higher raw cosine similarity (0.985) to query than newer update (0.955)
    old_emb = np.zeros(dim, dtype=np.float32)
    old_emb[0] = 0.985
    old_emb[1] = np.sqrt(1.0 - 0.985**2)

    new_emb = np.zeros(dim, dtype=np.float32)
    new_emb[0] = 0.955
    new_emb[2] = np.sqrt(1.0 - 0.955**2)

    distractor_emb = np.zeros(dim, dtype=np.float32)
    distractor_emb[5] = 1.0

    rag_cos = SemanticRAGBaseline(recency_decay=0.0, bm25_weight=0.0, top_k=2)
    rag_hyb = SemanticRAGBaseline(recency_decay=1.6, bm25_weight=0.25, top_k=2)

    for store in (rag_cos, rag_hyb):
        store.ingest(
            "Alex Rivera currently lives in Tokyo.",
            old_emb,
            step=1,
            session_id=0,
            value="Tokyo",
            entity="alex.city",
        )
        for s in range(2, 20):
            store.ingest(
                f"Unrelated background telemetry event {s}.",
                distractor_emb,
                step=s,
                session_id=2,
                value=f"bg_{s}",
                entity=f"bg.{s}",
            )
        store.ingest(
            "Update: Alex Rivera relocated and now lives in Zurich.",
            new_emb,
            step=25,
            session_id=5,
            value="Zurich",
            entity="alex.city",
        )

    cos_hits = rag_cos.retrieve("Where does Alex Rivera currently live?", q_emb, top_k=2)
    hyb_hits = rag_hyb.retrieve("Where does Alex Rivera currently live?", q_emb, top_k=2)

    # Classic dense cosine ranks the older slightly-closer vector #1 ("Tokyo")
    assert cos_hits[0]["value"] == "Tokyo"
    assert cos_hits[1]["value"] == "Zurich"

    # Recency-aware hybrid RAG promotes the newer update ("Zurich") to #1 while ignoring fresh unrelated distractors!
    assert hyb_hits[0]["value"] == "Zurich"
    assert hyb_hits[0]["step"] == 25
    assert rag_cos.memory_footprint_bytes() > 20 * dim * 4


def test_rolling_summary_strict_capacity_and_eviction() -> None:
    roll = RollingSummaryBaseline(max_chars=75, max_items=3)
    rng = np.random.default_rng(99)

    embs = [rng.normal(size=16).astype(np.float32) for _ in range(5)]
    texts = [
        "Fact zero: port is 8000.",   # 24 chars
        "Fact one: city is Tokyo.",   # 24 chars
        "Fact two: lang is Rust.",    # 23 chars (sum 0..2 = 71 <= 75, 3 items)
        "Fact three: db is DuckDB.",  # 25 chars -> evicts Fact zero (max_items=3 & max_chars=75)
        "Fact four: branch is release-2026-arm64.",  # 40 chars -> 25+40=65 <= 75 (Fact one & two evicted to stay <=75!)
    ]
    for i, (txt, emb) in enumerate(zip(texts, embs)):
        roll.ingest(txt, emb, step=i, session_id=i // 2, value=f"v{i}", entity=f"e{i}")
        assert len(roll.active_items) <= 3
        assert roll.active_chars <= 75

    kept_values = [it["value"] for it in roll.active_items]
    assert kept_values == ["v3", "v4"]
    assert "v0" not in kept_values and "v1" not in kept_values and "v2" not in kept_values

    # Retrieve with embedding vs without embedding (recency fallback)
    hits_emb = roll.retrieve("Which branch?", embs[4], top_k=2)
    assert hits_emb[0]["value"] == "v4"
    hits_rec = roll.retrieve("Any recent facts?", None, top_k=2)
    assert [h["value"] for h in hits_rec] == ["v4", "v3"]
    assert roll.memory_footprint_bytes() > 0


def test_load_longmemeval_knowledge_updates_offline(tmp_path: Path) -> None:
    sample_json = [
        {
            "question_id": "single_001",
            "question_type": "single-session-user",
            "question": "What color is my bike?",
            "answer": "Red",
            "question_date": "2025/04/01",
            "haystack_session_ids": ["s_a"],
            "haystack_dates": ["2025/03/01"],
            "haystack_sessions": [[{"role": "user", "content": "My bike is red."}]],
            "answer_session_ids": ["s_a"],
        },
        {
            "question_id": "ku_101",
            "question_type": "knowledge-update",
            "question": "Where do I attend yoga classes now?",
            "answer": "Lotus Flow Studio",
            "question_date": "2025/06/15",
            "haystack_session_ids": ["sess_1", "sess_2"],
            "haystack_dates": ["2025/02/10", "2025/05/20"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "I signed up for yoga at Sunrise Gym."},
                    {"role": "assistant", "content": "Enjoy Sunrise Gym!"},
                ],
                [
                    {"role": "user", "content": "I switched my yoga membership to Lotus Flow Studio last week."},
                    {"role": "assistant", "content": "Got it, Lotus Flow Studio noted."},
                ],
            ],
            "answer_session_ids": ["sess_2"],
        },
        {
            "question_id": "ku_102",
            "question_type": "knowledge-update",
            "question": "我现在用哪款主力笔记软件？",
            "answer": "Obsidian",
            "question_date": "2025/07/01",
            "haystack_session_ids": ["sess_zh_1"],
            "haystack_dates": ["2025/06/28"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "我已经从 Notion 彻底迁移到 Obsidian 了。"},
                    {"role": "assistant", "content": "好的，已记录主力笔记为 Obsidian。"},
                ]
            ],
            "answer_session_ids": ["sess_zh_1"],
        },
    ]

    p = tmp_path / "longmemeval_oracle.json"
    p.write_text(json.dumps(sample_json, ensure_ascii=False), encoding="utf-8")

    loaded = load_longmemeval_knowledge_updates(p, max_items=40)
    assert len(loaded) == 2
    assert [it["question_id"] for it in loaded] == ["ku_101", "ku_102"]

    first = loaded[0]
    assert first["answer"] == "Lotus Flow Studio"
    assert first["question_date"] == "2025/06/15"
    assert first["answer_session_ids"] == ["sess_2"]
    assert len(first["sessions"]) == 2
    assert first["sessions"][0]["session_id"] == "sess_1"
    assert "User: I signed up for yoga at Sunrise Gym.\nAssistant: Enjoy Sunrise Gym!" in first["sessions"][0]["turns"][0]

    capped = load_longmemeval_knowledge_updates(p, max_items=1)
    assert len(capped) == 1
    assert capped[0]["question_id"] == "ku_101"


def test_score_answer_text_bilingual_and_stale_detection() -> None:
    # English exact & embedded answer match
    r1 = score_answer_text("The current base is Zurich.", "Zurich", ["Tokyo", "Berlin"])
    assert r1 == {"correct": True, "is_stale": False, "abstention": False}

    # English stale prediction (superseded value predicted)
    r2 = score_answer_text("Alex currently lives in Berlin.", "Zurich", ["Tokyo", "Berlin"])
    assert r2 == {"correct": False, "is_stale": True, "abstention": False}

    # Chinese match without spaces
    r3 = score_answer_text("林知夏现在长期定居在苏黎世。", "苏黎世", ["杭州", "新加坡"])
    assert r3 == {"correct": True, "is_stale": False, "abstention": False}

    # Chinese stale prediction
    r4 = score_answer_text("林知夏常驻在杭州工作。", "苏黎世", ["杭州", "新加坡"])
    assert r4 == {"correct": False, "is_stale": True, "abstention": False}

    # Short token / port boundary safety ("Go" must not false-match "Google"; "844" must not match "8443")
    r5 = score_answer_text("They host docs on Google Cloud.", "Go", ["Rust"])
    assert r5["correct"] is False
    r6 = score_answer_text("Listening on port 8443.", "844", ["9092"])
    assert r6["correct"] is False

    # Abstention detection (EN + ZH)
    r7 = score_answer_text("UNKNOWN", "Zurich", ["Tokyo"])
    assert r7 == {"correct": False, "is_stale": False, "abstention": True}
    r8 = score_answer_text("抱歉，未提及相关信息，不知道。", "苏黎世", ["杭州"])
    assert r8 == {"correct": False, "is_stale": False, "abstention": True}
