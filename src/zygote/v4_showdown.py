"""Zygote v0.4 end-to-end showdown runner: Qwen3-4B-4bit + block-sparse sidecar vs RAG & Summary.

Runs:
1. Step 0 capacity comparison (`M=30 -> 100 -> 300 -> 500`, `v0.3 char-only` vs `v0.4 semantic block-sparse`).
2. `Qwen3-4B-4bit` native `input_embeddings` latent-prefix hook smoke probe (zero edits to `mlx-lm`).
3. Dynamic Bilingual (EN+ZH) Contradiction + Paraphrase QA Showdown across 5 models sharing the
   exact same frozen `Qwen3-4B-4bit` embeddings and greedy answer generator:
     - `zygote_v4` (block-sparse semantic sidecar + contradiction unlock + sleep consolidation)
     - `rag_cosine` (strong dense cosine RAG)
     - `rag_recency_hybrid` (strong recency-weighted + BM25 hybrid RAG)
     - `rolling_summary` (bounded rolling summary buffer)
     - `frozen_context` (no external memory)
4. Real public `LongMemEval` (`knowledge-update` subset, loaded from local HF cache) evaluation.

CLI usage:
    python -m zygote.v4_showdown --results-dir results --lme-items 15 --eval-queries 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from .sidecar import ZygoteSidecar
from .v4_baselines import (
    FrozenContextBaseline,
    RollingSummaryBaseline,
    SemanticRAGBaseline,
    score_answer_text,
)
from .v4_dataset import build_dynamic_bilingual_suite, load_longmemeval_knowledge_updates
from .v4_llm_hook import Qwen3Hook, center_bilingual_embeddings
from .v4_semantic_sidecar import SemanticBlockSparseSidecar
from .v4_viz import plot_v4_showdown, plot_v4_sparse_speedup


def run_capacity_probe(emb_dim: int = 256, seed: int = 42) -> list[dict[str, Any]]:
    """Measure `v0.3` char-only vs `v0.4` semantic block-sparse scaling at `M=30..500`."""
    rows: list[dict[str, Any]] = []
    for M in (30, 100, 300, 500):
        rng = np.random.default_rng(seed)
        keys = [f"svc_{i:03d}_cfg_{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}" for i in range(M)]
        vals_v1 = [f"val1_{i:04d}" for i in range(M)]
        vals_v2 = [f"val2_{i:04d}" for i in range(M)]
        n_upd = M // 3
        upd_idx = rng.choice(M, size=n_upd, replace=False)
        upd_set = set(int(i) for i in upd_idx)
        exp_val = {i: (vals_v2[i] if i in upd_set else vals_v1[i]) for i in range(M)}

        # v0.3 char-only baseline
        s3 = ZygoteSidecar(d_cortex=256, k_active=24)
        for k, v in zip(keys, vals_v1):
            s3.teach(k, v)
        for i in upd_idx:
            s3.teach(keys[int(i)], vals_v2[int(i)])
        v3_exact = sum(s3.query(keys[i])["answer"] == exp_val[i] for i in range(M)) / float(M)
        v3_upd = sum(s3.query(keys[int(i)])["answer"] == vals_v2[int(i)] for i in upd_idx) / float(n_upd)

        # v0.4 semantic block-sparse sidecar
        embs = rng.normal(0.0, 1.0, size=(M, emb_dim)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        s4 = SemanticBlockSparseSidecar(emb_dim=emb_dim, d_cortex=1024, max_slots=640, k_active=64, seed=seed)
        t0 = time.perf_counter()
        for i in range(M):
            s4.teach(keys[i], embs[i], value=vals_v1[i], entity=f"e{i}", step=i)
        for i in upd_idx:
            ii = int(i)
            s4.teach(keys[ii] + "_u", embs[ii], value=vals_v2[ii], entity=f"e{ii}", step=M + ii, is_update=True)
        write_ms = (time.perf_counter() - t0) * 1000.0 / float(M + n_upd)

        t1 = time.perf_counter()
        v4_exact = sum(s4.retrieve(embs[i], top_k=1)[0]["value"] == exp_val[i] for i in range(M)) / float(M)
        query_ms = (time.perf_counter() - t1) * 1000.0 / float(M)
        v4_upd = sum(s4.retrieve(embs[int(i)], top_k=1)[0]["value"] == vals_v2[int(i)] for i in upd_idx) / float(n_upd)
        s4.sleep_consolidate()
        v4_sleep = sum(s4.retrieve(embs[i], top_k=1)[0]["value"] == exp_val[i] for i in range(M)) / float(M)

        rows.append(
            {
                "m": M,
                "n_updates": n_upd,
                "v3_exact_acc": round(float(v3_exact), 4),
                "v3_update_acc": round(float(v3_upd), 4),
                "v4_exact_acc": round(float(v4_exact), 4),
                "v4_update_acc": round(float(v4_upd), 4),
                "v4_post_sleep_acc": round(float(v4_sleep), 4),
                "v4_write_ms": round(float(write_ms), 4),
                "v4_query_ms": round(float(query_ms), 4),
                "v4_mem_kb": round(float(s4.memory_footprint_bytes()) / 1024.0, 1),
            }
        )
        print(
            f"  [cap] M={M:3d} | v0.3 exact={v3_exact*100:5.1f}% upd={v3_upd*100:5.1f}% "
            f"| v0.4 exact={v4_exact*100:5.1f}% upd={v4_upd*100:5.1f}% sleep={v4_sleep*100:5.1f}% "
            f"| w={write_ms:.3f}ms q={query_ms:.3f}ms mem={s4.memory_footprint_bytes()/1024:.0f}KB"
        )
    return rows


def _select_stratified_queries(queries, max_queries: int) -> list:
    if max_queries <= 0 or len(queries) <= max_queries:
        return list(queries)
    by_type: dict[str, list] = {}
    for q in queries:
        by_type.setdefault(q.query_type, []).append(q)
    per = max(1, max_queries // max(len(by_type), 1))
    picked = []
    for qt in sorted(by_type.keys()):
        picked.extend(by_type[qt][:per])
    return picked[:max_queries]


def run_bilingual_showdown(
    hook: Qwen3Hook,
    n_entities: int = 120,
    n_updated_entities: int = 50,
    max_eval_queries: int = 60,
    top_k: int = 4,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run bilingual dynamic contradiction + paraphrase QA showdown across all 5 systems."""
    suite = build_dynamic_bilingual_suite(
        n_entities=n_entities,
        n_updated_entities=n_updated_entities,
        n_sessions=6,
        seed=seed,
    )
    print(
        f"[v4-showdown] Bilingual suite: {suite.unique_entities} entities, "
        f"{len(suite.events)} events ({suite.n_updates} updates), {len(suite.queries)} total queries"
    )

    # Pre-embed ALL unique event texts and query texts once with frozen Qwen3-4B-4bit
    # and apply per-language mean-centering (`All-but-the-Top`) identically for ALL models!
    t0 = time.perf_counter()
    ev_texts = [ev.text for ev in suite.events]
    ev_embs_raw = [hook.embed_text(t, raw=True) for t in ev_texts]
    eval_queries = _select_stratified_queries(suite.queries, max_eval_queries)
    q_texts = [q.question for q in eval_queries]
    q_embs_raw = [hook.embed_text(t, raw=True) for t in q_texts]

    ev_embs = center_bilingual_embeddings(ev_texts, ev_embs_raw)
    # Center queries using the event corpus mean (zero query leakage!)
    ev_arr = np.stack(ev_embs_raw, axis=0).astype(np.float32)
    is_ev_zh = np.asarray([any("\u4e00" <= c <= "\u9fff" for c in t) for t in ev_texts], dtype=bool)
    mu_en = ev_arr[~is_ev_zh].mean(axis=0) if (~is_ev_zh).any() else np.zeros(hook.hidden_dim, dtype=np.float32)
    mu_zh = ev_arr[is_ev_zh].mean(axis=0) if is_ev_zh.any() else np.zeros(hook.hidden_dim, dtype=np.float32)
    q_embs = []
    for qt, qr in zip(q_texts, q_embs_raw):
        mu = mu_zh if any("\u4e00" <= c <= "\u9fff" for c in qt) else mu_en
        vc = qr - mu
        vc = vc / (np.linalg.norm(vc) + 1e-8)
        q_embs.append(vc.astype(np.float32))
    print(
        f"  Embedded {len(ev_embs)} events + {len(q_embs)} queries via {hook.model_id} "
        f"(PromptEOL + bilingual centering, dim={hook.hidden_dim}) in {time.perf_counter()-t0:.1f}s"
    )

    # Initialize all 5 memory systems
    z4 = SemanticBlockSparseSidecar(
        emb_dim=hook.hidden_dim,
        d_cortex=1024,
        max_slots=640,
        k_active=64,
        active_block_frac=0.50,
        contradiction_cos=0.62,
        seed=seed,
    )
    rag_cos = SemanticRAGBaseline(recency_decay=0.0, bm25_weight=0.0, top_k=top_k)
    rag_hyb = SemanticRAGBaseline(recency_decay=1.5, bm25_weight=0.10, top_k=top_k)
    roll = RollingSummaryBaseline(max_chars=1200, max_items=16)
    froz = FrozenContextBaseline()

    write_times: dict[str, list[float]] = {k: [] for k in ("zygote_v4", "rag_cosine", "rag_recency_hybrid", "rolling_summary", "frozen_context")}

    prev_sess = -1
    for ev, emb in zip(suite.events, ev_embs):
        if prev_sess != -1 and ev.session_id != prev_sess:
            z4.wipe_session()
            z4.sleep_consolidate(fast_clear=0.90)
        prev_sess = ev.session_id

        r_z = z4.teach(
            ev.text,
            emb,
            value=ev.value,
            entity=ev.entity,
            step=ev.step,
            session_id=ev.session_id,
            is_update=bool(ev.is_update),
        )
        write_times["zygote_v4"].append(r_z["write_ms"])
        write_times["rag_cosine"].append(rag_cos.ingest(ev.text, emb, step=ev.step, session_id=ev.session_id, value=ev.value, entity=ev.entity))
        write_times["rag_recency_hybrid"].append(rag_hyb.ingest(ev.text, emb, step=ev.step, session_id=ev.session_id, value=ev.value, entity=ev.entity))
        write_times["rolling_summary"].append(roll.ingest(ev.text, emb, step=ev.step, session_id=ev.session_id, value=ev.value, entity=ev.entity))
        write_times["frozen_context"].append(0.0)

    z4.sleep_consolidate(fast_clear=0.90)

    # Probe native `input_embeddings` latent prefix injection on frozen Qwen3-4B-4bit
    pref = z4.build_latent_prefix(q_embs[0], hidden_dim=hook.hidden_dim, n_prefix=4)
    prefix_probe = hook.probe_input_embeddings_prefix(eval_queries[0].question, pref, max_new_tokens=16)
    print(f"  [input_embeddings prefix probe] shape={prefix_probe['prefix_shape']} cos={prefix_probe['prob_cosine_vs_base']} diff={prefix_probe['logit_max_abs_diff']} ms={prefix_probe['latency_ms']}")

    systems = [
        ("zygote_v4", lambda q, e: z4.retrieve(e, top_k=top_k), z4.memory_footprint_bytes()),
        ("rag_cosine", lambda q, e: rag_cos.retrieve(q, e, top_k=top_k), rag_cos.memory_footprint_bytes()),
        ("rag_recency_hybrid", lambda q, e: rag_hyb.retrieve(q, e, top_k=top_k), rag_hyb.memory_footprint_bytes()),
        ("rolling_summary", lambda q, e: roll.retrieve(q, e, top_k=top_k), roll.memory_footprint_bytes()),
        ("frozen_context", lambda q, e: froz.retrieve(q, e, top_k=top_k), 0),
    ]

    results_models: dict[str, dict[str, Any]] = {}
    for name, fn_ret, mem_bytes in systems:
        correct_all, stale_all, ret_ms, gen_ms = [], [], [], []
        by_type: dict[str, list[float]] = {"exact": [], "paraphrase": [], "updated_overwrite": [], "long_term_retained": []}

        for q, e in zip(eval_queries, q_embs):
            tr0 = time.perf_counter()
            hits = fn_ret(q.question, e)
            ret_ms.append((time.perf_counter() - tr0) * 1000.0)
            snippets = [h["text"] for h in hits] if hits else None
            pred, g_ms = hook.generate_answer(q.question, context_snippets=snippets, max_tokens=20)
            gen_ms.append(g_ms)
            sc = score_answer_text(pred, q.expected_answer, q.stale_answers)
            correct_all.append(float(sc["correct"]))
            stale_all.append(float(sc["is_stale"]))
            if q.query_type in by_type:
                by_type[q.query_type].append(float(sc["correct"]))

        avg_fn = lambda arr: round(float(np.mean(arr)), 4) if arr else 0.0
        results_models[name] = {
            "overall_acc": avg_fn(correct_all),
            "exact_acc": avg_fn(by_type["exact"]),
            "paraphrase_acc": avg_fn(by_type["paraphrase"]),
            "update_override_acc": avg_fn(by_type["updated_overwrite"]),
            "retained_acc": avg_fn(by_type["long_term_retained"]),
            "stale_rate": avg_fn(stale_all),
            "avg_write_ms": round(float(np.mean(write_times[name])), 4),
            "avg_query_ms": round(float(np.mean(ret_ms)), 4),
            "avg_gen_ms": round(float(np.mean(gen_ms)), 2),
            "memory_kb": round(float(mem_bytes) / 1024.0, 1),
        }
        m = results_models[name]
        print(
            f"  {name:18s} | ov={m['overall_acc']*100:5.1f}% | para={m['paraphrase_acc']*100:5.1f}% "
            f"| upd={m['update_override_acc']*100:5.1f}% | ret={m['retained_acc']*100:5.1f}% "
            f"| stale={m['stale_rate']*100:4.1f}% | w={m['avg_write_ms']:.3f}ms q={m['avg_query_ms']:.3f}ms | mem={m['memory_kb']:.0f}KB"
        )

    return {
        "n_entities": suite.unique_entities,
        "n_events": len(suite.events),
        "n_updates": suite.n_updates,
        "n_eval_queries": len(eval_queries),
        "top_k": top_k,
        "models": results_models,
    }, prefix_probe


def run_longmemeval_ku(hook: Qwen3Hook, lme_path: Path, max_items: int = 12) -> dict[str, Any]:
    """Evaluate real public `LongMemEval` `knowledge-update` oracle items."""
    items = load_longmemeval_knowledge_updates(lme_path, max_items=max_items)
    print(f"[v4-lme] Evaluating {len(items)} real LongMemEval knowledge-update items...")
    models_res: dict[str, dict[str, Any]] = {}
    stats: dict[str, dict[str, list[float]]] = {
        k: {"acc": [], "lat": []}
        for k in ("zygote_v4", "rag_recency_hybrid", "rag_cosine", "rolling_summary", "frozen_context")
    }

    for item in items:
        q_text = item["question"]
        ans = str(item["answer"])
        q_emb = hook.embed_text(q_text)

        z4 = SemanticBlockSparseSidecar(emb_dim=hook.hidden_dim, d_cortex=1024, max_slots=256, k_active=64, contradiction_cos=0.78, seed=7)
        rc = SemanticRAGBaseline(recency_decay=0.0, bm25_weight=0.0, top_k=4)
        rh = SemanticRAGBaseline(recency_decay=1.5, bm25_weight=0.10, top_k=4)
        rl = RollingSummaryBaseline(max_chars=1600, max_items=8)

        # Parse parenthetical gold variants like "25 minutes and 50 seconds (or 25:50)"
        or_alts = re.findall(r"\(or\s+([^)]+)\)", ans)
        ans_clean = re.sub(r"\s*\(or\s+[^)]+\)", "", ans).strip()
        gold_variants = [v.strip() for v in ([ans_clean] + or_alts) if v.strip()] or [ans]

        step = 0
        raw_chunks: list[tuple[int, str, np.ndarray]] = []
        for s_idx, sess in enumerate(item["sessions"]):
            turns = sess.get("turns", [])
            chunks = turns if turns else [sess["text"]]
            for ch in chunks:
                raw_txt = str(ch).strip()
                if not raw_txt:
                    continue
                # Extract the User utterance cleanly so long Assistant replies don't push out updates
                user_part = raw_txt.split("\nAssistant:", 1)[0].strip() if "\nAssistant:" in raw_txt else raw_txt
                if not user_part:
                    user_part = raw_txt
                # Sliding chunking if user message exceeds 700 chars
                if len(user_part) <= 700:
                    sub_chunks = [user_part]
                else:
                    sub_chunks = [user_part[pos : pos + 450] for pos in range(0, len(user_part), 380) if user_part[pos : pos + 450].strip()]
                for txt in sub_chunks:
                    raw_chunks.append((s_idx, txt, hook.embed_text(txt, raw=True)))
        if raw_chunks:
            c_arr = np.stack([c[2] for c in raw_chunks], axis=0).astype(np.float32)
            c_mu = c_arr.mean(axis=0)
            q_raw = hook.embed_text(q_text, raw=True)
            q_emb = q_raw - c_mu
            q_emb = (q_emb / (np.linalg.norm(q_emb) + 1e-8)).astype(np.float32)
            prev_s = -1
            for s_idx, txt, er in raw_chunks:
                if prev_s != -1 and s_idx != prev_s:
                    z4.sleep_consolidate(fast_clear=0.85)
                prev_s = s_idx
                ec = er - c_mu
                ec = (ec / (np.linalg.norm(ec) + 1e-8)).astype(np.float32)
                z4.teach(txt, ec, value=txt[:120], entity=None, step=step, session_id=s_idx)
                rc.ingest(txt, ec, step=step, session_id=s_idx, value=txt[:120])
                rh.ingest(txt, ec, step=step, session_id=s_idx, value=txt[:120])
                rl.ingest(txt, ec, step=step, session_id=s_idx, value=txt[:120])
                step += 1
            z4.sleep_consolidate(fast_clear=0.85)

        for name, snips_fn in (
            ("zygote_v4", lambda: [h["text"] for h in z4.retrieve(q_emb, top_k=4)]),
            ("rag_recency_hybrid", lambda: [h["text"] for h in rh.retrieve(q_text, q_emb, top_k=4)]),
            ("rag_cosine", lambda: [h["text"] for h in rc.retrieve(q_text, q_emb, top_k=4)]),
            ("rolling_summary", lambda: [h["text"] for h in rl.retrieve(q_text, q_emb, top_k=4)]),
            ("frozen_context", lambda: []),
        ):
            t0 = time.perf_counter()
            snips = snips_fn()
            pred, g_ms = hook.generate_answer(q_text, context_snippets=snips or None, max_tokens=32)
            lat = (time.perf_counter() - t0) * 1000.0
            is_ok = any(score_answer_text(pred, cand, [])["correct"] for cand in gold_variants)
            stats[name]["acc"].append(float(is_ok))
            stats[name]["lat"].append(lat)

    for name, d in stats.items():
        acc = float(np.mean(d["acc"])) if d["acc"] else 0.0
        lat = float(np.mean(d["lat"])) if d["lat"] else 0.0
        models_res[name] = {
            "acc": round(acc, 4),
            "stale_rate": 0.0,
            "avg_latency_ms": round(lat, 1),
        }
        print(f"  LME {name:18s} | acc={acc*100:5.1f}% | avg_lat={lat:6.1f}ms")

    return {"n_items": len(items), "models": models_res}


def _find_cached_lme_oracle() -> Path | None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    hits = sorted(hub.glob("datasets--xiaowu0162--longmemeval-cleaned/snapshots/*/longmemeval_oracle.json"))
    return hits[-1] if hits else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zygote v0.4 real LLM/RAG showdown.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3-4B-4bit")
    parser.add_argument("--eval-queries", type=int, default=60)
    parser.add_argument("--lme-items", type=int, default=12)
    args = parser.parse_args(argv)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    cap_rows = run_capacity_probe()

    hook = Qwen3Hook(args.model)
    print(f"[v4-showdown] Loaded {hook.model_id} (hidden_dim={hook.hidden_dim}) in {hook.load_s}s")

    bilingual, prefix_probe = run_bilingual_showdown(hook, max_eval_queries=args.eval_queries)

    lme_path = _find_cached_lme_oracle()
    lme_res = None
    if lme_path is not None and args.lme_items > 0:
        lme_res = run_longmemeval_ku(hook, lme_path, max_items=args.lme_items)

    payload = {
        "schema_version": "v4_showdown_metrics",
        "llm_model": hook.model_id,
        "hidden_dim": hook.hidden_dim,
        "sparse_block_size": 32,
        "capacity_probe": cap_rows,
        "input_embeddings_prefix_probe": prefix_probe,
        "bilingual_suite": bilingual,
        "longmemeval_ku": lme_res,
    }
    out_json = args.results_dir / "v4_showdown_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v4-showdown] Saved -> {out_json}")

    plot_v4_showdown(payload, args.results_dir / "v4_showdown_rag.png")
    sparse_json = args.results_dir / "v4_sparse_bench.json"
    if sparse_json.exists():
        plot_v4_sparse_speedup(json.loads(sparse_json.read_text(encoding="utf-8")), args.results_dir / "v4_sparse_speedup.png")
    print("[v4-showdown] Rendered v4_showdown_rag.png & v4_sparse_speedup.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
