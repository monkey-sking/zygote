"""Strong, Honest Practical Memory Baselines & Bilingual Answer Scoring for Zygote v0.4.

All baselines accept precomputed L2-normalized semantic embeddings (`np.ndarray [D]`)
from the shared frozen LLM encoder (`Qwen3-4B-4bit`) so every system in the showdown
shares the exact same semantic perception:
1. `FrozenContextBaseline`: zero external memory (`ingest` no-op, `retrieve` returns `[]`).
2. `SemanticRAGBaseline`: append-only dense vector store supporting both classic cosine RAG
   (`recency_decay=0.0, bm25_weight=0.0`) and strong industry Recency-Aware + BM25 Hybrid RAG.
3. `RollingSummaryBaseline`: bounded sliding-window summary memory enforcing strict
   `max_items` and `max_chars` budgets by evicting oldest entries first.
4. `score_answer_text(pred_text, expected_answer, stale_answers)`: bilingual (EN + ZH)
   normalized answer evaluator detecting exact/token/CJK matches, superseded stale
   hallucinations (`is_stale`), and explicit abstentions (`abstention`).
"""

from __future__ import annotations

from collections import Counter
import math
import re
import time
from typing import Any
import unicodedata

import numpy as np

_CJK_RANGE_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_WORD_OR_NUM_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")
_PUNCT_STRIP_RE = re.compile(r"[\s\.,;:!\?\-\(\)\[\]\{\}\"'`~@#%^&*_+=|\\/<>，。；：！？、（）【】《》“”‘’·…—]+")

_ABSTENTION_PATTERNS = (
    "unknown",
    "not known",
    "i don't know",
    "i do not know",
    "cannot answer",
    "can't answer",
    "no information",
    "not provided",
    "not mentioned",
    "unspecified",
    "unsure",
    "n/a",
    "未知",
    "不知道",
    "不清楚",
    "无法回答",
    "未提及",
    "没有提供",
    "暂无信息",
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if nrm > 1e-8:
        return (arr / nrm).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def _bilingual_tokens(text: str) -> list[str]:
    """Tokenize bilingual EN + ZH text into lowercase alphanumeric words + CJK unigrams & bigrams."""
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = _WORD_OR_NUM_RE.findall(norm)

    # Extract contiguous CJK runs and emit character unigrams + overlapping bigrams
    cjk_buf: list[str] = []
    for ch in norm:
        if _CJK_RANGE_RE.match(ch):
            cjk_buf.append(ch)
        else:
            if cjk_buf:
                tokens.extend(cjk_buf)
                if len(cjk_buf) >= 2:
                    tokens.extend(cjk_buf[i] + cjk_buf[i + 1] for i in range(len(cjk_buf) - 1))
                cjk_buf.clear()
    if cjk_buf:
        tokens.extend(cjk_buf)
        if len(cjk_buf) >= 2:
            tokens.extend(cjk_buf[i] + cjk_buf[i + 1] for i in range(len(cjk_buf) - 1))
    return tokens


class FrozenContextBaseline:
    """Zero-memory baseline (`ingest` is a no-op, `retrieve` always returns `[]`)."""

    def ingest(
        self,
        text: str,
        emb: np.ndarray | None = None,
        step: int = 0,
        session_id: int = 0,
        value: str | None = None,
        entity: str | None = None,
    ) -> float:
        _ = (text, emb, step, session_id, value, entity)
        return 0.0

    def retrieve(
        self,
        query_text: str,
        query_emb: np.ndarray | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        _ = (query_text, query_emb, top_k)
        return []

    def memory_footprint_bytes(self) -> int:
        return 0


class SemanticRAGBaseline:
    """Honest, strong append-only Vector RAG supporting Classic Cosine and Recency + BM25 Hybrid."""

    def __init__(
        self,
        recency_decay: float = 0.0,
        bm25_weight: float = 0.0,
        top_k: int = 4,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.recency_decay = float(recency_decay)
        self.bm25_weight = float(bm25_weight)
        self.top_k = int(top_k)
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)

        self._texts: list[str] = []
        self._embs: list[np.ndarray] = []
        self._steps: list[int] = []
        self._session_ids: list[int] = []
        self._values: list[str] = []
        self._entities: list[str] = []

        # Incremental BM25-lite inverted statistics (EN + ZH tokens)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._total_doc_len: int = 0

        # Cached stacked matrix rebuilt lazily on retrieve
        self._emb_matrix: np.ndarray | None = None

    def ingest(
        self,
        text: str,
        emb: np.ndarray,
        step: int | None = None,
        session_id: int = 0,
        value: str | None = None,
        entity: str | None = None,
    ) -> float:
        """Append normalized `(text, emb, step, session_id, metadata)` to vector store; return write ms."""
        t0 = time.perf_counter()
        e_norm = _l2_normalize(emb)
        eff_step = len(self._texts) if step is None else int(step)

        self._texts.append(str(text))
        self._embs.append(e_norm)
        self._steps.append(eff_step)
        self._session_ids.append(int(session_id))
        self._values.append("" if value is None else str(value))
        self._entities.append("" if entity is None else str(entity))
        self._emb_matrix = None

        toks = _bilingual_tokens(str(text))
        tf = Counter(toks)
        self._doc_tfs.append(tf)
        self._doc_lens.append(len(toks))
        self._total_doc_len += len(toks)
        for term in tf.keys():
            self._df[term] += 1

        return (time.perf_counter() - t0) * 1000.0

    def _bm25_scores(self, query_text: str) -> np.ndarray:
        n_docs = len(self._texts)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0 or not query_text:
            return scores
        q_terms = _bilingual_tokens(query_text)
        if not q_terms:
            return scores

        avgdl = max(float(self._total_doc_len) / float(n_docs), 1.0)
        k1 = self.bm25_k1
        b = self.bm25_b

        # Unique query terms weighted by query multiplicity
        q_counts = Counter(q_terms)
        for term, q_mult in q_counts.items():
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (float(n_docs) - float(df) + 0.5) / (float(df) + 0.5))
            for idx in range(n_docs):
                f = self._doc_tfs[idx].get(term, 0)
                if f == 0:
                    continue
                dl = float(self._doc_lens[idx])
                denom = float(f) + k1 * (1.0 - b + b * (dl / avgdl))
                scores[idx] += float(q_mult) * idf * (float(f) * (k1 + 1.0)) / max(denom, 1e-8)

        max_s = float(np.max(scores))
        if max_s > 1e-8:
            scores /= max_s
        return scores

    def retrieve(
        self,
        query_text: str,
        query_emb: np.ndarray,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k memory entries ranked by cosine (+ optional recency decay + BM25-lite)."""
        n_docs = len(self._texts)
        if n_docs == 0:
            return []

        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            return []

        if self._emb_matrix is None or self._emb_matrix.shape[0] != n_docs:
            self._emb_matrix = np.vstack(self._embs).astype(np.float32)

        q_norm = _l2_normalize(query_emb)
        cos_scores = (self._emb_matrix @ q_norm).astype(np.float32)

        # Combine semantic cosine + normalized BM25-lite lexical match
        if self.bm25_weight > 0.0 and query_text:
            bm25_norm = self._bm25_scores(query_text)
            combined = cos_scores + self.bm25_weight * bm25_norm
        else:
            combined = cos_scores.copy()

        # Apply smooth recency boost when `recency_decay > 0`:
        # Gently favors newer updates (`exp(recency_decay * (step - max_step) / scale)`)
        # while gating the recency bonus/multiplier so completely irrelevant recent chunks do not drown out semantic hits.
        if self.recency_decay > 0.0 and n_docs > 1:
            steps_arr = np.asarray(self._steps, dtype=np.float32)
            min_step = float(np.min(steps_arr))
            max_step = float(np.max(steps_arr))
            scale = max(max_step - min_step, 1.0)
            recency_factor = np.exp(self.recency_decay * (steps_arr - max_step) / scale).astype(np.float32)
            # Blend multiplicative decay on positive relevance + mild tie-breaking additive recency lift
            pos_rel = np.maximum(combined, 0.0)
            combined = pos_rel * (0.65 + 0.35 * recency_factor) + np.minimum(combined, 0.0) + 0.06 * self.recency_decay * (recency_factor - 0.5) * np.maximum(cos_scores, 0.0)

        k_eff = min(k, n_docs)
        # Put newer items first on exact score ties
        order = sorted(
            range(n_docs),
            key=lambda i: (float(combined[i]), self._steps[i]),
            reverse=True,
        )[:k_eff]

        results: list[dict[str, Any]] = []
        for idx in order:
            results.append(
                {
                    "text": self._texts[idx],
                    "score": round(float(combined[idx]), 6),
                    "step": int(self._steps[idx]),
                    "session_id": int(self._session_ids[idx]),
                    "value": self._values[idx],
                    "entity": self._entities[idx],
                }
            )
        return results

    def memory_footprint_bytes(self) -> int:
        """Raw UTF-8 text bytes + float32 embedding vector bytes."""
        text_bytes = sum(len(t.encode("utf-8")) for t in self._texts)
        emb_bytes = sum(int(e.nbytes) for e in self._embs)
        return int(text_bytes + emb_bytes)


class RollingSummaryBaseline:
    """Bounded rolling summary window (`max_items` & `max_chars`), evicting oldest entries when over budget."""

    def __init__(self, max_chars: int = 1200, max_items: int = 16) -> None:
        if max_chars <= 0 or max_items <= 0:
            raise ValueError("max_chars and max_items must be positive")
        self.max_chars = int(max_chars)
        self.max_items = int(max_items)
        self._window: list[dict[str, Any]] = []
        self._total_chars: int = 0

    @property
    def active_items(self) -> list[dict[str, Any]]:
        return list(self._window)

    @property
    def active_chars(self) -> int:
        return self._total_chars

    def ingest(
        self,
        text: str,
        emb: np.ndarray | None = None,
        step: int | None = None,
        session_id: int = 0,
        value: str | None = None,
        entity: str | None = None,
    ) -> float:
        """Append fact to rolling window and compact/evict oldest entries until under both caps."""
        t0 = time.perf_counter()
        clean_text = str(text)
        # If a single item exceeds max_chars, truncate its tail to fit the summary budget cleanly
        if len(clean_text) > self.max_chars:
            clean_text = clean_text[-self.max_chars :]

        e_norm = _l2_normalize(emb) if emb is not None else None
        eff_step = (self._window[-1]["step"] + 1 if self._window else 0) if step is None else int(step)

        entry = {
            "text": clean_text,
            "emb": e_norm,
            "step": eff_step,
            "session_id": int(session_id),
            "value": "" if value is None else str(value),
            "entity": "" if entity is None else str(entity),
        }
        self._window.append(entry)
        self._total_chars += len(clean_text)

        while len(self._window) > self.max_items or (self._total_chars > self.max_chars and len(self._window) > 0):
            evicted = self._window.pop(0)
            self._total_chars -= len(evicted["text"])

        return (time.perf_counter() - t0) * 1000.0

    def retrieve(
        self,
        query_text: str,
        query_emb: np.ndarray | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve up to `top_k` active summary items (cosine-ranked if `query_emb` given, else recency)."""
        _ = query_text
        if not self._window or top_k <= 0:
            return []

        k_eff = min(int(top_k), len(self._window))
        has_q_emb = query_emb is not None and all(it["emb"] is not None for it in self._window)

        scored: list[tuple[float, int, dict[str, Any]]] = []
        if has_q_emb:
            q_norm = _l2_normalize(query_emb)  # type: ignore[arg-type]
            for idx, it in enumerate(self._window):
                sim = float(np.dot(it["emb"], q_norm))
                scored.append((sim, int(it["step"]), it))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        else:
            # Recency order: most recent first
            n = len(self._window)
            for idx, it in enumerate(reversed(self._window)):
                rec_score = 1.0 - float(idx) / float(max(n, 1))
                scored.append((rec_score, int(it["step"]), it))

        out: list[dict[str, Any]] = []
        for sc, _, it in scored[:k_eff]:
            out.append(
                {
                    "text": it["text"],
                    "score": round(float(sc), 6),
                    "step": int(it["step"]),
                    "session_id": int(it["session_id"]),
                    "value": it["value"],
                    "entity": it["entity"],
                }
            )
        return out

    def memory_footprint_bytes(self) -> int:
        """Active summary text UTF-8 bytes + stored float32 embedding bytes."""
        text_bytes = sum(len(it["text"].encode("utf-8")) for it in self._window)
        emb_bytes = sum(int(it["emb"].nbytes) for it in self._window if it["emb"] is not None)
        return int(text_bytes + emb_bytes)


def _normalize_for_match(s: str) -> tuple[str, str]:
    """Return `(lower_nfkc, compact_no_punct_or_space)` for robust EN + ZH matching."""
    norm = unicodedata.normalize("NFKC", str(s)).strip().lower()
    # Normalize currency thousand separators like "$14,500" -> "$14500" before general punctuation strip
    norm_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm)
    compact = _PUNCT_STRIP_RE.sub("", norm_num)
    return norm_num, compact


def _contains_candidate(pred_raw: str, cand_raw: str) -> bool:
    """Check if `cand_raw` appears inside `pred_raw` without false partial-number/short-word collisions."""
    cand_str = str(cand_raw).strip()
    if not cand_str:
        return False

    pred_norm, pred_compact = _normalize_for_match(pred_raw)
    cand_norm, cand_compact = _normalize_for_match(cand_str)
    if not cand_compact:
        return False

    has_cjk = bool(_CJK_RANGE_RE.search(cand_norm))
    if has_cjk:
        # Chinese / mixed CJK substring check (no whitespace required in Chinese prose!)
        return (cand_norm in pred_norm) or (cand_compact in pred_compact)

    # Pure ASCII / numeric / symbol candidate:
    # For short tokens or pure numbers (e.g. "Go", "8443", "Zig"), enforce alphanumeric boundary
    # so "Go" doesn't match "Google" and "844" doesn't match "8443".
    is_short_or_num = len(cand_compact) <= 4 or cand_compact.isdigit()
    if is_short_or_num:
        pattern = r"(?<![a-z0-9])" + re.escape(cand_norm) + r"(?![a-z0-9])"
        if re.search(pattern, pred_norm):
            return True
        if cand_compact != cand_norm:
            pattern_c = r"(?<![a-z0-9])" + re.escape(cand_compact) + r"(?![a-z0-9])"
            return bool(re.search(pattern_c, pred_norm))
        return False

    # Longer multi-char or multi-word English phrase (e.g. "PostgreSQL 17", "Blue Bottle", "release/v4.2")
    if cand_norm in pred_norm or cand_compact in pred_compact:
        return True

    # Token coverage check when minor articles/prepositions differ in multi-word expected answers
    cand_words = _WORD_OR_NUM_RE.findall(cand_norm)
    if len(cand_words) >= 2:
        pred_words = set(_WORD_OR_NUM_RE.findall(pred_norm))
        if all(w in pred_words for w in cand_words):
            return True

    return False


def _is_abstention_response(pred_raw: str) -> bool:
    pred_norm, pred_compact = _normalize_for_match(pred_raw)
    if not pred_compact:
        return True
    for pat in _ABSTENTION_PATTERNS:
        if pat in ("n/a", "unknown", "unsure"):
            if re.search(r"(?<![a-z0-9])" + re.escape(pat) + r"(?![a-z0-9])", pred_norm):
                return True
        elif pat in pred_norm:
            return True
    return False


def score_answer_text(
    pred_text: str,
    expected_answer: str,
    stale_answers: list[str] | tuple[str, ...] | None = None,
) -> dict[str, bool]:
    """Uniform EN + ZH answer evaluator shared across Zygote v0.4 and all RAG/Summary baselines.

    Returns:
        `{"correct": bool, "is_stale": bool, "abstention": bool}`
        - `correct` is True when `expected_answer` matches `pred_text`.
        - `is_stale` is True when `correct` is False AND any superseded value in `stale_answers`
          is predicted in `pred_text` (measuring stale-fact hallucination honestly).
        - `abstention` is True when `correct` is False, `is_stale` is False, and `pred_text`
          is empty or explicitly abstains (`UNKNOWN`, `不知道`, etc.).
    """
    pred = "" if pred_text is None else str(pred_text)
    expected = "" if expected_answer is None else str(expected_answer)
    stales = [str(s) for s in (stale_answers or []) if str(s).strip()]

    has_expected = _contains_candidate(pred, expected)
    has_stale = any(_contains_candidate(pred, st) for st in stales if st.strip().lower() != expected.strip().lower())

    # If the model blindly lists both the old stale value AND the new value without resolving, or predicts only expected:
    # When expected is present and not negated, count as correct unless ONLY stale is present.
    correct = bool(has_expected)
    is_stale = bool((not correct) and has_stale)
    abstention = bool((not correct) and (not is_stale) and _is_abstention_response(pred))

    return {
        "correct": correct,
        "is_stale": is_stale,
        "abstention": abstention,
    }
