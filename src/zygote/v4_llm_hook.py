"""Zero-intrusion `mlx-lm` Qwen3-4B-4bit hook (`embed_text`, `generate_answer`, `input_embeddings` prefix)."""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
import numpy as np


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def center_bilingual_embeddings(texts: list[str], embs: list[np.ndarray]) -> list[np.ndarray]:
    """Per-language mean-centering (`All-but-the-Top`) to remove causal-LLM anisotropy."""
    if len(embs) < 4:
        return embs
    arr = np.stack(embs, axis=0).astype(np.float32)
    is_zh = np.asarray([_has_cjk(t) for t in texts], dtype=bool)
    out = arr.copy()
    for mask in (~is_zh, is_zh):
        if int(mask.sum()) >= 2:
            out[mask] = out[mask] - out[mask].mean(axis=0, keepdims=True)
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return [out[i] for i in range(out.shape[0])]


class Qwen3Hook:
    """Thin wrapper over frozen local `mlx-lm` Qwen3/Llama model (zero source edits to `mlx-lm`)."""

    def __init__(self, model_id: str = "mlx-community/Qwen3-4B-4bit") -> None:
        from mlx_lm import load

        self.model_id = model_id
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model_id)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.hidden_dim = int(self.model.args.hidden_size)
        self._emb_cache: dict[str, np.ndarray] = {}

    def embed_text(self, text: str, max_len: int = 192, use_cache: bool = True, raw: bool = False) -> np.ndarray:
        """Extract bilingual `PromptEOL` hidden-state embedding via one frozen forward pass."""
        cache_key = f"{int(raw)}:{text}"
        if use_cache and cache_key in self._emb_cache:
            return self._emb_cache[cache_key]
        if _has_cjk(text):
            prompt = f'用一句话概括这句话讨论的主题对象："{text}"\n主题对象：'
        else:
            prompt = f'Extract the core topic of this message in one word: "{text}"\nTopic:'
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not ids:
            ids = [self.tokenizer.eos_token_id or 0]
        if len(ids) > max_len:
            ids = ids[:max_len]
        x = mx.array(np.asarray([ids], dtype=np.int32))
        h = self.model.model(x)  # [1, T, hidden_dim]
        vec = h[0, -1, :].astype(mx.float32)
        if not raw:
            vec = vec / (mx.linalg.norm(vec) + 1e-8)
        mx.eval(vec)
        out = np.array(vec, dtype=np.float32)
        if use_cache:
            self._emb_cache[cache_key] = out
        return out

    def probe_input_embeddings_prefix(
        self,
        prompt: str,
        prefix_embeddings: mx.array,
        max_new_tokens: int = 16,
    ) -> dict[str, Any]:
        """Verify zero-intrusion native `input_embeddings` latent prefix injection on `Qwen3Model`."""
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        x = mx.array(np.asarray([ids], dtype=np.int32))
        tok_emb = self.model.model.embed_tokens(x)  # [1, T, H]
        pref = prefix_embeddings.astype(tok_emb.dtype)
        combined = mx.concatenate([pref, tok_emb], axis=1)  # [1, K+T, H]

        t0 = time.perf_counter()
        # Run full forward with native `input_embeddings` parameter (no KV-cache mutation outside)
        logits_pref = self.model(x, input_embeddings=combined)
        logits_base = self.model(x)
        mx.eval(logits_pref, logits_base)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        lp = logits_pref[0, -1, :].astype(mx.float32)
        lb = logits_base[0, -1, :].astype(mx.float32)
        pp = mx.softmax(lp, axis=-1)
        pb = mx.softmax(lb, axis=-1)
        cos = float(mx.sum(pp * pb) / (mx.linalg.norm(pp) * mx.linalg.norm(pb) + 1e-8))
        top_diff = float(mx.max(mx.abs(lp - lb)).item())

        # Greedy decode a few tokens to verify clean non-NaN language generation
        gen_ids: list[int] = []
        cur_emb = combined
        for _ in range(max_new_tokens):
            lg = self.model(x, input_embeddings=cur_emb)
            nxt = int(mx.argmax(lg[0, -1, :]).item())
            if nxt == self.tokenizer.eos_token_id:
                break
            gen_ids.append(nxt)
            nxt_emb = self.model.model.embed_tokens(mx.array([[nxt]], dtype=mx.int32))
            cur_emb = mx.concatenate([cur_emb, nxt_emb], axis=1)
        return {
            "prefix_shape": list(pref.shape),
            "logit_max_abs_diff": round(top_diff, 4),
            "prob_cosine_vs_base": round(cos, 4),
            "generated": self.tokenizer.decode(gen_ids).strip(),
            "latency_ms": round(dt_ms, 2),
        }

    def generate_answer(
        self,
        question: str,
        context_snippets: list[str] | None = None,
        max_tokens: int = 24,
    ) -> tuple[str, float]:
        """Greedy zero-temperature answer generation shared across all showdown baselines."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        if context_snippets:
            ctx = "\n".join(f"- {s}" for s in context_snippets)
            user_msg = (
                f"Known facts (if multiple versions conflict, trust the most recent update):\n{ctx}\n\n"
                f"Question: {question}\n"
                "Answer concisely with ONLY the direct answer (no explanation, no thinking tags)."
            )
        else:
            user_msg = (
                f"Question: {question}\n"
                "Answer concisely if known, or say UNKNOWN if not known."
            )

        messages = [{"role": "user", "content": user_msg}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        t0 = time.perf_counter()
        text = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Strip any accidental <think>...</think> wrappers if model ignores enable_thinking=False
        clean = text.strip()
        if "</think>" in clean:
            clean = clean.split("</think>")[-1].strip()
        return clean, dt_ms
