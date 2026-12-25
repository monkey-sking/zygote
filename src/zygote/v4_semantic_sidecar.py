"""Zygote v0.4 Semantic Block-Sparse Living Sidecar (`COL_DIM=32`, `mx.block_masked_mm`).

Upgrades `v0.3`'s char-only `ZygoteSidecar` to solve both flaws surfaced in Step 0:
1. **True semantic generalization (paraphrases / cross-lingual EN+ZH)** via dense
   normalized embeddings from a frozen local LLM (`Qwen3-4B-4bit`), projected through
   a `block_size=32` microcolumn block-sparse Dentate-Gyrus expansion (`mx.block_masked_mm`)
   into sparse `k-WTA` cortical codes.
2. **High-capacity contradiction-safe readout (`M=30..500`)**: replaces correlated
   char-gram value codebooks with orthogonal slot readout weights (`w_fast`, `w_slow`)
   updated by zero-backprop **Gated DeltaNet-2** decoupled erase/write, prediction-error
   stiffness unlocking (`e_j^2`), and buffer-free Slow-Wave Sleep consolidation (`sleep_consolidate`).
"""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
import numpy as np

from .v4_sparse_kernel import BLOCK_SIZE

STIFFNESS_MAX = 10.0


def _kwta_l2_np(v: np.ndarray, k: int) -> np.ndarray:
    """Sparse Dentate-Gyrus winner-take-all ReLU + L2 normalization (supports signed or +k)."""
    abs_v = np.abs(v)
    if k >= len(v):
        h = v.copy()
    else:
        idx = np.argpartition(abs_v, -k)[-k:]
        h = np.zeros_like(v)
        h[idx] = v[idx]
    norm = float(np.linalg.norm(h))
    if norm < 1e-8:
        return np.zeros_like(v)
    return (h / norm).astype(np.float32)


def _kwta_l2_mx(v: mx.array, k: int) -> mx.array:
    """MLX top-k signed Winner-Take-All + L2 norm for batched cortical vectors `[B, D]`."""
    abs_v = mx.abs(v)
    th = mx.sort(abs_v, axis=-1)[:, -k : -k + 1]
    h = mx.where(abs_v >= th, v, mx.zeros_like(v))
    norm = mx.linalg.norm(h, axis=-1, keepdims=True)
    return mx.where(norm > 1e-7, h / (norm + 1e-8), mx.zeros_like(h))


class SemanticBlockSparseSidecar:
    """Zero-backprop semantic hippocampal sidecar with `COL_DIM=32` block-sparse cortex."""

    def __init__(
        self,
        emb_dim: int = 2560,
        d_cortex: int = 1024,
        max_slots: int = 640,
        k_active: int = 64,
        active_block_frac: float = 0.50,
        block_size: int = BLOCK_SIZE,
        beta_logit: float = 14.0,
        lr_write: float = 1.6,
        lr_erase: float = 1.8,
        stiff_grow: float = 1.8,
        stiff_prot: float = 2.0,
        contradiction_cos: float = 0.58,
        seed: int = 2026,
    ) -> None:
        if d_cortex % block_size != 0:
            raise ValueError(f"d_cortex ({d_cortex}) must be divisible by block_size ({block_size})")
        # Pad internal projection input dim up to a multiple of block_size so mx.block_masked_mm works cleanly
        self.emb_dim = int(emb_dim)
        self.pad_emb_dim = int(((emb_dim + block_size - 1) // block_size) * block_size)
        self.d_cortex = int(d_cortex)
        self.max_slots = int(((max_slots + block_size - 1) // block_size) * block_size)
        self.k_active = int(k_active)
        self.block_size = int(block_size)
        self.beta_logit = float(beta_logit)
        self.lr_write = float(lr_write)
        self.lr_erase = float(lr_erase)
        self.stiff_grow = float(stiff_grow)
        self.stiff_prot = float(stiff_prot)
        self.contradiction_cos = float(contradiction_cos)

        rng = np.random.default_rng(seed)

        # Block-sparse Dentate-Gyrus expansion matrix: [pad_emb_dim, d_cortex]
        n_rb = self.pad_emb_dim // block_size
        n_cb = self.d_cortex // block_size
        total_blocks = n_rb * n_cb
        n_keep = max(1, int(round(total_blocks * active_block_frac)))
        flat_bm = np.zeros(total_blocks, dtype=bool)
        flat_bm[rng.choice(total_blocks, size=n_keep, replace=False)] = True
        self.exp_block_mask_np = flat_bm.reshape(n_rb, n_cb)
        self.exp_block_mask = mx.array(self.exp_block_mask_np)
        exp_elem = np.repeat(np.repeat(self.exp_block_mask_np, block_size, axis=0), block_size, axis=1)
        scale = 1.0 / np.sqrt(float(emb_dim) * max(active_block_frac, 0.05))
        w_exp_np = rng.normal(0.0, scale, size=(self.pad_emb_dim, self.d_cortex)).astype(np.float32) * exp_elem
        self.w_exp = mx.array(w_exp_np)
        mx.eval(self.w_exp, self.exp_block_mask)

        # Dual-timescale orthogonal readout weights: [d_cortex, max_slots]
        # Note: kept dense numpy for ultra-low-latency single-row CPU/unified-mem online updates,
        # while cortical expansion runs via MLX GPU `mx.block_masked_mm`!
        self.w_fast = np.zeros((self.d_cortex, self.max_slots), dtype=np.float32)
        self.w_slow = np.zeros((self.d_cortex, self.max_slots), dtype=np.float32)
        self.stiffness = np.zeros((self.d_cortex, self.max_slots), dtype=np.float32)

        # Dynamic fact slot metadata (stores concise canonical memory string & entity hint, NO raw replay buffer!)
        self.slot_values: list[str] = []
        self.slot_texts: list[str] = []
        self.slot_entities: list[str] = []
        self.slot_steps: list[int] = []
        self.slot_active: list[bool] = []
        self.slot_key_h: np.ndarray = np.zeros((self.max_slots, self.d_cortex), dtype=np.float32)
        self.slot_emb_sum: np.ndarray = np.zeros((self.max_slots, self.emb_dim), dtype=np.float32)
        self._entity_to_slot: dict[str, int] = {}

        # Optional projection matrix for latent `input_embeddings` prefix generation
        self._prefix_proj: np.ndarray | None = None
        self.session_buffer: list[str] = []
        self.sleep_cycles = 0
        self.total_writes = 0
        self.total_overwrites = 0

    def encode_embedding(self, emb: np.ndarray) -> np.ndarray:
        """Project normalized LLM embedding through `COL_DIM=32` `mx.block_masked_mm` + `k-WTA`."""
        e = np.asarray(emb, dtype=np.float32).reshape(-1)
        if e.shape[0] != self.emb_dim:
            raise ValueError(f"Expected emb dim {self.emb_dim}, got {e.shape[0]}")
        nrm = float(np.linalg.norm(e))
        if nrm > 1e-8:
            e = e / nrm
        if self.pad_emb_dim > self.emb_dim:
            ep = np.pad(e, (0, self.pad_emb_dim - self.emb_dim))
        else:
            ep = e
        x_mx = mx.array(ep[None, :])
        z_mx = mx.block_masked_mm(x_mx, self.w_exp, block_size=self.block_size, mask_rhs=self.exp_block_mask)
        h_mx = _kwta_l2_mx(z_mx, k=self.k_active)
        mx.eval(h_mx)
        return np.array(h_mx[0], dtype=np.float32)

    def _find_contradicted_slot(self, h: np.ndarray, entity: str | None) -> tuple[int | None, float]:
        """Detect existing memory slot contradicted by incoming update (via entity OR cortical resonance)."""
        if len(self.slot_values) == 0:
            return None, 0.0
        if entity is not None and entity in self._entity_to_slot:
            sid = self._entity_to_slot[entity]
            if self.slot_active[sid]:
                sim = float(np.dot(h, self.slot_key_h[sid]))
                return sid, max(sim, 1.0)
        # Fallback when entity tag is absent: pure cortical cosine resonance!
        n_used = len(self.slot_values)
        sims = self.slot_key_h[:n_used] @ h
        for i in range(n_used):
            if not self.slot_active[i]:
                sims[i] = -1.0
        best_id = int(np.argmax(sims))
        best_sim = float(sims[best_id])
        if best_sim >= self.contradiction_cos:
            return best_id, best_sim
        return None, best_sim

    def teach(
        self,
        text: str,
        emb: np.ndarray,
        value: str | None = None,
        entity: str | None = None,
        step: int = 0,
        session_id: int = 0,
        is_update: bool | None = None,
    ) -> dict[str, Any]:
        """Zero-backprop online write with Gated DeltaNet-2 decoupled erase/write & stiffness unlock."""
        t0 = time.perf_counter()
        h = self.encode_embedding(emb)
        val_str = str(value if value is not None else text)
        ent_key = entity.strip().lower() if entity else None

        # Check if this fact updates/contradicts an existing active memory slot
        contra_id, contra_sim = self._find_contradicted_slot(h, ent_key)
        did_overwrite = False

        blended_h: np.ndarray | None = None
        if contra_id is not None and (is_update is True or (is_update is None and contra_sim >= self.contradiction_cos)):
            # Contradiction-driven reconsolidation (`e_j^2` unlock):
            # Target VALUE (`slot_values`/`slot_texts`) is 100% overwritten (0% stale),
            # while associative KEY cues blend old + new phrasings so either style routes here!
            old_h = self.slot_key_h[contra_id].copy()
            active_pre = (np.abs(old_h) > 1e-5).astype(np.float32)
            # Unlock stiffness on conflicting slot fibers
            self.stiffness[:, contra_id] *= (1.0 - 0.65 * active_pre)
            blended_h = _kwta_l2_np(0.55 * old_h + 0.45 * h, self.k_active)
            slot_id = contra_id
            did_overwrite = True
            self.total_overwrites += 1
        else:
            if len(self.slot_values) >= self.max_slots:
                # Recycle oldest low-stiffness slot if full (bounded fixed memory!)
                stiff_sums = self.stiffness.sum(axis=0)
                slot_id = int(np.argmin(stiff_sums))
                self.w_slow[:, slot_id] = 0.0
                self.w_fast[:, slot_id] = 0.0
                self.stiffness[:, slot_id] = 0.0
            else:
                slot_id = len(self.slot_values)
                self.slot_values.append(val_str)
                self.slot_texts.append(text)
                self.slot_entities.append(ent_key or "")
                self.slot_steps.append(int(step))
                self.slot_active.append(True)

        # Update canonical slot contents cleanly (for overwrite, old value is completely superseded!)
        self.slot_values[slot_id] = val_str
        self.slot_texts[slot_id] = text
        self.slot_entities[slot_id] = ent_key or ""
        self.slot_steps[slot_id] = int(step)
        self.slot_active[slot_id] = True
        self.slot_key_h[slot_id] = blended_h if blended_h is not None else h
        if ent_key is not None:
            self._entity_to_slot[ent_key] = slot_id

        # Compute local prediction across active slots
        n_used = len(self.slot_values)
        w_eff = self.w_slow[:, :n_used] + self.w_fast[:, :n_used]
        logits = (h @ w_eff) * self.beta_logit
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs)) + 1e-8

        target_oh = np.zeros(n_used, dtype=np.float32)
        target_oh[slot_id] = 1.0
        err = target_oh - probs
        erase_mask = np.maximum(0.0, -err)
        write_mask = np.maximum(0.0, err)

        # Gated DeltaNet-2 decoupled erase/write update into fast weights
        dw_write = self.lr_write * np.outer(h, write_mask)
        dw_erase = -self.lr_erase * np.outer(h, erase_mask)
        self.w_fast[:, :n_used] = np.clip(self.w_fast[:, :n_used] + dw_write + dw_erase, -3.5, 3.5)

        # If direct contradiction occurred, blend old key link + write crisp new key link onto slow weights
        if did_overwrite:
            self.w_slow[:, slot_id] = np.clip(0.75 * self.w_slow[:, slot_id] + 1.05 * h, -3.5, 3.5)
            self.w_fast[:, slot_id] = 0.0

        self.session_buffer.append(text)
        self.total_writes += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "slot_id": int(slot_id),
            "overwrote": did_overwrite,
            "contra_sim": round(contra_sim, 4),
            "write_ms": round(dt_ms, 4),
        }

    def retrieve(self, query_emb: np.ndarray, top_k: int = 4) -> list[dict[str, Any]]:
        """Read-only cortical resonance readout (zero mutation, immune to query pollution!)."""
        n_used = len(self.slot_values)
        if n_used == 0:
            return []
        h = self.encode_embedding(query_emb)
        w_eff = self.w_slow[:, :n_used] + self.w_fast[:, :n_used]
        raw_scores = h @ w_eff
        # Blend lightly with exact normalized key resonance for crisp top-k paraphrase ordering
        key_sims = self.slot_key_h[:n_used] @ h
        scores = 0.65 * raw_scores + 0.35 * key_sims
        k = min(int(top_k), n_used)
        order = np.argsort(scores)[::-1][:k]
        out: list[dict[str, Any]] = []
        for sid in order:
            if not self.slot_active[int(sid)]:
                continue
            out.append(
                {
                    "slot_id": int(sid),
                    "text": self.slot_texts[int(sid)],
                    "value": self.slot_values[int(sid)],
                    "entity": self.slot_entities[int(sid)],
                    "step": int(self.slot_steps[int(sid)]),
                    "score": round(float(scores[int(sid)]), 4),
                    "syn_score": round(float(raw_scores[int(sid)]), 4),
                    "key_sim": round(float(key_sims[int(sid)]), 4),
                }
            )
        return out

    def wipe_session(self) -> None:
        """Clear transient session working buffer while preserving fast/slow synapses."""
        self.session_buffer.clear()

    def sleep_consolidate(self, fast_clear: float = 0.90) -> dict[str, float]:
        """Buffer-free Slow-Wave Sleep stiffness-shielded `fast -> slow` consolidation + SHY clear."""
        n_used = len(self.slot_values)
        if n_used == 0:
            return {"fast_norm_before": 0.0, "fast_norm_after": 0.0, "slow_norm_after": 0.0, "mean_stiffness": 0.0}

        wf = self.w_fast[:, :n_used]
        ws = self.w_slow[:, :n_used]
        st = self.stiffness[:, :n_used]
        fn_before = float(np.linalg.norm(wf))
        if fn_before < 1e-6:
            return {
                "fast_norm_before": 0.0,
                "fast_norm_after": 0.0,
                "slow_norm_after": float(np.linalg.norm(ws)),
                "mean_stiffness": float(st.mean()),
            }

        shield = np.exp(-self.stiff_prot * (st / 2.5))
        ws_next = np.clip(ws + wf * shield, -3.5, 3.5) * 0.996
        st_next = np.clip(st + np.abs(wf) * self.stiff_grow, 0.0, STIFFNESS_MAX)
        wf_next = wf * (1.0 - float(fast_clear))

        self.w_slow[:, :n_used] = ws_next
        self.stiffness[:, :n_used] = st_next
        self.w_fast[:, :n_used] = wf_next
        self.sleep_cycles += 1
        return {
            "fast_norm_before": round(fn_before, 4),
            "fast_norm_after": round(float(np.linalg.norm(wf_next)), 4),
            "slow_norm_after": round(float(np.linalg.norm(ws_next)), 4),
            "mean_stiffness": round(float(st_next.mean()), 5),
        }

    def build_latent_prefix(
        self,
        query_emb: np.ndarray,
        hidden_dim: int,
        n_prefix: int = 4,
        prefix_scale: float = 0.05,
    ) -> mx.array:
        """Project retrieved cortical memory state into `[1, n_prefix, hidden_dim]` prefix embeddings."""
        if self._prefix_proj is None or self._prefix_proj.shape != (self.d_cortex, n_prefix * hidden_dim):
            rng = np.random.default_rng(777)
            scale = prefix_scale / np.sqrt(float(self.d_cortex))
            self._prefix_proj = rng.normal(0.0, scale, size=(self.d_cortex, n_prefix * hidden_dim)).astype(np.float32)

        top = self.retrieve(query_emb, top_k=2)
        if not top:
            h_mem = np.zeros(self.d_cortex, dtype=np.float32)
        else:
            h_mem = self.slot_key_h[top[0]["slot_id"]]
        pref = (h_mem @ self._prefix_proj).reshape(1, n_prefix, hidden_dim).astype(np.float32)
        return mx.array(pref)

    def memory_footprint_bytes(self) -> int:
        """Total logical memory footprint (block-sparse expansion + dual readout + slot text metadata)."""
        exp_active = int(self.exp_block_mask_np.sum()) * self.block_size * self.block_size * 4
        exp_mask = self.exp_block_mask_np.nbytes
        n_used = max(len(self.slot_values), 1)
        readout_bytes = (
            self.w_fast[:, :n_used].nbytes
            + self.w_slow[:, :n_used].nbytes
            + self.stiffness[:, :n_used].nbytes
        )
        key_bytes = self.slot_key_h[:n_used].nbytes
        text_bytes = sum(len(t.encode("utf-8")) for t in self.slot_texts) + sum(len(v.encode("utf-8")) for v in self.slot_values)
        return int(exp_active + exp_mask + readout_bytes + key_bytes + text_bytes)
