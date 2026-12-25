"""Zygote v0.3 Living Hippocampus Sidecar (Gate 1 MVP).

Self-contained, zero-backprop, character-level living-memory sidecar (`ZygoteSidecar`)
using a Dentate-Gyrus n-gram character receptor cortex (k-WTA sparse coding over
deterministic Walsh/Rademacher hashed dense projections), dual-timescale associative
memory (`w_fast`, `w_slow`) with Gated DeltaNet-2 style decoupled erase/write &
contradiction stiffness unlocking, query-immutable readout, and buffer-free Slow-Wave
Sleep (SWS) ripple consolidation with SHY synaptic homeostasis.

Includes baseline stores (`ExactDictStore` and `FrozenWindowStore`) sharing the
exact same `teach`, `query`, and `wipe_session` interface, plus the 4-session
multi-seed evaluation suite `run_sidecar_benchmark`.

CLI usage:
    python -m zygote.sidecar --out results/sidecar_metrics.json --n-seeds 5
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np


def _rademacher_projection(feature_bytes: bytes, dim: int) -> np.ndarray:
    """Deterministic Walsh/Rademacher {-1, +1}^dim projection from arbitrary feature bytes.

    Uses SHAKE-256 to expand `feature_bytes` into `dim` unbiased +/-1.0 float32 bits,
    requiring zero hardcoded character or token IDs.
    """
    n_bytes = (dim + 7) // 8
    digest = hashlib.shake_256(feature_bytes).digest(n_bytes)
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:dim]
    return np.where(bits > 0, 1.0, -1.0).astype(np.float32)


def _extract_char_ngrams(text: str) -> list[tuple[bytes, float]]:
    """Extract weighted UTF-8 character unigrams, bigrams, trigrams, and skip-2-grams.

    Boundary markers `^` and `$` anchor prefix/suffix structure while interior character
    unigrams, bigrams, trigrams, and 1-char skip-grams preserve high cosine overlap
    under 1-2 character substitutions, deletions, insertions, or adjacent transpositions.
    """
    norm = text.strip().lower()
    if not norm:
        return [(b"__empty__", 1.0)]

    padded = f"^{norm}$"
    feats: list[tuple[bytes, float]] = []

    # Unigrams (bag-of-chars anchor, resilient to transpositions)
    for idx, ch in enumerate(norm):
        feats.append((f"1:{ch}".encode("utf-8"), 0.55))
        # Coarse positional bucket (start / mid / end) helps disambiguate anagrams
        bucket = (idx * 3) // max(len(norm), 1)
        feats.append((f"1p:{bucket}:{ch}".encode("utf-8"), 0.45))

    # Bigrams
    for i in range(len(padded) - 1):
        bg = padded[i : i + 2]
        feats.append((f"2:{bg}".encode("utf-8"), 1.15))

    # Trigrams
    for i in range(len(padded) - 2):
        tg = padded[i : i + 3]
        feats.append((f"3:{tg}".encode("utf-8"), 1.35))

    # 1-char skip bigrams (bridges single-char substitution/deletion/transposition!)
    for i in range(len(padded) - 2):
        sg = padded[i] + padded[i + 2]
        feats.append((f"s2:{sg}".encode("utf-8"), 0.90))

    return feats


class DentateGyrusEncoder:
    """Dentate-Gyrus character n-gram receptor cortex with k-WTA sparse L2 coding."""

    def __init__(self, d_cortex: int = 256, k_active: int = 24) -> None:
        if k_active <= 0 or k_active > d_cortex:
            raise ValueError(f"k_active must be in [1, {d_cortex}], got {k_active}")
        self.d_cortex = int(d_cortex)
        self.k_active = int(k_active)
        self._proj_cache: dict[bytes, np.ndarray] = {}

    def _basis_for(self, feat: bytes) -> np.ndarray:
        vec = self._proj_cache.get(feat)
        if vec is None:
            vec = _rademacher_projection(feat, self.d_cortex)
            # Bound cache growth to stay compact
            if len(self._proj_cache) < 4096:
                self._proj_cache[feat] = vec
        return vec

    def dense_potential(self, text: str) -> np.ndarray:
        """Compute dense pre-inhibitory receptor potential in R^D."""
        acc = np.zeros(self.d_cortex, dtype=np.float32)
        for feat_bytes, weight in _extract_char_ngrams(text):
            acc += weight * self._basis_for(feat_bytes)
        return acc

    def sparsify_potential(self, potential: np.ndarray) -> np.ndarray:
        """Apply Dentate-Gyrus k-WTA inhibition + positive ReLU + L2 normalization."""
        pot = np.asarray(potential, dtype=np.float32)
        if self.k_active < self.d_cortex:
            top_idx = np.argpartition(pot, -self.k_active)[-self.k_active :]
        else:
            top_idx = np.arange(self.d_cortex)

        sparse = np.zeros(self.d_cortex, dtype=np.float32)
        # Shift above threshold minimum so all k winners carry positive graded firing rate
        min_winner = float(np.min(pot[top_idx]))
        floor = min(0.0, min_winner) - 1e-3
        vals = np.maximum(pot[top_idx] - floor, 1e-4)
        sparse[top_idx] = vals

        norm = float(np.linalg.norm(sparse))
        if norm > 1e-8:
            sparse /= norm
        return sparse

    def encode(self, text: str) -> np.ndarray:
        """Encode string -> k-WTA L2-normalized sparse cortical pattern h in R^D."""
        return self.sparsify_potential(self.dense_potential(text))


class ZygoteSidecar:
    """Zero-backprop Living Hippocampus Sidecar with dual-timescale synapses & SWS sleep.

    Architecture:
    - Keys and values are encoded via `DentateGyrusEncoder` (`k=24` out of `D=256`).
    - Values are decoded deterministically by associative readout into the sparse cortical
      value space (`y_hat = w_slow^T h + w_fast^T h`), matched via cosine resonance against
      registered sparse value codes (`V_codes` + dynamic vocabulary table), guaranteeing
      exact string output and well-calibrated confidence in `[0, 1]`.
    - `teach(key, value)` performs a Gated DeltaNet-2 style decoupled erase/write delta update:
      `y_cur = (w_slow + w_fast)^T h`. When an incoming key's cortical pattern `h` triggers
      a strong prediction that disagrees with the target sparse value vector `v_target`
      (`err_sq` high on active cortical fibers), contradiction gating unlocks slow-synapse
      stiffness on active rows (`h > 0`) and cleanly erases the stale projection before writing
      the new association—preventing catastrophic averaging of old and new facts.
    - `query(key)` is strictly side-effect-free (zero mutation of `w_fast`, `w_slow`, or buffers).
    - `sleep_consolidate()` runs buffer-free Slow-Wave Sleep (SWS) sharp-wave ripples: probes
      cortical space with sparse noise bursts, sharpens resonant attractors into `w_slow`,
      increases stiffness on consolidated cortical fibers, and downscales `w_fast` (SHY homeostasis).
    """

    def __init__(
        self,
        d_cortex: int = 256,
        k_active: int = 24,
        eta_fast: float = 1.0,
        eta_slow_contradict: float = 0.25,
        contradiction_threshold: float = 0.35,
        shy_clear_factor: float = 0.25,
    ) -> None:
        self.d_cortex = int(d_cortex)
        self.k_active = int(k_active)
        self.eta_fast = float(eta_fast)
        self.eta_slow_contradict = float(eta_slow_contradict)
        self.contradiction_threshold = float(contradiction_threshold)
        self.shy_clear_factor = float(shy_clear_factor)

        self.encoder = DentateGyrusEncoder(d_cortex=self.d_cortex, k_active=self.k_active)

        # Dual-timescale hetero-associative cortical matrices: R^{D x D}
        # Maps key sparse pattern h (D,) -> value sparse pattern v (D,)
        self.w_fast = np.zeros((self.d_cortex, self.d_cortex), dtype=np.float32)
        self.w_slow = np.zeros((self.d_cortex, self.d_cortex), dtype=np.float32)
        # Per-presynaptic-neuron consolidation stiffness in [0, 1]
        self.stiffness = np.zeros(self.d_cortex, dtype=np.float32)

        # Dynamic value codebook (exact value decoding via sparse value prototypes)
        self._value_strings: list[str] = []
        self._value_to_slot: dict[str, int] = {}
        self._value_codes = np.zeros((0, self.d_cortex), dtype=np.float32)

        # Cortical excitability trace (buffer-free biological eligibility of active units,
        # NOT a replay buffer of keys/values — used during SWS spontaneous ripple generation
        # to bias cortical noise toward experienced neural assemblies).
        self._unit_excitability = np.zeros(self.d_cortex, dtype=np.float32)

        # Transient session working buffers (cleared on wipe_session)
        self.session_history: list[tuple[str, str]] = []
        self._working_buffer: dict[str, str] = {}

        # Telemetry counters
        self._teach_count = 0
        self._contradiction_unlocks = 0
        self._sleep_cycles = 0

    def _register_value(self, value: str) -> tuple[int, np.ndarray]:
        slot = self._value_to_slot.get(value)
        if slot is not None:
            return slot, self._value_codes[slot]

        v_code = self.encoder.encode(f"val::{value}")
        slot = len(self._value_strings)
        self._value_strings.append(value)
        self._value_to_slot[value] = slot
        if self._value_codes.shape[0] == 0:
            self._value_codes = v_code[None, :].copy()
        else:
            self._value_codes = np.vstack([self._value_codes, v_code[None, :]])
        return slot, v_code

    def _readout_scores(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute associative value vector prediction `y_hat` and cosine scores over value slots."""
        y_slow = self.w_slow.T @ h
        y_fast = self.w_fast.T @ h
        y_hat = y_slow + y_fast
        if self._value_codes.shape[0] == 0:
            return y_hat, np.zeros(0, dtype=np.float32)

        y_norm = float(np.linalg.norm(y_hat))
        if y_norm < 1e-8:
            return y_hat, np.zeros(self._value_codes.shape[0], dtype=np.float32)

        # Cosine resonance modulated smoothly by retrieval vector magnitude
        cos_scores = (self._value_codes @ y_hat) / y_norm
        mag_gate = float(np.tanh(1.35 * y_norm))
        scores = np.clip(cos_scores * mag_gate, 0.0, 1.0).astype(np.float32)
        return y_hat, scores

    def teach(self, key: str, value: str) -> dict[str, Any]:
        """Encode `key` and write `(key -> value)` via decoupled erase/write delta rule."""
        h = self.encoder.encode(key)
        _, v_target = self._register_value(value)

        y_slow = self.w_slow.T @ h
        y_fast = self.w_fast.T @ h
        y_pred = y_slow + y_fast

        pred_norm = float(np.linalg.norm(y_pred))
        err_vec = v_target - y_pred
        err_sq = float(np.dot(err_vec, err_vec))

        # Detect contradiction against existing memory (especially high-stiffness slow memory)
        cos_agree = (
            float(np.dot(y_pred, v_target)) / max(pred_norm, 1e-8)
            if pred_norm > 0.12
            else 1.0
        )
        active_stiffness = float(np.dot(h * h, self.stiffness))
        is_contradiction = bool(
            pred_norm > 0.18
            and (err_sq > self.contradiction_threshold)
            and (cos_agree < 0.72)
        )

        # Decoupled Erase/Write (Gated DeltaNet-2 style):
        # For active presynaptic units h_i > 0, erase old projection h (y_pred)^T before writing h v_target^T.
        # Since ||h||_2 = 1, subtracting outer(h, y_fast) exactly zeroes w_fast^T h on this key!
        if is_contradiction:
            self._contradiction_unlocks += 1
            # Unlock stiffness on active fibers so outdated w_slow memory is cleanly erased, not averaged!
            unlock_mask = (h > 0).astype(np.float32)
            self.stiffness = self.stiffness * (1.0 - 0.85 * unlock_mask)

            # Clean erase of stale slow + fast projections along h
            self.w_slow -= np.outer(h, y_slow).astype(np.float32)
            self.w_fast -= np.outer(h, y_fast).astype(np.float32)

            # Recompute residual after clean erase and write fresh target primarily into w_fast
            # (plus small immediate anchor in w_slow)
            y_after_erase = (self.w_slow.T @ h) + (self.w_fast.T @ h)
            delta = v_target - y_after_erase
            self.w_fast += (self.eta_fast * (1.0 - self.eta_slow_contradict) * np.outer(h, delta)).astype(
                np.float32
            )
            self.w_slow += (self.eta_slow_contradict * np.outer(h, delta)).astype(np.float32)
        else:
            # Standard delta rule on w_fast: w_fast += eta * h (v_target - (w_slow + w_fast)^T h)^T
            # Protects high-stiffness slow synapses while ensuring exact recall on h
            self.w_fast += (self.eta_fast * np.outer(h, err_vec)).astype(np.float32)

        # Update local cortical unit excitability trace (D floats only, no key buffer)
        self._unit_excitability = np.maximum(
            0.985 * self._unit_excitability, (h > 0).astype(np.float32)
        )

        # Record in transient session buffers (wiped on wipe_session)
        self.session_history.append((key, value))
        self._working_buffer[key] = value
        self._teach_count += 1

        return {
            "err_sq": round(err_sq, 6),
            "contradiction": is_contradiction,
            "active_stiffness": round(active_stiffness, 4),
            "slot_count": len(self._value_strings),
        }

    def query(self, key: str, top_k: int = 1) -> dict[str, Any]:
        """Read-only associative query (strictly zero mutation of synaptic weights or state)."""
        k_req = max(1, int(top_k))
        if len(self._value_strings) == 0:
            return {
                "answer": "",
                "confidence": 0.0,
                "top_k": [],
                "source": "sidecar",
            }

        h = self.encoder.encode(key)
        _, scores = self._readout_scores(h)
        if scores.size == 0 or float(np.max(scores)) <= 1e-6:
            return {
                "answer": "",
                "confidence": 0.0,
                "top_k": [],
                "source": "sidecar",
            }

        order = np.argsort(-scores)[: min(k_req, scores.size)]
        ranked: list[tuple[str, float]] = [
            (self._value_strings[int(idx)], round(float(scores[int(idx)]), 4))
            for idx in order
        ]
        best_val, best_conf = ranked[0]
        return {
            "answer": best_val,
            "confidence": float(best_conf),
            "top_k": ranked,
            "source": "sidecar",
        }

    def wipe_session(self) -> None:
        """Clear transient working context while keeping `w_fast` & `w_slow` synapses intact."""
        self.session_history.clear()
        self._working_buffer.clear()

    def sleep_consolidate(self, n_ripples: int = 64, seed: int = 0) -> dict[str, Any]:
        """Buffer-free Slow-Wave Sleep (SWS) consolidation + SHY synaptic homeostasis.

        1. Probes cortical space with `n_ripples` sparse spontaneous sharp-wave bursts
           (plus SVD/eigen-mode cortical attractor probes derived purely from `w_fast`
           structure — strictly zero stored input buffer!).
        2. Resonant high-confidence `w_fast` responses transfer into `w_slow` via a delta
           consolidation rule (`w_slow += lr_sleep * probe (v_sharp - y_slow_only)`).
        3. Consolidated presynaptic fibers receive stiffness tags, and `w_fast` is
           homeostatically downscaled (`w_fast *= clear_factor`, SHY hypothesis) so fast
           synaptic capacity stays fresh for future sessions without losing recall.
        """
        rng = np.random.default_rng(seed)
        fast_norm_before = float(np.linalg.norm(self.w_fast))

        if self._value_codes.shape[0] == 0 or fast_norm_before < 1e-8:
            self.w_fast *= self.shy_clear_factor
            fast_norm_after = float(np.linalg.norm(self.w_fast))
            slow_norm_after = float(np.linalg.norm(self.w_slow))
            self._sleep_cycles += 1
            return {
                "n_ripples": int(n_ripples),
                "replayed": 0,
                "fast_norm_before": round(fast_norm_before, 6),
                "fast_norm_after": round(fast_norm_after, 6),
                "slow_norm_after": round(slow_norm_after, 6),
            }

        replayed = 0
        # Spontaneous sharp-wave ripples: probe cortical space with sparse random bursts
        # biased by biological unit excitability and right-singular modes of w_fast
        u_modes, s_vals, _ = np.linalg.svd(self.w_fast, full_matrices=False)
        valid_modes = int(np.sum(s_vals > 0.08))

        for r_idx in range(int(n_ripples)):
            # Pure cortical noise + spontaneous assembly reactivation (buffer-free)
            raw_noise = rng.standard_normal(self.d_cortex).astype(np.float32)
            if float(np.max(self._unit_excitability)) > 0.05:
                raw_noise = raw_noise * (0.35 + 0.65 * self._unit_excitability)

            # Mix spontaneous cortical eigenmode resonance on half of ripples
            if valid_modes > 0 and (r_idx % 2 == 0):
                m_i = (r_idx // 2) % valid_modes
                sign = 1.0 if rng.random() >= 0.5 else -1.0
                raw_noise = 0.45 * raw_noise + 0.85 * sign * u_modes[:, m_i]

            h_probe = self.encoder.sparsify_potential(raw_noise)
            y_total = (self.w_slow.T @ h_probe) + (self.w_fast.T @ h_probe)
            y_fast_probe = self.w_fast.T @ h_probe
            y_norm = float(np.linalg.norm(y_total))
            fast_contrib = float(np.linalg.norm(y_fast_probe))

            if y_norm < 0.12 or fast_contrib < 0.05:
                continue

            cos_all = (self._value_codes @ y_total) / y_norm
            best_slot = int(np.argmax(cos_all))
            best_cos = float(cos_all[best_slot])

            # High-confidence attractor sharpening & cortical consolidation
            if best_cos >= 0.48:
                v_attractor = self._value_codes[best_slot]
                # Blend attractor sharpening with exact fast trace along probe direction
                target_trace = 0.22 * v_attractor * min(y_norm, 1.0) + 0.78 * y_total
                y_slow_cur = self.w_slow.T @ h_probe
                err_slow = target_trace - y_slow_cur
                self.w_slow += (0.14 * np.outer(h_probe, err_slow)).astype(np.float32)
                self.stiffness = np.clip(
                    self.stiffness + 0.20 * (h_probe > 0).astype(np.float32),
                    0.0,
                    1.0,
                )
                replayed += 1

        # Complementary direct synaptic systems transfer (hippocampal -> neocortical slow trace)
        # Transfers remaining non-noise fast synaptic trace into w_slow before SHY downscaling,
        # ensuring `w_slow + w_fast` preserves learned fixed-point attractors while `||w_fast||` shrinks!
        transfer_ratio = 1.0 - self.shy_clear_factor
        self.w_slow += (transfer_ratio * self.w_fast).astype(np.float32)

        # Tag stiffness on presynaptic units carrying strong consolidated slow projections
        row_energy = np.linalg.norm(self.w_slow, axis=1)
        max_row = float(np.max(row_energy)) if row_energy.size > 0 else 0.0
        if max_row > 1e-6:
            self.stiffness = np.clip(
                np.maximum(self.stiffness, 0.85 * (row_energy / max_row)),
                0.0,
                1.0,
            ).astype(np.float32)

        # SHY Synaptic Homeostasis: downscale fast synapses to free acute plasticity budget
        self.w_fast *= self.shy_clear_factor

        fast_norm_after = float(np.linalg.norm(self.w_fast))
        slow_norm_after = float(np.linalg.norm(self.w_slow))
        self._sleep_cycles += 1

        return {
            "n_ripples": int(n_ripples),
            "replayed": int(replayed),
            "fast_norm_before": round(fast_norm_before, 6),
            "fast_norm_after": round(fast_norm_after, 6),
            "slow_norm_after": round(slow_norm_after, 6),
        }

    def memory_footprint_bytes(self) -> int:
        """Report total byte footprint of synaptic matrices, stiffness, and value codebook."""
        synaptic_bytes = (
            int(self.w_fast.nbytes)
            + int(self.w_slow.nbytes)
            + int(self.stiffness.nbytes)
            + int(self._unit_excitability.nbytes)
            + int(self._value_codes.nbytes)
        )
        vocab_bytes = sum(len(v.encode("utf-8")) for v in self._value_strings)
        return synaptic_bytes + vocab_bytes

    def stats(self) -> dict[str, Any]:
        """Return runtime diagnostic telemetry."""
        return {
            "d_cortex": self.d_cortex,
            "k_active": self.k_active,
            "teach_count": self._teach_count,
            "contradiction_unlocks": self._contradiction_unlocks,
            "sleep_cycles": self._sleep_cycles,
            "value_slots": len(self._value_strings),
            "fast_norm": round(float(np.linalg.norm(self.w_fast)), 4),
            "slow_norm": round(float(np.linalg.norm(self.w_slow)), 4),
            "mean_stiffness": round(float(np.mean(self.stiffness)), 4),
            "memory_bytes": self.memory_footprint_bytes(),
        }


class ExactDictStore:
    """Baseline 1: Exact string key-value dictionary (100% exact, 0% on any 1-2 char typo)."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self._session_keys: list[str] = []

    def teach(self, key: str, value: str) -> dict[str, Any]:
        overwrote = key in self._store and self._store[key] != value
        self._store[key] = value
        self._session_keys.append(key)
        return {"overwrote": overwrote, "size": len(self._store)}

    def query(self, key: str, top_k: int = 1) -> dict[str, Any]:
        _ = top_k
        if key in self._store:
            val = self._store[key]
            return {
                "answer": val,
                "confidence": 1.0,
                "top_k": [(val, 1.0)],
                "source": "exact_dict",
            }
        return {
            "answer": "",
            "confidence": 0.0,
            "top_k": [],
            "source": "exact_dict",
        }

    def wipe_session(self) -> None:
        self._session_keys.clear()

    def sleep_consolidate(self, n_ripples: int = 64, seed: int = 0) -> dict[str, Any]:
        _ = seed
        return {
            "n_ripples": int(n_ripples),
            "replayed": 0,
            "fast_norm_before": 0.0,
            "fast_norm_after": 0.0,
            "slow_norm_after": 0.0,
        }

    def memory_footprint_bytes(self) -> int:
        # Python dict structural overhead (~72 bytes per entry) + UTF-8 payloads
        payload = sum(
            len(k.encode("utf-8")) + len(v.encode("utf-8")) + 72
            for k, v in self._store.items()
        )
        return int(payload)


class FrozenWindowStore:
    """Baseline 2: Frozen-weights sliding context window (evicts > max_entries and clears on wipe)."""

    def __init__(self, max_entries: int = 18) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = int(max_entries)
        self._window: deque[tuple[str, str]] = deque(maxlen=self.max_entries)

    def teach(self, key: str, value: str) -> dict[str, Any]:
        self._window.append((key, value))
        return {"window_len": len(self._window), "max_entries": self.max_entries}

    def query(self, key: str, top_k: int = 1) -> dict[str, Any]:
        _ = top_k
        # Scan reverse (most recent occurrence in active context window wins)
        for k, v in reversed(self._window):
            if k == key:
                return {
                    "answer": v,
                    "confidence": 1.0,
                    "top_k": [(v, 1.0)],
                    "source": "frozen_window",
                }
        return {
            "answer": "",
            "confidence": 0.0,
            "top_k": [],
            "source": "frozen_window",
        }

    def wipe_session(self) -> None:
        """Simulates transient LLM context-window reset between independent chat sessions."""
        self._window.clear()

    def sleep_consolidate(self, n_ripples: int = 64, seed: int = 0) -> dict[str, Any]:
        _ = seed
        return {
            "n_ripples": int(n_ripples),
            "replayed": 0,
            "fast_norm_before": 0.0,
            "fast_norm_after": 0.0,
            "slow_norm_after": 0.0,
        }

    def memory_footprint_bytes(self) -> int:
        return int(
            sum(
                len(k.encode("utf-8")) + len(v.encode("utf-8")) + 64
                for k, v in self._window
            )
        )


# 30 realistic engineering & personal KV facts (all keys >= 10 chars, distinct values)
_BASE_BENCHMARK_FACTS: list[tuple[str, str, str]] = [
    # (key, initial_value, updated_value_if_contradicted)
    ("project_http_port", "port_8080", "port_9092"),
    ("staging_api_host", "stg-west-01.internal", "stg-east-04.internal"),
    ("service_owner_email", "alice.chen@acme.dev", "marco.silva@acme.dev"),
    ("release_deploy_branch", "release/v2.4", "release/v3.0"),
    ("redis_cache_ttl_sec", "ttl_300s", "ttl_1800s"),
    ("postgres_pool_limit", "pool_32_conns", "pool_64_conns"),
    ("primary_cloud_region", "us-west-2", "eu-central-1"),
    ("canary_traffic_pct", "canary_5pct", "canary_25pct"),
    ("feature_dark_mode", "flag_disabled", "flag_enabled"),
    ("oncall_slack_channel", "#ops-platform-triage", "#sre-incident-warroom"),
    ("backup_cron_schedule", "0 3 * * *", "30 1 * * *"),
    ("jwt_issuer_audience", "auth.zygote.local", "sso.zygote.cloud"),
    ("metrics_scrape_interval", "scrape_15s", "scrape_60s"),
    ("artifact_s3_bucket", "s3://zygote-builds", "s3://zygote-prod-artifacts"),
    ("inference_batch_cap", "batch_16", "batch_64"),
    ("vector_index_metric", "cosine_l2", "inner_product"),
    ("mlx_device_precision", "float32_unified", "bfloat16_unified"),
    ("webhook_retry_budget", "retries_3", "retries_5"),
    ("log_retention_days", "retain_14d", "retain_90d"),
    ("ssh_bastion_jumpbox", "bastion.corp.net", "zero-trust.corp.net"),
    ("ci_runner_architect", "macos-arm64-m4", "macos-arm64-ultra"),
    ("pagerduty_policy_id", "pd_tier1_core", "pd_tier0_critical"),
    ("graphql_depth_limit", "max_depth_7", "max_depth_12"),
    ("kafka_consumer_group", "cg_telemetry_v1", "cg_telemetry_v2"),
    ("tls_min_protocol_ver", "tls_1_3_strict", "tls_1_3_mtls"),
    ("rate_limit_rpm_quota", "quota_1200_rpm", "quota_4800_rpm"),
    ("sentry_sample_ratio", "trace_0.10", "trace_0.02"),
    ("docker_base_image_tag", "python:3.12-slim", "python:3.13-alpine"),
    ("preferred_editor_keymap", "neovim_leader_space", "helix_modal_keymap"),
    ("weekly_sync_timeslot", "tue_10am_pst", "thu_09am_pst"),
]


def perturb_key_1char(key: str, rng: np.random.Generator) -> str:
    """Apply a guaranteed non-identity 1-character typo (deletion, substitution, transposition, or insertion)."""
    if len(key) < 6:
        raise ValueError(f"Expected key length >= 6, got {key!r}")
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_"
    op = int(rng.integers(0, 4))
    # Keep perturbations inside interior characters [1 .. len-2] for realistic typing slips
    pos = int(rng.integers(1, len(key) - 1))

    if op == 0:
        # 1 deletion
        mutated = key[:pos] + key[pos + 1 :]
    elif op == 1:
        # 1 substitution
        cur = key[pos]
        choices = [c for c in alphabet if c != cur]
        rep = choices[int(rng.integers(0, len(choices)))]
        mutated = key[:pos] + rep + key[pos + 1 :]
    elif op == 2:
        # 1 adjacent transposition (ensure two adjacent chars differ)
        diff_positions = [i for i in range(1, len(key) - 1) if key[i] != key[i + 1]]
        if diff_positions:
            tpos = diff_positions[int(rng.integers(0, len(diff_positions)))]
            mutated = key[:tpos] + key[tpos + 1] + key[tpos] + key[tpos + 2 :]
        else:
            mutated = key[:pos] + key[pos + 1 :]
    else:
        # 1 extra character insertion
        ins = alphabet[int(rng.integers(0, len(alphabet)))]
        mutated = key[:pos] + ins + key[pos:]

    if mutated == key:
        mutated = key[:pos] + key[pos + 1 :]
    return mutated


def perturb_key_2char(key: str, rng: np.random.Generator) -> str:
    """Apply two non-overlapping 1-character typos (2-char edit perturbation) on keys of length >= 8."""
    if len(key) < 6:
        raise ValueError(f"Expected key length >= 6, got {key!r}")
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_"
    # Pick two well-separated interior indices so edits don't cancel out
    n = len(key)
    left_pos = int(rng.integers(1, max(2, n // 2)))
    right_pos = int(rng.integers(max(left_pos + 2, n // 2), n - 1))

    chars = list(key)
    # Edit 1 at right_pos (apply right first so left index stays aligned)
    op_r = int(rng.integers(0, 3))
    if op_r == 0:
        del chars[right_pos]
    elif op_r == 1:
        choices = [c for c in alphabet if c != chars[right_pos]]
        chars[right_pos] = choices[int(rng.integers(0, len(choices)))]
    else:
        if right_pos + 1 < len(chars) and chars[right_pos] != chars[right_pos + 1]:
            chars[right_pos], chars[right_pos + 1] = chars[right_pos + 1], chars[right_pos]
        else:
            del chars[right_pos]

    # Edit 2 at left_pos
    op_l = int(rng.integers(0, 3))
    if op_l == 0:
        del chars[left_pos]
    elif op_l == 1:
        choices = [c for c in alphabet if c != chars[left_pos]]
        chars[left_pos] = choices[int(rng.integers(0, len(choices)))]
    else:
        if left_pos + 1 < len(chars) and chars[left_pos] != chars[left_pos + 1]:
            chars[left_pos], chars[left_pos + 1] = chars[left_pos + 1], chars[left_pos]
        else:
            del chars[left_pos]

    mutated = "".join(chars)
    if mutated == key:
        mutated = key[1:-1]
    return mutated


def _evaluate_single_seed(seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    n_facts = len(_BASE_BENCHMARK_FACTS)
    n_updates = 10

    perm = rng.permutation(n_facts)
    facts = [_BASE_BENCHMARK_FACTS[int(i)] for i in perm]

    # Choose 10 facts from Sessions 1-2 (indices 0..19) to receive contradicting updates in Sessions 3-4
    update_indices = set(int(i) for i in rng.choice(20, size=n_updates, replace=False))
    sorted_updates = sorted(update_indices)
    sess3_updates = sorted_updates[:5]
    sess4_updates = sorted_updates[5:]

    stores: dict[str, Any] = {
        "zygote_sidecar": ZygoteSidecar(d_cortex=256, k_active=24),
        "exact_dict": ExactDictStore(),
        "frozen_window": FrozenWindowStore(max_entries=18),
    }

    # Pre-generate deterministic typo queries for this seed so all 3 models see identical queries
    typo1_queries = {k: perturb_key_1char(k, rng) for k, _, _ in facts}
    typo2_queries = {k: perturb_key_2char(k, rng) for k, _, _ in facts}

    ground_truth: dict[str, str] = {}

    # Session 1: Facts 0..9 + context wipe
    for idx in range(0, 10):
        k, v_init, _ = facts[idx]
        ground_truth[k] = v_init
        for model in stores.values():
            model.teach(k, v_init)
    for model in stores.values():
        model.wipe_session()

    # Session 2: Facts 10..19 + context wipe
    for idx in range(10, 20):
        k, v_init, _ = facts[idx]
        ground_truth[k] = v_init
        for model in stores.values():
            model.teach(k, v_init)
    for model in stores.values():
        model.wipe_session()

    # Session 3: Facts 20..24 + 5 contradiction updates on early keys + context wipe
    for idx in range(20, 25):
        k, v_init, _ = facts[idx]
        ground_truth[k] = v_init
        for model in stores.values():
            model.teach(k, v_init)
    for u_idx in sess3_updates:
        k, _, v_new = facts[u_idx]
        ground_truth[k] = v_new
        for model in stores.values():
            model.teach(k, v_new)
    for model in stores.values():
        model.wipe_session()

    # Session 4: Facts 25..29 + 5 contradiction updates (stay in active Session 4 before pre-sleep exam!)
    # Note: Session 4 has 10 teaches total (5 new + 5 updates), so FrozenWindowStore(18) retains
    # Session 4 items while forgetting wiped Sessions 1-3, whereas ZygoteSidecar retains all 30!
    for idx in range(25, 30):
        k, v_init, _ = facts[idx]
        ground_truth[k] = v_init
        for model in stores.values():
            model.teach(k, v_init)
    for u_idx in sess4_updates:
        k, _, v_new = facts[u_idx]
        ground_truth[k] = v_new
        for model in stores.values():
            model.teach(k, v_new)

    updated_keys = {facts[i][0] for i in sorted_updates}
    retained_unchanged_keys = [
        facts[i][0] for i in range(n_facts) if i not in update_indices
    ]

    seed_results: dict[str, dict[str, float]] = {}
    for name, model in stores.items():
        t0 = time.perf_counter()
        n_queries = 0

        # 1. Exact retained accuracy across all 30 active facts (or unchanged + updated)
        exact_hits = 0
        for k in retained_unchanged_keys:
            res = model.query(k)
            n_queries += 1
            if res["answer"] == ground_truth[k]:
                exact_hits += 1
        exact_retained_acc = exact_hits / max(len(retained_unchanged_keys), 1)

        # 2. Update override accuracy on the 10 contradicted facts (must return NEW value, not stale)
        upd_hits = 0
        for k in updated_keys:
            res = model.query(k)
            n_queries += 1
            if res["answer"] == ground_truth[k]:
                upd_hits += 1
        update_override_acc = upd_hits / max(len(updated_keys), 1)

        # 3. 1-char typo accuracy across all 30 facts
        t1_hits = 0
        for k, _, _ in facts:
            res = model.query(typo1_queries[k])
            n_queries += 1
            if res["answer"] == ground_truth[k]:
                t1_hits += 1
        typo_1char_acc = t1_hits / n_facts

        # 4. 2-char typo accuracy across all 30 facts
        t2_hits = 0
        for k, _, _ in facts:
            res = model.query(typo2_queries[k])
            n_queries += 1
            if res["answer"] == ground_truth[k]:
                t2_hits += 1
        typo_2char_acc = t2_hits / n_facts

        # Measure active session footprint before final wipe
        active_mem_bytes = float(model.memory_footprint_bytes())

        # 5. Wipe Session 4 + Sleep Consolidation check
        model.wipe_session()
        model.sleep_consolidate(n_ripples=64, seed=seed + 100)

        post_exact_hits = 0
        post_typo_hits = 0
        for k, _, _ in facts:
            r_ex = model.query(k)
            r_ty = model.query(typo1_queries[k])
            n_queries += 2
            if r_ex["answer"] == ground_truth[k]:
                post_exact_hits += 1
            if r_ty["answer"] == ground_truth[k]:
                post_typo_hits += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_query_ms = elapsed_ms / max(n_queries, 1)

        seed_results[name] = {
            "exact_retained_acc": float(exact_retained_acc),
            "update_override_acc": float(update_override_acc),
            "typo_1char_acc": float(typo_1char_acc),
            "typo_2char_acc": float(typo_2char_acc),
            "post_sleep_exact_acc": float(post_exact_hits / n_facts),
            "post_sleep_typo_acc": float(post_typo_hits / n_facts),
            "avg_query_ms": float(avg_query_ms),
            "memory_bytes": float(max(active_mem_bytes, float(model.memory_footprint_bytes()))),
        }

    return seed_results


def run_sidecar_benchmark(seed: int = 42, n_seeds: int = 5) -> dict[str, Any]:
    """Run multi-session KV persistence, contradiction overwrite, typo & SWS benchmark."""
    if n_seeds <= 0:
        raise ValueError("n_seeds must be >= 1")

    per_seed = [_evaluate_single_seed(seed + i * 97) for i in range(int(n_seeds))]
    model_names = ("zygote_sidecar", "exact_dict", "frozen_window")
    metric_keys = (
        "exact_retained_acc",
        "update_override_acc",
        "typo_1char_acc",
        "typo_2char_acc",
        "post_sleep_exact_acc",
        "post_sleep_typo_acc",
        "avg_query_ms",
        "memory_bytes",
    )

    models_summary: dict[str, dict[str, Any]] = {}
    for m_name in model_names:
        agg: dict[str, Any] = {}
        for mk in metric_keys:
            vals = [s[m_name][mk] for s in per_seed]
            mean_val = float(np.mean(vals))
            if mk == "memory_bytes":
                agg[mk] = int(round(mean_val))
            else:
                agg[mk] = round(mean_val, 4)
        models_summary[m_name] = agg

    return {
        "schema_version": "sidecar_v03",
        "n_seeds": int(n_seeds),
        "n_facts": len(_BASE_BENCHMARK_FACTS),
        "n_updates": 10,
        "models": models_summary,
    }


def _format_summary_table(report: dict[str, Any]) -> str:
    lines = [
        f"Zygote v0.3 Gate 1 Living Sidecar Benchmark (seeds={report['n_seeds']}, facts={report['n_facts']}, updates={report['n_updates']})",
        "-" * 102,
        f"{'Model':<18} {'ExactRet':>10} {'UpdateOvr':>10} {'Typo-1c':>10} {'Typo-2c':>10} {'SleepEx':>10} {'SleepTyp':>10} {'Query(ms)':>10} {'Bytes':>10}",
        "-" * 102,
    ]
    for m_name, st in report["models"].items():
        lines.append(
            f"{m_name:<18} "
            f"{st['exact_retained_acc']*100:>9.1f}% "
            f"{st['update_override_acc']*100:>9.1f}% "
            f"{st['typo_1char_acc']*100:>9.1f}% "
            f"{st['typo_2char_acc']*100:>9.1f}% "
            f"{st['post_sleep_exact_acc']*100:>9.1f}% "
            f"{st['post_sleep_typo_acc']*100:>9.1f}% "
            f"{st['avg_query_ms']:>10.4f} "
            f"{st['memory_bytes']:>10d}"
        )
    lines.append("-" * 102)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Zygote v0.3 Living Hippocampus Sidecar multi-session benchmark."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (e.g. results/sidecar_metrics.json)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Number of evaluation random seeds (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42)",
    )
    args = parser.parse_args(argv)

    report = run_sidecar_benchmark(seed=args.seed, n_seeds=args.n_seeds)
    print(_format_summary_table(report))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[sidecar] Metrics saved to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
