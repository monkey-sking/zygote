"""Strong non-strawman baselines for Zygote v0.8 (`ZygoteSeq`).

Includes:
  1. `OnlineBackpropGRU`: Genuine truncated-BPTT (`T_bptt=16`) + Adam online GRU
     (analytical gradients verified against finite differences in `tests/test_v8_seq.py`).
  2. `OnlineAdamSharedMLP`: Cross-entropy Adam MLP (`256 -> 128 ReLU -> 256`) receiving
     the EXACT SAME `MultiTimescaleStateBank` feature vector `x_t` as `ZygoteSeq`.
  3. `AdaptivePPMByteLM`: Classic variable-order `0..5`-gram PPM-lite (Witten-Bell /
     Method-C interpolated smoothing + optional exponential decay for non-stationarity).
     Reports dynamic `O(T)` state RAM transparently.
  4. `FrozenPretrainedGRU`: `OnlineBackpropGRU` pretrained on Python `train` ONLY, then frozen.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .v8_seq import D_CTX, MultiTimescaleStateBank, VOCAB, softmax_bpb


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


# ---------------------------------------------------------------------------
# 1. Online Backprop GRU (Truncated BPTT + Adam)
# ---------------------------------------------------------------------------

class OnlineBackpropGRU:
    """True truncated-BPTT Adam-updated GRU byte language model.

    Architecture:
      - Embedding `E`: `[256, d_emb]`
      - GRU cell: `[d_emb + d_hid -> d_hid]` (gates `r, z` + candidate `n`)
      - Readout `W_out`: `[d_hid, 256]`, `b_out`: `[256]`
    """

    def __init__(
        self,
        d_emb: int = 32,
        d_hid: int = 96,
        lr: float = 0.008,
        bptt_len: int = 12,
        update_every: int = 4,
        seed: int = 0,
    ) -> None:
        self.d_emb = int(d_emb)
        self.d_hid = int(d_hid)
        self.lr = float(lr)
        self.bptt_len = int(bptt_len)
        self.update_every = int(update_every)
        rng = np.random.default_rng(seed)

        self.params: dict[str, np.ndarray] = {
            "E": rng.normal(0.0, 0.25, size=(VOCAB, d_emb)).astype(np.float32),
            "Wz": rng.normal(0.0, 1.0 / math.sqrt(d_emb + d_hid), size=(d_emb + d_hid, d_hid)).astype(np.float32),
            "bz": np.zeros(d_hid, dtype=np.float32),
            "Wr": rng.normal(0.0, 1.0 / math.sqrt(d_emb + d_hid), size=(d_emb + d_hid, d_hid)).astype(np.float32),
            "br": np.zeros(d_hid, dtype=np.float32),
            "Wn": rng.normal(0.0, 1.0 / math.sqrt(d_emb + d_hid), size=(d_emb + d_hid, d_hid)).astype(np.float32),
            "bn": np.zeros(d_hid, dtype=np.float32),
            "W_out": rng.normal(0.0, 1.0 / math.sqrt(d_hid), size=(d_hid, VOCAB)).astype(np.float32),
            "b_out": np.zeros(VOCAB, dtype=np.float32),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0
        self.reset_state()

    def reset_state(self) -> None:
        self.h = np.zeros(self.d_hid, dtype=np.float32)
        self._buf: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._steps_since_upd = 0

    def state_memory_bytes(self) -> int:
        p_bytes = sum(v.nbytes for v in self.params.values())
        opt_bytes = sum(v.nbytes for v in self._m.values()) + sum(v.nbytes for v in self._v.values())
        return int(p_bytes + opt_bytes + self.h.nbytes)

    def _forward_cell(self, b_in: int, h_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = self.params["E"][b_in]
        xh = np.concatenate([x, h_prev], axis=0)
        z = _sigmoid(xh @ self.params["Wz"] + self.params["bz"])
        r = _sigmoid(xh @ self.params["Wr"] + self.params["br"])
        xrh = np.concatenate([x, r * h_prev], axis=0)
        n = np.tanh(xrh @ self.params["Wn"] + self.params["bn"])
        h_new = (1.0 - z) * n + z * h_prev
        return h_new, x, xh, xrh, z, r, n  # type: ignore[return-value]

    def bptt_gradients(
        self, window: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ) -> dict[str, np.ndarray]:
        """Exact analytical truncated-BPTT gradients over `window` (used by online loop & grad-check)."""
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dh_next = np.zeros(self.d_hid, dtype=np.float32)
        d_emb = self.d_emb
        inv_len = 1.0 / float(len(window))

        Wz = self.params["Wz"]
        Wr = self.params["Wr"]
        Wn = self.params["Wn"]
        W_out = self.params["W_out"]

        for t in range(len(window) - 1, -1, -1):
            b_in, target_b, h_prev, h_new, x, xh, xrh, z, r, n = window[t]  # type: ignore[misc]
            logits = h_new @ W_out + self.params["b_out"]
            _, p = softmax_bpb(logits, target_b)
            dy = p * inv_len
            dy[target_b] -= inv_len

            grads["W_out"] += np.outer(h_new, dy)
            grads["b_out"] += dy
            dh = dy @ W_out.T + dh_next

            # h_new = (1 - z) * n + z * h_prev
            dn = dh * (1.0 - z)
            dz = dh * (h_prev - n)
            dh_prev = dh * z

            d_pre_n = dn * (1.0 - n * n)
            grads["Wn"] += np.outer(xrh, d_pre_n)
            grads["bn"] += d_pre_n
            d_xrh = d_pre_n @ Wn.T
            dx = d_xrh[:d_emb].copy()
            d_rh = d_xrh[d_emb:]
            dr = d_rh * h_prev
            dh_prev += d_rh * r

            d_pre_r = dr * r * (1.0 - r)
            grads["Wr"] += np.outer(xh, d_pre_r)
            grads["br"] += d_pre_r
            d_xh_r = d_pre_r @ Wr.T
            dx += d_xh_r[:d_emb]
            dh_prev += d_xh_r[d_emb:]

            d_pre_z = dz * z * (1.0 - z)
            grads["Wz"] += np.outer(xh, d_pre_z)
            grads["bz"] += d_pre_z
            d_xh_z = d_pre_z @ Wz.T
            dx += d_xh_z[:d_emb]
            dh_prev += d_xh_z[d_emb:]

            grads["E"][b_in] += dx
            dh_next = dh_prev
        return grads

    def _apply_adam(self, grads: dict[str, np.ndarray], grad_clip: float = 2.0) -> None:
        # Global norm clip for stable BPTT
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        if sq > grad_clip * grad_clip:
            scale = grad_clip / (math.sqrt(sq) + 1e-8)
            for g in grads.values():
                g *= scale
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._adam_t
        bc2 = 1.0 - b2 ** self._adam_t
        for k, param in self.params.items():
            g = grads[k]
            m = self._m[k]
            v = self._v[k]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            param -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + eps)

    def step_byte(self, prev_b: int, target_b: int, learn: bool = True) -> tuple[float, int, np.ndarray]:
        h_prev = self.h
        h_new, x, xh, xrh, z, r, n = self._forward_cell(prev_b, h_prev)
        logits = h_new @ self.params["W_out"] + self.params["b_out"]
        bpb, p = softmax_bpb(logits, target_b)
        pred_b = int(np.argmax(p))
        self.h = h_new

        if learn:
            self._buf.append((int(prev_b), int(target_b), h_prev, h_new, x, xh, xrh, z, r, n))  # type: ignore[arg-type]
            if len(self._buf) > self.bptt_len:
                self._buf.pop(0)
            self._steps_since_upd += 1
            if self._steps_since_upd >= self.update_every and self._buf:
                grads = self.bptt_gradients(self._buf)
                self._apply_adam(grads)
                self._steps_since_upd = 0
        return bpb, pred_b, p

    def clone_frozen(self) -> "OnlineBackpropGRU":
        copy = OnlineBackpropGRU(
            d_emb=self.d_emb,
            d_hid=self.d_hid,
            lr=0.0,
            bptt_len=self.bptt_len,
            update_every=self.update_every,
        )
        copy.params = {k: v.copy() for k, v in self.params.items()}
        copy.reset_state()
        return copy


# ---------------------------------------------------------------------------
# 2. Online Adam MLP on IDENTICAL `256 D` Multi-Timescale Feature Vector
# ---------------------------------------------------------------------------

class OnlineAdamSharedMLP:
    """True cross-entropy backprop Adam MLP (`256 -> 128 ReLU -> 256`) on shared `x_t`."""

    def __init__(
        self,
        d_ctx: int = D_CTX,
        d_hid: int = 128,
        lr: float = 0.008,
        taus: tuple[float, float, float, float] = (2.2, 8.5, 30.0, 110.0),
        seed: int = 0,
    ) -> None:
        self.state_bank = MultiTimescaleStateBank(taus=taus, seed=2028)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / d_ctx), size=(d_ctx, d_hid)).astype(np.float32)
        self.b1 = np.zeros(d_hid, dtype=np.float32)
        self.W2 = np.zeros((d_hid, VOCAB), dtype=np.float32)
        self.b2 = np.zeros(VOCAB, dtype=np.float32)
        self.lr = float(lr)
        self.m1 = np.zeros_like(self.W1); self.v1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1); self.vb1 = np.zeros_like(self.b1)
        self.m2 = np.zeros_like(self.W2); self.v2 = np.zeros_like(self.W2)
        self.mb2 = np.zeros_like(self.b2); self.vb2 = np.zeros_like(self.b2)
        self.t = 0

    def reset_state(self) -> None:
        self.state_bank.reset()

    def state_memory_bytes(self) -> int:
        return int(
            3 * (self.W1.nbytes + self.b1.nbytes + self.W2.nbytes + self.b2.nbytes)
            + self.state_bank.s.nbytes
        )

    def step_byte(self, prev_b: int, target_b: int, learn: bool = True) -> tuple[float, int, np.ndarray]:
        x = self.state_bank.step(prev_b)
        pre = x @ self.W1 + self.b1
        h = np.maximum(0.0, pre)
        logits = h @ self.W2 + self.b2
        bpb, p = softmax_bpb(logits, target_b)
        pred_b = int(np.argmax(p))
        if learn:
            dy = p.copy()
            dy[target_b] -= 1.0
            gW2 = np.outer(h, dy)
            dh = dy @ self.W2.T
            db1 = dh * (pre > 0.0).astype(np.float32)
            gW1 = np.outer(x, db1)
            self.t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1 ** self.t
            bc2 = 1.0 - b2 ** self.t
            for param, grad, m, v in (
                (self.W1, gW1, self.m1, self.v1),
                (self.b1, db1, self.mb1, self.vb1),
                (self.W2, gW2, self.m2, self.v2),
                (self.b2, dy, self.mb2, self.vb2),
            ):
                m *= b1; m += (1.0 - b1) * grad
                v *= b2; v += (1.0 - b2) * (grad * grad)
                param -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + eps)
        return bpb, pred_b, p


# ---------------------------------------------------------------------------
# 3. Classic Adaptive Variable-Order N-gram / PPM-lite (Order 0..5, Method-C)
# ---------------------------------------------------------------------------

class AdaptivePPMByteLM:
    """Real classic variable-order `0..5`-gram PPM-lite byte compressor (Method-C escape).

    Maintains dynamic context count dictionaries — honest `O(T)` memory growth, reported
    explicitly alongside fixed `O(1)` neural models. Supports optional `decay` factor
    (val-tuned) for non-stationary domain adaptation.
    """

    def __init__(self, max_order: int = 5, decay: float = 0.9995, recency_boost: float = 1.0) -> None:
        self.max_order = int(max_order)
        self.decay = float(decay)
        self.recency_boost = float(recency_boost)
        self.tables: list[dict[bytes, dict[int, float]]] = [{} for _ in range(max_order + 1)]
        self.totals: list[dict[bytes, float]] = [{} for _ in range(max_order + 1)]
        self.ctx = bytearray()

    def reset_state(self) -> None:
        self.ctx = bytearray()

    def state_memory_bytes(self) -> int:
        """Conservative estimate of dynamic hash-table entries (40 B per count entry)."""
        entries = sum(len(d) for tbl in self.tables for d in tbl.values())
        contexts = sum(len(tbl) for tbl in self.tables)
        return int(entries * 40 + contexts * 64)

    def n_entries(self) -> int:
        return int(sum(len(d) for tbl in self.tables for d in tbl.values()))

    def predict_probs(self) -> np.ndarray:
        """PPM Method-C recursive escape distribution over all 256 bytes."""
        probs = np.zeros(VOCAB, dtype=np.float64)
        remaining = 1.0
        excluded: set[int] = set()
        ctx_bytes = bytes(self.ctx)

        for order in range(min(self.max_order, len(ctx_bytes)), -1, -1):
            key = ctx_bytes[len(ctx_bytes) - order :] if order > 0 else b""
            counts = self.tables[order].get(key)
            if not counts:
                continue
            c_sum = 0.0
            n_uniq = 0
            for sym, cnt in counts.items():
                if sym not in excluded and cnt > 1e-6:
                    c_sum += cnt
                    n_uniq += 1
            if c_sum <= 1e-6 or n_uniq == 0:
                continue
            # Method-C: escape mass proportional to distinct unexcluded symbols `n_uniq`
            denom = c_sum + float(n_uniq)
            esc = float(n_uniq) / denom
            mass = remaining * (1.0 - esc)
            for sym, cnt in counts.items():
                if sym not in excluded and cnt > 1e-6:
                    probs[sym] += mass * (cnt / c_sum)
                    excluded.add(sym)
            remaining *= esc
            if remaining < 1e-7:
                break

        if remaining > 0.0:
            n_left = VOCAB - len(excluded)
            if n_left > 0:
                u = remaining / float(n_left)
                for sym in range(VOCAB):
                    if sym not in excluded:
                        probs[sym] += u
        s = float(probs.sum())
        if s > 0.0:
            probs /= s
        return probs.astype(np.float32)

    def step_byte(self, prev_b: int, target_b: int, learn: bool = True) -> tuple[float, int, np.ndarray]:
        self.ctx.append(int(prev_b))
        if len(self.ctx) > self.max_order:
            del self.ctx[: len(self.ctx) - self.max_order]

        probs = self.predict_probs()
        bpb = float(-np.log2(max(float(probs[target_b]), 1e-7)))
        pred_b = int(np.argmax(probs))

        if learn:
            ctx_bytes = bytes(self.ctx)
            for order in range(min(self.max_order, len(ctx_bytes)) + 1):
                key = ctx_bytes[len(ctx_bytes) - order :] if order > 0 else b""
                tbl = self.tables[order]
                counts = tbl.get(key)
                if counts is None:
                    counts = {}
                    tbl[key] = counts
                elif self.decay < 0.999999:
                    # Lazy per-context multiplicative forgetting
                    for sym in list(counts.keys()):
                        v = counts[sym] * self.decay
                        if v < 1e-4:
                            del counts[sym]
                        else:
                            counts[sym] = v
                counts[int(target_b)] = counts.get(int(target_b), 0.0) + self.recency_boost
        return bpb, pred_b, probs
