"""Iso-parameter (~55K–63K params) 256-byte ICL baselines meta-trained via AdamW in MLX."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .baselines import count_params
from .cortex_envs import VOCAB_BYTES, generate_byte_icl_batch


def _sinusoidal_pe(max_len: int, d_model: int) -> mx.array:
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pos = np.arange(max_len, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return mx.array(pe)


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(dims=d_model, num_heads=n_heads, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def __call__(self, h: mx.array, mask: mx.array) -> mx.array:
        a = self.ln1(h)
        h = h + self.attn(a, a, a, mask=mask)
        f = self.ln2(h)
        return h + self.ff2(nn.gelu(self.ff1(f)))


class ByteTransformer(nn.Module):
    """PE-free content-addressable 2-layer causal 256-byte Transformer (~59.6K params, 3-tap shift)."""

    def __init__(self, d_model: int = 44, n_heads: int = 4, d_ff: int = 84, max_len: int = 192) -> None:
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(VOCAB_BYTES, d_model)
        self.p0 = nn.Linear(d_model, d_model)
        self.p1 = nn.Linear(d_model, d_model, bias=False)
        self.p2 = nn.Linear(d_model, d_model, bias=False)
        self.b1 = _CausalBlock(d_model, n_heads, d_ff)
        self.b2 = _CausalBlock(d_model, n_heads, d_ff)
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_BYTES)

    def __call__(self, byte_ids: mx.array) -> mx.array:
        B, T = byte_ids.shape
        tok = self.embed(byte_ids)
        z1 = mx.zeros((B, 1, tok.shape[-1]), dtype=tok.dtype)
        z2 = mx.zeros((B, 2, tok.shape[-1]), dtype=tok.dtype)
        t1 = mx.concatenate([z1, tok[:, :-1, :]], axis=1)
        t2 = mx.concatenate([z2, tok[:, :-2, :]], axis=1)
        h = self.p0(tok) + self.p1(t1) + self.p2(t2)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
        h = self.b2(self.b1(h, mask), mask)
        return self.head(self.ln_out(h))


class ByteGRU(nn.Module):
    """Iso-parameter 256-byte GRU with causal 3-tap embedding shift (~61K trainable params)."""

    def __init__(self, emb_dim: int = 32, hidden_size: int = 84) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB_BYTES, emb_dim)
        self.p0 = nn.Linear(emb_dim, emb_dim)
        self.p1 = nn.Linear(emb_dim, emb_dim, bias=False)
        self.p2 = nn.Linear(emb_dim, emb_dim, bias=False)
        self.gru = nn.GRU(input_size=emb_dim, hidden_size=hidden_size)
        self.head = nn.Linear(hidden_size, VOCAB_BYTES)

    def __call__(self, byte_ids: mx.array) -> mx.array:
        B, T = byte_ids.shape
        tok = self.embed(byte_ids)
        z1 = mx.zeros((B, 1, tok.shape[-1]), dtype=tok.dtype)
        z2 = mx.zeros((B, 2, tok.shape[-1]), dtype=tok.dtype)
        t1 = mx.concatenate([z1, tok[:, :-1, :]], axis=1)
        t2 = mx.concatenate([z2, tok[:, :-2, :]], axis=1)
        h = self.gru(self.p0(tok) + self.p1(t1) + self.p2(t2))
        return self.head(h)

    def step(
        self,
        byte_id: int,
        state: tuple[mx.array | None, mx.array | None, mx.array | None] | None,
    ) -> tuple[int, tuple[mx.array, mx.array, mx.array]]:
        if state is None:
            hidden, prev1, prev2 = None, None, None
        else:
            hidden, prev1, prev2 = state
        t0 = self.embed(mx.array([[byte_id]], dtype=mx.int32))  # [1, 1, D]
        t1 = prev1 if prev1 is not None else mx.zeros_like(t0)
        t2 = prev2 if prev2 is not None else mx.zeros_like(t0)
        x = self.p0(t0) + self.p1(t1) + self.p2(t2)
        out = self.gru(x, hidden=hidden)
        h_next = out[:, -1, :]
        logits = self.head(h_next)[0]
        return int(np.argmax(np.array(logits))), (h_next, t0, t1)


def train_byte_baseline_icl(
    model_factory,
    name: str,
    steps: int = 650,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 42,
    aux_weight: float = 0.0,
    max_restarts: int = 3,
    target_loss: float = 0.50,
) -> tuple[nn.Module, dict]:
    """Supervised meta-training via AdamW on Session-0 256-byte KV ICL episodes."""
    best_model = None
    best_loss = float("inf")
    best_acc = 0.0
    n_params = 0

    for attempt in range(max_restarts):
        a_seed = seed + attempt * 131
        mx.random.seed(a_seed)
        rng = np.random.default_rng(a_seed)
        model = model_factory()
        optimizer = optim.AdamW(learning_rate=lr)

        def loss_fn(m: nn.Module, x_in: mx.array, y_tgt: mx.array, q_mask: mx.array) -> mx.array:
            logits = m(x_in)  # [B, T, 256]
            ce = nn.losses.cross_entropy(logits, y_tgt, reduction="none")
            q_loss = mx.sum(ce * q_mask) / (mx.sum(q_mask) + 1e-6)
            return q_loss + aux_weight * mx.mean(ce) if aux_weight > 0.0 else q_loss

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        last_loss = 0.0
        for _ in range(steps):
            x_np, y_np, qm_np = generate_byte_icl_batch(batch_size=batch_size, rng=rng, exposure_passes=2, queries_per_seq=8)
            x_mx, y_mx, qm_mx = mx.array(x_np), mx.array(y_np), mx.array(qm_np)
            loss, grads = loss_and_grad(model, x_mx, y_mx, qm_mx)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            last_loss = float(loss)

        xv, yv, qmv = generate_byte_icl_batch(batch_size=40, rng=np.random.default_rng(seed + 9999))
        preds = np.argmax(np.array(model(mx.array(xv))), axis=-1)
        q_acc = float(((preds == yv) * qmv).sum() / max(qmv.sum(), 1.0))
        n_params = count_params(model)
        if last_loss < best_loss:
            best_loss = last_loss
            best_model = model
            best_acc = q_acc
        if last_loss <= target_loss:
            break

    assert best_model is not None
    print(f"[byte-baseline:{name}] trained {steps} steps | params={n_params:,} | final_loss={best_loss:.4f} | val_in_sess={best_acc*100:.1f}%")
    return best_model, {"name": name, "params": n_params, "final_loss": best_loss, "val_in_session_acc": best_acc}


def eval_byte_transformer_step(model: ByteTransformer, ctx_buf: list[int]) -> int:
    seq = np.asarray(ctx_buf[-model.max_len :], dtype=np.int32)[None, :]
    logits = model(mx.array(seq))[0, -1]
    return int(np.argmax(np.array(logits)))
