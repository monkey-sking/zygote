"""Fair iso-parameter frozen-weight baselines meta-trained via AdamW in MLX.

Both baselines receive the EXACT same 10D `sensory_t` sequence (`obs_t + prev_action + prev_reward`)
and are supervised meta-trained across thousands of multi-regime episodes to perform optimal
In-Context Learning (ICL). At test time, their weights are frozen and whenever `session_reset`
fires, their context buffer (Transformer) or hidden state `h` (GRU) is wiped identically to
Zygote's `reset_transient()`.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .envs import N_ACTIONS, SENSORY_DIM, generate_icl_batch


def count_params(model: nn.Module) -> int:
    total = 0

    def _walk(x):
        nonlocal total
        if isinstance(x, mx.array):
            total += int(x.size)
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif isinstance(x, list):
            for v in x:
                _walk(v)

    _walk(model.trainable_parameters())
    return total


def _sinusoidal_pos_encoding(max_len: int, d_model: int) -> mx.array:
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pos = np.arange(max_len, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return mx.array(pe)


class MiniTransformer(nn.Module):
    """Causal 1-layer Transformer baseline with 1-step shifted projection (~3,678 trainable params)."""

    def __init__(self, in_dim: int = SENSORY_DIM, d_model: int = 20, n_heads: int = 2, d_ff: int = 36, max_len: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.proj_cur = nn.Linear(in_dim, d_model)
        self.proj_prev = nn.Linear(in_dim, d_model, bias=False)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(dims=d_model, num_heads=n_heads, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_ACTIONS)
        self._pe = _sinusoidal_pos_encoding(max_len, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, SENSORY_DIM]
        B, T, D = x.shape
        x_prev = mx.concatenate([mx.zeros((B, 1, D), dtype=x.dtype), x[:, :-1, :]], axis=1)
        h = self.proj_cur(x) + self.proj_prev(x_prev) + self._pe[:T][None, :, :]
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
        a_in = self.ln1(h)
        h = h + self.attn(a_in, a_in, a_in, mask=mask)
        f_in = self.ln2(h)
        h = h + self.ff2(nn.gelu(self.ff1(f_in)))
        return self.head(self.ln_out(h))


class StaticRNN(nn.Module):
    """Static GRU baseline (~2,290 trainable parameters)."""

    def __init__(self, in_dim: int = SENSORY_DIM, hidden_size: int = 22) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_size)
        self.head = nn.Linear(hidden_size, N_ACTIONS)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, SENSORY_DIM]
        h = self.gru(x)
        return self.head(h)


def train_baseline_icl(
    model_factory,
    name: str,
    steps: int = 800,
    batch_size: int = 64,
    seq_len: int = 12,
    reversal_interval: int = 999,
    session_len: int = 12,
    lr: float = 3e-3,
    seed: int = 123,
    max_restarts: int = 5,
    target_ce: float = 0.35,
) -> tuple[nn.Module, dict]:
    """Supervised meta-training via AdamW BPTT with saddle-point restarts for strong ICL baselines."""
    best_model = None
    best_loss = float("inf")
    best_params = 0

    for attempt in range(max_restarts):
        attempt_seed = seed + attempt * 997
        mx.random.seed(attempt_seed)
        model = model_factory()
        rng = np.random.default_rng(attempt_seed)
        optimizer = optim.AdamW(learning_rate=lr)

        def loss_fn(m: nn.Module, x_in: mx.array, y_tgt: mx.array) -> mx.array:
            logits = m(x_in)  # [B, T, 2]
            return mx.mean(nn.losses.cross_entropy(logits, y_tgt))

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        last_loss = 0.0
        for step in range(steps):
            x_np, y_np = generate_icl_batch(
                batch_size=batch_size,
                seq_len=seq_len,
                reversal_interval=reversal_interval,
                session_len=session_len,
                rng=rng,
            )
            loss, grads = loss_and_grad(model, mx.array(x_np), mx.array(y_np))
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            last_loss = float(loss)

        n_params = count_params(model)
        if last_loss < best_loss:
            best_loss = last_loss
            best_model = model
            best_params = n_params
        if last_loss <= target_ce:
            break

    assert best_model is not None
    print(f"[baseline:{name}] trained {steps} steps | params={best_params} | final_ce={best_loss:.4f}")
    return best_model, {"name": name, "params": best_params, "final_ce": best_loss}


def eval_transformer_step(model: MiniTransformer, ctx_buffer: list[np.ndarray]) -> int:
    """Predict action for the last token in `ctx_buffer` with frozen weights."""
    seq = np.stack(ctx_buffer[-model.max_len :], axis=0)[None, :, :]  # [1, L, 10]
    logits = model(mx.array(seq, dtype=mx.float32))[0, -1]
    return int(np.argmax(np.array(logits)))


def eval_rnn_step(model: StaticRNN, x_t: np.ndarray, h_state: mx.array | None) -> tuple[int, mx.array]:
    """Single-step GRU rollout keeping recurrent state across steps until wiped."""
    x_mx = mx.array(x_t[None, None, :], dtype=mx.float32)  # [1, 1, 10]
    # MLX GRU accepts sequence [B, T, D] and optional hidden [B, H]
    out = model.gru(x_mx, hidden=h_state)  # [1, 1, H]
    h_next = out[:, -1, :]
    logits = model.head(h_next)[0]
    return int(np.argmax(np.array(logits))), h_next
