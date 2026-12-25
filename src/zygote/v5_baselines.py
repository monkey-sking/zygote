"""Non-strawman strong baselines for Zygote v0.5 (`ContinualBackpropMLP`, `StandardAdamMLP`, `OnlineRLS`).

Pure NumPy implementations with exact analytical gradients / Sherman-Morrison updates:
1. `StandardAdamMLP`: 2-layer ReLU MLP + Adam (shows dead-ReLU loss of plasticity).
2. `ContinualBackpropMLP`: faithful Dohare & Sutton (*Nature* 2024) Continual Backprop —
   tracks hidden-unit age & bias-corrected contribution utility and periodically replaces
   the lowest-utility mature units with fresh Kaiming incoming weights & zero outgoing weights.
3. `OnlineRLS`: exact Recursive Least Squares (Sherman-Morrison) adaptive filter with
   forgetting factor `lambda ∈ (0.85, 1.0]`.
"""

from __future__ import annotations

import numpy as np


class StandardAdamMLP:
    """2-layer ReLU MLP trained online with exact analytical backprop + Adam."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        lr: float = 0.015,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        seed: int = 0,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.reset_state()

    def reset_state(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        s1 = np.sqrt(2.0 / float(max(self.in_dim, 1)))
        s2 = np.sqrt(1.0 / float(max(self.hidden_dim, 1)))
        self.W1 = self.rng.normal(0.0, s1, size=(self.in_dim, self.hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.W2 = self.rng.normal(0.0, s2, size=(self.hidden_dim, self.out_dim)).astype(np.float32)
        self.b2 = np.zeros(self.out_dim, dtype=np.float32)

        self.mW1 = np.zeros_like(self.W1)
        self.vW1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1)
        self.vb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2)
        self.vW2 = np.zeros_like(self.W2)
        self.mb2 = np.zeros_like(self.b2)
        self.vb2 = np.zeros_like(self.b2)
        self.t = 0
        self.act_ema = np.ones(self.hidden_dim, dtype=np.float32) * 0.5

    def _adam_step(self, param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray) -> None:
        m *= self.beta1
        m += (1.0 - self.beta1) * grad
        v *= self.beta2
        v += (1.0 - self.beta2) * (grad * grad)
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        m_hat = m / max(bc1, 1e-12)
        v_hat = v / max(bc2, 1e-12)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float32).reshape(-1)
        h = np.maximum(0.0, xv @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).astype(np.float32)

    def update(self, x: np.ndarray, target: np.ndarray) -> float:
        xv = np.asarray(x, dtype=np.float32).reshape(-1)
        tv = np.asarray(target, dtype=np.float32).reshape(-1)
        pre = xv @ self.W1 + self.b1
        h = np.maximum(0.0, pre)
        y = h @ self.W2 + self.b2
        err = y - tv
        mse = float(np.mean(err * err))

        # Exact analytical MSE gradients
        dy = (2.0 / float(self.out_dim)) * err
        gW2 = np.outer(h, dy)
        gb2 = dy
        dh = dy @ self.W2.T
        dpre = dh * (pre > 0.0).astype(np.float32)
        gW1 = np.outer(xv, dpre)
        gb1 = dpre

        self.t += 1
        # Per-unit age tracking (defaults to global step `self.t` for StandardAdamMLP;
        # ContinualBackpropMLP resets `ages[u] = 0` on replacement to prevent 32x Adam spike!).
        ages_arr = getattr(self, "ages", None)
        if ages_arr is not None:
            ages_arr += 1
            t_u = np.maximum(ages_arr.astype(np.float32), 1.0)
            bc1_u = 1.0 - np.power(self.beta1, t_u)
            bc2_u = 1.0 - np.power(self.beta2, t_u)

            self.mW1 *= self.beta1; self.mW1 += (1.0 - self.beta1) * gW1
            self.vW1 *= self.beta2; self.vW1 += (1.0 - self.beta2) * (gW1 * gW1)
            self.W1 -= self.lr * (self.mW1 / np.maximum(bc1_u[None, :], 1e-12)) / (np.sqrt(self.vW1 / np.maximum(bc2_u[None, :], 1e-12)) + self.eps)

            self.mb1 *= self.beta1; self.mb1 += (1.0 - self.beta1) * gb1
            self.vb1 *= self.beta2; self.vb1 += (1.0 - self.beta2) * (gb1 * gb1)
            self.b1 -= self.lr * (self.mb1 / np.maximum(bc1_u, 1e-12)) / (np.sqrt(self.vb1 / np.maximum(bc2_u, 1e-12)) + self.eps)

            self.mW2 *= self.beta1; self.mW2 += (1.0 - self.beta1) * gW2
            self.vW2 *= self.beta2; self.vW2 += (1.0 - self.beta2) * (gW2 * gW2)
            self.W2 -= self.lr * (self.mW2 / np.maximum(bc1_u[:, None], 1e-12)) / (np.sqrt(self.vW2 / np.maximum(bc2_u[:, None], 1e-12)) + self.eps)

            self._adam_step(self.b2, gb2, self.mb2, self.vb2)
        else:
            self._adam_step(self.W1, gW1, self.mW1, self.vW1)
            self._adam_step(self.b1, gb1, self.mb1, self.vb1)
            self._adam_step(self.W2, gW2, self.mW2, self.vW2)
            self._adam_step(self.b2, gb2, self.mb2, self.vb2)

        self.act_ema = 0.96 * self.act_ema + 0.04 * (np.abs(h) > 1e-6).astype(np.float32)
        return mse

    def dead_neuron_fraction(self) -> float:
        return float(np.mean(self.act_ema <= 0.02))

    def param_count(self) -> int:
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def memory_footprint_bytes(self) -> int:
        # Weights + Adam first & second moments (3x parameter footprint!)
        return int(3 * self.param_count() * 4)


class ContinualBackpropMLP(StandardAdamMLP):
    """Dohare & Sutton (*Nature* 2024) Continual Backprop (Adam + ReLU + periodic unit replacement)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        lr: float = 0.015,
        replacement_rate: float = 0.02,
        maturity_threshold: int = 20,
        decay_rate: float = 0.99,
        seed: int = 0,
    ) -> None:
        self.replacement_rate = float(replacement_rate)
        self.maturity_threshold = int(maturity_threshold)
        self.decay_rate = float(decay_rate)
        super().__init__(in_dim, hidden_dim, out_dim, lr=lr, seed=seed)

    def reset_state(self) -> None:
        super().reset_state()
        self.ages = np.zeros(self.hidden_dim, dtype=np.int32)
        self.mean_abs_act = np.zeros(self.hidden_dim, dtype=np.float32)
        self.util = np.zeros(self.hidden_dim, dtype=np.float32)
        self._repl_budget = 0.0
        self.total_replacements = 0

    def update(self, x: np.ndarray, target: np.ndarray) -> float:
        xv = np.asarray(x, dtype=np.float32).reshape(-1)
        mse = super().update(xv, target)
        # Recompute hidden activation for exact utility tracking (age already incremented in super().update!)
        h = np.maximum(0.0, xv @ self.W1 + self.b1)
        self.mean_abs_act = self.decay_rate * self.mean_abs_act + (1.0 - self.decay_rate) * np.abs(h)
        out_l1 = np.sum(np.abs(self.W2), axis=1)
        bc = 1.0 - np.power(self.decay_rate, np.maximum(self.ages, 1))
        self.util = (self.mean_abs_act * out_l1) / np.maximum(bc, 1e-6)

        eligible = np.nonzero(self.ages >= self.maturity_threshold)[0]
        if len(eligible) > 0:
            self._repl_budget += self.replacement_rate * float(len(eligible))
            n_rep = int(np.floor(self._repl_budget))
            if n_rep > 0:
                self._repl_budget -= float(n_rep)
                n_rep = min(n_rep, len(eligible))
                low_local = np.argpartition(self.util[eligible], n_rep - 1)[:n_rep]
                rep_idx = eligible[low_local]
                s1 = np.sqrt(2.0 / float(max(self.in_dim, 1)))
                for u in rep_idx:
                    ui = int(u)
                    self.W1[:, ui] = self.rng.normal(0.0, s1, size=self.in_dim).astype(np.float32)
                    self.b1[ui] = 0.0
                    # Zero outgoing weights so replacement causes zero immediate disruption
                    self.W2[ui, :] = 0.0
                    self.mW1[:, ui] = 0.0
                    self.vW1[:, ui] = 0.0
                    self.mb1[ui] = 0.0
                    self.vb1[ui] = 0.0
                    self.mW2[ui, :] = 0.0
                    self.vW2[ui, :] = 0.0
                    self.ages[ui] = 0
                    self.mean_abs_act[ui] = 0.0
                    self.util[ui] = 0.0
                    self.act_ema[ui] = 0.5
                    self.total_replacements += 1
        return mse

    def utility_stats(self) -> dict[str, float]:
        return {
            "total_replacements": float(self.total_replacements),
            "mean_age": float(np.mean(self.ages)),
            "mean_util": float(np.mean(self.util)),
            "dead_frac": self.dead_neuron_fraction(),
        }


class OnlineRLS:
    """Exact Sherman-Morrison Recursive Least Squares (RLS) with forgetting factor `λ`."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        forgetting_factor: float = 0.96,
        delta: float = 10.0,
    ) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.lam = float(np.clip(forgetting_factor, 0.85, 1.0))
        self.delta = float(delta)
        self.reset_state()

    def reset_state(self) -> None:
        self.W = np.zeros((self.in_dim, self.out_dim), dtype=np.float32)
        self.P = (np.eye(self.in_dim, dtype=np.float64) * self.delta)
        self._steps = 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float32).reshape(-1)
        return (xv @ self.W).astype(np.float32)

    def update(self, x: np.ndarray, target: np.ndarray) -> float:
        xv = np.asarray(x, dtype=np.float64).reshape(-1)
        tv = np.asarray(target, dtype=np.float64).reshape(-1)
        pred = xv @ self.W.astype(np.float64)
        err = tv - pred
        mse = float(np.mean(err * err))

        Px = self.P @ xv
        denom = self.lam + float(xv @ Px)
        k = Px / max(denom, 1e-8)
        self.W = (self.W.astype(np.float64) + np.outer(k, err)).astype(np.float32)
        self.P = (self.P - np.outer(k, Px)) / self.lam
        self._steps += 1
        if self._steps % 25 == 0:
            self.P = 0.5 * (self.P + self.P.T)
            # Prevent trace explosion during long constant-input stretches
            tr = float(np.trace(self.P))
            max_tr = self.delta * self.in_dim * 4.0
            if tr > max_tr:
                self.P *= max_tr / tr
        return mse

    def param_count(self) -> int:
        return int(self.W.size)

    def memory_footprint_bytes(self) -> int:
        return int(self.W.nbytes + self.P.nbytes)
