"""Vectorized MLX microcolumnar cortex engine (`BatchedCortex`, ~163,840 candidate synapses).

Key biological mechanisms:
1. Sparse Dentate-Gyrus `k-WTA` receptors for all 256 raw byte values (0 hardcoded byte IDs).
2. Dual-clock microcolumns:
   - `H_mem` (`128` prefrontal working-memory neurons): gated by evolved PBWM striatal input gate
     and sustained across 5..7 ASCII distractors strictly via `H_mem -> H_mem` recurrent synapses.
   - `H_fast` (`128` fast associative neurons): multi-tick recurrent settling (`1..3` ticks) with
     `k-WTA` sparsity (`k=24`).
3. Evolved cholinergic (`ACh`) encode-vs-retrieve gate driving zero-backprop Rao-Ballard local
   predictive-Oja plasticity on the masked 256-byte readout (`[256, 256]`).
4. Vectorized quantile pruning & sprouting using BDNF-like trophic survival scores.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .cortex_envs import VOCAB_BYTES
from .cortex_genome import (
    DecodedCortexDNA,
    GATE_DIM,
    MASK_CTX_HF_REC,
    MASK_CTX_HM_HF,
    MASK_CTX_HM_REC,
    MASK_CTX_SCUR_HM,
    MASK_CTX_SLAG_HF,
    N_CANDIDATE_CTX,
    N_CANDIDATE_OUT,
    N_CANDIDATE_TOTAL,
    N_CORTEX,
    N_H,
    N_HF,
    N_HM,
    N_SCUR,
    N_SLAG,
    SLICE_HF,
    SLICE_HM,
    SLICE_SCUR,
    SLICE_SLAG,
    T_SLICE_HF,
    T_SLICE_HM,
    VALID_CTX_MASK,
)

W_OUT_MAX = 2.5
ROW_NORM_CAP = 4.5
K_WTA_CORTEX = 24
MAX_CORTEX_TICKS = 3


def _kwta_l2(v: mx.array, k: int = K_WTA_CORTEX) -> mx.array:
    """Apply top-k Winner-Take-All ReLU sparsity + soft-thresholded L2 normalization."""
    th = mx.sort(v, axis=-1)[:, -k : -k + 1]
    h = mx.maximum(0.0, v - mx.maximum(th, 0.0))
    # Guard against all-equal positive ties
    h = mx.where(mx.max(v, axis=-1, keepdims=True) > 1e-6, h, mx.zeros_like(h))
    norm = mx.linalg.norm(h, axis=-1, keepdims=True)
    # Soft firing threshold prevents 1e-4 closed-gate subthreshold trickle from amplifying to unit norm
    gain = mx.tanh(norm * 3.0)
    return mx.where(norm > 1e-5, (h / (norm + 1e-6)) * gain, mx.zeros_like(h))


class BatchedCortex:
    """Runs `Pop` microcolumnar cortical organisms in parallel on Apple Silicon GPU."""

    def __init__(self, dna: DecodedCortexDNA, seed: int = 0) -> None:
        self.dna = dna
        self.P = dna.pop_size
        self.rng = np.random.default_rng(seed)
        self.epigenetic_locked = False

        # Structural masks & synaptic weights
        self.mask_ctx = mx.array(dna.init_mask_ctx)
        self.infant_mask_ctx = mx.array(dna.init_mask_ctx)
        self.mask_out = mx.array(dna.init_mask_out)
        self.infant_mask_out = mx.array(dna.init_mask_out)

        self.w_ctx = mx.array(dna.w_ctx_init) * self.mask_ctx
        self.w_out_slow = mx.zeros((self.P, N_H, VOCAB_BYTES), dtype=mx.float32)
        self.w_out_fast = mx.zeros((self.P, N_H, VOCAB_BYTES), dtype=mx.float32)

        self.trophic_ctx = mx.zeros((self.P, N_CORTEX, N_H), dtype=mx.float32)
        self.trophic_out = mx.zeros((self.P, N_H, VOCAB_BYTES), dtype=mx.float32)

        # Transient neural & thalamic relay state (ALL wiped on reset_transient!)
        self.h_hf = mx.zeros((self.P, N_HF), dtype=mx.float32)
        self.v_hf = mx.zeros((self.P, N_HF), dtype=mx.float32)
        self.h_hm = mx.zeros((self.P, N_HM), dtype=mx.float32)
        self.v_hm = mx.zeros((self.P, N_HM), dtype=mx.float32)
        self.s_cur_last = mx.zeros((self.P, N_SCUR), dtype=mx.float32)
        self.s_lag1 = mx.zeros((self.P, N_SLAG), dtype=mx.float32)
        self.f_cur_last = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.f_lag1 = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.f_lag2 = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.has_lag1 = mx.zeros((self.P,), dtype=mx.float32)
        self.has_lag2 = mx.zeros((self.P,), dtype=mx.float32)

        # Slow epigenetic states (preserved across reset_transient!)
        self.surprise_ema = mx.full((self.P,), 0.5, dtype=mx.float32)
        self.wm_usage_ema = mx.zeros((self.P,), dtype=mx.float32)

        # Cached forward outputs for local predictive-Oja update
        self.last_h_proj = mx.zeros((self.P, N_H), dtype=mx.float32)
        self.last_logits = mx.zeros((self.P, VOCAB_BYTES), dtype=mx.float32)
        self.last_g_wm = mx.zeros((self.P,), dtype=mx.float32)
        self.last_g_ach = mx.zeros((self.P,), dtype=mx.float32)

        # Precompute static valid mask and row lr template
        self._valid_ctx = mx.array(VALID_CTX_MASK[None, :, :])
        self._row_is_hf = mx.concatenate([mx.ones((N_HF,), dtype=mx.float32), mx.zeros((N_HM,), dtype=mx.float32)], axis=0)[None, :, None]
        self._row_is_hm = 1.0 - self._row_is_hf
        self.eval_state()

    def eval_state(self) -> None:
        mx.eval(
            self.mask_ctx,
            self.mask_out,
            self.w_ctx,
            self.w_out_slow,
            self.w_out_fast,
            self.trophic_ctx,
            self.trophic_out,
            self.h_hf,
            self.v_hf,
            self.h_hm,
            self.v_hm,
            self.s_lag1,
            self.f_lag1,
            self.f_lag2,
            self.has_lag1,
            self.has_lag2,
            self.surprise_ema,
            self.wm_usage_ema,
        )

    def reset_transient(self) -> None:
        """Wipe all transient firing & thalamic lag buffers (leaves synapses & epigenetics intact!)."""
        self.h_hf = mx.zeros((self.P, N_HF), dtype=mx.float32)
        self.v_hf = mx.zeros((self.P, N_HF), dtype=mx.float32)
        self.h_hm = mx.zeros((self.P, N_HM), dtype=mx.float32)
        self.v_hm = mx.zeros((self.P, N_HM), dtype=mx.float32)
        self.s_cur_last = mx.zeros((self.P, N_SCUR), dtype=mx.float32)
        self.s_lag1 = mx.zeros((self.P, N_SLAG), dtype=mx.float32)
        self.f_cur_last = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.f_lag1 = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.f_lag2 = mx.zeros((self.P, GATE_DIM), dtype=mx.float32)
        self.has_lag1 = mx.zeros((self.P,), dtype=mx.float32)
        self.has_lag2 = mx.zeros((self.P,), dtype=mx.float32)

    def epigenetic_gains(self) -> tuple[mx.array, mx.array]:
        """Return (epi_plast_gain, epi_mem_gain) each [P] in (0, 1)."""
        ep = self.dna.epi_plast_w
        em = self.dna.epi_mem_w
        p_gain = mx.sigmoid(ep[:, 0] + ep[:, 1] * self.surprise_ema + ep[:, 2] * self.wm_usage_ema)
        m_gain = mx.sigmoid(em[:, 0] + em[:, 1] * self.surprise_ema + em[:, 2] * self.wm_usage_ema)
        return p_gain, m_gain

    def _lookup_receptors(self, byte_ids: np.ndarray | mx.array) -> tuple[mx.array, mx.array]:
        b_mx = byte_ids if isinstance(byte_ids, mx.array) else mx.array(np.asarray(byte_ids, dtype=np.int32))
        if b_mx.ndim == 0:
            b_mx = mx.broadcast_to(b_mx[None], (self.P,))
        p_idx = mx.arange(self.P, dtype=mx.int32)
        s_cur = self.dna.rec64[p_idx, b_mx]  # [P, 64]
        f_cur = self.dna.gate_feat[b_mx]     # [P, 16]
        return s_cur, f_cur

    def forward_byte(self, byte_ids: np.ndarray | int, return_preds: bool = True) -> tuple[np.ndarray | None, mx.array]:
        """Process one raw byte per organism across the 24-microcolumn cortex and return (pred_bytes, logits)."""
        if isinstance(byte_ids, (int, np.integer)):
            b_arr = np.full(self.P, int(byte_ids), dtype=np.int32)
        else:
            b_arr = np.asarray(byte_ids, dtype=np.int32)
        s_cur, f_cur = self._lookup_receptors(b_arr)
        self.s_cur_last = s_cur
        self.f_cur_last = f_cur

        w_ctx_eff = self.w_ctx * self.mask_ctx
        # 1. Slow prefrontal working-memory microcolumns `H_mem` (gated by evolved PBWM gate)
        g_wm_raw = mx.sum(self.f_lag1 * self.dna.w_wm, axis=-1) + self.dna.b_wm - 1.5
        g_wm = mx.sigmoid(g_wm_raw) * self.has_lag1  # [P]
        self.last_g_wm = g_wm

        in_hm = mx.einsum("pi,pij->pj", s_cur, w_ctx_eff[:, SLICE_SCUR, T_SLICE_HM])
        rec_hm = mx.einsum("pi,pij->pj", self.h_hm, w_ctx_eff[:, SLICE_HM, T_SLICE_HM])
        # Strictly zero-leak when mask_ctx == 0; decays cleanly as 0.05^L if H_mem->H_mem is pruned!
        g_wm_b = g_wm[:, None]
        v_hm_next = (1.0 - g_wm_b) * (0.05 * self.v_hm + 0.95 * rec_hm) + g_wm_b * in_hm
        h_hm_next = _kwta_l2(v_hm_next, k=K_WTA_CORTEX)
        self.v_hm = v_hm_next
        self.h_hm = h_hm_next

        # 2. Fast associative microcolumns `H_fast` (multi-tick settling with Dale signs + k-WTA)
        d_s_cur = mx.einsum("pi,pij->pj", s_cur, w_ctx_eff[:, SLICE_SCUR, T_SLICE_HF])
        d_s_lag = mx.einsum("pi,pij->pj", self.s_lag1, w_ctx_eff[:, SLICE_SLAG, T_SLICE_HF])
        d_hm_hf = mx.einsum("pi,pij->pj", h_hm_next, w_ctx_eff[:, SLICE_HM, T_SLICE_HF])
        static_hf_drive = d_s_lag + 0.25 * d_s_cur + self.dna.hf_mem_mix[:, None] * d_hm_hf

        w_hf_rec = w_ctx_eff[:, SLICE_HF, T_SLICE_HF] * self.dna.dale_sign[:, SLICE_HF, None]
        tau = self.dna.tau_hf[:, None]
        gain = self.dna.ctx_gain[:, None]
        halt_eps = self.dna.halt_eps
        h_hf_cur = self.h_hf
        v_hf_cur = self.v_hf
        halted = mx.zeros((self.P,), dtype=mx.bool_)

        for tick in range(MAX_CORTEX_TICKS):
            rec_hf = 0.08 * mx.einsum("pi,pij->pj", h_hf_cur, w_hf_rec)
            drive_hf = (static_hf_drive + rec_hf) * gain
            v_next = (1.0 - tau) * v_hf_cur + tau * drive_hf
            h_next = _kwta_l2(v_next, k=K_WTA_CORTEX)
            delta = mx.mean(mx.abs(h_next - h_hf_cur), axis=-1)
            if tick == 0:
                v_hf_cur = v_next
                h_hf_cur = h_next
            else:
                keep = (~halted)[:, None]
                v_hf_cur = mx.where(keep, v_next, v_hf_cur)
                h_hf_cur = mx.where(keep, h_next, h_hf_cur)
                halted = halted | (delta < halt_eps)

        self.v_hf = v_hf_cur
        self.h_hf = h_hf_cur

        # 3. 256-byte cortical readout projection (`[H_fast, H_mem] -> Readout256`)
        h_proj = mx.concatenate([h_hf_cur, h_hm_next], axis=-1)  # [P, 256]
        self.last_h_proj = h_proj
        w_out_eff = (self.w_out_slow + self.w_out_fast) * self.mask_out
        logits = mx.einsum("pi,piv->pv", h_proj, w_out_eff) * self.dna.beta_logit[:, None]
        self.last_logits = logits
        preds = np.argmax(np.array(logits), axis=-1).astype(np.int32) if return_preds else None
        return preds, logits

    def plasticity_byte(self, next_bytes: np.ndarray | int) -> None:
        """Zero-backprop Rao-Ballard local predictive-Oja update gated by evolved ACh gate."""
        if isinstance(next_bytes, (int, np.integer)):
            nb_mx = mx.full((self.P,), int(next_bytes), dtype=mx.int32)
        else:
            nb_mx = mx.array(np.asarray(next_bytes, dtype=np.int32))

        # 1. Evolved cholinergic encode-vs-retrieve gate reading 2-step lagged thalamic parity trace
        g_ach_raw = mx.sum(self.f_lag2 * self.dna.w_ach, axis=-1) + self.dna.b_ach
        g_ach = mx.sigmoid(g_ach_raw) * self.has_lag2  # [P]
        self.last_g_ach = g_ach

        # 2. Local predictive error on 256-byte readout
        probs = mx.softmax(self.last_logits, axis=-1)
        target_oh = (mx.arange(VOCAB_BYTES, dtype=mx.int32)[None, :] == nb_mx[:, None]).astype(mx.float32)
        err = target_oh - probs  # [P, 256]
        surprise = 0.5 * mx.sum(mx.abs(err), axis=-1)  # [P] in [0, 1]

        # 3. Epigenetic slow states (frozen when epigenetic_locked=True during cross-swap)
        wm_norm = mx.linalg.norm(self.h_hm, axis=-1)  # ~1.0 when H_mem active, ~0.0 when silent
        if not self.epigenetic_locked:
            a_e = 0.03
            # Track volatility only when encoding gate is open (prevents silent query bias)
            self.surprise_ema = (1.0 - a_e * g_ach) * self.surprise_ema + (a_e * g_ach) * surprise
            self.wm_usage_ema = (1.0 - a_e) * self.wm_usage_ema + a_e * wm_norm

        epi_plast, epi_mem = self.epigenetic_gains()
        lr_hf = self.dna.eta_out_hf * (0.4 + 1.6 * epi_plast)
        lr_hm = self.dna.eta_out_hm * (0.4 + 1.6 * epi_mem)
        lr_rows = lr_hf[:, None, None] * self._row_is_hf + lr_hm[:, None, None] * self._row_is_hm

        # 4. Signed local outer-product predictive-Oja update on masked 256x256 readout
        h_proj = self.last_h_proj
        dw = (lr_rows * g_ach[:, None, None]) * (h_proj[:, :, None] * err[:, None, :])
        # Oja decay touches ONLY active presynaptic rows so idle keys persist indefinitely!
        oja = self.dna.eta_oja[:, None, None] * (g_ach[:, None, None] * mx.square(h_proj)[:, :, None]) * self.w_out_fast
        lam = self.dna.lambda_out[:, None, None] * (0.1 + 0.9 * g_ach[:, None, None])

        wf_next = (1.0 - lam) * self.w_out_fast + dw - oja
        wf_next = mx.clip(wf_next, -W_OUT_MAX, W_OUT_MAX) * self.mask_out

        # Slow consolidation when ACh gate open and surprise moderate/low
        eta_c = (self.dna.eta_cons * g_ach)[:, None, None]
        ws_next = (1.0 - eta_c) * self.w_out_slow + eta_c * wf_next
        ws_next = mx.clip(ws_next, -W_OUT_MAX, W_OUT_MAX) * self.mask_out

        # Per-row L2 norm conservation cap
        row_norm = mx.linalg.norm(ws_next + wf_next, axis=-1, keepdims=True)
        scale = mx.minimum(1.0, ROW_NORM_CAP / (row_norm + 1e-6))
        self.w_out_fast = (wf_next * scale) * self.mask_out
        self.w_out_slow = (ws_next * scale) * self.mask_out

        # 5. Vectorized BDNF-like trophic utility accumulation for structural pruning
        td = self.dna.trophic_decay[:, None, None]
        u_out = mx.abs(dw) + 0.25 * (mx.abs(h_proj)[:, :, None] * mx.abs(self.w_out_fast + self.w_out_slow))
        self.trophic_out = (td * self.trophic_out + (1.0 - td) * u_out) * self.mask_out

        h_pre = mx.concatenate([self.s_cur_last, self.s_lag1, self.h_hf, self.h_hm], axis=-1)
        h_post = h_proj
        u_ctx = mx.abs(h_pre[:, :, None] * h_post[:, None, :] * self.w_ctx)
        self.trophic_ctx = (td * self.trophic_ctx + (1.0 - td) * u_ctx) * self.mask_ctx

        # 6. Advance thalamic lag relays
        self.f_lag2 = self.f_lag1
        self.has_lag2 = self.has_lag1
        self.f_lag1 = self.f_cur_last
        self.s_lag1 = self.s_cur_last
        self.has_lag1 = mx.ones((self.P,), dtype=mx.float32)

    def _remodel_tensor(
        self,
        mask: np.ndarray,
        trophic: np.ndarray,
        aff: np.ndarray,
        valid: np.ndarray,
        prune_rates: np.ndarray,
        sprout_ratios: np.ndarray,
        min_dens: np.ndarray,
    ) -> np.ndarray:
        """Fast vectorized quantile pruning + sprouting per organism (zero Python edge loops)."""
        P = mask.shape[0]
        flat_v = valid.reshape(-1) > 0.5
        n_valid = int(flat_v.sum())
        out_mask = mask.copy()

        for p in range(P):
            m = out_mask[p].reshape(-1)
            active = (m > 0.5) & flat_v
            n_active = int(active.sum())
            n_min = int(max(64, round(float(min_dens[p]) * n_valid)))
            if n_active <= n_min:
                continue

            n_prune = int(min(n_active - n_min, max(1, round(n_active * float(prune_rates[p])))))
            # Rank only active edges; push dormant edges to +inf so partition selects lowest active scores
            sc = np.where(active, trophic[p].reshape(-1), np.inf)
            kth_val = float(np.partition(sc, n_prune - 1)[n_prune - 1])
            prune_sel = active & (sc <= kth_val)
            # Trim exact count in case of ties (e.g., many zero-trophic silent synapses!)
            idx_prune = np.nonzero(prune_sel)[0]
            if len(idx_prune) > n_prune:
                # Prefer pruning lowest developmental affinity among tied trophic scores
                aff_tie = aff[p].reshape(-1)[idx_prune]
                idx_prune = idx_prune[np.argsort(aff_tie)[:n_prune]]
            m[idx_prune] = 0.0

            # Sprout fewer dormant edges than pruned -> net infant->adult trimming
            n_sprout = int(max(1, round(len(idx_prune) * float(sprout_ratios[p]))))
            dormant = (m < 0.5) & flat_v
            idx_dorm = np.nonzero(dormant)[0]
            if len(idx_dorm) > 0:
                sp_sc = aff[p].reshape(-1)[idx_dorm] + self.rng.normal(0.0, 0.05, size=len(idx_dorm)).astype(np.float32)
                take = min(n_sprout, len(idx_dorm))
                if take < len(idx_dorm):
                    pick = idx_dorm[np.argpartition(sp_sc, -take)[-take:]]
                else:
                    pick = idx_dorm
                m[pick] = 1.0

            out_mask[p] = m.reshape(mask.shape[1:])
        return out_mask

    def developmental_remodel(self) -> None:
        """Apply habitat-driven pruning and sprouting across all 163,840 candidate synapses."""
        prune_rates = np.array(self.dna.prune_rate)
        sprout_ratios = np.array(self.dna.sprout_ratio)
        min_dens = np.array(self.dna.min_density)
        aff_ctx = np.array(self.dna.aff_ctx)
        aff_out = np.array(self.dna.aff_out)

        new_m_ctx = self._remodel_tensor(
            np.array(self.mask_ctx),
            np.array(self.trophic_ctx),
            aff_ctx,
            VALID_CTX_MASK,
            prune_rates,
            sprout_ratios,
            min_dens,
        )
        valid_out = np.ones((N_H, VOCAB_BYTES), dtype=np.float32)
        new_m_out = self._remodel_tensor(
            np.array(self.mask_out),
            np.array(self.trophic_out),
            aff_out,
            valid_out,
            prune_rates,
            sprout_ratios,
            min_dens,
        )

        # Initialize newly sprouted intra-cortical synapses gently while zeroing pruned edges
        old_m_ctx = np.array(self.mask_ctx)
        sprouted_ctx = (new_m_ctx > 0.5) & (old_m_ctx < 0.5)
        w_ctx_np = np.array(self.w_ctx) * new_m_ctx
        if np.any(sprouted_ctx):
            w_ctx_np[sprouted_ctx] = np.maximum(0.02, np.array(self.dna.w_ctx_init)[sprouted_ctx])

        self.mask_ctx = mx.array(new_m_ctx)
        self.mask_out = mx.array(new_m_out)
        self.w_ctx = mx.array(w_ctx_np) * self.mask_ctx
        self.w_out_fast = self.w_out_fast * self.mask_out
        self.w_out_slow = self.w_out_slow * self.mask_out
        self.trophic_ctx = self.trophic_ctx * self.mask_ctx
        self.trophic_out = self.trophic_out * self.mask_out

    def topology_stats(self) -> dict[str, np.ndarray]:
        """Compute microcolumnar tract densities, readout split, and epigenetic states."""
        mc = np.array(self.mask_ctx)          # [P, 384, 256]
        mo = np.array(self.mask_out)          # [P, 256, 256]
        ic = np.array(self.infant_mask_ctx)
        io = np.array(self.infant_mask_out)

        active_ctx = mc.sum(axis=(1, 2))
        active_out = mo.sum(axis=(1, 2))
        active_total = active_ctx + active_out
        infant_total = np.maximum((ic.sum(axis=(1, 2)) + io.sum(axis=(1, 2))), 1.0)
        n_valid_total = float((VALID_CTX_MASK > 0.5).sum() + N_CANDIDATE_OUT)

        hf_out_edges = mo[:, T_SLICE_HF, :].sum(axis=(1, 2))
        hm_out_edges = mo[:, T_SLICE_HM, :].sum(axis=(1, 2))
        slag_hf_edges = (mc * MASK_CTX_SLAG_HF[None, :, :]).sum(axis=(1, 2))
        scur_hm_edges = (mc * MASK_CTX_SCUR_HM[None, :, :]).sum(axis=(1, 2))
        hm_rec_edges = (mc * MASK_CTX_HM_REC[None, :, :]).sum(axis=(1, 2))
        hf_rec_edges = (mc * MASK_CTX_HF_REC[None, :, :]).sum(axis=(1, 2))
        hm_autapse = np.diagonal(mc[:, SLICE_HM, T_SLICE_HM], axis1=1, axis2=2).sum(axis=-1)

        epi_plast, epi_mem = self.epigenetic_gains()
        return {
            "active_ctx_synapses": active_ctx,
            "active_out_synapses": active_out,
            "active_total_synapses": active_total,
            "infant_total_synapses": infant_total,
            "synapse_density": active_total / n_valid_total,
            "pruning_ratio": 1.0 - active_total / infant_total,
            "hf_out_density": hf_out_edges / float(N_HF * VOCAB_BYTES),
            "hm_out_density": hm_out_edges / float(N_HM * VOCAB_BYTES),
            "slag_hf_density": slag_hf_edges / float(N_SLAG * N_HF),
            "scur_hm_density": scur_hm_edges / float(N_SCUR * N_HM),
            "hm_rec_density": hm_rec_edges / float(N_HM * N_HM),
            "hf_rec_density": hf_rec_edges / float(N_HF * N_HF),
            "hm_autapse_count": hm_autapse,
            "epi_plast_gain": np.array(epi_plast),
            "epi_mem_gain": np.array(epi_mem),
            "wm_usage_ema": np.array(self.wm_usage_ema),
            "surprise_ema": np.array(self.surprise_ema),
        }
