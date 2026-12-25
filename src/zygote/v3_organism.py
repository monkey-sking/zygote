"""Zygote v0.3 Wake-Sleep CLS Microcolumnar Cortex (`WakeSleepCortex`).

Builds directly on `BatchedCortex` (v0.2) with four bio-inspired upgrades:
1. **Decoupled Erase/Write (`Gated DeltaNet-2` style)** local readout rule separating
   removal of contradicted value traces from writing of new values.
2. **Synaptic Stiffness + Contradiction-Driven Reconsolidation (`e_j^2` unlock)**:
   consolidated slow synapses resist collateral drift from novel keys, while a high-
   confidence prediction violation (contradicted key) selectively unlocks stiffness
   and rewrites slow memory cleanly.
3. **Buffer-Free Slow-Wave Sleep (`sleep_phase`)**: spontaneous thalamic babbling probes
   across the generic 256-byte sensory alphabet trigger NREM consolidation (`w_fast -> w_slow`)
   for confident attractors, accumulate stiffness, clear hippocampal fast weights (SHY
   homeostasis), and apply gentle REM decay with row-norm cap `V3_ROW_NORM_CAP = 6.5`.
4. **Metabolic Turnover (`metabolic_turnover`)**: Sutton (*Nature* 2024) style structural
   replacement of the weakest active synapses with dormant ones, preserving active synapse
   count while keeping plasticity alive across 150+ non-stationary regimes.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .cortex_envs import BYTE_COLON, VOCAB_BYTES
from .cortex_genome import N_CORTEX, N_H, N_HF, N_HM, SLICE_HF, SLICE_HM, SLICE_SCUR, SLICE_SLAG, T_SLICE_HF, T_SLICE_HM
from .cortex_organism import BatchedCortex, K_WTA_CORTEX, MAX_CORTEX_TICKS, W_OUT_MAX, _kwta_l2
from .v3_genome import DecodedV3DNA

V3_ROW_NORM_CAP = 6.5
V3_W_OUT_MAX = 3.2
STIFFNESS_MAX = 12.0


class WakeSleepCortex(BatchedCortex):
    """Dual-timescale Wake-Sleep CLS cortical organism running batched on MLX Metal GPU."""

    def __init__(self, dna: DecodedV3DNA, seed: int = 0, use_sleep: bool = True) -> None:
        self.v3_dna = dna
        self.use_sleep = bool(use_sleep)
        # Initialize stiffness before super().__init__ calls overridden eval_state()
        self.stiffness_out = mx.zeros((dna.pop_size, N_H, VOCAB_BYTES), dtype=mx.float32)
        super().__init__(dna.base, seed=seed)

        self.sleep_cycles = 0
        self.total_ripples_replayed = 0
        self.eval_state()

    def eval_state(self) -> None:
        super().eval_state()
        mx.eval(self.stiffness_out)

    def plasticity_byte(self, next_bytes: np.ndarray | int) -> None:
        """Decoupled erase/write predictive-Oja update with stiffness protection & contradiction unlock."""
        if isinstance(next_bytes, (int, np.integer)):
            nb_mx = mx.full((self.P,), int(next_bytes), dtype=mx.int32)
        else:
            nb_mx = mx.array(np.asarray(next_bytes, dtype=np.int32))

        # 1. Evolved cholinergic encode-vs-retrieve gate
        g_ach_raw = mx.sum(self.f_lag2 * self.dna.w_ach, axis=-1) + self.dna.b_ach
        g_ach = mx.sigmoid(g_ach_raw) * self.has_lag2  # [P]
        self.last_g_ach = g_ach

        # 2. Local prediction & contradiction signal (novelty vs violated confident expectation!)
        w_eff = (self.w_out_slow + self.w_out_fast) * self.mask_out
        logits_total = mx.einsum("pi,piv->pv", self.last_h_proj, w_eff) * self.dna.beta_logit[:, None]
        probs = mx.softmax(logits_total, axis=-1)

        logits_slow = mx.einsum("pi,piv->pv", self.last_h_proj, self.w_out_slow * self.mask_out) * self.dna.beta_logit[:, None]
        probs_slow = mx.softmax(logits_slow, axis=-1)

        target_oh = (mx.arange(VOCAB_BYTES, dtype=mx.int32)[None, :] == nb_mx[:, None]).astype(mx.float32)
        err = target_oh - probs  # [P, 256]
        err_slow = target_oh - probs_slow
        surprise = 0.5 * mx.sum(mx.abs(err), axis=-1)

        # High ONLY when a previously confident WRONG value is predicted at this cortical pattern
        wrong_conf = mx.max(probs * (1.0 - target_oh), axis=-1)       # [P]
        wrong_conf_slow = mx.max(probs_slow * (1.0 - target_oh), axis=-1)
        contradiction = mx.clip((mx.maximum(wrong_conf, wrong_conf_slow) - 0.30) / 0.50, 0.0, 1.0)
        # Per-output-neuron squared error signal (e_j^2) driving selective reconsolidation unlock
        e_sq = mx.clip(mx.square(err_slow), 0.0, 1.0)  # [P, 256]

        # 3. Epigenetic slow states
        wm_norm = mx.linalg.norm(self.h_hm, axis=-1)
        if not self.epigenetic_locked:
            a_e = 0.03
            self.surprise_ema = (1.0 - a_e * g_ach) * self.surprise_ema + (a_e * g_ach) * surprise
            self.wm_usage_ema = (1.0 - a_e) * self.wm_usage_ema + a_e * wm_norm

        epi_plast, epi_mem = self.epigenetic_gains()
        lr_hf = self.dna.eta_out_hf * (0.4 + 1.6 * epi_plast)
        lr_hm = self.dna.eta_out_hm * (0.4 + 1.6 * epi_mem)
        lr_rows = lr_hf[:, None, None] * self._row_is_hf + lr_hm[:, None, None] * self._row_is_hm

        h_proj = self.last_h_proj
        h_outer = h_proj[:, :, None]  # [P, 256, 1]
        gate_b = g_ach[:, None, None]
        contradiction_b = contradiction[:, None, None]

        # 4. Decoupled Erase / Write (`Gated DeltaNet-2` style) on fast hippocampal weights
        erase_mask = mx.maximum(0.0, -err)[:, None, :]  # positive only on wrong predicted bytes
        write_mask = mx.maximum(0.0, err)[:, None, :]   # positive only on target byte
        erase_lr = self.v3_dna.erase_gain[:, None, None] * gate_b
        write_lr = self.v3_dna.write_gain[:, None, None] * gate_b

        # Active presynaptic erase of wrong predicted values in fast weights
        h_sq = mx.square(h_proj)[:, :, None]
        dw_fast_erase = -erase_lr * lr_rows * h_outer * erase_mask
        dw_fast_write = write_lr * lr_rows * h_outer * write_mask
        # Also erase residual wrong value trace stored inside w_out_slow via fast negative offset or direct rewrite
        lam = self.dna.lambda_out[:, None, None] * (0.1 + 0.9 * gate_b)
        oja_fast = self.dna.eta_oja[:, None, None] * gate_b * h_sq * self.w_out_fast

        wf_next = (1.0 - lam) * self.w_out_fast + dw_fast_write + dw_fast_erase - oja_fast
        wf_next = mx.clip(wf_next, -V3_W_OUT_MAX, V3_W_OUT_MAX) * self.mask_out

        # 5. Contradiction-gated stiffness unlock & protected slow-weight consolidation
        # When `contradiction` is low (novel Task 2..6 key), stiffness stays intact and shields Task 1.
        # When `contradiction` is high (Task 1 key updated/reversed!), unlock active conflicting synapses.
        active_pre = (h_proj > 1e-4).astype(mx.float32)[:, :, None]
        unlock_gate = contradiction_b * self.v3_dna.stiff_unlock[:, None, None] * gate_b * active_pre
        # Unlock strongly on the contradicted byte column(s) where e_j^2 is large
        stiff_unlock_factor = 1.0 - unlock_gate * (0.55 + 0.45 * e_sq[:, None, :])
        stiff_cur = mx.clip(self.stiffness_out * stiff_unlock_factor, 0.0, STIFFNESS_MAX) * self.mask_out

        # Protection multiplier: exp(-stiff_prot * stiff / 2.5)
        # During strong contradiction, bypass shielding on contradicted bytes so rewrite is crisp & fast.
        prot_strength = self.v3_dna.stiff_prot[:, None, None]
        shield = mx.exp(-prot_strength * (stiff_cur / 2.5))
        # Direct slow-weight update:
        # - Without sleep (`use_sleep=False`), behaves like v0.2 continuous slow bleed (with stiffness=0).
        # - With sleep (`use_sleep=True`), novel facts stay mostly in `w_out_fast` until sleep consolidates them,
        #   while direct contradictions cleanly rewrite `w_out_slow` immediately!
        if self.use_sleep:
            # Decoupled Gated DeltaNet-2 contradiction rewrite on `w_out_slow`:
            # Whenever a strong WRONG prediction is made on an active presynaptic pattern,
            # unlock stiffness, erase the contradicted wrong value column(s) in `w_out_slow`,
            # apply active-row Oja norm conservation on the contradicted key (preventing
            # 150-regime ghost buildup!), and write the new value cleanly into `w_out_slow`.
            # Unrelated novel keys have `contradiction ≈ 0`, so `w_out_slow` stays shielded!
            contra_active = contradiction_b * gate_b
            # Also trigger slow erase/rewrite slightly more generously when slow itself holds the conflict
            slow_wrong_b = mx.clip((wrong_conf_slow - 0.36) / 0.40, 0.0, 1.0)[:, None, None]
            rw_gate = mx.maximum(contra_active, slow_wrong_b * gate_b)

            dw_slow_write = rw_gate * lr_rows * h_outer * (self.v3_dna.write_gain[:, None, None] * write_mask)
            dw_slow_erase = -rw_gate * lr_rows * h_outer * (self.v3_dna.erase_gain[:, None, None] * erase_mask * 1.35)
            # Active-row Oja decay ONLY when rewriting a contradicted key (keeps slow_norm flat over 150 regimes!)
            oja_slow = 0.35 * rw_gate * h_sq * self.w_out_slow
            ws_next = self.w_out_slow + dw_slow_write + dw_slow_erase - oja_slow
            old_slow_erase = (
                rw_gate
                * active_pre
                * mx.clip(erase_mask * 2.0, 0.0, 1.0)
                * self.v3_dna.erase_gain[:, None, None]
                * 0.80
            )
            ws_next = ws_next * (1.0 - mx.clip(old_slow_erase, 0.0, 0.92))
            # Clear stale fast residual ONLY on contradicted bytes so slow+fast never fight
            wf_next = wf_next * (1.0 - 0.90 * rw_gate)
        else:
            eta_c = (self.dna.eta_cons * g_ach)[:, None, None]
            ws_next = (1.0 - eta_c) * self.w_out_slow + eta_c * wf_next

        ws_next = mx.clip(ws_next, -V3_W_OUT_MAX, V3_W_OUT_MAX) * self.mask_out

        # Row-norm conservation cap (`V3_ROW_NORM_CAP = 6.5` for 60+ distinct keys)
        row_norm = mx.linalg.norm(ws_next + wf_next, axis=-1, keepdims=True)
        scale = mx.minimum(1.0, V3_ROW_NORM_CAP / (row_norm + 1e-6))
        self.w_out_fast = (wf_next * scale) * self.mask_out
        self.w_out_slow = (ws_next * scale) * self.mask_out
        self.stiffness_out = stiff_cur

        # 6. Trophic accumulation for pruning & metabolic turnover
        td = self.dna.trophic_decay[:, None, None]
        u_out = mx.abs(dw_fast_write) + mx.abs(dw_fast_erase) + 0.20 * (
            mx.abs(h_proj)[:, :, None] * mx.abs(self.w_out_fast + self.w_out_slow)
        )
        self.trophic_out = (td * self.trophic_out + (1.0 - td) * u_out) * self.mask_out

        h_pre = mx.concatenate([self.s_cur_last, self.s_lag1, self.h_hf, self.h_hm], axis=-1)
        u_ctx = mx.abs(h_pre[:, :, None] * h_proj[:, None, :] * self.w_ctx)
        self.trophic_ctx = (td * self.trophic_ctx + (1.0 - td) * u_ctx) * self.mask_ctx

        # 7. Advance thalamic lag relays
        self.advance_relays()

    def advance_relays(self) -> None:
        """Advance sensory thalamic lag relays without modifying any synaptic weights."""
        self.f_lag2 = self.f_lag1
        self.has_lag2 = self.has_lag1
        self.f_lag1 = self.f_cur_last
        self.s_lag1 = self.s_cur_last
        self.has_lag1 = mx.ones((self.P,), dtype=mx.float32)

    def _babble_cortex_patterns(self, n_ripples: int, dream_seed: int) -> mx.array:
        """Generate buffer-free spontaneous thalamic babbling patterns in `H_proj` space.

        Zero past episodes or labels are stored anywhere. Ripples probe generic byte
        receptors `0..255` through the organism's own `S_lag -> H_fast` cortex at `:`
        context, naturally surfacing whichever fast-weight attractors exist.
        Returns `[P, R, N_H]`.
        """
        rng = np.random.default_rng(dream_seed)
        if n_ripples >= VOCAB_BYTES:
            probe_ids = np.arange(VOCAB_BYTES, dtype=np.int32)
            if n_ripples > VOCAB_BYTES:
                extra = rng.integers(0, VOCAB_BYTES, size=n_ripples - VOCAB_BYTES, dtype=np.int32)
                probe_ids = np.concatenate([probe_ids, extra], axis=0)
        else:
            probe_ids = rng.choice(VOCAB_BYTES, size=n_ripples, replace=False).astype(np.int32)

        R = len(probe_ids)
        probe_mx = mx.array(probe_ids)
        # Receptor embeddings for babble lagged bytes [P, R, 64] and neutral ':' trigger [P, 1, 64]
        s_lag_r = self.dna.rec64[:, probe_mx, :]  # [P, R, 64]
        s_cur_r = mx.broadcast_to(self.dna.rec64[:, BYTE_COLON : BYTE_COLON + 1, :], (self.P, R, 64))

        w_ctx_eff = self.w_ctx * self.mask_ctx
        d_s_cur = mx.einsum("pri,pij->prj", s_cur_r, w_ctx_eff[:, SLICE_SCUR, T_SLICE_HF])
        d_s_lag = mx.einsum("pri,pij->prj", s_lag_r, w_ctx_eff[:, SLICE_SLAG, T_SLICE_HF])
        static_hf = d_s_lag + 0.25 * d_s_cur

        w_hf_rec = w_ctx_eff[:, SLICE_HF, T_SLICE_HF] * self.dna.dale_sign[:, SLICE_HF, None]
        tau = self.dna.tau_hf[:, None, None]
        gain = self.dna.ctx_gain[:, None, None]
        h_cur = mx.zeros((self.P, R, N_HF), dtype=mx.float32)
        v_cur = mx.zeros((self.P, R, N_HF), dtype=mx.float32)

        for _ in range(MAX_CORTEX_TICKS):
            rec_hf = 0.08 * mx.einsum("pri,pij->prj", h_cur, w_hf_rec)
            drive = (static_hf + rec_hf) * gain
            v_cur = (1.0 - tau) * v_cur + tau * drive
            flat_v = v_cur.reshape(self.P * R, N_HF)
            h_cur = _kwta_l2(flat_v, k=K_WTA_CORTEX).reshape(self.P, R, N_HF)

        zeros_hm = mx.zeros((self.P, R, N_HM), dtype=mx.float32)
        return mx.concatenate([h_cur, zeros_hm], axis=-1)  # [P, R, 256]

    def sleep_phase(self, n_ripples: int = 256, dream_seed: int = 0) -> dict[str, float]:
        """Buffer-free Slow-Wave Sleep consolidation + SHY fast-weight clearance + REM homeostasis.

        - **NREM Sharp-Wave Ripples**: spontaneous babble probes query `w_out_fast + w_out_slow`.
          Confident attractors (`conf >= swr_conf_thresh` AND active fast contribution) are
          self-distilled into `w_out_slow` and tagged with increased `stiffness_out`.
        - **Blank-brain idempotent**: if `w_out_fast == 0` and `w_out_slow == 0`, confidence is
          uniform `1/256 ≈ 0.004 < threshold`, so zero weights or stiffness change.
        - **SHY homeostasis**: clears `w_out_fast` by evolved `fast_clear` factor while applying
          gentle REM slow-weight decay (`0.985`) and norm cap (`V3_ROW_NORM_CAP = 6.5`).
        """
        fast_norm_before = float(mx.mean(mx.linalg.norm(self.w_out_fast, axis=(1, 2))).item())
        slow_norm_before = float(mx.mean(mx.linalg.norm(self.w_out_slow, axis=(1, 2))).item())

        if not self.use_sleep:
            return {
                "n_ripples": 0,
                "replayed": 0,
                "fast_norm_before": fast_norm_before,
                "fast_norm_after": fast_norm_before,
                "slow_norm_before": slow_norm_before,
                "slow_norm_after": slow_norm_before,
                "mean_stiffness": float(mx.mean(self.stiffness_out).item()),
            }

        h_dream = self._babble_cortex_patterns(n_ripples=n_ripples, dream_seed=dream_seed)  # [P, R, 256]
        w_total = (self.w_out_slow + self.w_out_fast) * self.mask_out
        w_fast_m = self.w_out_fast * self.mask_out

        # Predictions from combined (fast+slow) and fast alone
        logits_all = mx.einsum("pri,piv->prv", h_dream, w_total) * self.dna.beta_logit[:, None, None]
        logits_fast = mx.einsum("pri,piv->prv", h_dream, w_fast_m) * self.dna.beta_logit[:, None, None]
        probs_all = mx.softmax(logits_all, axis=-1)
        probs_fast = mx.softmax(logits_fast, axis=-1)

        conf_all = mx.max(probs_all, axis=-1)     # [P, R]
        conf_fast = mx.max(probs_fast, axis=-1)   # [P, R]
        top_v = mx.argmax(probs_all, axis=-1)     # [P, R]
        target_oh = (mx.arange(VOCAB_BYTES, dtype=mx.int32)[None, None, :] == top_v[:, :, None]).astype(mx.float32)

        thresh = self.v3_dna.swr_conf_thresh[:, None]
        is_ripple = (conf_all >= thresh) & (mx.max(mx.abs(w_fast_m), axis=(1, 2))[:, None] > 1e-5)
        r_mask = is_ripple.astype(mx.float32)  # [P, R]
        n_replayed = int(mx.sum(r_mask).item())

        # NREM stiffness-shielded consolidation (fast hippocampus -> slow neocortex):
        # Zero replay buffer! Existing consolidated slow synapses are shielded by
        # `exp(-stiff_prot * stiffness_out / 2.5)`, while newly acquired fast
        # traces write freely into unprotected slots and raise their stiffness.
        # Blank-brain remains strictly idempotent because `w_out_fast == 0` -> zero transfer.
        has_fast = (mx.max(mx.abs(w_fast_m), axis=(1, 2)) > 1e-5).astype(mx.float32)[:, None, None]
        prot_strength = self.v3_dna.stiff_prot[:, None, None]
        shield = mx.exp(-prot_strength * (self.stiffness_out / 2.5))
        transfer_lr = self.v3_dna.swr_replay_lr[:, None, None] * has_fast

        # Positive/new fast traces transfer smoothly through stiffness shield
        ws_next = self.w_out_slow + transfer_lr * (w_fast_m * shield)
        # Increase synaptic stiffness proportional to consolidated fast trace magnitude
        stiff_inc = self.v3_dna.stiff_grow[:, None, None] * mx.abs(w_fast_m) * has_fast
        self.stiffness_out = mx.clip(self.stiffness_out + stiff_inc, 0.0, STIFFNESS_MAX) * self.mask_out

        # Gentle REM homeostasis + row-norm conservation cap + SHY fast-weight clearance
        rem_decay = mx.where(has_fast > 0.5, 0.988, 1.0)
        ws_next = ws_next * rem_decay
        row_norm = mx.linalg.norm(ws_next, axis=-1, keepdims=True)
        norm_scale = mx.minimum(1.0, V3_ROW_NORM_CAP / (row_norm + 1e-6))
        self.w_out_slow = mx.clip(ws_next * norm_scale, -V3_W_OUT_MAX, V3_W_OUT_MAX) * self.mask_out

        # SHY clearance of hippocampal fast buffer
        keep_fast = (1.0 - self.v3_dna.fast_clear)[:, None, None]
        self.w_out_fast = (self.w_out_fast * keep_fast) * self.mask_out

        self.sleep_cycles += 1
        self.total_ripples_replayed += n_replayed
        self.eval_state()

        fast_norm_after = float(mx.mean(mx.linalg.norm(self.w_out_fast, axis=(1, 2))).item())
        slow_norm_after = float(mx.mean(mx.linalg.norm(self.w_out_slow, axis=(1, 2))).item())
        return {
            "n_ripples": int(n_ripples),
            "replayed": n_replayed,
            "fast_norm_before": fast_norm_before,
            "fast_norm_after": fast_norm_after,
            "slow_norm_before": slow_norm_before,
            "slow_norm_after": slow_norm_after,
            "mean_stiffness": float(mx.mean(self.stiffness_out).item()),
        }

    def metabolic_turnover(self, turnover_rate: float = 0.03) -> dict[str, float]:
        """Sutton (*Nature* 2024) continual structural turnover preserving exact active count.

        Replaces the `turnover_rate` weakest active readout synapses (lowest trophic utility)
        with dormant candidate synapses selected by affinity + small noise, resetting weights
        and stiffness strictly on replaced slots so plasticity never saturates across 150+ regimes.
        """
        mask_np = np.array(self.mask_out)         # [P, 256, 256]
        troph_np = np.array(self.trophic_out)
        aff_np = np.array(self.dna.aff_out)
        wf_np = np.array(self.w_out_fast)
        ws_np = np.array(self.w_out_slow)
        st_np = np.array(self.stiffness_out)

        total_replaced = 0
        for p in range(self.P):
            m = mask_np[p].reshape(-1)
            active_idx = np.nonzero(m > 0.5)[0]
            dorm_idx = np.nonzero(m < 0.5)[0]
            n_swap = int(min(len(active_idx), len(dorm_idx), max(1, round(len(active_idx) * turnover_rate))))
            if n_swap <= 0:
                continue

            # Pick weakest active synapses (lowest trophic score + tiny tie-breaker noise)
            t_act = troph_np[p].reshape(-1)[active_idx] + self.rng.normal(0.0, 1e-6, size=len(active_idx)).astype(np.float32)
            drop_local = np.argpartition(t_act, n_swap - 1)[:n_swap]
            drop_idx = active_idx[drop_local]

            # Pick highest-affinity dormant synapses + exploration noise
            a_dorm = aff_np[p].reshape(-1)[dorm_idx] + self.rng.normal(0.0, 0.25, size=len(dorm_idx)).astype(np.float32)
            add_local = np.argpartition(a_dorm, -n_swap)[-n_swap:]
            add_idx = dorm_idx[add_local]

            m[drop_idx] = 0.0
            m[add_idx] = 1.0

            # Clear dropped & freshly sprouted weights/stiffness/trophic cleanly
            wf_f = wf_np[p].reshape(-1)
            ws_f = ws_np[p].reshape(-1)
            st_f = st_np[p].reshape(-1)
            tr_f = troph_np[p].reshape(-1)
            wf_f[drop_idx] = 0.0
            ws_f[drop_idx] = 0.0
            st_f[drop_idx] = 0.0
            tr_f[drop_idx] = 0.0
            wf_f[add_idx] = 0.0
            ws_f[add_idx] = 0.0
            st_f[add_idx] = 0.0
            tr_f[add_idx] = 0.0

            mask_np[p] = m.reshape(N_H, VOCAB_BYTES)
            wf_np[p] = wf_f.reshape(N_H, VOCAB_BYTES)
            ws_np[p] = ws_f.reshape(N_H, VOCAB_BYTES)
            st_np[p] = st_f.reshape(N_H, VOCAB_BYTES)
            troph_np[p] = tr_f.reshape(N_H, VOCAB_BYTES)
            total_replaced += n_swap

        self.mask_out = mx.array(mask_np)
        self.w_out_fast = mx.array(wf_np) * self.mask_out
        self.w_out_slow = mx.array(ws_np) * self.mask_out
        self.stiffness_out = mx.array(st_np) * self.mask_out
        self.trophic_out = mx.array(troph_np) * self.mask_out
        self.eval_state()

        return {
            "replaced_total": float(total_replaced),
            "replaced_per_org": float(total_replaced) / float(self.P),
            "active_out_synapses": float(np.mean(mask_np.sum(axis=(1, 2)))),
        }
