"""Vectorized MLX population engine for Zygote organisms (`[Pop, N, N]`).

Key biological properties enforced at every step:
1. Strict structural mask (`mask == 0` -> zero conductance, zero trace, zero signal leak).
2. Dale's-law excitatory/inhibitory neuron signs (`+1` / `-1`) with non-negative conductance.
3. Internal deliberation ticks (`1..max_ticks`) with adaptive energy-based halting.
4. Zero-backprop three-factor neuromodulated Oja-homeostatic plasticity + slow consolidation.
5. Epigenetic slow switches responding to experienced volatility & delay-memory demand.
6. Developmental pruning and synaptogenesis (sprouting) driven by BDNF-like trophic utility.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .envs import N_ACTIONS
from .genome import (
    DecodedPopulationDNA,
    MASK_HH,
    MASK_HM_TO_M,
    MASK_HMEM_REC,
    MASK_MEM_PATH,
    MASK_REFLEX,
    MASK_S_TO_HM,
    MASK_S_TO_M,
    MASK_TO_MOTOR,
    N_H_FAST,
    N_H_MEM,
    N_HIDDEN,
    N_SENSORY,
    N_TOTAL,
    SLICE_HF,
    SLICE_HM,
    SLICE_M,
    VALID_EDGE_MASK,
)

W_MAX = 2.5
INCOMING_BUDGET_MAX = 6.0
MAX_TICKS = 5


class BatchedPopulation:
    """Runs `Pop` Zygote organisms in parallel on Apple Silicon GPU via MLX."""

    def __init__(self, dna: DecodedPopulationDNA, seed: int = 0) -> None:
        self.dna = dna
        self.P = dna.pop_size
        self.N = N_TOTAL
        self.rng = np.random.default_rng(seed)

        # Static pathway masks broadcastable to [1, N, N]
        self._valid = mx.array(VALID_EDGE_MASK[None, :, :])
        self._mask_hh = mx.array(MASK_HH[None, :, :])
        self._mask_hmem_rec = mx.array(MASK_HMEM_REC[None, :, :])
        self._mask_rfx = mx.array(MASK_REFLEX[None, :, :])
        self._mask_hm_to_m = mx.array(MASK_HM_TO_M[None, :, :])
        self._mask_to_m = mx.array(MASK_TO_MOTOR[None, :, :])
        self._mask_s_to_m = mx.array(MASK_S_TO_M[None, :, :])
        self._mask_s_to_hm = mx.array(MASK_S_TO_HM[None, :, :])
        self._mask_mem_path = mx.array(MASK_MEM_PATH[None, :, :])
        self.epigenetic_locked = False

        # Structural & synaptic state [P, N, N]
        self.mask = mx.array(dna.init_mask)
        self.infant_mask = mx.array(dna.init_mask)
        self.w_slow = mx.array(dna.w_slow_init)
        self.w_fast = mx.zeros((self.P, self.N, self.N), dtype=mx.float32)
        self.elig = mx.zeros((self.P, self.N, self.N), dtype=mx.float32)
        self.trophic = mx.zeros((self.P, self.N, self.N), dtype=mx.float32)
        self.coact = mx.zeros((self.P, self.N, self.N), dtype=mx.float32)

        # Fast transient neural state [P, N]
        self.h = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.v = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.h_prev = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.h_pre_step = mx.zeros((self.P, self.N), dtype=mx.float32)

        # Slow epigenetic states [P]
        self.r_ema = mx.zeros((self.P,), dtype=mx.float32)
        self.volatility = mx.full((self.P,), 0.5, dtype=mx.float32)
        self.delay_ema = mx.full((self.P,), 0.25, dtype=mx.float32)
        self.last_logits = mx.zeros((self.P, N_ACTIONS), dtype=mx.float32)
        self.eval_state()

    def eval_state(self) -> None:
        """Force MLX lazy graph materialization to keep computation graphs shallow."""
        mx.eval(
            self.mask,
            self.w_slow,
            self.w_fast,
            self.elig,
            self.trophic,
            self.coact,
            self.h,
            self.v,
            self.h_prev,
            self.r_ema,
            self.volatility,
            self.delay_ema,
        )

    def reset_transient(self) -> None:
        """Wipe transient firing activity & eligibility traces at session boundaries.

        Leaves physical `mask`, `w_slow`, `w_fast`, `trophic`, and epigenetic
        slow states completely intact!
        """
        self.h = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.v = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.h_prev = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.h_pre_step = mx.zeros((self.P, self.N), dtype=mx.float32)
        self.elig = mx.zeros((self.P, self.N, self.N), dtype=mx.float32)

    def effective_weights(self) -> mx.array:
        """Effective strictly masked synaptic conductance [P, N, N]."""
        fg = self.dna.fast_gain[:, None, None]
        w_eff = (self.w_slow + fg * self.w_fast) * self.mask
        return w_eff

    def epigenetic_gains(self) -> tuple[mx.array, mx.array, mx.array]:
        """Compute epigenetic modulation gates: (plast_gain, rec_keep_gain, beta_mod)."""
        ep = self.dna.epi_plast_w
        er = self.dna.epi_rec_w
        eb = self.dna.epi_beta_w
        plast_raw = ep[:, 0] + ep[:, 1] * self.volatility + ep[:, 2] * self.delay_ema
        rec_raw = er[:, 0] + er[:, 1] * self.volatility + er[:, 2] * self.delay_ema
        plast_gain = mx.sigmoid(plast_raw)
        rec_gain = mx.sigmoid(rec_raw)
        beta_mod = 0.6 + 1.2 * mx.sigmoid(eb[:, 0] * self.volatility + eb[:, 1] * self.delay_ema)
        return plast_gain, rec_gain, beta_mod

    def forward_step(
        self,
        sensory_t: np.ndarray | mx.array,
        sample_actions: bool = True,
        deterministic_eval: bool = False,
    ) -> tuple[np.ndarray, mx.array, np.ndarray]:
        """Run 1..MAX_TICKS internal deliberation ticks and return (actions, logits, ticks_used)."""
        s_arr = sensory_t if isinstance(sensory_t, mx.array) else mx.array(sensory_t, dtype=mx.float32)
        if s_arr.ndim == 1:
            s_arr = mx.broadcast_to(s_arr[None, :], (self.P, N_SENSORY))

        self.h_pre_step = self.h
        w_eff = self.effective_weights()
        # Apply Dale's law sign to presynaptic firing inside matrix product:
        # signed_w[p, i, j] = dale_sign[p, i] * w_eff[p, i, j]
        signed_w = self.dna.dale_sign[:, :, None] * w_eff

        # Clamp sensory neurons to incoming afferent vector scaled by sensory_gain
        s_in = mx.clip(s_arr, -2.0, 2.0) * self.dna.sensory_gain[:, None]
        zeros_hm = mx.zeros((self.P, self.N - N_SENSORY), dtype=mx.float32)
        h_cur = mx.concatenate([s_in, self.h[:, N_SENSORY:]], axis=-1)
        v_cur = self.v

        tau = self.dna.tau
        thresh = self.dna.thresh
        bias = self.dna.bias
        rec_gain = self.dna.recurrent_gain[:, None]
        halt_eps = self.dna.halt_eps

        ticks_used = mx.ones((self.P,), dtype=mx.float32)
        halted = mx.zeros((self.P,), dtype=mx.bool_)

        v_hm_fixed = self.v[:, SLICE_HM]
        h_hm_fixed = self.h[:, SLICE_HM]
        lat = self.dna.hmem_lat_inh[:, None]

        for tick in range(MAX_TICKS):
            # Recurrent drive I[p, j] = sum_i h_cur[p, i] * signed_w[p, i, j]
            drive_all = mx.einsum("pi,pij->pj", h_cur, signed_w) * rec_gain
            drive = drive_all + bias

            # Dual-clock update: H_mem updates ONCE per external step (tick == 0)
            # with lateral competition so cue-specific sparse assemblies persist sharply
            # across silent delays ONLY when H_mem -> H_mem synapses are intact.
            if tick == 0:
                drive_hm = drive_all[:, SLICE_HM]
                centered_hm = drive_hm - lat * mx.mean(drive_hm, axis=-1, keepdims=True) + bias[:, SLICE_HM]
                v_hm_fixed = 0.08 * v_cur[:, SLICE_HM] + 0.92 * centered_hm
                h_hm_fixed = mx.tanh(mx.maximum(v_hm_fixed - thresh[:, SLICE_HM], 0.0))

            v_hf_next = (1.0 - tau[:, SLICE_HF]) * v_cur[:, SLICE_HF] + tau[:, SLICE_HF] * drive[:, SLICE_HF]
            v_m_next = (1.0 - tau[:, SLICE_M]) * v_cur[:, SLICE_M] + tau[:, SLICE_M] * drive[:, SLICE_M]
            v_next = mx.concatenate([v_cur[:, :N_SENSORY], v_hf_next, v_hm_fixed, v_m_next], axis=-1)

            # Sparse non-negative ReLU+tanh firing for biological plausibility (BDH-inspired)
            h_hf_next = mx.tanh(mx.maximum(v_hf_next - thresh[:, SLICE_HF], 0.0))
            h_m_next = mx.tanh(mx.maximum(v_m_next - thresh[:, SLICE_M], 0.0))
            h_next = mx.concatenate([s_in, h_hf_next, h_hm_fixed, h_m_next], axis=-1)

            delta = mx.mean(mx.abs(h_next[:, N_SENSORY:] - h_cur[:, N_SENSORY:]), axis=-1)
            if tick == 0:
                v_cur = v_next
                h_cur = h_next
            else:
                keep_mask = (~halted)[:, None]
                v_cur = mx.where(keep_mask, v_next, v_cur)
                h_cur = mx.where(keep_mask, h_next, h_cur)
                ticks_used = mx.where(~halted, ticks_used + 1.0, ticks_used)
                halted = halted | (delta < halt_eps)

        self.h_prev = self.h_pre_step
        self.v = v_cur
        self.h = h_cur

        # Readout logits from motor neurons [P, 2]
        motor_raw = v_cur[:, -N_ACTIONS:] - thresh[:, -N_ACTIONS:]
        _, _, beta_mod = self.epigenetic_gains()
        logits = mx.clip(motor_raw * (self.dna.beta_act * beta_mod)[:, None], -12.0, 12.0)
        self.last_logits = logits

        # Action selection
        logits_np = np.array(logits)
        if deterministic_eval or not sample_actions:
            actions = np.argmax(logits_np, axis=-1).astype(np.int32)
        else:
            # Stable softmax sampling
            z = logits_np - logits_np.max(axis=-1, keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=-1, keepdims=True)
            u = self.rng.random(self.P)
            actions = (u > probs[:, 0]).astype(np.int32)

        ticks_np = np.array(ticks_used)
        return actions, logits, ticks_np

    def plasticity_step(
        self,
        chosen_actions: np.ndarray,
        rewards: np.ndarray,
        scored_mask: np.ndarray,
        is_delay_mask: np.ndarray,
    ) -> None:
        """Apply zero-backprop three-factor neuromodulated Oja-homeostatic plasticity."""
        act_mx = mx.array(np.asarray(chosen_actions, dtype=np.int32))
        rew_mx = mx.array(np.asarray(rewards, dtype=np.float32))
        scored_mx = mx.array(np.asarray(scored_mask, dtype=np.float32))
        delay_mx = mx.array(np.asarray(is_delay_mask, dtype=np.float32))

        # 1. Build postsynaptic activity with motor efference contrast on scored steps
        a_onehot = mx.stack(
            [(act_mx == 0).astype(mx.float32), (act_mx == 1).astype(mx.float32)], axis=-1
        )  # [P, 2]
        contrast = self.dna.elig_contrast[:, None]
        # Contrastive efference: +1 for chosen motor, -contrast for unchosen motor
        eff_m = (a_onehot - contrast * (1.0 - a_onehot)) * (self.dna.kappa_eff * scored_mx)[:, None]
        post_eff = mx.concatenate([self.h[:, :-N_ACTIONS], eff_m], axis=-1)

        # Presynaptic activity: blend current cue & delayed pre-step trace so temporal bridging works
        pre_s = self.h[:, :N_SENSORY]
        pre_h = 0.55 * self.h[:, N_SENSORY:-N_ACTIONS] + 0.45 * self.h_prev[:, N_SENSORY:-N_ACTIONS]
        pre_m = self.h[:, -N_ACTIONS:]
        pre_vec = mx.concatenate([pre_s, pre_h, pre_m], axis=-1)

        # 2. Pathway-specific ABCD Hebbian eligibility increment
        corr = pre_vec[:, :, None] * post_eff[:, None, :]
        # For H_mem -> M readout at query time, use current sustained H_mem directly
        corr_current = self.h[:, :, None] * post_eff[:, None, :]
        corr = mx.where(self._mask_hm_to_m > 0.5, corr_current, corr)
        pre_b = mx.broadcast_to(pre_vec[:, :, None], (self.P, self.N, self.N))
        post_b = mx.broadcast_to(post_eff[:, None, :], (self.P, self.N, self.N))

        c_rfx = self.dna.abcd_rfx
        c_rec = self.dna.abcd_rec
        delta_e_rfx = (
            c_rfx[:, 0, None, None] * corr
            + c_rfx[:, 1, None, None] * pre_b
            + c_rfx[:, 2, None, None] * post_b
            + c_rfx[:, 3, None, None]
        )
        delta_e_rec = (
            c_rec[:, 0, None, None] * corr
            + c_rec[:, 1, None, None] * pre_b
            + c_rec[:, 2, None, None] * post_b
            + c_rec[:, 3, None, None]
        )
        delta_e = mx.where(self._mask_hh > 0.5, delta_e_rec, delta_e_rfx)
        # Gate motor readout eligibility strictly to scored steps so silent delays do not
        # inject non-selective a_pre / a_bias noise into M0/M1 columns.
        delta_e = mx.where(self._mask_to_m > 0.5, delta_e * scored_mx[:, None, None], delta_e)

        # Accumulate eligibility trace across delay steps; strictly masked by structural Mask
        gamma = self.dna.gamma_elig[:, None, None]
        # Decay slightly faster on silent delay? Keep high enough to bridge delay_steps=2
        gamma_eff = mx.where(delay_mx[:, None, None] > 0.5, mx.maximum(gamma, 0.72), gamma)
        self.elig = mx.clip(gamma_eff * self.elig + delta_e, -4.0, 4.0) * self.mask

        # 3. Neuromodulator m_t (dopamine / RPE / surprise) — gated to 0 on non-scored delay steps
        rpe = rew_mx - self.r_ema
        m_raw = (
            self.dna.g_rew * rew_mx
            + self.dna.g_rpe * rpe
            + self.dna.g_abs_rpe * mx.abs(rpe)
        )
        mod_pos = mx.tanh(m_raw) * scored_mx
        # Asymmetric anti-Hebbian boost when reward is negative (enables fast reversal unlearning)
        neg_boost = mx.where(rew_mx < 0.0, self.dna.anti_hebb_neg, 1.0)
        mod_eff = mod_pos * neg_boost

        # 4. Update epigenetic slow states
        alpha_r = self.dna.r_ema_alpha
        self.r_ema = mx.where(
            scored_mx > 0.5,
            (1.0 - alpha_r) * self.r_ema + alpha_r * rew_mx,
            self.r_ema,
        )
        alpha_e = 0.03
        vol_sample = mx.abs(rpe) * 0.5
        if not self.epigenetic_locked:
            self.volatility = mx.where(
                scored_mx > 0.5,
                (1.0 - alpha_e) * self.volatility + alpha_e * vol_sample,
                self.volatility,
            )
            self.delay_ema = (1.0 - alpha_e) * self.delay_ema + alpha_e * delay_mx

        # 5. Epigenetically gated three-factor Oja update
        plast_gain, rec_gain, _ = self.epigenetic_gains()
        eta_mod = 0.25 + 1.75 * plast_gain  # [P]

        # Per-pathway learning rates
        lr_map = (
            self._mask_rfx * self.dna.eta_rfx[:, None, None]
            + self._mask_hm_to_m * self.dna.eta_mem_to_m[:, None, None]
            + self._mask_hh * self.dna.eta_rec[:, None, None] * (0.4 + 1.2 * rec_gain[:, None, None])
        )
        # Fallback learning rate for any remaining valid edges (e.g. M->H efference, S->Hm)
        covered = self._mask_rfx + self._mask_hm_to_m + self._mask_hh
        lr_map = mx.where(covered > 0.5, lr_map, self.dna.eta_rec[:, None, None])
        lr_eff = lr_map * eta_mod[:, None, None]

        # Wait: on negative-reward reversal, preserve fast weight decay low and flip via mod_eff * elig
        delta_w_fast = lr_eff * (mod_eff[:, None, None] * self.elig)

        # Optional unsupervised Hebbian stabilization for H_mem->H_mem during silent delay steps
        bridge_coact = mx.maximum(self.h_prev, 0.0)[:, :, None] * mx.maximum(self.h, 0.0)[:, None, :]
        unsup_term = (
            self._mask_hmem_rec
            * (self.dna.unsup_delay_lr * delay_mx * (0.4 + 1.2 * rec_gain))[:, None, None]
            * bridge_coact
        )

        # Oja homeostatic self-regulation prevents runaway Hebbian growth
        post_sq = mx.square(post_eff)[:, None, :]
        oja_decay = self.dna.eta_oja[:, None, None] * post_sq * self.w_fast * scored_mx[:, None, None]
        # Decay fast weights slightly only on scored steps so silent delay steps preserve memory
        lam = self.dna.lambda_fast[:, None, None] * (0.2 + 0.8 * scored_mx[:, None, None])

        w_fast_next = (1.0 - lam) * self.w_fast + delta_w_fast + unsup_term - oja_decay
        w_fast_next = mx.clip(w_fast_next, 0.0, W_MAX) * self.mask

        # Slow consolidation when reward is positive and surprise is low
        cons_gate = mx.maximum(rew_mx, 0.0) * scored_mx * mx.clip(1.0 - 0.5 * mx.abs(rpe), 0.1, 1.0)
        eta_c = (self.dna.eta_cons * cons_gate)[:, None, None]
        w_slow_next = (1.0 - eta_c) * self.w_slow + eta_c * w_fast_next
        w_slow_next = mx.clip(w_slow_next, 0.0, W_MAX) * self.mask

        # Per-postsynaptic incoming L1 conductance budget conservation (metabolic cap!)
        w_total = w_slow_next + w_fast_next
        in_sum = mx.sum(w_total, axis=1, keepdims=True)  # [P, 1, N]
        scale = mx.minimum(1.0, INCOMING_BUDGET_MAX / (in_sum + 1e-6))
        self.w_fast = (w_fast_next * scale) * self.mask
        self.w_slow = (w_slow_next * scale) * self.mask

        # 6. Accumulate BDNF-like trophic survival score & coactivation for morphogenesis
        td = self.dna.trophic_decay[:, None, None]
        # Reward-modulated utility peaks on reflex / RPE pathways in volatile Habitat A
        rpe_util = mx.abs(mod_eff[:, None, None] * self.elig) * self.dna.trophic_rpe_w[:, None, None]
        # Temporal-bridging utility peaks across the 3-stage working-memory circuit (S->Hm, Hm->Hm, Hm->M)
        bridge_util = (
            bridge_coact
            * (delay_mx * (0.5 + 1.5 * rec_gain))[:, None, None]
            * self.dna.trophic_bridge_w[:, None, None]
        )
        cond_util = (self.w_slow + self.w_fast) * self.dna.trophic_cond_w[:, None, None] * 0.25
        # Pathway niche reinforcement: reflex thrives under volatility; 3-stage memory path thrives under delay
        niche_util = (
            self._mask_rfx * (scored_mx * self.volatility)[:, None, None] * 0.45
            + self._mask_mem_path * (delay_mx * (1.0 - 0.5 * self.volatility))[:, None, None] * 1.15
        )
        util = rpe_util + bridge_util + cond_util + niche_util
        self.trophic = (td * self.trophic + (1.0 - td) * util) * self.mask
        self.coact = (td * self.coact + (1.0 - td) * bridge_coact) * self._valid

    def developmental_remodel(self) -> None:
        """Execute activity-dependent synaptic pruning and sprouting (NumPy/MLX hybrid)."""
        mask_np = np.array(self.mask)
        trophic_np = np.array(self.trophic)
        coact_np = np.array(self.coact)
        aff_np = np.array(self.dna.affinity)
        w_slow_np = np.array(self.w_slow)
        w_fast_np = np.array(self.w_fast)
        elig_np = np.array(self.elig)

        prune_rate = np.array(self.dna.prune_rate)
        sprout_ratio = np.array(self.dna.sprout_ratio)
        sprout_coact_w = np.array(self.dna.sprout_coact_w)
        sprout_aff_w = np.array(self.dna.sprout_aff_w)
        prune_rec_bias = np.array(self.dna.prune_rec_bias)
        min_density = np.array(self.dna.min_density)
        delay_ema = np.array(self.delay_ema)
        vol_ema = np.array(self.volatility)

        n_valid = int((VALID_EDGE_MASK > 0.5).sum())
        is_mem_path = (MASK_MEM_PATH > 0.5)
        is_rfx = (MASK_REFLEX > 0.5)
        is_hm_to_m = (MASK_HM_TO_M > 0.5)
        is_s_to_hm = (MASK_S_TO_HM > 0.5)

        for p in range(self.P):
            m = mask_np[p]
            active_idx = np.argwhere(m > 0.5)
            n_active = len(active_idx)
            n_min = int(max(16, round(float(min_density[p]) * n_valid)))
            if n_active <= n_min:
                continue

            # Compute pruning score: higher = safer to keep
            score = trophic_np[p].copy()
            # Habitat-coupled epigenetic survival modifier:
            # calm delay habitats protect S->Hm->Hm->M working-memory pathway; volatile habitats protect reflex pathways
            mem_bonus = float(prune_rec_bias[p]) + 0.55 * (float(delay_ema[p]) - 0.45 * float(vol_ema[p]))
            rfx_bonus = 0.45 * (float(vol_ema[p]) - float(delay_ema[p]))
            score[is_mem_path] += mem_bonus
            score[is_rfx] += rfx_bonus

            active_scores = score[active_idx[:, 0], active_idx[:, 1]]
            n_prune = int(min(n_active - n_min, max(1, round(n_active * float(prune_rate[p])))))
            order = np.argsort(active_scores)

            # Track incoming count per motor neuron & Hab B working-memory bridge counts
            motor_in = m[:, -N_ACTIONS:].sum(axis=0).astype(np.int32)
            protect_mem = float(delay_ema[p]) > 0.40
            hm_to_m_cnt = int((m * is_hm_to_m).sum())
            s_to_hm_cnt = int((m * is_s_to_hm).sum())
            pruned_count = 0
            for k in order:
                if pruned_count >= n_prune:
                    break
                r, c = int(active_idx[k, 0]), int(active_idx[k, 1])
                if c >= N_SENSORY + N_HIDDEN:
                    mi = c - (N_SENSORY + N_HIDDEN)
                    if motor_in[mi] <= 3:
                        continue
                if protect_mem:
                    if is_hm_to_m[r, c] and hm_to_m_cnt <= 4:
                        continue
                    if is_s_to_hm[r, c] and s_to_hm_cnt <= 4:
                        continue
                if c >= N_SENSORY + N_HIDDEN:
                    motor_in[c - (N_SENSORY + N_HIDDEN)] -= 1
                if protect_mem:
                    if is_hm_to_m[r, c]:
                        hm_to_m_cnt -= 1
                    if is_s_to_hm[r, c]:
                        s_to_hm_cnt -= 1
                m[r, c] = 0.0
                w_slow_np[p, r, c] = 0.0
                w_fast_np[p, r, c] = 0.0
                elig_np[p, r, c] = 0.0
                trophic_np[p, r, c] = 0.0
                pruned_count += 1

            # Synaptogenesis (sprouting fewer edges than pruned -> net infant->adult trimming)
            n_sprout = int(max(1, round(pruned_count * float(sprout_ratio[p]))))
            dormant = (m < 0.5) & (VALID_EDGE_MASK > 0.5)
            d_idx = np.argwhere(dormant)
            if len(d_idx) > 0:
                sp_noise = self.rng.normal(0.0, 0.05, size=len(d_idx)).astype(np.float32)
                sp_score = (
                    float(sprout_aff_w[p]) * aff_np[p, d_idx[:, 0], d_idx[:, 1]]
                    + float(sprout_coact_w[p]) * coact_np[p, d_idx[:, 0], d_idx[:, 1]]
                    + sp_noise
                )
                take = np.argsort(sp_score)[-min(n_sprout, len(d_idx)):]
                for idx_k in take:
                    r, c = int(d_idx[idx_k, 0]), int(d_idx[idx_k, 1])
                    m[r, c] = 1.0
                    w_slow_np[p, r, c] = 0.04
                    w_fast_np[p, r, c] = 0.0
                    trophic_np[p, r, c] = 0.05

            mask_np[p] = m

        self.mask = mx.array(mask_np)
        self.w_slow = mx.array(w_slow_np) * self.mask
        self.w_fast = mx.array(w_fast_np) * self.mask
        self.elig = mx.array(elig_np) * self.mask
        self.trophic = mx.array(trophic_np) * self.mask

    def topology_stats(self) -> dict[str, np.ndarray]:
        """Extract interpretable physical topology & epigenetic stats for every organism."""
        m = np.array(self.mask)           # [P, N, N]
        inf = np.array(self.infant_mask)  # [P, N, N]
        dale = np.array(self.dna.dale_sign)  # [P, N]
        n_valid = float((VALID_EDGE_MASK > 0.5).sum())

        active_edges = m.sum(axis=(1, 2))
        infant_edges = np.maximum(inf.sum(axis=(1, 2)), 1.0)
        density = active_edges / n_valid
        pruning_ratio = 1.0 - active_edges / infant_edges

        hh_edges = (m * MASK_HH[None, :, :]).sum(axis=(1, 2))
        hmem_rec_edges = (m * MASK_HMEM_REC[None, :, :]).sum(axis=(1, 2))
        rfx_edges = (m * MASK_REFLEX[None, :, :]).sum(axis=(1, 2))
        inhib_src = (dale < 0.0).astype(np.float32)[:, :, None]
        inhib_edges = (m * inhib_src).sum(axis=(1, 2))

        plast_gain, rec_gain, beta_mod = self.epigenetic_gains()
        return {
            "active_edges": active_edges,
            "infant_edges": infant_edges,
            "edge_density": density,
            "pruning_ratio": pruning_ratio,
            "recurrent_hh_ratio": hh_edges / np.maximum(active_edges, 1.0),
            "hmem_rec_ratio": hmem_rec_edges / np.maximum(active_edges, 1.0),
            "reflex_ratio": rfx_edges / np.maximum(active_edges, 1.0),
            "inhibitory_edge_ratio": inhib_edges / np.maximum(active_edges, 1.0),
            "epigenetic_plasticity_gain": np.array(plast_gain),
            "epigenetic_rec_gain": np.array(rec_gain),
            "epigenetic_beta_mod": np.array(beta_mod),
            "volatility": np.array(self.volatility),
            "delay_ema": np.array(self.delay_ema),
        }
