"""Compact DNA genome (< 1 KB) and vectorized developmental decoding for Zygote.

The DNA never stores a static wiring diagram or pretrained weights. Instead it
stores ~180 float32 genes encoding:
  1. Cell identity morphogen network + block connectivity priors (infant overgrowth).
  2. Dual-timescale interneuron dynamics (`H_fast` vs `H_mem`) + adaptive halt threshold.
  3. Three-factor neuromodulated Oja-homeostatic plasticity coefficients.
  4. Epigenetic switches + BDNF-like trophic pruning & sprouting rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

# Fixed architectural block sizes
N_SENSORY = 10   # 0..9
N_H_FAST = 18    # 10..27
N_H_MEM = 18     # 28..45
N_HIDDEN = N_H_FAST + N_H_MEM
N_MOTOR = 2      # 46..47
N_TOTAL = N_SENSORY + N_HIDDEN + N_MOTOR  # 48

SLICE_S = slice(0, N_SENSORY)
SLICE_HF = slice(N_SENSORY, N_SENSORY + N_H_FAST)
SLICE_HM = slice(N_SENSORY + N_H_FAST, N_SENSORY + N_HIDDEN)
SLICE_H = slice(N_SENSORY, N_SENSORY + N_HIDDEN)
SLICE_M = slice(N_SENSORY + N_HIDDEN, N_TOTAL)

CELL_POS_DIM = 8
CELL_EMB_DIM = 8


def _build_layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Static 8D topographic morphogen coordinates [N, 8], block IDs [N], and valid structural mask [N, N]."""
    pos = np.zeros((N_TOTAL, CELL_POS_DIM), dtype=np.float32)
    block_ids = np.zeros(N_TOTAL, dtype=np.int32)  # 0=S, 1=H_fast, 2=H_mem, 3=M
    blocks = [
        (0, N_SENSORY, 0),
        (N_SENSORY, N_SENSORY + N_H_FAST, 1),
        (N_SENSORY + N_H_FAST, N_SENSORY + N_HIDDEN, 2),
        (N_SENSORY + N_HIDDEN, N_TOTAL, 3),
    ]
    for s, e, b in blocks:
        length = e - s
        for k, idx in enumerate(range(s, e)):
            pos[idx, b] = 1.0
            block_ids[idx] = b
            denom = 4.0 if (b == 0 and k < 4) else float(max(length, 1))
            ang = 2.0 * np.pi * (k / denom)
            pos[idx, 4] = np.sin(ang)
            pos[idx, 5] = np.cos(ang)
            pos[idx, 6] = np.sin(2.0 * ang)
            pos[idx, 7] = np.cos(2.0 * ang)

    valid = np.ones((N_TOTAL, N_TOTAL), dtype=np.float32)
    valid[:, SLICE_S] = 0.0
    # Tonic bias / query trigger / prev_action_reward channels S[4:10] route to H_fast & M,
    # never overwriting exteroceptive cue working-memory buffer H_mem (only S[0:4] cues enter H_mem)
    valid[4:N_SENSORY, SLICE_HM] = 0.0
    for i in range(N_MOTOR):
        idx = N_SENSORY + N_HIDDEN + i
        valid[idx, idx] = 0.0
    return pos, block_ids, valid


NEURON_POS, BLOCK_IDS, VALID_EDGE_MASK = _build_layout()

# Precompute boolean pathway masks [N, N]
_SRC_IS_S = (BLOCK_IDS[:, None] == 0)
_SRC_IS_HF = (BLOCK_IDS[:, None] == 1)
_SRC_IS_HM = (BLOCK_IDS[:, None] == 2)
_SRC_IS_H = _SRC_IS_HF | _SRC_IS_HM
_SRC_IS_M = (BLOCK_IDS[:, None] == 3)

_DST_IS_HF = (BLOCK_IDS[None, :] == 1)
_DST_IS_HM = (BLOCK_IDS[None, :] == 2)
_DST_IS_H = _DST_IS_HF | _DST_IS_HM
_DST_IS_M = (BLOCK_IDS[None, :] == 3)

MASK_HH = (_SRC_IS_H & _DST_IS_H).astype(np.float32) * VALID_EDGE_MASK
MASK_HMEM_REC = (_SRC_IS_HM & _DST_IS_HM).astype(np.float32) * VALID_EDGE_MASK
MASK_REFLEX = ((_SRC_IS_S & _DST_IS_M) | (_SRC_IS_S & _DST_IS_HF) | (_SRC_IS_HF & _DST_IS_M)).astype(np.float32) * VALID_EDGE_MASK
MASK_TO_MOTOR = _DST_IS_M.astype(np.float32) * VALID_EDGE_MASK
MASK_HM_TO_M = (_SRC_IS_HM & _DST_IS_M).astype(np.float32) * VALID_EDGE_MASK
MASK_S_TO_M = (_SRC_IS_S & _DST_IS_M).astype(np.float32) * VALID_EDGE_MASK
MASK_S_TO_HM = (_SRC_IS_S & _DST_IS_HM).astype(np.float32) * VALID_EDGE_MASK
MASK_MEM_PATH = (
    (_SRC_IS_S & _DST_IS_HM)
    | (_SRC_IS_HM & _DST_IS_HM)
    | (_SRC_IS_HM & _DST_IS_M)
).astype(np.float32) * VALID_EDGE_MASK


# Gene slice table (deterministic flat vector specification)
GENE_SPEC: list[tuple[str, tuple[int, ...]]] = [
    # 1. Morphogen & block priors
    ("w_cell", (CELL_POS_DIM, CELL_EMB_DIM)),   # 32
    ("b_cell", (CELL_EMB_DIM,)),                # 8
    ("w_pre", (CELL_EMB_DIM, CELL_EMB_DIM)),    # 64
    ("b_block", (4, 3)),                        # 12: {S,H_f,H_m,M} -> {H_f,H_m,M}
    ("init_density_raw", (1,)),                 # 1
    ("inhib_ratio_raw", (1,)),                  # 1
    ("w_init_scale_raw", (1,)),                 # 1
    ("hmem_self_prior_raw", (1,)),              # 1
    ("hmem_lat_inh_raw", (1,)),                 # 1
    # 2. Membrane & internal ticks
    ("tau_fast_raw", (1,)),                     # 1
    ("tau_mem_raw", (1,)),                      # 1
    ("tau_motor_raw", (1,)),                    # 1
    ("thresh_fast_raw", (1,)),                  # 1
    ("thresh_mem_raw", (1,)),                   # 1
    ("thresh_motor_raw", (1,)),                 # 1
    ("bias_fast_raw", (1,)),                    # 1
    ("bias_mem_raw", (1,)),                     # 1
    ("bias_motor_raw", (1,)),                   # 1
    ("halt_eps_raw", (1,)),                     # 1
    ("beta_act_raw", (1,)),                     # 1
    ("sensory_gain_raw", (1,)),                 # 1
    ("recurrent_gain_raw", (1,)),               # 1
    # 3. Three-factor neuromodulated Oja plasticity
    ("eta_rfx_raw", (1,)),                      # 1
    ("eta_rec_raw", (1,)),                      # 1
    ("eta_mem_to_m_raw", (1,)),                 # 1
    ("abcd_rfx", (4,)),                         # 4: corr, pre, post, bias
    ("abcd_rec", (4,)),                         # 4: corr, pre, post, bias
    ("gamma_elig_raw", (1,)),                   # 1
    ("kappa_eff_raw", (1,)),                    # 1
    ("g_rew_raw", (1,)),                        # 1
    ("g_rpe_raw", (1,)),                        # 1
    ("g_abs_rpe_raw", (1,)),                    # 1
    ("lambda_fast_raw", (1,)),                  # 1
    ("eta_oja_raw", (1,)),                      # 1
    ("eta_cons_raw", (1,)),                     # 1
    ("unsup_delay_lr_raw", (1,)),               # 1
    ("elig_contrast_raw", (1,)),                # 1
    ("r_ema_alpha_raw", (1,)),                  # 1
    ("anti_hebb_neg_raw", (1,)),                # 1
    ("fast_gain_raw", (1,)),                    # 1
    # 4. Epigenetic switch & trophic morphogenesis
    ("epi_plast_w", (3,)),                      # 3: [bias, volatility, delay_ema]
    ("epi_rec_w", (3,)),                        # 3: [bias, volatility, delay_ema]
    ("epi_beta_w", (2,)),                       # 2: [volatility, delay_ema]
    ("trophic_rpe_raw", (1,)),                  # 1
    ("trophic_bridge_raw", (1,)),               # 1
    ("trophic_cond_raw", (1,)),                 # 1
    ("trophic_decay_raw", (1,)),                # 1
    ("prune_rate_raw", (1,)),                   # 1
    ("sprout_ratio_raw", (1,)),                 # 1
    ("sprout_coact_raw", (1,)),                 # 1
    ("sprout_aff_raw", (1,)),                   # 1
    ("prune_rec_bias_raw", (1,)),               # 1
    ("min_density_raw", (1,)),                  # 1
]


def _compute_slices() -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
    offsets: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    cur = 0
    for name, shape in GENE_SPEC:
        size = int(np.prod(shape))
        offsets[name] = (cur, cur + size, shape)
        cur += size
    return offsets, cur


GENE_SLICES, D_GENOME = _compute_slices()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def default_genome() -> np.ndarray:
    """Biologically grounded pluripotent initial DNA vector (mean for CMA-ES)."""
    rng = np.random.default_rng(42)
    theta = rng.normal(0.0, 0.25, size=D_GENOME).astype(np.float32)

    def set_gene(name: str, val) -> None:
        s, e, shape = GENE_SLICES[name]
        arr = np.broadcast_to(np.asarray(val, dtype=np.float32), shape)
        theta[s:e] = arr.reshape(-1)

    # Default cell morphogen & bilinear affinity initialized with moderate diversity
    # so different sensory cues project onto distinct sparse H_mem assemblies (pattern separation)
    set_gene("w_cell", rng.normal(0.0, 0.9, size=(CELL_POS_DIM, CELL_EMB_DIM)).astype(np.float32))
    set_gene("w_pre", rng.normal(0.0, 0.9, size=(CELL_EMB_DIM, CELL_EMB_DIM)).astype(np.float32))

    # Mild positive block priors favoring S->H, H_m->H_m, S->M, H->M
    b_block = np.array([
        [0.4, 0.8, 0.6],   # S -> [Hf, Hm, M]
        [0.2, -0.2, 0.5],  # Hf -> [Hf, Hm, M]
        [-0.2, 0.1, 0.8],  # Hm -> [Hf, Hm, M] (off-diagonal Hm->Hm gentle; autapses carry memory)
        [0.1, 0.0, -2.0],  # M -> [Hf, Hm, M]
    ], dtype=np.float32)
    set_gene("b_block", b_block)
    set_gene("init_density_raw", _logit(0.55))      # ~0.69 infant density
    set_gene("inhib_ratio_raw", _logit(0.45))       # ~0.29 inhibitory H fraction
    set_gene("w_init_scale_raw", _logit(0.35))
    set_gene("hmem_self_prior_raw", _logit(0.75))
    set_gene("hmem_lat_inh_raw", _logit(0.75))

    # Dual timescale interneurons: fast reflex vs slow memory integrator
    set_gene("tau_fast_raw", _logit(0.75))
    set_gene("tau_mem_raw", _logit(0.25))
    set_gene("tau_motor_raw", _logit(0.85))
    set_gene("thresh_fast_raw", 0.0)
    set_gene("thresh_mem_raw", 0.0)
    set_gene("thresh_motor_raw", 0.0)
    set_gene("bias_fast_raw", 0.1)
    set_gene("bias_mem_raw", 0.1)
    set_gene("bias_motor_raw", 0.0)
    set_gene("halt_eps_raw", _logit(0.25))
    set_gene("beta_act_raw", _logit(0.50))
    set_gene("sensory_gain_raw", _logit(0.55))
    set_gene("recurrent_gain_raw", _logit(0.40))

    # Three-factor plasticity priors (positive correlation-driven + contrast)
    set_gene("eta_rfx_raw", _logit(0.55))
    set_gene("eta_rec_raw", _logit(0.25))
    set_gene("eta_mem_to_m_raw", _logit(0.55))
    set_gene("abcd_rfx", [1.0, 0.0, 0.0, 0.0])
    set_gene("abcd_rec", [0.8, 0.0, 0.0, 0.0])
    set_gene("gamma_elig_raw", _logit(0.50))
    set_gene("kappa_eff_raw", _logit(0.65))
    set_gene("g_rew_raw", 1.2)
    set_gene("g_rpe_raw", 0.4)
    set_gene("g_abs_rpe_raw", -0.2)
    set_gene("lambda_fast_raw", _logit(0.05))       # slow forgetting across session resets!
    set_gene("eta_oja_raw", _logit(0.25))
    set_gene("eta_cons_raw", _logit(0.15))
    set_gene("unsup_delay_lr_raw", _logit(0.30))
    set_gene("elig_contrast_raw", _logit(0.85))
    set_gene("r_ema_alpha_raw", _logit(0.25))
    set_gene("anti_hebb_neg_raw", _logit(0.65))
    set_gene("fast_gain_raw", _logit(0.65))

    # Epigenetic switches & developmental pruning
    set_gene("epi_plast_w", [0.0, 1.5, -1.0])
    set_gene("epi_rec_w", [0.0, -1.0, 1.8])
    set_gene("epi_beta_w", [0.4, 0.4])
    set_gene("trophic_rpe_raw", _logit(0.75))
    set_gene("trophic_bridge_raw", _logit(0.75))
    set_gene("trophic_cond_raw", _logit(0.40))
    set_gene("trophic_decay_raw", _logit(0.60))
    set_gene("prune_rate_raw", _logit(0.50))
    set_gene("sprout_ratio_raw", _logit(0.25))
    set_gene("sprout_coact_raw", _logit(0.50))
    set_gene("sprout_aff_raw", _logit(0.50))
    set_gene("prune_rec_bias_raw", 0.0)
    set_gene("min_density_raw", _logit(0.35))
    return theta


def genome_byte_size(theta: np.ndarray) -> int:
    """Raw float32 byte footprint of the DNA vector."""
    return int(np.asarray(theta, dtype=np.float32).nbytes)


def save_genome(path: str | Path, theta: np.ndarray, metadata: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"theta": np.asarray(theta, dtype=np.float32)}
    if metadata:
        for k, v in metadata.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez(p, **payload)


def load_genome(path: str | Path) -> tuple[np.ndarray, dict]:
    data = np.load(Path(path), allow_pickle=False)
    theta = data["theta"].astype(np.float32)
    meta = {k[5:]: data[k].tolist() for k in data.files if k.startswith("meta_")}
    return theta, meta


@dataclass
class DecodedPopulationDNA:
    """Decoded vectorized DNA parameters for a population of size P (MLX arrays)."""

    pop_size: int
    affinity: mx.array            # [P, N, N]
    init_mask: mx.array           # [P, N, N]
    w_slow_init: mx.array         # [P, N, N]
    dale_sign: mx.array           # [P, N] (+1 or -1)
    init_density: mx.array        # [P]
    inhib_ratio: mx.array         # [P]
    # Membrane & tick parameters
    tau: mx.array                 # [P, N]
    thresh: mx.array              # [P, N]
    bias: mx.array                # [P, N]
    halt_eps: mx.array            # [P]
    beta_act: mx.array            # [P]
    sensory_gain: mx.array        # [P]
    recurrent_gain: mx.array      # [P]
    hmem_lat_inh: mx.array        # [P]
    # Plasticity parameters
    eta_rfx: mx.array             # [P]
    eta_rec: mx.array             # [P]
    eta_mem_to_m: mx.array        # [P]
    abcd_rfx: mx.array            # [P, 4]
    abcd_rec: mx.array            # [P, 4]
    gamma_elig: mx.array          # [P]
    kappa_eff: mx.array           # [P]
    g_rew: mx.array               # [P]
    g_rpe: mx.array               # [P]
    g_abs_rpe: mx.array           # [P]
    lambda_fast: mx.array         # [P]
    eta_oja: mx.array             # [P]
    eta_cons: mx.array            # [P]
    unsup_delay_lr: mx.array      # [P]
    elig_contrast: mx.array       # [P]
    r_ema_alpha: mx.array         # [P]
    anti_hebb_neg: mx.array       # [P]
    fast_gain: mx.array           # [P]
    # Epigenetic & developmental remodeling parameters
    epi_plast_w: mx.array         # [P, 3]
    epi_rec_w: mx.array           # [P, 3]
    epi_beta_w: mx.array          # [P, 2]
    trophic_rpe_w: mx.array       # [P]
    trophic_bridge_w: mx.array    # [P]
    trophic_cond_w: mx.array      # [P]
    trophic_decay: mx.array       # [P]
    prune_rate: mx.array          # [P]
    sprout_ratio: mx.array        # [P]
    sprout_coact_w: mx.array      # [P]
    sprout_aff_w: mx.array        # [P]
    prune_rec_bias: mx.array      # [P]
    min_density: mx.array         # [P]


def decode_genomes(
    thetas: np.ndarray,
    embryo_noise_std: float = 0.03,
    embryo_seed: int = 0,
    per_individual_noise: bool = True,
) -> DecodedPopulationDNA:
    """Decode [P, D_GENOME] flat DNA vectors into infant organisms.

    If `per_individual_noise=False` and all rows of `thetas` are identical,
    every clone starts with the EXACT same infant graph (`mask`, `w_slow_init`,
    `dale_sign`) — used to verify pure experience-driven twin divergence.
    """
    thetas = np.asarray(thetas, dtype=np.float32)
    if thetas.ndim == 1:
        thetas = thetas[None, :]
    P, D = thetas.shape
    assert D == D_GENOME, f"Expected genome dim {D_GENOME}, got {D}"

    def slice_g(name: str) -> np.ndarray:
        s, e, shape = GENE_SLICES[name]
        return thetas[:, s:e].reshape((P, *shape))

    rng = np.random.default_rng(embryo_seed)

    # 1. Cell identities & bilinear developmental affinity matrix [P, N, N]
    w_cell = slice_g("w_cell")    # [P, 4, 8]
    b_cell = slice_g("b_cell")    # [P, 8]
    w_pre = slice_g("w_pre")      # [P, 8, 8]
    b_block = slice_g("b_block")  # [P, 4, 3]

    if per_individual_noise:
        cell_noise = rng.normal(0.0, embryo_noise_std, size=(P, N_TOTAL, CELL_EMB_DIM)).astype(np.float32)
        edge_noise = rng.normal(0.0, embryo_noise_std * 2.0, size=(P, N_TOTAL, N_TOTAL)).astype(np.float32)
    else:
        cn_one = rng.normal(0.0, embryo_noise_std, size=(1, N_TOTAL, CELL_EMB_DIM)).astype(np.float32)
        en_one = rng.normal(0.0, embryo_noise_std * 2.0, size=(1, N_TOTAL, N_TOTAL)).astype(np.float32)
        cell_noise = np.repeat(cn_one, P, axis=0)
        edge_noise = np.repeat(en_one, P, axis=0)

    # z[p, i, k] = tanh(pos[i] @ w_cell[p] + b_cell[p] + cell_noise[p, i])
    z = np.tanh(np.einsum("id,pdk->pik", NEURON_POS, w_cell) + b_cell[:, None, :] + cell_noise)
    # Bilinear affinity [P, N, N]
    zw = np.einsum("pik,pkl->pil", z, w_pre)
    affinity = np.einsum("pil,pjl->pij", zw, z) / np.sqrt(float(CELL_EMB_DIM))

    # Add block priors for columns projecting into {H_fast(1), H_mem(2), M(3)}
    for src_b in range(4):
        src_idx = np.where(BLOCK_IDS == src_b)[0]
        for dst_col, dst_b in enumerate((1, 2, 3)):
            dst_idx = np.where(BLOCK_IDS == dst_b)[0]
            affinity[:, src_idx[:, None], dst_idx[None, :]] += b_block[:, src_b, dst_col][:, None, None]

    hmem_self_prior = (0.5 + 2.0 * _sigmoid_np(slice_g("hmem_self_prior_raw").squeeze(-1))).astype(np.float32)
    for idx_hm in range(N_SENSORY + N_H_FAST, N_SENSORY + N_HIDDEN):
        affinity[:, idx_hm, idx_hm] += hmem_self_prior

    affinity = (affinity + edge_noise).astype(np.float32)

    init_density = (0.55 + 0.25 * _sigmoid_np(slice_g("init_density_raw").squeeze(-1))).astype(np.float32)
    inhib_ratio = (0.15 + 0.30 * _sigmoid_np(slice_g("inhib_ratio_raw").squeeze(-1))).astype(np.float32)
    w_init_scale = (0.12 + 0.45 * _sigmoid_np(slice_g("w_init_scale_raw").squeeze(-1))).astype(np.float32)

    # Infant overgrown mask: top `init_density` fraction of valid edges by affinity
    valid_flat = VALID_EDGE_MASK.reshape(-1) > 0.5
    n_valid = int(valid_flat.sum())
    init_mask = np.zeros((P, N_TOTAL, N_TOTAL), dtype=np.float32)
    for p in range(P):
        k = int(np.clip(round(float(init_density[p]) * n_valid), 1, n_valid))
        scores = affinity[p].reshape(-1)[valid_flat]
        thresh = np.partition(scores, -k)[-k]
        sel = (affinity[p] >= thresh) & (VALID_EDGE_MASK > 0.5)
        init_mask[p] = sel.astype(np.float32)
        # Ensure every motor neuron has at least 4 incoming infant edges
        for m_idx in range(N_SENSORY + N_HIDDEN, N_TOTAL):
            if init_mask[p, :, m_idx].sum() < 4:
                col = np.where(VALID_EDGE_MASK[:, m_idx] > 0.5, affinity[p, :, m_idx], -1e9)
                top4 = np.argsort(col)[-4:]
                init_mask[p, top4, m_idx] = 1.0

    # Non-negative initial slow conductance: keep cue->H_mem sharp via sharper sigmoid
    # and give excitatory H_mem autapses strong reverberant conductance (~0.95) vs weak off-diagonal cross-talk
    w_slow_init = (_sigmoid_np(affinity * 1.4) * w_init_scale[:, None, None] * init_mask).astype(np.float32)
    s_hm_aff = affinity[:, :4, SLICE_HM]
    s_hm_norm = (s_hm_aff - s_hm_aff.mean(axis=-1, keepdims=True)) / (s_hm_aff.std(axis=-1, keepdims=True) + 1e-5)
    w_slow_init[:, SLICE_S, SLICE_HM] = 0.0
    w_slow_init[:, :4, SLICE_HM] = (
        np.maximum(0.0, np.tanh(s_hm_norm)) * 0.65 * init_mask[:, :4, SLICE_HM]
    ).astype(np.float32)
    hm_off = np.ones((N_H_MEM, N_H_MEM), dtype=np.float32) - np.eye(N_H_MEM, dtype=np.float32)
    w_slow_init[:, SLICE_HM, SLICE_HM] *= (0.12 * hm_off)[None, :, :]
    autapse_w = (0.85 + 0.45 * _sigmoid_np(slice_g("hmem_self_prior_raw").squeeze(-1))).astype(np.float32)
    for idx_hm in range(N_SENSORY + N_H_FAST, N_SENSORY + N_HIDDEN):
        init_mask[:, idx_hm, idx_hm] = 1.0  # infant embryo grows working-memory autapses (prunable in Hab A!)
        w_slow_init[:, idx_hm, idx_hm] = autapse_w

    # Dale's law signs: S (+1), M (+1), inhibitory interneurons balanced separately inside H_fast and H_mem
    dale_sign = np.ones((P, N_TOTAL), dtype=np.float32)
    for p in range(P):
        n_inh_f = int(np.clip(round(float(inhib_ratio[p]) * N_H_FAST), 1, N_H_FAST - 4))
        inh_order_f = np.argsort(z[p, SLICE_HF, 0])
        dale_sign[p, N_SENSORY + inh_order_f[:n_inh_f]] = -1.0

        # Keep >= 14 excitatory H_mem pyramidal cells so working-memory autapses remain excitatory (+1)
        n_inh_m = int(np.clip(round(float(inhib_ratio[p]) * 0.35 * N_H_MEM), 1, 4))
        inh_order_m = np.argsort(z[p, SLICE_HM, 0])
        inh_hm_idx = N_SENSORY + N_H_FAST + inh_order_m[:n_inh_m]
        dale_sign[p, inh_hm_idx] = -1.0
        # Zero autapses on inhibitory H_mem interneurons (biology: self-inhibition kills memory)
        for idx_im in inh_hm_idx:
            init_mask[p, idx_im, idx_im] = 0.0
            w_slow_init[p, idx_im, idx_im] = 0.0

    # Per-neuron membrane leak, firing threshold, and bias
    tau_fast = (0.20 + 0.76 * _sigmoid_np(slice_g("tau_fast_raw").squeeze(-1))).astype(np.float32)
    tau_mem = (0.15 + 0.78 * _sigmoid_np(slice_g("tau_mem_raw").squeeze(-1))).astype(np.float32)
    tau_motor = (0.30 + 0.68 * _sigmoid_np(slice_g("tau_motor_raw").squeeze(-1))).astype(np.float32)
    tau = np.ones((P, N_TOTAL), dtype=np.float32)
    tau[:, SLICE_HF] = tau_fast[:, None]
    tau[:, SLICE_HM] = tau_mem[:, None]
    tau[:, SLICE_M] = tau_motor[:, None]

    thresh = np.zeros((P, N_TOTAL), dtype=np.float32)
    thresh[:, SLICE_HF] = (0.5 * np.tanh(slice_g("thresh_fast_raw").squeeze(-1)))[:, None]
    thresh[:, SLICE_HM] = (0.5 * np.tanh(slice_g("thresh_mem_raw").squeeze(-1)))[:, None]
    thresh[:, SLICE_M] = (0.5 * np.tanh(slice_g("thresh_motor_raw").squeeze(-1)))[:, None]

    bias = np.zeros((P, N_TOTAL), dtype=np.float32)
    bias[:, SLICE_HF] = (0.5 * np.tanh(slice_g("bias_fast_raw").squeeze(-1)))[:, None]
    bias[:, SLICE_HM] = (0.5 * np.tanh(slice_g("bias_mem_raw").squeeze(-1)))[:, None]
    bias[:, SLICE_M] = (0.5 * np.tanh(slice_g("bias_motor_raw").squeeze(-1)))[:, None]

    def g1(name: str, lo: float, hi: float) -> mx.array:
        arr = (lo + (hi - lo) * _sigmoid_np(slice_g(name).squeeze(-1))).astype(np.float32)
        return mx.array(arr)

    def g_tanh(name: str, scale: float) -> mx.array:
        return mx.array((scale * np.tanh(slice_g(name).squeeze(-1))).astype(np.float32))

    return DecodedPopulationDNA(
        pop_size=P,
        affinity=mx.array(affinity),
        init_mask=mx.array(init_mask),
        w_slow_init=mx.array(w_slow_init),
        dale_sign=mx.array(dale_sign),
        init_density=mx.array(init_density),
        inhib_ratio=mx.array(inhib_ratio),
        tau=mx.array(tau),
        thresh=mx.array(thresh),
        bias=mx.array(bias),
        halt_eps=g1("halt_eps_raw", 0.01, 0.16),
        beta_act=g1("beta_act_raw", 1.0, 9.0),
        sensory_gain=g1("sensory_gain_raw", 0.6, 2.6),
        recurrent_gain=g1("recurrent_gain_raw", 0.4, 2.2),
        hmem_lat_inh=g1("hmem_lat_inh_raw", 0.40, 0.95),
        eta_rfx=g1("eta_rfx_raw", 0.02, 0.65),
        eta_rec=g1("eta_rec_raw", 0.005, 0.35),
        eta_mem_to_m=g1("eta_mem_to_m_raw", 0.02, 0.70),
        abcd_rfx=mx.array((1.5 * np.tanh(slice_g("abcd_rfx"))).astype(np.float32)),
        abcd_rec=mx.array((1.5 * np.tanh(slice_g("abcd_rec"))).astype(np.float32)),
        gamma_elig=g1("gamma_elig_raw", 0.05, 0.85),
        kappa_eff=g1("kappa_eff_raw", 0.3, 2.2),
        g_rew=g_tanh("g_rew_raw", 3.0),
        g_rpe=g_tanh("g_rpe_raw", 3.0),
        g_abs_rpe=g_tanh("g_abs_rpe_raw", 2.0),
        lambda_fast=g1("lambda_fast_raw", 0.001, 0.05),
        eta_oja=g1("eta_oja_raw", 0.005, 0.25),
        eta_cons=g1("eta_cons_raw", 0.0005, 0.03),
        unsup_delay_lr=g1("unsup_delay_lr_raw", 0.0, 0.025),
        elig_contrast=g1("elig_contrast_raw", 0.0, 1.0),
        r_ema_alpha=g1("r_ema_alpha_raw", 0.02, 0.25),
        anti_hebb_neg=g1("anti_hebb_neg_raw", 0.2, 2.0),
        fast_gain=g1("fast_gain_raw", 0.5, 3.0),
        epi_plast_w=mx.array((3.0 * np.tanh(slice_g("epi_plast_w") * 0.5)).astype(np.float32)),
        epi_rec_w=mx.array((3.0 * np.tanh(slice_g("epi_rec_w") * 0.5)).astype(np.float32)),
        epi_beta_w=mx.array((1.5 * np.tanh(slice_g("epi_beta_w") * 0.5)).astype(np.float32)),
        trophic_rpe_w=g1("trophic_rpe_raw", 0.05, 1.5),
        trophic_bridge_w=g1("trophic_bridge_raw", 0.05, 1.5),
        trophic_cond_w=g1("trophic_cond_raw", 0.05, 1.0),
        trophic_decay=g1("trophic_decay_raw", 0.70, 0.98),
        prune_rate=g1("prune_rate_raw", 0.05, 0.16),
        sprout_ratio=g1("sprout_ratio_raw", 0.10, 0.45),
        sprout_coact_w=g1("sprout_coact_raw", 0.0, 2.0),
        sprout_aff_w=g1("sprout_aff_raw", 0.0, 2.0),
        prune_rec_bias=g_tanh("prune_rec_bias_raw", 0.6),
        min_density=g1("min_density_raw", 0.16, 0.30),
    )
