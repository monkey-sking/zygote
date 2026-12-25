"""Cortical microcolumnar DNA genome (< 1 KB) expanding into 163,840 candidate synapses.

Zero hardcoded byte IDs exist anywhere in this module. All 256 raw byte values
(`0..255`) are transformed through a generic 162D Walsh dendritic polynomial basis
(`1,2,3,4`-way bit products) into a sparse Dentate-Gyrus `k-WTA` receptor code.

Microcolumn layout (`24` microcolumns × `16` neurons/column = `384` cortical neurons):
  - Cols  0..3  (`0..63`):   `S_cur`  (phasic thalamic receptors for byte `b_t`)
  - Cols  4..7  (`64..127`): `S_lag`  (lagged thalamic relay for byte `b_{t-1}`)
  - Cols  8..15 (`128..255`): `H_fast` (fast associative cortical microcolumns)
  - Cols 16..23 (`256..383`): `H_mem`  (prefrontal working-memory microcolumns)
Readout layer:
  - `[H_fast(128), H_mem(128)]` (`256` projection neurons) -> `256` byte outputs
  - NO direct `S -> Readout` bypass! Every prediction routes through cortex.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .cortex_envs import VOCAB_BYTES

N_SCUR = 64
N_SLAG = 64
N_HF = 128
N_HM = 128
N_CORTEX = N_SCUR + N_SLAG + N_HF + N_HM  # 384
N_H = N_HF + N_HM                          # 256
N_MICROCOLS = 24
COL_DIM = 16
N_TARGET_COLS = 16  # H_fast (8) + H_mem (8)
N_CANDIDATE_CTX = N_CORTEX * N_H           # 98,304
N_CANDIDATE_OUT = N_H * VOCAB_BYTES        # 65,536
N_CANDIDATE_TOTAL = N_CANDIDATE_CTX + N_CANDIDATE_OUT  # 163,840

SLICE_SCUR = slice(0, N_SCUR)
SLICE_SLAG = slice(N_SCUR, N_SCUR + N_SLAG)
SLICE_HF = slice(N_SCUR + N_SLAG, N_SCUR + N_SLAG + N_HF)
SLICE_HM = slice(N_SCUR + N_SLAG + N_HF, N_CORTEX)

# In target-axis space [0..255] (`H_fast`, `H_mem`):
T_SLICE_HF = slice(0, N_HF)
T_SLICE_HM = slice(N_HF, N_H)

GATE_DIM = 16
COL_POS_DIM = 8
COL_EMB_DIM = 8
K_WTA_REC = 8


def _build_walsh_and_gate_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generic 8-bit Walsh dendritic basis [256, 162], parity gate features [256, 16], and fixed base projection."""
    bits = np.unpackbits(np.arange(VOCAB_BYTES, dtype=np.uint8)[:, None], axis=1).astype(np.float32) * 2.0 - 1.0
    feats = [bits]
    # Pairwise (28)
    for i in range(8):
        for j in range(i + 1, 8):
            feats.append((bits[:, i] * bits[:, j])[:, None])
    # Triple (56)
    for i in range(8):
        for j in range(i + 1, 8):
            for k in range(j + 1, 8):
                feats.append((bits[:, i] * bits[:, j] * bits[:, k])[:, None])
    # Quadruple (70)
    for i in range(8):
        for j in range(i + 1, 8):
            for k in range(j + 1, 8):
                for l in range(k + 1, 8):
                    feats.append((bits[:, i] * bits[:, j] * bits[:, k] * bits[:, l])[:, None])
    walsh = np.concatenate(feats, axis=1).astype(np.float32)  # [256, 162]

    # Generic 16D bit-parity summary for evolved neuromodulatory gates (zero byte IDs)
    pairs8 = np.stack([bits[:, i] * bits[:, (i + 1) % 8] for i in range(8)], axis=1)
    gate_feat = (np.concatenate([bits, pairs8], axis=1) * 0.75).astype(np.float32)  # [256, 16]

    # Deterministic orthogonal random projection from Walsh basis to 64 thalamic receptors
    rng_b = np.random.default_rng(20261225)
    base_proj = rng_b.normal(0.0, 1.0, size=(walsh.shape[1], N_SCUR)).astype(np.float32)
    return walsh, gate_feat, base_proj


WALSH_162, GATE_FEAT_16, BASE_REC_PROJ = _build_walsh_and_gate_basis()


def _build_col_layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """24-microcolumn 8D topographic ring coordinates, block IDs, and valid structural tract mask."""
    pos = np.zeros((N_MICROCOLS, COL_POS_DIM), dtype=np.float32)
    block_ids = np.zeros(N_MICROCOLS, dtype=np.int32)  # 0=S_cur, 1=S_lag, 2=H_fast, 3=H_mem
    groups = [(0, 4, 0), (4, 8, 1), (8, 16, 2), (16, 24, 3)]
    for s, e, b in groups:
        L = e - s
        for k, c in enumerate(range(s, e)):
            pos[c, b] = 1.0
            block_ids[c] = b
            ang = 2.0 * np.pi * (k / float(L))
            pos[c, 4] = np.sin(ang)
            pos[c, 5] = np.cos(ang)
            pos[c, 6] = np.sin(2.0 * ang)
            pos[c, 7] = np.cos(2.0 * ang)

    # Valid intra-cortical mask [384, 256]:
    # - S_cur (0..63) projects to H_fast & H_mem
    # - S_lag (64..127) projects to H_fast (keeps working-memory buffer H_mem pure from lagged echo)
    # - H_fast (128..255) & H_mem (256..383) project within cortex
    valid_ctx = np.ones((N_CORTEX, N_H), dtype=np.float32)
    valid_ctx[SLICE_SLAG, T_SLICE_HM] = 0.0
    valid_ctx[SLICE_HF, T_SLICE_HM] = 0.0  # keep prefrontal WM insulated from rapid H_fast interference
    return pos, block_ids, valid_ctx


COL_POS, COL_BLOCK_IDS, VALID_CTX_MASK = _build_col_layout()

# Precompute deterministic topographic projection templates (microcolumnar alignment!)
_TOPO_SLAG_HF = np.zeros((N_SLAG, N_HF), dtype=np.float32)
_TOPO_SCUR_HF = np.zeros((N_SCUR, N_HF), dtype=np.float32)
_TOPO_SCUR_HM = np.zeros((N_SCUR, N_HM), dtype=np.float32)
for _i in range(N_SCUR):
    _TOPO_SLAG_HF[_i, _i] = 1.0
    _TOPO_SLAG_HF[_i, _i + 64] = 0.90
    _TOPO_SCUR_HF[_i, _i] = 0.40
    _TOPO_SCUR_HM[_i, _i] = 1.0
    _TOPO_SCUR_HM[_i, _i + 64] = 0.90

# Pathway indicator masks in ctx [384, 256] and out [256, 256]
MASK_CTX_SLAG_HF = np.zeros((N_CORTEX, N_H), dtype=np.float32)
MASK_CTX_SLAG_HF[SLICE_SLAG, T_SLICE_HF] = 1.0
MASK_CTX_SCUR_HM = np.zeros((N_CORTEX, N_H), dtype=np.float32)
MASK_CTX_SCUR_HM[SLICE_SCUR, T_SLICE_HM] = 1.0
MASK_CTX_HM_REC = np.zeros((N_CORTEX, N_H), dtype=np.float32)
MASK_CTX_HM_REC[SLICE_HM, T_SLICE_HM] = 1.0
MASK_CTX_HF_REC = np.zeros((N_CORTEX, N_H), dtype=np.float32)
MASK_CTX_HF_REC[SLICE_HF, T_SLICE_HF] = 1.0
MASK_CTX_HM_HF = np.zeros((N_CORTEX, N_H), dtype=np.float32)
MASK_CTX_HM_HF[SLICE_HM, T_SLICE_HF] = 1.0


# Compact DNA specification: 224 float32 genes = 896 bytes (< 1 KB)!
CORTEX_GENE_SPEC: list[tuple[str, tuple[int, ...]]] = [
    ("rec_gains", (16,)),                       # 16: thalamic receptor gains (tiled to 64)
    ("w_col_cell", (COL_POS_DIM, COL_EMB_DIM)), # 64: microcolumn morphogen encoder
    ("b_col_cell", (COL_EMB_DIM,)),             # 8
    ("w_col_pre", (COL_EMB_DIM, COL_EMB_DIM)),  # 64: microcolumn bilinear tract affinity
    ("b_tract", (4, 2)),                        # 8: {Scur, Slag, Hf, Hm} -> {Hf, Hm}
    ("b_readout_prior", (2,)),                  # 2: {Hf, Hm} -> Readout256
    ("fine_jitter_raw", (1,)),                  # 1
    ("init_density_raw", (1,)),                 # 1
    ("inhib_ratio_raw", (1,)),                  # 1
    ("topo_align_raw", (1,)),                   # 1
    ("hmem_autapse_raw", (1,)),                 # 1
    ("w_ach", (GATE_DIM,)),                     # 16: evolved cholinergic encode/retrieve gate
    ("b_ach", (1,)),                            # 1
    ("w_wm", (GATE_DIM,)),                      # 16: evolved PBWM striatal input gate
    ("b_wm", (1,)),                             # 1
    ("tau_hf_raw", (1,)),                       # 1
    ("halt_eps_raw", (1,)),                     # 1
    ("beta_logit_raw", (1,)),                   # 1
    ("hf_mem_mix_raw", (1,)),                   # 1
    ("ctx_gain_raw", (1,)),                     # 1
    ("eta_out_hf_raw", (1,)),                   # 1
    ("eta_out_hm_raw", (1,)),                   # 1
    ("eta_ctx_raw", (1,)),                      # 1
    ("lambda_out_raw", (1,)),                   # 1
    ("eta_oja_raw", (1,)),                      # 1
    ("eta_cons_raw", (1,)),                     # 1
    ("epi_plast_w", (3,)),                      # 3
    ("epi_mem_w", (3,)),                        # 3
    ("trophic_decay_raw", (1,)),                # 1
    ("prune_rate_raw", (1,)),                   # 1
    ("sprout_ratio_raw", (1,)),                 # 1
    ("min_density_raw", (1,)),                  # 1
]


def _compute_slices() -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
    offsets: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    cur = 0
    for name, shape in CORTEX_GENE_SPEC:
        size = int(np.prod(shape))
        offsets[name] = (cur, cur + size, shape)
        cur += size
    return offsets, cur


CORTEX_GENE_SLICES, D_CORTEX_GENOME = _compute_slices()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def default_cortex_genome() -> np.ndarray:
    """Biologically grounded pluripotent initial DNA vector (mean for Sep-CMA-ES)."""
    rng = np.random.default_rng(7)
    theta = rng.normal(0.0, 0.25, size=D_CORTEX_GENOME).astype(np.float32)

    def set_g(name: str, val) -> None:
        s, e, shape = CORTEX_GENE_SLICES[name]
        theta[s:e] = np.broadcast_to(np.asarray(val, dtype=np.float32), shape).reshape(-1)

    set_g("rec_gains", np.zeros(16, dtype=np.float32))
    set_g("w_col_cell", rng.normal(0.0, 0.5, (COL_POS_DIM, COL_EMB_DIM)).astype(np.float32))
    set_g("w_col_pre", rng.normal(0.0, 0.5, (COL_EMB_DIM, COL_EMB_DIM)).astype(np.float32))
    # Tract priors: {Scur, Slag, Hf, Hm} -> {Hf, Hm}
    set_g("b_tract", np.array([
        [0.1, 0.8],   # Scur -> [Hf, Hm]
        [0.9, -2.0],  # Slag -> [Hf, Hm]
        [0.1, -2.0],  # Hf   -> [Hf, Hm]
        [-0.2, 0.8],  # Hm   -> [Hf, Hm]
    ], dtype=np.float32))
    set_g("b_readout_prior", [0.4, 0.4])
    set_g("fine_jitter_raw", _logit(0.35))
    set_g("init_density_raw", _logit(0.65))   # ~0.68 infant overgrowth (~111K active infant synapses!)
    set_g("inhib_ratio_raw", _logit(0.45))    # ~0.28 inhibitory per microcolumn
    set_g("topo_align_raw", _logit(0.75))
    set_g("hmem_autapse_raw", _logit(0.65))   # ~1.05 reverberant autapse

    # Default neutral cholinergic gate & default-closed striatal PBWM gate prior!
    set_g("w_ach", rng.normal(0.0, 0.3, (GATE_DIM,)).astype(np.float32))
    set_g("b_ach", 0.0)
    set_g("w_wm", rng.normal(0.0, 0.3, (GATE_DIM,)).astype(np.float32))
    set_g("b_wm", -1.2)  # combines with -1.5 biological offset inside organism for closed default

    set_g("tau_hf_raw", _logit(0.85))
    set_g("halt_eps_raw", _logit(0.30))
    set_g("beta_logit_raw", _logit(0.50))     # ~15.0 logit sharpness for 256-way softmax
    set_g("hf_mem_mix_raw", _logit(0.30))
    set_g("ctx_gain_raw", _logit(0.50))

    # Predictive-Oja learning rates (fast 1-2 shot binding on 256-way readout)
    set_g("eta_out_hf_raw", _logit(0.55))
    set_g("eta_out_hm_raw", _logit(0.60))
    set_g("eta_ctx_raw", _logit(0.15))
    set_g("lambda_out_raw", _logit(0.08))     # ultra-low passive decay (~0.0005)
    set_g("eta_oja_raw", _logit(0.20))
    set_g("eta_cons_raw", _logit(0.10))

    set_g("epi_plast_w", [0.2, 1.2, -1.2])
    set_g("epi_mem_w", [0.0, -0.8, 1.5])
    set_g("trophic_decay_raw", _logit(0.60))
    set_g("prune_rate_raw", _logit(0.50))
    set_g("sprout_ratio_raw", _logit(0.22))
    set_g("min_density_raw", _logit(0.45))    # adult density floor ~0.35 (~57K synapses)
    return theta


def cortex_genome_bytes(theta: np.ndarray) -> int:
    return int(np.asarray(theta, dtype=np.float32).nbytes)


def save_cortex_genome(path: str | Path, theta: np.ndarray, metadata: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"theta": np.asarray(theta, dtype=np.float32)}
    if metadata:
        for k, v in metadata.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez(p, **payload)


def load_cortex_genome(path: str | Path) -> tuple[np.ndarray, dict]:
    data = np.load(Path(path), allow_pickle=False)
    theta = data["theta"].astype(np.float32)
    meta = {k[5:]: data[k].tolist() for k in data.files if k.startswith("meta_")}
    return theta, meta


@dataclass
class DecodedCortexDNA:
    """Decoded vectorized cortical DNA for population size P (MLX arrays)."""

    pop_size: int
    rec64: mx.array            # [P, 256, 64] sparse Dentate-Gyrus thalamic receptors
    gate_feat: mx.array        # [256, 16] generic bit-parity gate features
    aff_ctx: mx.array          # [P, 384, 256]
    aff_out: mx.array          # [P, 256, 256]
    init_mask_ctx: mx.array    # [P, 384, 256]
    init_mask_out: mx.array    # [P, 256, 256]
    w_ctx_init: mx.array       # [P, 384, 256]
    dale_sign: mx.array        # [P, 384]
    w_ach: mx.array            # [P, 16]
    b_ach: mx.array            # [P]
    w_wm: mx.array             # [P, 16]
    b_wm: mx.array             # [P]
    tau_hf: mx.array           # [P]
    halt_eps: mx.array         # [P]
    beta_logit: mx.array       # [P]
    hf_mem_mix: mx.array       # [P]
    ctx_gain: mx.array         # [P]
    eta_out_hf: mx.array       # [P]
    eta_out_hm: mx.array       # [P]
    eta_ctx: mx.array          # [P]
    lambda_out: mx.array       # [P]
    eta_oja: mx.array          # [P]
    eta_cons: mx.array         # [P]
    epi_plast_w: mx.array      # [P, 3]
    epi_mem_w: mx.array        # [P, 3]
    trophic_decay: mx.array    # [P]
    prune_rate: mx.array       # [P]
    sprout_ratio: mx.array     # [P]
    min_density: mx.array      # [P]


def decode_cortex_genomes(
    thetas: np.ndarray,
    embryo_noise_std: float = 0.04,
    embryo_seed: int = 0,
    per_individual_noise: bool = True,
) -> DecodedCortexDNA:
    """Develop [P, D_CORTEX_GENOME] (<1 KB DNA each) into [P, 163,840] infant cortical synapses."""
    thetas = np.asarray(thetas, dtype=np.float32)
    if thetas.ndim == 1:
        thetas = thetas[None, :]
    P, D = thetas.shape
    assert D == D_CORTEX_GENOME, f"Expected {D_CORTEX_GENOME} genes, got {D}"

    def slice_g(name: str) -> np.ndarray:
        s, e, shape = CORTEX_GENE_SLICES[name]
        return thetas[:, s:e].reshape((P, *shape))

    rng = np.random.default_rng(embryo_seed)

    # 1. Generic Dentate-Gyrus 64D k-WTA sparse receptor bank [P, 256, 64]
    raw_base = WALSH_162 @ BASE_REC_PROJ  # [256, 64]
    rec_gains = np.exp(0.35 * np.tanh(slice_g("rec_gains")))  # [P, 16]
    rec_gains64 = np.tile(rec_gains, (1, 4))                  # [P, 64]
    raw_rec = raw_base[None, :, :] * rec_gains64[:, None, :]  # [P, 256, 64]
    th_rec = np.partition(raw_rec, -K_WTA_REC, axis=-1)[:, :, -K_WTA_REC : -K_WTA_REC + 1]
    rec64 = np.maximum(0.0, raw_rec - th_rec)
    rec64 /= (np.linalg.norm(rec64, axis=-1, keepdims=True) + 1e-6)
    rec64 = rec64.astype(np.float32)

    # 2. Microcolumn-to-microcolumn developmental tract affinity [P, 24, 16]
    w_col_cell = slice_g("w_col_cell")
    b_col_cell = slice_g("b_col_cell")
    w_col_pre = slice_g("w_col_pre")
    b_tract = slice_g("b_tract")
    b_readout = slice_g("b_readout_prior")

    if per_individual_noise:
        col_noise = rng.normal(0.0, embryo_noise_std, size=(P, N_MICROCOLS, COL_EMB_DIM)).astype(np.float32)
        fine_ctx_noise = rng.normal(0.0, 1.0, size=(P, N_CORTEX, N_H)).astype(np.float32)
        fine_out_noise = rng.normal(0.0, 1.0, size=(P, N_H, VOCAB_BYTES)).astype(np.float32)
    else:
        col_noise = np.repeat(rng.normal(0.0, embryo_noise_std, size=(1, N_MICROCOLS, COL_EMB_DIM)).astype(np.float32), P, axis=0)
        fine_ctx_noise = np.repeat(rng.normal(0.0, 1.0, size=(1, N_CORTEX, N_H)).astype(np.float32), P, axis=0)
        fine_out_noise = np.repeat(rng.normal(0.0, 1.0, size=(1, N_H, VOCAB_BYTES)).astype(np.float32), P, axis=0)

    z = np.tanh(np.einsum("cd,pdk->pck", COL_POS, w_col_cell) + b_col_cell[:, None, :] + col_noise)
    zw = np.einsum("pck,pkl->pcl", z, w_col_pre)
    aff_col = np.einsum("pcl,pdl->pcd", zw, z[:, 8:, :]) / np.sqrt(float(COL_EMB_DIM))  # [P, 24, 16]
    for sb in range(4):
        s_idx = np.where(COL_BLOCK_IDS == sb)[0]
        for ti, tb in enumerate((2, 3)):
            t_idx = np.where(COL_BLOCK_IDS == tb)[0] - 8
            aff_col[:, s_idx[:, None], t_idx[None, :]] += b_tract[:, sb, ti][:, None, None]

    # Expand column tracts [P, 24, 16] -> neuron-level [P, 384, 256]
    aff_ctx = np.repeat(np.repeat(aff_col, COL_DIM, axis=1), COL_DIM, axis=2)
    fine_scale = (0.05 + 0.35 * _sigmoid_np(slice_g("fine_jitter_raw").squeeze(-1))).astype(np.float32)
    topo_align = (0.6 + 1.8 * _sigmoid_np(slice_g("topo_align_raw").squeeze(-1))).astype(np.float32)
    aff_ctx = aff_ctx + fine_scale[:, None, None] * fine_ctx_noise

    # Inject strong microcolumnar topographic alignment for crisp 256-byte pattern separation
    aff_ctx[:, SLICE_SLAG, T_SLICE_HF] += topo_align[:, None, None] * _TOPO_SLAG_HF[None, :, :]
    aff_ctx[:, SLICE_SCUR, T_SLICE_HF] += (0.25 * topo_align)[:, None, None] * _TOPO_SCUR_HF[None, :, :]
    aff_ctx[:, SLICE_SCUR, T_SLICE_HM] += topo_align[:, None, None] * _TOPO_SCUR_HM[None, :, :]

    # Ensure H_mem reverberant diagonal autapses have high infant affinity (prunable in Hab A!)
    autapse_w = (1.15 + 0.30 * _sigmoid_np(slice_g("hmem_autapse_raw").squeeze(-1))).astype(np.float32)
    for k in range(N_HM):
        aff_ctx[:, N_SCUR + N_SLAG + N_HF + k, N_HF + k] += 3.0

    # Readout affinity [P, 256, 256]
    aff_out = fine_scale[:, None, None] * fine_out_noise
    aff_out[:, T_SLICE_HF, :] += b_readout[:, 0][:, None, None]
    aff_out[:, T_SLICE_HM, :] += b_readout[:, 1][:, None, None]

    # Infant overgrown masks (~68% active density across valid synapses -> ~100K-115K active infant synapses!)
    init_density = (0.58 + 0.22 * _sigmoid_np(slice_g("init_density_raw").squeeze(-1))).astype(np.float32)
    inhib_ratio = (0.16 + 0.28 * _sigmoid_np(slice_g("inhib_ratio_raw").squeeze(-1))).astype(np.float32)

    valid_ctx_flat = VALID_CTX_MASK.reshape(-1) > 0.5
    n_valid_ctx = int(valid_ctx_flat.sum())
    init_mask_ctx = np.zeros((P, N_CORTEX, N_H), dtype=np.float32)
    init_mask_out = np.zeros((P, N_H, VOCAB_BYTES), dtype=np.float32)

    for p in range(P):
        kc = int(np.clip(round(float(init_density[p]) * n_valid_ctx), 100, n_valid_ctx))
        sc = aff_ctx[p].reshape(-1)[valid_ctx_flat]
        tc = np.partition(sc, -kc)[-kc]
        init_mask_ctx[p] = ((aff_ctx[p] >= tc) & (VALID_CTX_MASK > 0.5)).astype(np.float32)

        ko = int(np.clip(round(float(init_density[p]) * N_CANDIDATE_OUT), 100, N_CANDIDATE_OUT))
        so = aff_out[p].reshape(-1)
        to = np.partition(so, -ko)[-ko]
        init_mask_out[p] = (aff_out[p] >= to).astype(np.float32)

    # Guarantee infant H_mem autapses exist (so Habitat B can retain them & Habitat A can prune them!)
    for k in range(N_HM):
        init_mask_ctx[:, N_SCUR + N_SLAG + N_HF + k, N_HF + k] = 1.0

    # Build Dale-balanced topographic initial intra-cortical weights
    w_ctx_init = (0.04 * fine_ctx_noise * init_mask_ctx).astype(np.float32)
    w_ctx_init[:, SLICE_SLAG, T_SLICE_HF] = (
        (_TOPO_SLAG_HF[None, :, :] + 0.08 * fine_ctx_noise[:, SLICE_SLAG, T_SLICE_HF])
        * init_mask_ctx[:, SLICE_SLAG, T_SLICE_HF]
    ).astype(np.float32)
    w_ctx_init[:, SLICE_SCUR, T_SLICE_HM] = (
        (_TOPO_SCUR_HM[None, :, :] + 0.08 * fine_ctx_noise[:, SLICE_SCUR, T_SLICE_HM])
        * init_mask_ctx[:, SLICE_SCUR, T_SLICE_HM]
    ).astype(np.float32)
    w_ctx_init[:, SLICE_SCUR, T_SLICE_HF] = (
        (0.25 * _TOPO_SCUR_HF[None, :, :] + 0.03 * fine_ctx_noise[:, SLICE_SCUR, T_SLICE_HF])
        * init_mask_ctx[:, SLICE_SCUR, T_SLICE_HF]
    ).astype(np.float32)
    # Weak off-diagonal H_mem -> H_mem lateral mixing + strong diagonal autapses
    hm_off = np.ones((N_HM, N_HM), dtype=np.float32) - np.eye(N_HM, dtype=np.float32)
    w_ctx_init[:, SLICE_HM, T_SLICE_HM] = (
        0.04 * fine_ctx_noise[:, SLICE_HM, T_SLICE_HM] * hm_off[None, :, :] * init_mask_ctx[:, SLICE_HM, T_SLICE_HM]
    ).astype(np.float32)
    for k in range(N_HM):
        w_ctx_init[:, N_SCUR + N_SLAG + N_HF + k, N_HF + k] = autapse_w * init_mask_ctx[:, N_SCUR + N_SLAG + N_HF + k, N_HF + k]

    # Dale's-law sign vector [P, 384]: balanced inhibitory interneurons inside each H_fast microcolumn
    dale_sign = np.ones((P, N_CORTEX), dtype=np.float32)
    for p in range(P):
        n_inh_col = int(np.clip(round(float(inhib_ratio[p]) * COL_DIM), 1, 6))
        for mc in range(8, 16):  # H_fast microcolumns
            start = mc * COL_DIM
            dale_sign[p, start : start + n_inh_col] = -1.0

    def g1(name: str, lo: float, hi: float) -> mx.array:
        return mx.array((lo + (hi - lo) * _sigmoid_np(slice_g(name).squeeze(-1))).astype(np.float32))

    return DecodedCortexDNA(
        pop_size=P,
        rec64=mx.array(rec64),
        gate_feat=mx.array(GATE_FEAT_16),
        aff_ctx=mx.array(aff_ctx.astype(np.float32)),
        aff_out=mx.array(aff_out.astype(np.float32)),
        init_mask_ctx=mx.array(init_mask_ctx),
        init_mask_out=mx.array(init_mask_out),
        w_ctx_init=mx.array(w_ctx_init),
        dale_sign=mx.array(dale_sign),
        w_ach=mx.array((2.5 * np.tanh(slice_g("w_ach"))).astype(np.float32)),
        b_ach=mx.array((3.0 * np.tanh(slice_g("b_ach").squeeze(-1))).astype(np.float32)),
        w_wm=mx.array((2.5 * np.tanh(slice_g("w_wm"))).astype(np.float32)),
        b_wm=mx.array((3.0 * np.tanh(slice_g("b_wm").squeeze(-1))).astype(np.float32)),
        tau_hf=g1("tau_hf_raw", 0.35, 0.96),
        halt_eps=g1("halt_eps_raw", 0.01, 0.15),
        beta_logit=g1("beta_logit_raw", 8.0, 22.0),
        hf_mem_mix=g1("hf_mem_mix_raw", 0.0, 0.5),
        ctx_gain=g1("ctx_gain_raw", 0.6, 1.4),
        eta_out_hf=g1("eta_out_hf_raw", 0.4, 2.2),
        eta_out_hm=g1("eta_out_hm_raw", 0.4, 2.4),
        eta_ctx=g1("eta_ctx_raw", 0.0, 0.04),
        lambda_out=g1("lambda_out_raw", 0.0001, 0.004),
        eta_oja=g1("eta_oja_raw", 0.002, 0.08),
        eta_cons=g1("eta_cons_raw", 0.0005, 0.02),
        epi_plast_w=mx.array((3.0 * np.tanh(slice_g("epi_plast_w") * 0.5)).astype(np.float32)),
        epi_mem_w=mx.array((3.0 * np.tanh(slice_g("epi_mem_w") * 0.5)).astype(np.float32)),
        trophic_decay=g1("trophic_decay_raw", 0.75, 0.97),
        prune_rate=g1("prune_rate_raw", 0.05, 0.15),
        sprout_ratio=g1("sprout_ratio_raw", 0.08, 0.35),
        min_density=g1("min_density_raw", 0.25, 0.42),
    )
