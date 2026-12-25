"""Zygote v0.5 compact developmental DNA (< 2 KB) scaling to N = 512..4,096 neurons.

Uses `COL_DIM = 32` microcolumns so EVERY developmental mask and recurrent cortical
matrix aligns directly to Apple Silicon Metal GPU `mx.block_masked_mm(..., block_size=32)`.
The exact same `D_V5_GENOME = 240` (`960 B < 2 KB`) DNA expands dynamically into:
  - `N =  512` ( 16 cols,    262,144 candidate syn)
  - `N = 1024` ( 32 cols,  1,048,576 candidate syn)
  - `N = 2048` ( 64 cols,  4,194,304 candidate syn)
  - `N = 4096` (128 cols, 16,777,216 candidate syn)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

BLOCK_SIZE = 32
COL_DIM = 32
COL_POS_DIM = 8
COL_EMB_DIM = 8

V5_GENE_SPEC: list[tuple[str, tuple[int, ...]]] = [
    ("w_col_cell", (COL_POS_DIM, COL_EMB_DIM)),  # 64: topographic microcolumn morphogen encoder
    ("b_col_cell", (COL_EMB_DIM,)),              # 8
    ("w_col_pre", (COL_EMB_DIM, COL_EMB_DIM)),   # 64: microcolumn bilinear tract affinity
    ("w_col_post", (COL_EMB_DIM, COL_EMB_DIM)),  # 64: asymmetric directed cortical wiring
    ("b_diag_prior", (1,)),                      # 1: self-column reverberation prior
    ("block_density_raw", (1,)),                 # 1: target active 32x32 block fraction
    ("k_frac_raw", (1,)),                        # 1: k-WTA cortical sparsity fraction
    ("tau_settle_raw", (1,)),                    # 1: multi-tick settling rate
    ("gain_rec_raw", (1,)),                      # 1: recurrent drive gain
    ("lr_write_raw", (1,)),                      # 1: decoupled write learning rate
    ("lr_erase_raw", (1,)),                      # 1: decoupled erase learning rate
    ("eta_oja_raw", (1,)),                       # 1: active-row Oja homeostatic decay
    ("beta_sharp_raw", (1,)),                    # 1: readout/prediction softmax sharpness
    ("stiff_grow_raw", (1,)),                    # 1: synaptic stiffness accumulation
    ("stiff_prot_raw", (1,)),                    # 1: stiffness protection exponent
    ("stiff_unlock_raw", (1,)),                  # 1: contradiction-driven reconsolidation unlock
    ("fast_clear_raw", (1,)),                    # 1: SHY fast-weight clearance on sleep
    ("turnover_rate_raw", (1,)),                 # 1: metabolic block/synapse turnover rate
    ("ctrl_lr_raw", (1,)),                       # 1: continuous sensorimotor 3-factor LR
    ("ctrl_erase_raw", (1,)),                    # 1: continuous sensorimotor erase/forgetting
    ("ctrl_k_raw", (1,)),                        # 1: sensorimotor cortical sparsity
    ("ctrl_gain_raw", (1,)),                     # 1: sensorimotor output gain
    ("reserved_plastic", (22,)),                 # 22: future evolutionary headroom (keeps < 1 KB)
]


def _compute_v5_slices() -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
    offsets: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    cur = 0
    for name, shape in V5_GENE_SPEC:
        size = int(np.prod(shape))
        offsets[name] = (cur, cur + size, shape)
        cur += size
    return offsets, cur


V5_GENE_SLICES, D_V5_GENOME = _compute_v5_slices()


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def v5_genome_bytes(theta: np.ndarray) -> int:
    return int(np.asarray(theta, dtype=np.float32).nbytes)


def default_v5_genome(seed: int = 2026) -> np.ndarray:
    """Pluripotent initial `< 2 KB` DNA (`D_V5_GENOME=240`, `960 B`)."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 0.25, size=D_V5_GENOME).astype(np.float32)

    def set_g(name: str, val) -> None:
        s, e, shape = V5_GENE_SLICES[name]
        theta[s:e] = np.broadcast_to(np.asarray(val, dtype=np.float32), shape).reshape(-1)

    set_g("w_col_cell", rng.normal(0.0, 0.55, (COL_POS_DIM, COL_EMB_DIM)).astype(np.float32))
    set_g("b_col_cell", np.zeros(COL_EMB_DIM, dtype=np.float32))
    set_g("w_col_pre", rng.normal(0.0, 0.55, (COL_EMB_DIM, COL_EMB_DIM)).astype(np.float32))
    set_g("w_col_post", rng.normal(0.0, 0.55, (COL_EMB_DIM, COL_EMB_DIM)).astype(np.float32))
    set_g("b_diag_prior", -0.8)  # slightly disfavor trivial self-loops so 2-hop chains flow across columns
    set_g("block_density_raw", _logit(0.25))     # 75% pruned `32x32` microcolumn tiles by default!
    set_g("k_frac_raw", _logit(0.22))
    set_g("tau_settle_raw", _logit(0.85))
    set_g("gain_rec_raw", _logit(0.55))
    set_g("lr_write_raw", _logit(0.58))
    set_g("lr_erase_raw", _logit(0.62))
    set_g("eta_oja_raw", _logit(0.25))
    set_g("beta_sharp_raw", _logit(0.55))
    set_g("stiff_grow_raw", _logit(0.55))
    set_g("stiff_prot_raw", _logit(0.60))
    set_g("stiff_unlock_raw", _logit(0.85))
    set_g("fast_clear_raw", _logit(0.85))
    set_g("turnover_rate_raw", _logit(0.25))
    set_g("ctrl_lr_raw", _logit(0.52))
    set_g("ctrl_erase_raw", _logit(0.35))
    set_g("ctrl_k_raw", _logit(0.45))
    set_g("ctrl_gain_raw", _logit(0.50))
    set_g("reserved_plastic", 0.0)
    return theta


def save_v5_genome(path: str | Path, theta: np.ndarray, metadata: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"theta": np.asarray(theta, dtype=np.float32)}
    if metadata:
        for k, v in metadata.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez(p, **payload)


def load_v5_genome(path: str | Path) -> tuple[np.ndarray, dict]:
    data = np.load(Path(path), allow_pickle=False)
    theta = data["theta"].astype(np.float32)
    meta = {k[5:]: data[k].tolist() for k in data.files if k.startswith("meta_")}
    return theta, meta


@dataclass
class DecodedV5DNA:
    """Decoded block-sparse developmental circuit blueprint for ANY scale `N` (multiple of 32)."""

    n_neurons: int
    n_cols: int
    block_mask: mx.array         # [n_cols, n_cols] bool for mx.block_masked_mm
    block_mask_np: np.ndarray    # [n_cols, n_cols] bool
    block_aff_np: np.ndarray     # [n_cols, n_cols] float32 developmental affinity
    block_sparsity: float
    k_active: int
    tau_settle: float
    gain_rec: float
    lr_write: float
    lr_erase: float
    eta_oja: float
    beta_sharp: float
    stiff_grow: float
    stiff_prot: float
    stiff_unlock: float
    fast_clear: float
    turnover_rate: float
    ctrl_lr: float
    ctrl_erase: float
    ctrl_k: int
    ctrl_gain: float


def decode_v5_genome(
    theta: np.ndarray,
    n_neurons: int = 1024,
    active_block_frac: float | None = None,
    seed: int = 0,
) -> DecodedV5DNA:
    """Expand `< 2 KB` DNA into a `COL_DIM=32` block-sparse cortical blueprint of size `N`."""
    if n_neurons % BLOCK_SIZE != 0 or n_neurons < 64:
        raise ValueError(f"n_neurons ({n_neurons}) must be >= 64 and divisible by {BLOCK_SIZE}")
    arr = np.asarray(theta, dtype=np.float32).reshape(-1)
    assert arr.shape[0] == D_V5_GENOME, f"Expected {D_V5_GENOME} genes, got {arr.shape[0]}"

    def sl(name: str) -> np.ndarray:
        s, e, shape = V5_GENE_SLICES[name]
        return arr[s:e].reshape(shape)

    def g1(name: str, lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * _sigmoid(float(sl(name).item())))

    n_cols = n_neurons // BLOCK_SIZE
    # 8D ring + harmonic topographic coordinates for `n_cols` microcolumns
    pos = np.zeros((n_cols, COL_POS_DIM), dtype=np.float32)
    for c in range(n_cols):
        ang = 2.0 * np.pi * (c / float(n_cols))
        pos[c, 0] = np.sin(ang)
        pos[c, 1] = np.cos(ang)
        pos[c, 2] = np.sin(2.0 * ang)
        pos[c, 3] = np.cos(2.0 * ang)
        pos[c, 4] = np.sin(3.0 * ang)
        pos[c, 5] = np.cos(3.0 * ang)
        pos[c, 6] = (c / float(max(n_cols - 1, 1))) * 2.0 - 1.0
        pos[c, 7] = 1.0 if (c % 2 == 0) else -1.0

    z = np.tanh(pos @ sl("w_col_cell") + sl("b_col_cell")[None, :])  # [n_cols, 8]
    u_pre = z @ sl("w_col_pre")
    u_post = z @ sl("w_col_post")
    rng = np.random.default_rng(seed)
    aff = (u_pre @ u_post.T) / np.sqrt(float(COL_EMB_DIM))
    aff += float(sl("b_diag_prior").item()) * np.eye(n_cols, dtype=np.float32)
    aff += rng.normal(0.0, 0.12, size=(n_cols, n_cols)).astype(np.float32)

    frac = float(active_block_frac) if active_block_frac is not None else g1("block_density_raw", 0.125, 0.50)
    frac = float(np.clip(frac, 0.0625, 1.0))
    total_blocks = n_cols * n_cols
    n_keep = max(n_cols, int(round(total_blocks * frac)))
    # Keep minimum balanced out-degree per microcolumn so zero symbols become isolated during pruning!
    min_per_row = max(1, int(np.floor(n_keep / float(n_cols))))
    mask = np.zeros((n_cols, n_cols), dtype=bool)
    for r in range(n_cols):
        row_sc = aff[r].copy()
        row_sc[r] = -1e9  # avoid pure self-loop crowding
        idx = np.argpartition(row_sc, -min_per_row)[-min_per_row:]
        mask[r, idx] = True
    rem = n_keep - int(mask.sum())
    if rem > 0:
        dorm = np.argwhere(~mask)
        dorm_sc = aff[~mask]
        take = min(rem, len(dorm_sc))
        pick = np.argpartition(dorm_sc, -take)[-take:]
        for p in pick:
            mask[dorm[p, 0], dorm[p, 1]] = True

    k_active = max(16, min(n_neurons // 4, int(round(max(24.0, np.sqrt(float(n_neurons)) * 1.8)))))
    ctrl_k = max(16, min(n_neurons // 2, int(round(n_neurons * g1("ctrl_k_raw", 0.08, 0.25)))))

    return DecodedV5DNA(
        n_neurons=n_neurons,
        n_cols=n_cols,
        block_mask=mx.array(mask),
        block_mask_np=mask,
        block_aff_np=aff.astype(np.float32),
        block_sparsity=float(1.0 - mask.mean()),
        k_active=k_active,
        tau_settle=g1("tau_settle_raw", 0.45, 0.98),
        gain_rec=g1("gain_rec_raw", 0.70, 1.60),
        lr_write=g1("lr_write_raw", 0.60, 2.20),
        lr_erase=g1("lr_erase_raw", 0.60, 2.40),
        eta_oja=g1("eta_oja_raw", 0.005, 0.06),
        beta_sharp=g1("beta_sharp_raw", 8.0, 22.0),
        stiff_grow=g1("stiff_grow_raw", 0.50, 3.00),
        stiff_prot=g1("stiff_prot_raw", 0.50, 5.00),
        stiff_unlock=g1("stiff_unlock_raw", 0.45, 1.00),
        fast_clear=g1("fast_clear_raw", 0.60, 0.95),
        turnover_rate=g1("turnover_rate_raw", 0.01, 0.06),
        ctrl_lr=g1("ctrl_lr_raw", 0.10, 0.75),
        ctrl_erase=g1("ctrl_erase_raw", 0.005, 0.08),
        ctrl_k=ctrl_k,
        ctrl_gain=g1("ctrl_gain_raw", 1.2, 4.0),
    )
