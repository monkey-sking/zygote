"""Zygote v0.3 DNA genome: Wake-Sleep CLS, decoupled erase/write & metaplasticity (< 1 KB).

Extends `v0.2` `CORTEX_GENE_SPEC` (222 float32 genes = 888 B) with 8 new
developmental/metaplasticity genes -> `D_V3_GENOME = 230` (`920 B < 1 KB`).
Warm-starts phylogenetically from evolved `results/cortex_seed_genome.npz`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .cortex_genome import (
    CORTEX_GENE_SPEC,
    D_CORTEX_GENOME,
    DecodedCortexDNA,
    _logit,
    _sigmoid_np,
    decode_cortex_genomes,
    default_cortex_genome,
    load_cortex_genome,
)

V3_EXTRA_GENE_SPEC: list[tuple[str, tuple[int, ...]]] = [
    ("erase_gain_raw", (1,)),      # Gated DeltaNet-2 decoupled erase strength
    ("write_gain_raw", (1,)),      # Gated DeltaNet-2 decoupled write strength
    ("swr_conf_thresh_raw", (1,)), # Slow-Wave Sleep ripple confidence threshold
    ("swr_replay_lr_raw", (1,)),   # NREM fast->slow consolidation learning rate
    ("stiff_grow_raw", (1,)),      # Synaptic stiffness accumulation during sleep/consolidation
    ("stiff_prot_raw", (1,)),      # How strongly stiffness shields slow weights from novel interference
    ("stiff_unlock_raw", (1,)),    # Contradiction-driven (high wrong confidence) reconsolidation unlock
    ("fast_clear_raw", (1,)),      # SHY hippocampal fast-weight clearance ratio after sleep
]

V3_GENE_SPEC: list[tuple[str, tuple[int, ...]]] = list(CORTEX_GENE_SPEC) + V3_EXTRA_GENE_SPEC


def _compute_v3_slices() -> tuple[dict[str, tuple[int, int, tuple[int, ...]]], int]:
    offsets: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    cur = 0
    for name, shape in V3_GENE_SPEC:
        size = int(np.prod(shape))
        offsets[name] = (cur, cur + size, shape)
        cur += size
    return offsets, cur


V3_GENE_SLICES, D_V3_GENOME = _compute_v3_slices()


def v3_genome_bytes(theta: np.ndarray) -> int:
    return int(np.asarray(theta, dtype=np.float32).nbytes)


def default_v3_genome(seed_v2_path: str | Path | None = None) -> np.ndarray:
    """Create initial v0.3 genome (optionally warm-started from evolved v0.2 DNA)."""
    base = None
    if seed_v2_path is not None and Path(seed_v2_path).exists():
        cand, _ = load_cortex_genome(seed_v2_path)
        if cand.shape[0] == D_CORTEX_GENOME:
            base = cand.astype(np.float32)
    if base is None:
        base = default_cortex_genome().astype(np.float32)

    theta = np.zeros(D_V3_GENOME, dtype=np.float32)
    theta[:D_CORTEX_GENOME] = base

    def set_g(name: str, val: float) -> None:
        s, e, shape = V3_GENE_SLICES[name]
        theta[s:e] = np.broadcast_to(np.asarray(val, dtype=np.float32), shape).reshape(-1)

    # Keep prefrontal H_mem gate closed by default on arbitrary non-frame ASCII key streams
    # (v0.2's evolved w_wm was calibrated on 'A'..'L' and can spuriously fire on ASCII symbols).
    set_g("w_wm", 0.0)
    set_g("b_wm", -4.0)

    # Biologically grounded Wake-Sleep CLS + decoupled erase/write priors
    set_g("erase_gain_raw", _logit(0.55))
    set_g("write_gain_raw", _logit(0.55))
    set_g("swr_conf_thresh_raw", _logit(0.35))
    set_g("swr_replay_lr_raw", _logit(0.60))
    set_g("stiff_grow_raw", _logit(0.65))
    set_g("stiff_prot_raw", _logit(0.55))
    set_g("stiff_unlock_raw", _logit(0.88))
    set_g("fast_clear_raw", _logit(0.98))
    return theta


def save_v3_genome(path: str | Path, theta: np.ndarray, metadata: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"theta": np.asarray(theta, dtype=np.float32)}
    if metadata:
        for k, v in metadata.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez(p, **payload)


def load_v3_genome(path: str | Path) -> tuple[np.ndarray, dict]:
    data = np.load(Path(path), allow_pickle=False)
    theta = data["theta"].astype(np.float32)
    meta = {k[5:]: data[k].tolist() for k in data.files if k.startswith("meta_")}
    return theta, meta


@dataclass
class DecodedV3DNA:
    """Decoded v0.3 DNA wrapping `DecodedCortexDNA` + 8 Wake-Sleep/Metaplasticity genes."""

    base: DecodedCortexDNA
    pop_size: int
    erase_gain: mx.array       # [P]
    write_gain: mx.array       # [P]
    swr_conf_thresh: mx.array  # [P]
    swr_replay_lr: mx.array    # [P]
    stiff_grow: mx.array       # [P]
    stiff_prot: mx.array       # [P]
    stiff_unlock: mx.array     # [P]
    fast_clear: mx.array       # [P]

    def __getattr__(self, name: str):
        return getattr(self.base, name)


def decode_v3_genomes(
    thetas: np.ndarray,
    embryo_noise_std: float = 0.04,
    embryo_seed: int = 0,
    per_individual_noise: bool = True,
) -> DecodedV3DNA:
    """Decode [P, D_V3_GENOME] (920 B each) into `DecodedV3DNA`."""
    arr = np.asarray(thetas, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    P, D = arr.shape
    assert D == D_V3_GENOME, f"Expected {D_V3_GENOME} genes, got {D}"

    base_dna = decode_cortex_genomes(
        arr[:, :D_CORTEX_GENOME],
        embryo_noise_std=embryo_noise_std,
        embryo_seed=embryo_seed,
        per_individual_noise=per_individual_noise,
    )

    def g1(name: str, lo: float, hi: float) -> mx.array:
        s, e, _ = V3_GENE_SLICES[name]
        raw = arr[:, s:e].squeeze(-1)
        return mx.array((lo + (hi - lo) * _sigmoid_np(raw)).astype(np.float32))

    return DecodedV3DNA(
        base=base_dna,
        pop_size=P,
        erase_gain=g1("erase_gain_raw", 0.30, 1.35),
        write_gain=g1("write_gain_raw", 0.35, 1.60),
        swr_conf_thresh=g1("swr_conf_thresh_raw", 0.25, 0.85),
        swr_replay_lr=g1("swr_replay_lr_raw", 0.40, 1.60),
        stiff_grow=g1("stiff_grow_raw", 0.50, 4.00),
        stiff_prot=g1("stiff_prot_raw", 0.50, 6.00),
        stiff_unlock=g1("stiff_unlock_raw", 0.40, 1.00),
        fast_clear=g1("fast_clear_raw", 0.65, 1.00),
    )
