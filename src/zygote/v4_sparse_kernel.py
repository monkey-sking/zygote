"""Zygote v0.4 hardware block-sparse cortical kernel (`COL_DIM = 32`, `mx.block_masked_mm`).

Upgrades microcolumn width from `COL_DIM = 16` (`v0.2`/`v0.3`) to `COL_DIM = 32` so
microcolumn-bundle pruning translates directly into real Apple Silicon Metal GPU speedups
via native `mlx 0.33.0` `mx.block_masked_mm(..., block_size=32, mask_rhs=...)` — zero custom
C++/Metal shaders required.

CLI usage:
    python -m zygote.v4_sparse_kernel --out results/v4_sparse_bench.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

BLOCK_SIZE = 32


class BlockSparseCorticalLayer:
    """Block-aligned (`COL_DIM=32`) cortical projection backed by `mx.block_masked_mm`.

    Weights have shape `[in_dim, out_dim]` where both dimensions are multiples of
    `block_size=32`. `block_mask` has shape `[in_dim // 32, out_dim // 32]` (`bool`),
    enabling genuine tile-skipping execution on Apple Silicon Metal GPU.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        active_frac: float = 0.25,
        block_size: int = BLOCK_SIZE,
        seed: int = 42,
    ) -> None:
        if in_dim % block_size != 0 or out_dim % block_size != 0:
            raise ValueError(
                f"in_dim ({in_dim}) and out_dim ({out_dim}) must be multiples of block_size ({block_size})"
            )
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.block_size = int(block_size)
        self.active_frac = float(active_frac)

        n_rb = in_dim // block_size
        n_cb = out_dim // block_size
        rng = np.random.default_rng(seed)

        # Initialize deterministic block-sparse connectivity mask [n_rb, n_cb]
        total_blocks = n_rb * n_cb
        n_keep = max(1, int(round(total_blocks * active_frac)))
        flat_mask = np.zeros(total_blocks, dtype=bool)
        keep_idx = rng.choice(total_blocks, size=n_keep, replace=False)
        flat_mask[keep_idx] = True
        self.block_mask_np = flat_mask.reshape(n_rb, n_cb)
        self.block_mask = mx.array(self.block_mask_np)

        # Dense expanded element mask (only for correctness checks & elementwise baseline comparison)
        self.elem_mask_np = np.repeat(np.repeat(self.block_mask_np, block_size, axis=0), block_size, axis=1)
        scale = 1.0 / np.sqrt(float(in_dim) * max(active_frac, 0.05))
        w_np = rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32) * self.elem_mask_np
        self.weight = mx.array(w_np)
        self.elem_mask = mx.array(self.elem_mask_np.astype(np.float32))
        mx.eval(self.weight, self.block_mask, self.elem_mask)

    @property
    def sparsity(self) -> float:
        return float(1.0 - self.block_mask_np.mean())

    @property
    def active_synapses(self) -> int:
        return int(self.block_mask_np.sum()) * self.block_size * self.block_size

    @property
    def total_synapses(self) -> int:
        return self.in_dim * self.out_dim

    def forward_sparse(self, x: mx.array) -> mx.array:
        """True hardware block-sparse matmul skipping pruned `32x32` microcolumn tiles."""
        return mx.block_masked_mm(x, self.weight, block_size=self.block_size, mask_rhs=self.block_mask)

    def forward_masked_dense(self, x: mx.array) -> mx.array:
        """Legacy 'fake sparse' `x @ (w * elem_mask)` baseline."""
        return mx.matmul(x, self.weight * self.elem_mask)

    def forward_dense(self, x: mx.array) -> mx.array:
        """Unmasked dense `x @ w` baseline."""
        return mx.matmul(x, self.weight)

    def update_block_mask(self, new_block_mask: np.ndarray) -> None:
        """Prune/sprout entire `32x32` microcolumn tiles while zeroing pruned weights."""
        bm = np.asarray(new_block_mask, dtype=bool)
        if bm.shape != self.block_mask_np.shape:
            raise ValueError(f"Expected mask shape {self.block_mask_np.shape}, got {bm.shape}")
        self.block_mask_np = bm
        self.block_mask = mx.array(bm)
        self.elem_mask_np = np.repeat(np.repeat(bm, self.block_size, axis=0), self.block_size, axis=1)
        self.elem_mask = mx.array(self.elem_mask_np.astype(np.float32))
        self.weight = self.weight * self.elem_mask
        mx.eval(self.weight, self.block_mask, self.elem_mask)


def _time_fn(fn, warmup: int = 12, iters: int = 50) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(y)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn()
        mx.eval(y)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def run_sparse_kernel_benchmark(
    sizes: tuple[int, ...] = (512, 1024, 2048, 4096),
    sparsities: tuple[float, ...] = (0.50, 0.75, 0.875),
    batch_size: int = 64,
    warmup: int = 12,
    iters: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure real M5 Pro Metal GPU latency & memory for `block_masked_mm` vs dense & `w*mask`."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for n in sizes:
        x = mx.array(rng.normal(0.0, 1.0, size=(batch_size, n)).astype(np.float32))
        mx.eval(x)
        for sp in sparsities:
            active_frac = 1.0 - sp
            layer = BlockSparseCorticalLayer(n, n, active_frac=active_frac, block_size=BLOCK_SIZE, seed=seed + n)

            # Numerical parity check against exact dense masked reference
            y_sp = layer.forward_sparse(x)
            y_md = layer.forward_masked_dense(x)
            mx.eval(y_sp, y_md)
            max_abs_diff = float(mx.max(mx.abs(y_sp - y_md)).item())

            t_sp = _time_fn(lambda: layer.forward_sparse(x), warmup=warmup, iters=iters)
            t_md = _time_fn(lambda: layer.forward_masked_dense(x), warmup=warmup, iters=iters)
            t_dn = _time_fn(lambda: layer.forward_dense(x), warmup=warmup, iters=iters)

            # Logical weight + mask bytes (active sparse storage vs dense float32)
            dense_bytes = n * n * 4
            sparse_active_bytes = layer.active_synapses * 4 + layer.block_mask_np.nbytes

            rows.append(
                {
                    "n": int(n),
                    "batch_size": int(batch_size),
                    "block_size": BLOCK_SIZE,
                    "sparsity": round(float(sp), 4),
                    "active_frac": round(float(active_frac), 4),
                    "total_synapses": int(layer.total_synapses),
                    "active_synapses": int(layer.active_synapses),
                    "sparse_ms": round(t_sp, 4),
                    "masked_dense_ms": round(t_md, 4),
                    "dense_ms": round(t_dn, 4),
                    "speedup_vs_masked": round(t_md / max(t_sp, 1e-6), 3),
                    "speedup_vs_dense": round(t_dn / max(t_sp, 1e-6), 3),
                    "max_abs_diff": round(max_abs_diff, 6),
                    "dense_mb": round(dense_bytes / (1024 * 1024), 2),
                    "active_sparse_mb": round(sparse_active_bytes / (1024 * 1024), 2),
                }
            )

    return {
        "schema_version": "v4_sparse_bench",
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "block_size": BLOCK_SIZE,
        "batch_size": int(batch_size),
        "iters": int(iters),
        "results": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark COL_DIM=32 block_masked_mm on Apple Silicon MLX.")
    parser.add_argument("--out", type=Path, default=Path("results/v4_sparse_bench.json"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args(argv)

    data = run_sparse_kernel_benchmark(batch_size=args.batch_size, iters=args.iters)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"MLX {data['mlx_version']} | {data['device']} | block_size={BLOCK_SIZE} | B={data['batch_size']}")
    print("-" * 102)
    print(f"{'N':>5s} {'Sparsity':>9s} {'ActiveSyn':>11s} {'Sparse(ms)':>11s} {'w*mask(ms)':>11s} {'Dense(ms)':>10s} {'vs w*mask':>10s} {'vs Dense':>9s} {'MaxDiff':>9s}")
    print("-" * 102)
    for r in data["results"]:
        print(
            f"{r['n']:5d} {r['sparsity']*100:8.1f}% {r['active_synapses']:11,d} "
            f"{r['sparse_ms']:11.4f} {r['masked_dense_ms']:11.4f} {r['dense_ms']:10.4f} "
            f"{r['speedup_vs_masked']:9.2f}x {r['speedup_vs_dense']:8.2f}x {r['max_abs_diff']:9.5f}"
        )
    print("-" * 102)
    print(f"[v4_sparse_kernel] Saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
