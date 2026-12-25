"""Real public external benchmarks for Zygote v0.9 (`Zygote-Evolve`).

Strictly real, non-synthetic public datasets cached under `data/v9_cache/` (git-ignored):
  1. `Fashion-MNIST` (`zalandoresearch/fashion-mnist`, 60k train + 10k held-out test):
     Continual non-stationary streaming classification with unannounced label-shift &
     patch-permutation tasks (Dohare & Sutton, Nature 2024 style).
  2. `ETTh1` (`zhouhaoyi/ETDataset`, 17,420 hourly transformer sensor rows):
     Strict chronological split (`train` early months -> `val` mid months -> `test` future months)
     standardized strictly with `train`-split mean/std only (zero future leakage).
  3. Zero-shot OOD transfer: reuses `v0.7` exact Lagrangian 2-link manipulator physics.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
import struct
from typing import Any
import urllib.request

import numpy as np

CACHE_DIR = Path("data/v9_cache")

URLS = {
    "ETTh1.csv": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "fmnist_train_images.gz": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
    "fmnist_train_labels.gz": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz",
    "fmnist_test_images.gz": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
    "fmnist_test_labels.gz": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz",
}


def ensure_v9_datasets(cache_dir: str | Path = CACHE_DIR) -> Path:
    """Download public Fashion-MNIST & ETTh1 into `cache_dir` if not already cached."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        p = cdir / fname
        if p.exists() and p.stat().st_size > 1000:
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "zygote-v9/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            p.write_bytes(resp.read())
    return cdir


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad IDX image magic {magic} in {gz_path}")
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    imgs = raw.reshape(n, rows, cols).astype(np.float32) / 255.0
    # 2x2 average pooling: 28x28 -> 14x14 = 196 real visual features (fast streaming CPU/GPU)
    pooled = imgs.reshape(n, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(n, 196)
    return pooled


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad IDX label magic {magic} in {gz_path}")
        return np.frombuffer(f.read(), dtype=np.uint8).copy()


def load_fashion_mnist_splits(cache_dir: str | Path = CACHE_DIR) -> dict[str, Any]:
    """Load real Fashion-MNIST with strictly disjoint `train (0..44999) / val (45000..59999) / test (t10k)`."""
    cdir = ensure_v9_datasets(cache_dir)
    x_tr_full = _read_idx_images(cdir / "fmnist_train_images.gz")
    y_tr_full = _read_idx_labels(cdir / "fmnist_train_labels.gz")
    x_test = _read_idx_images(cdir / "fmnist_test_images.gz")
    y_test = _read_idx_labels(cdir / "fmnist_test_labels.gz")

    x_train, y_train = x_tr_full[:45000], y_tr_full[:45000]
    x_val, y_val = x_tr_full[45000:], y_tr_full[45000:]

    # Standardize strictly using train split mean/std only
    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True) + 1e-5
    x_train = ((x_train - mu) / sd).astype(np.float32)
    x_val = ((x_val - mu) / sd).astype(np.float32)
    x_test = ((x_test - mu) / sd).astype(np.float32)

    return {
        "name": "Fashion-MNIST",
        "d_in": 196,
        "d_out": 10,
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
        "meta": {"train_n": int(len(x_train)), "val_n": int(len(x_val)), "test_n": int(len(x_test))},
    }


def make_fmnist_continual_tasks(
    x: np.ndarray,
    y: np.ndarray,
    n_tasks: int = 20,
    steps_per_task: int = 200,
    seed: int = 0,
    subset_classes: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build unannounced non-stationary continual Fashion-MNIST tasks (patch-perm + label-shift).

    Every task applies a fresh permutation of the 49 `2x2` spatial patches AND a fresh class
    label remapping (classic continual loss-of-plasticity stress test on real images).
    """
    rng = np.random.default_rng(seed)
    n_avail = len(x)
    tasks: list[tuple[np.ndarray, np.ndarray]] = []
    # Permute 49 blocks of 4 elements (14x14 grouped into 7x7 spatial tiles of 2x2)
    block_order = np.arange(49)
    for _ in range(n_tasks):
        perm_blocks = rng.permutation(block_order)
        feat_perm = np.concatenate([np.arange(b * 4, b * 4 + 4) for b in perm_blocks])
        lbl_perm = rng.permutation(subset_classes)
        idxs = rng.choice(n_avail, size=steps_per_task, replace=(steps_per_task > n_avail))
        xt = x[idxs][:, feat_perm].astype(np.float32)
        yt = lbl_perm[y[idxs] % subset_classes].astype(np.int64)
        tasks.append((xt, yt))
    return tasks


def load_etth1_splits(
    cache_dir: str | Path = CACHE_DIR,
    horizon: int = 6,
    guard_gap: int = 48,
) -> dict[str, Any]:
    """Load real public `ETTh1.csv` with strict chronological `train / val / test` splits.

    Inputs at hour `t` (`d_in = 14`): `[z_t (7 sensors), z_t - z_{t-1} (7 deltas)]`.
    Targets (`d_out = 3`): `horizon`-hour ahead `[HUFL, MUFL, OT]` standardized with `train` stats only.
    """
    cdir = ensure_v9_datasets(cache_dir)
    csv_path = cdir / "ETTh1.csv"
    cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append([float(r[c]) for c in cols])
    raw = np.asarray(rows, dtype=np.float32)  # [17420, 7]
    n_rows = len(raw)

    t_end = 8640  # Year 1 (12 months)
    v_start = t_end + guard_gap
    v_end = 12960  # Months 13..18
    te_start = v_end + guard_gap  # Future ~6 months (unseen!)

    mu = raw[:t_end].mean(axis=0, keepdims=True)
    sd = raw[:t_end].std(axis=0, keepdims=True) + 1e-5
    z = ((raw - mu) / sd).astype(np.float32)

    def _slice_xy(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for t in range(a + 1, b - horizon):
            feat = np.concatenate([z[t], z[t] - z[t - 1]], axis=0)
            # Predict HUFL(0), MUFL(2), OT(6) `horizon` hours ahead
            tgt = np.array([z[t + horizon, 0], z[t + horizon, 2], z[t + horizon, 6]], dtype=np.float32)
            xs.append(feat)
            ys.append(tgt)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

    x_tr, y_tr = _slice_xy(0, t_end)
    x_va, y_va = _slice_xy(v_start, v_end)
    x_te, y_te = _slice_xy(te_start, n_rows)

    return {
        "name": "ETTh1",
        "d_in": 14,
        "d_out": 3,
        "horizon_h": horizon,
        "guard_gap_h": guard_gap,
        "train": (x_tr, y_tr),
        "val": (x_va, y_va),
        "test": (x_te, y_te),
        "meta": {
            "total_rows": int(n_rows),
            "train_range": [0, t_end],
            "val_range": [v_start, v_end],
            "test_range": [te_start, n_rows],
            "train_n": int(len(x_tr)),
            "val_n": int(len(x_va)),
            "test_n": int(len(x_te)),
        },
    }
