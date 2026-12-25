"""Unit tests for Zygote v0.4 `COL_DIM=32` block-sparse kernel and `SemanticBlockSparseSidecar`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from zygote.v4_semantic_sidecar import SemanticBlockSparseSidecar
from zygote.v4_sparse_kernel import BLOCK_SIZE, BlockSparseCorticalLayer


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def test_block_sparse_layer_matches_masked_dense() -> None:
    rng = np.random.default_rng(7)
    layer = BlockSparseCorticalLayer(256, 256, active_frac=0.25, block_size=BLOCK_SIZE, seed=7)
    x = mx.array(rng.normal(0.0, 1.0, size=(16, 256)).astype(np.float32))
    y_sp = layer.forward_sparse(x)
    y_md = layer.forward_masked_dense(x)
    mx.eval(y_sp, y_md)
    max_diff = float(mx.max(mx.abs(y_sp - y_md)).item())
    assert max_diff < 1e-2
    assert 0.70 <= layer.sparsity <= 0.80


def test_semantic_sidecar_capacity_and_updates_at_300() -> None:
    rng = np.random.default_rng(42)
    dim = 128
    M = 300
    sc = SemanticBlockSparseSidecar(emb_dim=dim, d_cortex=1024, max_slots=384, k_active=64, seed=42)
    embs = np.stack([_unit_vec(rng, dim) for _ in range(M)])
    for i in range(M):
        sc.teach(f"fact_{i}", embs[i], value=f"val1_{i}", entity=f"ent_{i}", step=i)
    upd = rng.choice(M, size=100, replace=False)
    for i in upd:
        sc.teach(f"fact_{i}_upd", embs[i], value=f"val2_{i}", entity=f"ent_{i}", step=M + int(i), is_update=True)

    exp = {i: f"val1_{i}" for i in range(M)}
    for i in upd:
        exp[int(i)] = f"val2_{int(i)}"

    hits = sum(sc.retrieve(embs[i], top_k=1)[0]["value"] == exp[i] for i in range(M))
    upd_hits = sum(sc.retrieve(embs[int(i)], top_k=1)[0]["value"] == f"val2_{int(i)}" for i in upd)
    assert hits / M >= 0.96
    assert upd_hits / len(upd) >= 0.98


def test_semantic_sidecar_paraphrase_and_sleep_retention() -> None:
    rng = np.random.default_rng(99)
    dim = 128
    sc = SemanticBlockSparseSidecar(emb_dim=dim, d_cortex=1024, max_slots=128, k_active=64, seed=99)
    base = _unit_vec(rng, dim)
    other = _unit_vec(rng, dim)
    # Simulated paraphrase: high cosine (~0.85) with original fact embedding
    para = base + 0.35 * _unit_vec(rng, dim)
    para /= np.linalg.norm(para)

    sc.teach("I moved to Zurich", base, value="Zurich", entity="city", step=1)
    sc.teach("My dog is named Miso", other, value="Miso", entity="dog", step=2)

    pre = sc.retrieve(para, top_k=1)[0]["value"]
    assert pre == "Zurich"

    sl = sc.sleep_consolidate(fast_clear=0.90)
    assert sl["fast_norm_after"] < 0.2 * sl["fast_norm_before"]
    assert sl["slow_norm_after"] > 0.0
    post = sc.retrieve(para, top_k=1)[0]["value"]
    assert post == "Zurich"

    # Latent prefix tensor shape check
    pref = sc.build_latent_prefix(para, hidden_dim=64, n_prefix=4)
    assert pref.shape == (1, 4, 64)


def test_semantic_sidecar_query_is_immutable() -> None:
    rng = np.random.default_rng(123)
    dim = 64
    sc = SemanticBlockSparseSidecar(emb_dim=dim, d_cortex=256, max_slots=64, k_active=24, seed=123)
    e = _unit_vec(rng, dim)
    sc.teach("port is 8080", e, value="8080", entity="port", step=1)
    wf0 = sc.w_fast.copy()
    ws0 = sc.w_slow.copy()
    st0 = sc.stiffness.copy()
    for _ in range(50):
        sc.retrieve(_unit_vec(rng, dim), top_k=2)
    assert np.array_equal(wf0, sc.w_fast)
    assert np.array_equal(ws0, sc.w_slow)
    assert np.array_equal(st0, sc.stiffness)
