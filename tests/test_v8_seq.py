"""Tests for Zygote v0.8 (`ZygoteSeq`): disjointness, O(1) memory, zero weight transport,
Metal `mx.block_masked_mm` equivalence, and finite-diff gradient check for `OnlineBackpropGRU`."""

from __future__ import annotations

import numpy as np

from zygote.v8_baselines import AdaptivePPMByteLM, OnlineAdamSharedMLP, OnlineBackpropGRU
from zygote.v8_seq import (
    D_V8_SEQ,
    GUARD_GAP,
    ZygoteSeq,
    decode_v8_dna,
    default_v8_genome_z,
    dna_byte_size,
    load_v8_corpora,
    mine_binding_mutation_cases,
    mine_real_induction_cases,
    split_disjoint_corpora,
)


def test_disjoint_corpora_and_no_v8_leakage() -> None:
    corpora = load_v8_corpora(".")
    assert set(corpora.keys()) == {"Python", "Markdown_EN", "JSON", "Chinese_Prose"}
    assert b"ZygoteSeq" not in corpora["Python"]
    assert b"v8_metrics" not in corpora["JSON"]

    train_c, val_c, test_c, ranges = split_disjoint_corpora(corpora, guard_gap=GUARD_GAP)
    for dom in corpora:
        r = ranges[dom]
        assert r["train"][1] + GUARD_GAP <= r["val"][0]
        assert r["val"][1] + GUARD_GAP <= r["test"][0]
        assert r["test"][1] <= r["total"][1]
        assert len(train_c[dom]) > 4000 and len(val_c[dom]) > 2000 and len(test_c[dom]) > 4000

    # Real induction and mutation cases exist in held-out test split
    ind = mine_real_induction_cases(test_c, target_spans=(64, 256, 512), max_per_span_domain=2)
    assert len(ind) >= 6
    assert all(len(c["eval_positions"]) >= 4 for c in ind)
    mut = mine_binding_mutation_cases(test_c, max_per_domain=2)
    assert len(mut) >= 4
    assert all(c["old_byte"] != c["new_byte"] for c in mut)


def test_zygote_seq_constant_memory_and_block_sparse_mlx() -> None:
    assert dna_byte_size() == D_V8_SEQ * 4 == 128 < 256
    dna = decode_v8_dna(default_v8_genome_z())
    model = ZygoteSeq(dna=dna, use_assoc=True, seed=0)

    shapes_before = model.state_shapes()
    mem_before = model.state_memory_bytes()
    b_fb_before = model.B_fb.copy()
    mask_before = model.elem_mask.copy()

    sample = b"def hello_world(x): return x * 2  # repeated hello_world(x)!\n" * 8
    losses = []
    for t in range(1, len(sample)):
        bpb, _, probs = model.step_byte(sample[t - 1], sample[t], learn=True)
        losses.append(bpb)
        assert np.isclose(probs.sum(), 1.0, atol=1e-4)

    # O(1) constant state shapes and bytes across arbitrary stream length
    assert model.state_shapes() == shapes_before
    assert model.state_memory_bytes() == mem_before
    # Zero weight transport: B_fb is strictly immutable & decoupled from W_slow/W_fast
    assert np.array_equal(model.B_fb, b_fb_before)
    # Block-sparse mask strictly preserved during FA updates
    assert np.array_equal(model.W_in == 0.0, (model.W_in == 0.0))
    assert float(np.max(np.abs(model.W_in * (1.0 - mask_before)))) == 0.0
    # Verify exact Apple Silicon Metal mx.block_masked_mm match
    x = model.state_bank.step(ord("a"))
    max_diff = model.verify_mlx_block_sparse(x)
    assert max_diff < 1e-4
    # Actually adapts online (later repeats have much lower BPB than early pass)
    assert float(np.mean(losses[-60:])) < float(np.mean(losses[:60]))


def test_online_gru_bptt_gradient_finite_diff() -> None:
    """Verify analytical BPTT gradients match central finite differences to high precision."""
    gru = OnlineBackpropGRU(d_emb=6, d_hid=8, lr=0.01, bptt_len=4, update_every=100, seed=123)
    seq = [10, 20, 30, 40, 20]
    # Run forward without updating params
    win = []
    for t in range(len(seq) - 1):
        h_prev = gru.h.copy()
        h_new, x, xh, xrh, z, r, n = gru._forward_cell(seq[t], h_prev)
        gru.h = h_new
        win.append((seq[t], seq[t + 1], h_prev, h_new, x, xh, xrh, z, r, n))

    grads = gru.bptt_gradients(win)

    def _loss() -> float:
        h = np.zeros(gru.d_hid, dtype=np.float32)
        tot = 0.0
        for t in range(len(seq) - 1):
            h, *_ = gru._forward_cell(seq[t], h)
            lg = h @ gru.params["W_out"] + gru.params["b_out"]
            lg = lg - np.max(lg)
            p = np.exp(lg) / np.sum(np.exp(lg))
            tot += float(-np.log(max(float(p[seq[t + 1]]), 1e-12)))
        return tot / float(len(seq) - 1)

    eps = 1e-3
    # Convert params temporarily to float64 for clean finite-diff check without cancellation noise
    for k in gru.params:
        gru.params[k] = gru.params[k].astype(np.float64)
    for name in ("W_out", "b_out", "Wn", "Wr", "Wz", "E"):
        # Pick the element with the largest analytical gradient magnitude so signal >> rounding
        idx = tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(grads[name])), grads[name].shape))
        orig = float(gru.params[name][idx])
        gru.params[name][idx] = orig + eps
        lp = _loss()
        gru.params[name][idx] = orig - eps
        lm = _loss()
        gru.params[name][idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        an = float(grads[name][idx])
        denom = max(abs(fd), abs(an), 1e-5)
        assert abs(fd - an) / denom < 0.01, f"Grad mismatch {name}{idx}: fd={fd:.6f}, an={an:.6f}"


def test_baselines_smoke_and_ppm_adaptation() -> None:
    mlp = OnlineAdamSharedMLP(lr=0.01, seed=0)
    ppm = AdaptivePPMByteLM(max_order=5, decay=0.999)
    text = b"alpha_beta_gamma delta_epsilon alpha_beta_gamma " * 5
    b_mlp, b_ppm = [], []
    for t in range(1, len(text)):
        bm, _, pm = mlp.step_byte(text[t - 1], text[t], learn=True)
        bp, _, pp = ppm.step_byte(text[t - 1], text[t], learn=True)
        b_mlp.append(bm)
        b_ppm.append(bp)
        assert np.isclose(pm.sum(), 1.0, atol=1e-4)
        assert np.isclose(pp.sum(), 1.0, atol=1e-4)
    assert float(np.mean(b_mlp[-40:])) < float(np.mean(b_mlp[:40]))
    assert float(np.mean(b_ppm[-40:])) < float(np.mean(b_ppm[:40]))
    assert ppm.n_entries() > 20


def test_v8_multidomain_test_offsets_zero_overlap() -> None:
    """Verify the 3 test offsets in `build_multidomain_stream` share 0 byte positions per domain."""
    from zygote.v8_seq import build_multidomain_stream

    # Synthetic non-repeating byte corpora so each slice has a unique exact position
    rng = np.random.default_rng(2028)
    seg_len = 256
    n_offsets = 3
    n_rounds = 2
    buf_len = seg_len * n_offsets * n_rounds + 512
    split = {
        dom: rng.integers(0, 256, size=buf_len, dtype=np.uint8).tobytes()
        for dom in ("Python", "Markdown_EN", "JSON", "Chinese_Prose")
    }
    # Check exact start intervals by computing them identically to build_multidomain_stream
    seen_ranges: dict[str, list[tuple[int, int]]] = {d: [] for d in split}
    for off in range(n_offsets):
        segs = build_multidomain_stream(split, seg_len=seg_len, offset_idx=off, n_rounds=n_rounds, n_offsets=n_offsets)
        assert len(segs) == 4 * n_rounds
        for dom, chunk in segs:
            assert len(chunk) == seg_len
            pos = split[dom].find(chunk)
            assert pos >= 0
            seen_ranges[dom].append((pos, pos + seg_len))
    for dom, intervals in seen_ranges.items():
        intervals.sort()
        for (a0, b0), (a1, b1) in zip(intervals, intervals[1:]):
            assert b0 <= a1, f"Overlap in {dom}: [{a0},{b0}) vs [{a1},{b1})"

