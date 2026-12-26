"""Zygote v0.8 (`ZygoteSeq`) — Zero-Backprop Multi-Timescale Block-Sparse Sequence Model.

Unifies the core Zygote building blocks into a native byte-level sequence model (`O(1)` fixed
memory, zero backprop, zero `W_out^T` weight transport, `128 B` evolvable DNA):
  1. `MultiTimescaleStateBank`: 4 evolvable leaky integrators (`tau_0..tau_3` in `[1.5, 256]`)
     + local byte/bigram/trigram projections -> shared `256 D` (`8 x 32`) feature vector `x_t`
     (passed identically to `OnlineAdamByteMLP` for strict apples-to-apples fairness).
  2. Hardware `COL_DIM=32` block-sparse cortical expansion (`256 -> 512`, 75% block-sparse)
     with dual-timescale readout (`W_slow + W_fast`) and Direct Feedback Alignment (FA)
     on `W_in` (completely independent fixed `B_fb`).
  3. Online Associative Fast-Weight Induction Head (`W_assoc`): fixed-size multi-scale
     (`order = 2, 4, 6`) continuous random-projection winner-take-all associative memory
     updated purely by the `v0.7` bounded contradiction-boosted DeltaNet-2 local law.
     No Python `dict`, no dynamic table allocation, no string hashing — strictly `O(1)` tensor RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .v4_sparse_kernel import BLOCK_SIZE

VOCAB = 256
D_EMB = 32
D_CTX = 256  # 8 x 32 (aligned to COL_DIM=32)
N_CORTEX = 512  # 16 x 32
D_V8_SEQ = 32  # 128 bytes < 256 bytes DNA budget
GUARD_GAP = 256  # strict byte gap between train / val / test splits

# Fixed continuous associative bank geometry (strictly O(1) float32 tensors)
ASSOC_N_HEADS = 2
ASSOC_SLOTS = 512  # multiple of COL_DIM=32; 3 scales x 2 heads x 512 = 3072 rows (~3.0 MB)
ASSOC_ORDERS = (2, 4, 6)  # short bigram / medium 4-gram / long 6-gram continuous context windows


def load_v8_corpora(repo_root: str | Path = ".") -> dict[str, bytes]:
    """Load 4 real repository domains excluding all `v8*` and `studio_data.json` files."""
    root = Path(repo_root)
    py_files = [
        p
        for p in sorted((root / "src" / "zygote").glob("*.py"))
        if not p.name.startswith("v8") and p.name not in ("cli.py", "studio_export.py")
    ]
    py_buf = b"".join(p.read_bytes() for p in py_files)
    en_md = (root / "README.md").read_bytes()
    json_files = [
        p
        for p in sorted((root / "results").glob("*.json"))
        if p.name != "studio_data.json" and not p.name.startswith("v8")
    ]
    json_buf = b"".join(p.read_bytes() for p in json_files)
    zh_files = sorted((root / "Docs").glob("*.md"))
    zh_buf = b"".join(p.read_bytes() for p in zh_files)
    return {
        "Python": py_buf,
        "Markdown_EN": en_md,
        "JSON": json_buf,
        "Chinese_Prose": zh_buf,
    }


def split_disjoint_corpora(
    corpora: dict[str, bytes], guard_gap: int = GUARD_GAP
) -> tuple[dict[str, bytes], dict[str, bytes], dict[str, bytes], dict[str, dict[str, list[int]]]]:
    """Split each domain into strictly disjoint contiguous `[train, val, test]` byte slices.

    Returns `(train_dict, val_dict, test_dict, ranges_meta)` where every pair of splits
    is separated by at least `guard_gap` bytes so no context window can straddle splits.
    """
    train_d: dict[str, bytes] = {}
    val_d: dict[str, bytes] = {}
    test_d: dict[str, bytes] = {}
    ranges: dict[str, dict[str, list[int]]] = {}
    for name, buf in corpora.items():
        n = len(buf)
        t_end = int(0.42 * n)
        v_start = t_end + guard_gap
        v_end = int(0.60 * n)
        te_start = v_end + guard_gap
        if not (0 < t_end < v_start < v_end < te_start < n):
            raise ValueError(f"Corpus '{name}' too small ({n} B) for disjoint split with guard={guard_gap}")
        train_d[name] = buf[:t_end]
        val_d[name] = buf[v_start:v_end]
        test_d[name] = buf[te_start:]
        ranges[name] = {
            "total": [0, n],
            "train": [0, t_end],
            "val": [v_start, v_end],
            "test": [te_start, n],
        }
    return train_d, val_d, test_d, ranges


def build_multidomain_stream(
    split_corpora: dict[str, bytes],
    seg_len: int,
    offset_idx: int = 0,
    n_rounds: int = 2,
    n_offsets: int = 3,
) -> list[tuple[str, bytes]]:
    """Build deterministic multi-round domain-switching stream strictly inside one split.

    Partitions each domain buffer into `n_offsets * n_rounds` strictly non-overlapping windows
    (zero shared byte positions across `offset_idx in 0..n_offsets-1` and rounds `0..n_rounds-1`).
    """
    if n_rounds == 1:
        order = ["Python", "Markdown_EN", "JSON", "Chinese_Prose"]
    else:
        base_orders = [
            ["Python", "Markdown_EN", "JSON", "Chinese_Prose"],
            ["Python", "JSON", "Markdown_EN", "Chinese_Prose"],
            ["Chinese_Prose", "Python", "Markdown_EN", "JSON"],
        ]
        order = []
        for r in range(n_rounds):
            order.extend(base_orders[(r + offset_idx) % len(base_orders)])
    segs: list[tuple[str, bytes]] = []
    seen_round: dict[str, int] = {}
    slots_per_dom = max(1, n_offsets * n_rounds)
    for dom in order:
        buf = split_corpora[dom]
        r_idx = seen_round.get(dom, 0)
        seen_round[dom] = r_idx + 1
        slot_idx = (offset_idx % n_offsets) * n_rounds + r_idx
        if len(buf) >= slots_per_dom * seg_len:
            slot_span = len(buf) // slots_per_dom
            start = slot_idx * slot_span
        else:
            # Fallback for tiny synthetic unit-test buffers where total length < slots * seg_len
            max_start = len(buf) - seg_len
            if max_start <= 0:
                raise ValueError(f"Split '{dom}' ({len(buf)} B) shorter than seg_len={seg_len}")
            start = int((slot_idx * max_start) // max(1, slots_per_dom - 1))
        segs.append((dom, buf[start : start + seg_len]))
    return segs


def mine_real_induction_cases(
    test_corpora: dict[str, bytes],
    target_spans: tuple[int, ...] = (64, 256, 512),
    max_per_span_domain: int = 4,
    min_match_len: int = 6,
) -> list[dict[str, Any]]:
    """Mine real repeated byte substrings (`len >= min_match_len`) inside held-out `test` split.

    Zero synthetic strings: extracts genuine repeating identifiers, JSON keys, Markdown tokens,
    and Chinese UTF-8 phrases separated by approximate lag `L in {64, 256, 512}` bytes.
    """
    cases: list[dict[str, Any]] = []
    for span in target_spans:
        lo = int(span * 0.65)
        hi = int(span * 1.45)
        for dom, buf in test_corpora.items():
            found = 0
            # Scan across disjoint anchors in the test buffer
            seen_pos: set[int] = set()
            scan_end = min(len(buf) - min_match_len - 16, 14000)
            step = max(3, scan_end // 1800)
            for p1 in range(48, scan_end, step):
                if found >= max_per_span_domain:
                    break
                if any(abs(p1 - sp) < 120 for sp in seen_pos):
                    continue
                needle = buf[p1 : p1 + min_match_len]
                # Require non-trivial substring (not repeated spaces/dashes/zeros)
                if len(set(needle)) < 4:
                    continue
                # For Python/JSON/Markdown prefer identifier/key-like non-whitespace starts
                if dom != "Chinese_Prose" and needle[0] in (32, 10, 9, 13):
                    continue
                p2 = buf.find(needle, p1 + lo, min(len(buf), p1 + hi + min_match_len))
                if p2 == -1:
                    continue
                # Extend exact match length up to 16 bytes
                m_len = min_match_len
                while (
                    m_len < 16
                    and p2 + m_len < len(buf)
                    and p1 + m_len < p2
                    and buf[p1 + m_len] == buf[p2 + m_len]
                ):
                    m_len += 1
                # Include warm-up prefix before p1 and context between p1 and p2
                ctx_start = max(0, p1 - 96)
                seq_end = min(len(buf), p2 + m_len + 4)
                # Positions of suffix bytes (after 2-byte cue) relative to ctx_start
                cue_len = 2
                eval_positions = list(range(p2 - ctx_start + cue_len, p2 - ctx_start + m_len))
                cases.append(
                    {
                        "domain": dom,
                        "target_span": span,
                        "actual_lag": int(p2 - p1),
                        "match_len": int(m_len),
                        "prefix_cue": buf[p1 : p1 + cue_len].decode("utf-8", errors="replace"),
                        "pattern_preview": buf[p1 : p1 + m_len].decode("utf-8", errors="replace"),
                        "stream": buf[ctx_start:seq_end],
                        "eval_positions": eval_positions,
                    }
                )
                seen_pos.add(p1)
                found += 1
    return cases


def mine_binding_mutation_cases(
    test_corpora: dict[str, bytes],
    max_per_domain: int = 4,
    cue_len: int = 4,
) -> list[dict[str, Any]]:
    """Mine real context-mutation events in `test`: same `cue_len`-byte prefix followed by two
    DIFFERENT real continuations (`buf[p1+cue_len] != buf[p2+cue_len]`) 40..360 B apart.
    """
    cases: list[dict[str, Any]] = []
    for dom, buf in test_corpora.items():
        found = 0
        seen: set[int] = set()
        scan_end = min(len(buf) - 420, 12000)
        for p1 in range(64, scan_end, 11):
            if found >= max_per_domain:
                break
            if any(abs(p1 - sp) < 160 for sp in seen):
                continue
            cue = buf[p1 : p1 + cue_len]
            if len(set(cue)) < 3:
                continue
            if dom != "Chinese_Prose" and cue[0] in (32, 10, 9, 13):
                continue
            b_old = buf[p1 + cue_len]
            p2 = buf.find(cue, p1 + 40, p1 + 360)
            if p2 == -1 or p2 + cue_len + 2 >= len(buf):
                continue
            b_new = buf[p2 + cue_len]
            if b_new == b_old:
                continue
            ctx_start = max(0, p1 - 64)
            cases.append(
                {
                    "domain": dom,
                    "lag": int(p2 - p1),
                    "cue_preview": cue.decode("utf-8", errors="replace"),
                    "old_byte": int(b_old),
                    "new_byte": int(b_new),
                    "stream": buf[ctx_start : p2 + cue_len + 2],
                    "mut_pos": int(p2 - ctx_start + cue_len),
                }
            )
            seen.add(p1)
            found += 1
    return cases


def softmax_bpb(logits: np.ndarray, target_b: int) -> tuple[float, np.ndarray]:
    """Numerically stable softmax returning `(bpb, probs)`."""
    lg = logits - float(np.max(logits))
    ex = np.exp(lg)
    p = ex / (float(np.sum(ex)) + 1e-12)
    return float(-np.log2(max(float(p[target_b]), 1e-7))), p


# ---------------------------------------------------------------------------
# Evolvable 128-Byte DNA (`D_V8_SEQ = 32` float32)
# ---------------------------------------------------------------------------

GENE_SPECS: list[tuple[str, float, float, float]] = [
    # (name, default, low, high)
    # 4 multi-timescale leaky constants (bytes)
    ("tau_0", 2.2, 1.2, 6.0),
    ("tau_1", 8.5, 4.0, 20.0),
    ("tau_2", 30.0, 12.0, 64.0),
    ("tau_3", 110.0, 40.0, 256.0),
    # 7 cortical dual-timescale & FA genes
    ("lr_slow", 1.15, 0.1, 3.0),
    ("lr_fast", 1.25, 0.1, 3.5),
    ("fast_decay", 0.035, 0.002, 0.25),
    ("lr_fa", 0.08, 0.0, 0.35),
    ("w_in_cap", 2.4, 0.8, 5.0),
    ("w_out_cap", 4.5, 1.0, 10.0),
    ("cort_gain", 1.0, 0.2, 2.5),
    # 13 associative DeltaNet-2 fast-weight genes (v0.7 bounded contradiction erase)
    ("assoc_lr_pos_s", 1.55, 0.1, 4.0),
    ("assoc_lr_pos_m", 1.85, 0.1, 4.5),
    ("assoc_lr_pos_l", 2.15, 0.1, 5.0),
    ("assoc_lr_neg", 1.15, 0.1, 4.0),
    ("k_contra", 1.8, 0.0, 5.0),
    ("r_contra", 1.2, 0.2, 3.5),
    ("assoc_decay_m", 0.0008, 0.0, 0.015),
    ("assoc_decay_l", 0.0004, 0.0, 0.01),
    ("assoc_w_cap", 3.2, 0.8, 7.0),
    ("assoc_trim", 0.04, 0.0, 0.4),
    ("gain_assoc_s", 0.95, 0.0, 2.5),
    ("gain_assoc_m", 1.15, 0.0, 2.8),
    ("gain_assoc_l", 1.10, 0.0, 2.8),
    # 3 adaptive unigram/domain homeostatic bias genes
    ("bias_lr_slow", 0.08, 0.0, 0.4),
    ("bias_lr_fast", 0.35, 0.0, 1.2),
    ("bias_decay", 0.025, 0.001, 0.15),
    # 5 modulation / consolidation / surprise-gating genes
    ("assoc_dom_mix", 0.15, 0.0, 0.8),
    ("rec_leak", 0.0, 0.0, 0.35),
    ("cort_decay", 0.001, 0.0, 0.02),
    ("temp_scale", 1.0, 0.5, 1.8),
    ("lr_surprise_boost", 0.25, 0.0, 1.5),
]
assert len(GENE_SPECS) == D_V8_SEQ


def default_v8_genome_z() -> np.ndarray:
    """Zero-centered unconstrained vector mapping smoothly into `GENE_SPECS` defaults."""
    z = np.zeros(D_V8_SEQ, dtype=np.float32)
    for i, (_, dft, lo, hi) in enumerate(GENE_SPECS):
        p = np.clip((dft - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
        z[i] = float(np.log(p / (1.0 - p)))
    return z


def decode_v8_dna(z: np.ndarray) -> dict[str, float]:
    """Decode unconstrained real vector `z` (`D_V8_SEQ=32`) into bounded plasticity dict."""
    arr = np.asarray(z, dtype=np.float32)
    out: dict[str, float] = {}
    for i, (name, _, lo, hi) in enumerate(GENE_SPECS):
        s = 1.0 / (1.0 + float(np.exp(-np.clip(arr[i], -12.0, 12.0))))
        out[name] = round(float(lo + (hi - lo) * s), 6)
    return out


def dna_byte_size(z: np.ndarray | None = None) -> int:
    return D_V8_SEQ * 4 if z is None else int(np.asarray(z, dtype=np.float32).nbytes)


def format_v8_dna_equation(dna: dict[str, float]) -> str:
    return (
        f"tau=({dna['tau_0']:.1f}, {dna['tau_1']:.1f}, {dna['tau_2']:.1f}, {dna['tau_3']:.1f}) B\n"
        f"cortex: lr_s={dna['lr_slow']:.2f}, lr_f={dna['lr_fast']:.2f}(λ={dna['fast_decay']:.3f}), "
        f"lr_FA={dna['lr_fa']:.3f}, gain={dna['cort_gain']:.2f}\n"
        f"W_assoc: c_neg=1+{dna['k_contra']:.2f}·tanh({dna['r_contra']:.2f}·||e⁻||), "
        f"lr+=({dna['assoc_lr_pos_s']:.2f},{dna['assoc_lr_pos_m']:.2f},{dna['assoc_lr_pos_l']:.2f}), "
        f"lr-={dna['assoc_lr_neg']:.2f}, cap={dna['assoc_w_cap']:.2f}\n"
        f"gates: assoc=({dna['gain_assoc_s']:.2f},{dna['gain_assoc_m']:.2f},{dna['gain_assoc_l']:.2f}), "
        f"temp={dna['temp_scale']:.2f}, surp_boost={dna['lr_surprise_boost']:.2f}"
    )


# ---------------------------------------------------------------------------
# Shared Multi-Timescale Leaky State Bank (`x_t in R^256`)
# ---------------------------------------------------------------------------

class MultiTimescaleStateBank:
    """Shared byte-agnostic multi-timescale leaky state bank (`256 D`, `8 x COL_DIM=32`).

    Used identically by `ZygoteSeq` AND `OnlineAdamByteMLP` so benchmarks cleanly isolate
    learning-law differences from feature-representation differences.
    """

    def __init__(self, taus: tuple[float, float, float, float] = (2.2, 8.5, 30.0, 110.0), seed: int = 2028) -> None:
        rng = np.random.default_rng(seed)
        self.emb = (rng.normal(0.0, 1.0, size=(VOCAB, D_EMB)) / np.sqrt(D_EMB)).astype(np.float32)
        self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-8
        # Continuous binding projections for 2-gram and 3-gram local slots (no dict)
        self.bind_bg = rng.normal(0.0, 1.0, size=(D_EMB, D_EMB)).astype(np.float32) / np.sqrt(D_EMB)
        self.bind_tg = rng.normal(0.0, 1.0, size=(D_EMB, D_EMB)).astype(np.float32) / np.sqrt(D_EMB)
        self.alphas = np.array([np.exp(-1.0 / max(t, 1.0)) for t in taus], dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros((4, D_EMB), dtype=np.float32)
        self.ring = [0, 0, 0, 0, 0, 0]  # last 6 bytes, newest at index -1

    def step(self, b: int) -> np.ndarray:
        """Advance state by observed byte `b` and return normalized `x_t in R^256`."""
        e_cur = self.emb[b]
        e_prev = self.emb[self.ring[-1]]
        e_prev2 = self.emb[self.ring[-2]]
        # Update 4 leaky integrators
        for k in range(4):
            a = self.alphas[k]
            self.s[k] = a * self.s[k] + (1.0 - a) * e_cur
        # Update ring buffer
        self.ring.pop(0)
        self.ring.append(int(b))
        # Continuous local bigram & trigram elementwise-bound embeddings (VSA / HRR)
        bg = np.tanh((e_prev @ self.bind_bg) * e_cur * 4.5)
        tg = np.tanh(((e_prev2 @ self.bind_tg) * (e_prev @ self.bind_bg)) * e_cur * 9.0)
        # Normalize each 32D microcolumn bundle to balanced variance
        parts = [
            e_cur,
            e_prev,
            bg / (np.linalg.norm(bg) + 1e-6),
            tg / (np.linalg.norm(tg) + 1e-6),
        ]
        for k in range(4):
            sk = self.s[k]
            parts.append(sk / (np.linalg.norm(sk) + 1e-6))
        x = np.concatenate(parts, axis=0).astype(np.float32)
        x /= float(np.linalg.norm(x)) + 1e-8
        return x


# ---------------------------------------------------------------------------
# Pre-built fixed continuous associative projection basis (shared across seeds)
# ---------------------------------------------------------------------------

def _build_fixed_assoc_projections(seed: int = 2029) -> dict[str, Any]:
    """Fixed continuous random-projection matrices for multi-scale K-WTA associative heads.

    Uses continuous float32 matrix products `ctx @ P_h` followed by winner-take-all `argmax`
    slot competition — 100% pure tensor ops, zero `dict`, zero string hashing.
    """
    rng = np.random.default_rng(seed)
    emb_key = rng.normal(0.0, 1.0, size=(VOCAB, 16)).astype(np.float32)
    emb_key /= np.linalg.norm(emb_key, axis=1, keepdims=True) + 1e-8
    projs: dict[int, list[np.ndarray]] = {}
    projs_flat: dict[int, np.ndarray] = {}
    for order in ASSOC_ORDERS:
        in_d = order * 16
        heads = []
        for _ in range(ASSOC_N_HEADS):
            p = rng.normal(0.0, 1.0 / np.sqrt(in_d), size=(in_d, ASSOC_SLOTS)).astype(np.float32)
            heads.append(p)
        projs[order] = heads
        projs_flat[order] = np.hstack(heads)
    # Separate slow domain-context modulation vector (`D_EMB -> ASSOC_SLOTS`)
    dom_proj = rng.normal(0.0, 1.0 / np.sqrt(D_EMB), size=(D_EMB, ASSOC_SLOTS)).astype(np.float32)
    return {"emb_key": emb_key, "projs": projs, "projs_flat": projs_flat, "dom_proj": dom_proj}


# ---------------------------------------------------------------------------
# `ZygoteSeq` (`v0.8`): Zero-Backprop Multi-Timescale Block-Sparse Sequence Model
# ---------------------------------------------------------------------------

class ZygoteSeq:
    """`Zygote v0.8` native zero-backprop sequence model (`O(1)` memory, `COL_DIM=32`)."""

    def __init__(
        self,
        dna: dict[str, float] | np.ndarray | None = None,
        use_assoc: bool = True,
        active_block_frac: float = 0.25,
        seed: int = 0,
        shared_assoc_basis: dict[str, Any] | None = None,
    ) -> None:
        if dna is None:
            self.dna = decode_v8_dna(default_v8_genome_z())
        elif isinstance(dna, dict):
            self.dna = dict(dna)
        else:
            self.dna = decode_v8_dna(dna)

        self.use_assoc = bool(use_assoc)
        self.active_block_frac = float(active_block_frac)
        rng = np.random.default_rng(seed)

        # 1. Shared multi-timescale leaky state bank
        taus = (
            self.dna["tau_0"],
            self.dna["tau_1"],
            self.dna["tau_2"],
            self.dna["tau_3"],
        )
        self.state_bank = MultiTimescaleStateBank(taus=taus, seed=2028)

        # 2. Hardware-aligned COL_DIM=32 block-sparse cortical expansion (256 -> 512)
        n_rb = D_CTX // BLOCK_SIZE
        n_cb = N_CORTEX // BLOCK_SIZE
        total_b = n_rb * n_cb
        n_keep = max(1, int(round(total_b * active_block_frac)))
        flat_m = np.zeros(total_b, dtype=bool)
        flat_m[rng.choice(total_b, size=n_keep, replace=False)] = True
        self.block_mask = flat_m.reshape(n_rb, n_cb)
        self.elem_mask = np.repeat(np.repeat(self.block_mask, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1).astype(np.float32)

        w_scale = 1.0 / np.sqrt(float(D_CTX) * max(active_block_frac, 0.05))
        self.W_in = (rng.normal(0.0, w_scale, size=(D_CTX, N_CORTEX)).astype(np.float32)) * self.elem_mask
        self.b_in = rng.uniform(-0.08, 0.08, size=N_CORTEX).astype(np.float32)
        # Direct Feedback Alignment matrix (completely independent of W_slow/W_fast!)
        self.B_fb = rng.normal(0.0, 0.5 / np.sqrt(float(VOCAB)), size=(VOCAB, N_CORTEX)).astype(np.float32)
        # Dual-timescale cortical readout
        self.W_slow = np.zeros((N_CORTEX, VOCAB), dtype=np.float32)
        self.W_fast = np.zeros((N_CORTEX, VOCAB), dtype=np.float32)
        # Homeostatic adaptive unigram bias (handles instant ASCII <-> UTF-8 shifts)
        self.b_slow = np.zeros(VOCAB, dtype=np.float32)
        self.b_fast = np.zeros(VOCAB, dtype=np.float32)

        # 3. Fixed-size O(1) continuous associative induction fast-weight banks
        basis = shared_assoc_basis if shared_assoc_basis is not None else _build_fixed_assoc_projections()
        self.emb_key: np.ndarray = basis["emb_key"]
        self.assoc_projs: dict[int, list[np.ndarray]] = basis["projs"]
        self.assoc_projs_flat: dict[int, np.ndarray] = basis["projs_flat"]
        self.dom_proj: np.ndarray = basis["dom_proj"]
        self.W_assoc: dict[int, np.ndarray] = {
            order: np.zeros((ASSOC_N_HEADS, ASSOC_SLOTS, VOCAB), dtype=np.float32)
            for order in ASSOC_ORDERS
        }
        # Local per-slot surprise running usage (O(1) fixed tensor) for soft confidence
        self.slot_count: dict[int, np.ndarray] = {
            order: np.zeros((ASSOC_N_HEADS, ASSOC_SLOTS), dtype=np.float32)
            for order in ASSOC_ORDERS
        }
        self._last_h = np.zeros(N_CORTEX, dtype=np.float32)

    def reset_state(self) -> None:
        """Reset transient streaming context while preserving learned cortical/fast weights."""
        self.state_bank.reset()
        self._last_h.fill(0.0)

    def state_memory_bytes(self) -> int:
        """Exact `O(1)` mutable state + parameter memory footprint in bytes."""
        total = (
            self.W_in.nbytes
            + self.b_in.nbytes
            + self.W_slow.nbytes
            + self.W_fast.nbytes
            + self.b_slow.nbytes
            + self.b_fast.nbytes
            + self.state_bank.s.nbytes
            + self._last_h.nbytes
        )
        if self.use_assoc:
            for order in ASSOC_ORDERS:
                total += self.W_assoc[order].nbytes + self.slot_count[order].nbytes
        return int(total)

    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Immutable shape signature proving `O(1)` constant memory across arbitrary stream length."""
        shapes = [
            self.W_in.shape,
            self.W_slow.shape,
            self.W_fast.shape,
            self.b_slow.shape,
            self.b_fast.shape,
            self.state_bank.s.shape,
        ]
        if self.use_assoc:
            for order in ASSOC_ORDERS:
                shapes.append(self.W_assoc[order].shape)
        return tuple(shapes)

    def verify_mlx_block_sparse(self, x: np.ndarray) -> float:
        """Compare NumPy cortical projection against Apple Silicon Metal `mx.block_masked_mm`."""
        x_f = x.astype(np.float32).reshape(1, D_CTX)
        np_out = x_f @ self.W_in
        mx_out = mx.block_masked_mm(
            mx.array(x_f),
            mx.array(self.W_in),
            block_size=BLOCK_SIZE,
            mask_rhs=mx.array(self.block_mask),
        )
        mx.eval(mx_out)
        return float(np.max(np.abs(np_out - np.array(mx_out))))

    def _assoc_addresses(self) -> dict[int, list[int]]:
        """Compute continuous random-projection winner-take-all slot indices per scale & head."""
        ring = self.state_bank.ring
        dom_vec = self.state_bank.s[3]
        dom_mix = self.dna["assoc_dom_mix"]
        dom_mod = dom_vec @ self.dom_proj if dom_mix > 1e-4 else None
        addrs: dict[int, list[int]] = {}
        for order in ASSOC_ORDERS:
            # Concatenate continuous embeddings of the last `order` bytes
            ctx_k = np.concatenate([self.emb_key[ring[-order + j]] for j in range(order)], axis=0)
            scores = (ctx_k @ self.assoc_projs_flat[order]).reshape(ASSOC_N_HEADS, ASSOC_SLOTS)
            if dom_mod is not None and order == 2:
                scores = scores + dom_mix * dom_mod[None, :]
            addrs[order] = np.argmax(scores, axis=1).tolist()
        return addrs

    def _update_assoc_head(self, order: int, idx_list: list[int], target_b: int) -> None:
        """Bounded contradiction-boosted DeltaNet-2 local update (`v0.7` law, zero backprop)."""
        dna = self.dna
        if order == 2:
            lr_pos = dna["assoc_lr_pos_s"]
            decay = 0.0
        elif order == 4:
            lr_pos = dna["assoc_lr_pos_m"]
            decay = dna["assoc_decay_m"]
        else:
            lr_pos = dna["assoc_lr_pos_l"]
            decay = dna["assoc_decay_l"]
        lr_neg = dna["assoc_lr_neg"]
        k_c = dna["k_contra"]
        r_c = dna["r_contra"]
        w_cap = dna["assoc_w_cap"]
        trim = dna["assoc_trim"]
        w_mat = self.W_assoc[order]
        cnt_mat = self.slot_count[order]

        for h_i, s_idx in enumerate(idx_list):
            row = w_mat[h_i, s_idx]
            # Local softmax prediction for THIS associative slot
            lg = row - float(np.max(row))
            ex = np.exp(lg)
            p = ex / (float(np.sum(ex)) + 1e-12)
            # Signed error decomposition: e_pos / e_neg
            e = -p
            e[target_b] += 1.0
            e_pos = np.maximum(e, 0.0)
            e_neg = np.maximum(-e, 0.0)
            en_norm = float(np.linalg.norm(e_neg))
            c_neg = 1.0 + k_c * float(np.tanh(r_c * en_norm))
            # v0.7 smooth bounded erase + potentiation
            if decay > 0.0:
                row *= 1.0 - decay
            delta = lr_pos * e_pos - lr_neg * c_neg * (1.0 + trim * np.abs(row)) * e_neg
            row += delta
            np.clip(row, -w_cap, w_cap, out=row)
            cnt_mat[h_i, s_idx] = min(cnt_mat[h_i, s_idx] + 1.0, 200.0)

    def step_byte(self, prev_b: int, target_b: int, learn: bool = True) -> tuple[float, int, np.ndarray]:
        """Consume `prev_b`, predict `target_b`, optionally apply zero-BP local plasticity.

        Returns `(bpb, pred_byte, probs)`.
        """
        dna = self.dna
        x = self.state_bank.step(prev_b)

        # Cortical block-sparse forward + optional leaky recurrence
        pre = x @ self.W_in + self.b_in
        if dna["rec_leak"] > 1e-4:
            pre = pre + dna["rec_leak"] * self._last_h
        h = np.maximum(0.0, pre)
        hn = float(np.linalg.norm(h))
        if hn > 1e-6:
            h = h / hn
        self._last_h = h

        cort_logits = (h @ (self.W_slow + self.W_fast)) * dna["cort_gain"]
        logits = cort_logits + self.b_slow + self.b_fast

        addrs: dict[int, list[int]] | None = None
        if self.use_assoc:
            addrs = self._assoc_addresses()
            gains = (dna["gain_assoc_s"], dna["gain_assoc_m"], dna["gain_assoc_l"])
            for order, gain in zip(ASSOC_ORDERS, gains):
                if gain <= 1e-4:
                    continue
                w_mat = self.W_assoc[order]
                cnt_mat = self.slot_count[order]
                acc = np.zeros(VOCAB, dtype=np.float32)
                w_sum = 0.0
                for h_i, s_idx in enumerate(addrs[order]):
                    c = float(cnt_mat[h_i, s_idx])
                    if c > 0.0:
                        # Confidence ramps smoothly from 0 -> 1 as slot sees observations
                        conf = c / (c + 1.5)
                        acc += conf * w_mat[h_i, s_idx]
                        w_sum += conf
                if w_sum > 1e-5:
                    logits = logits + gain * (acc / max(w_sum, 1e-5))

        logits = logits * dna["temp_scale"]
        bpb, p = softmax_bpb(logits, target_b)
        pred_b = int(np.argmax(p))

        if learn:
            err = -p
            err[target_b] += 1.0
            surprise = float(1.0 - p[target_b])
            mod = 1.0 + dna["lr_surprise_boost"] * surprise

            # Dual-timescale cortical readout (zero backprop)
            self.W_slow += (dna["lr_slow"] * mod) * np.outer(h, err)
            self.W_fast *= 1.0 - dna["fast_decay"]
            self.W_fast += (dna["lr_fast"] * mod) * np.outer(h, err)
            if dna["cort_decay"] > 0.0:
                self.W_slow *= 1.0 - dna["cort_decay"]
            w_cap = dna["w_out_cap"]
            np.clip(self.W_slow, -w_cap, w_cap, out=self.W_slow)
            np.clip(self.W_fast, -w_cap, w_cap, out=self.W_fast)

            # Adaptive unigram homeostatic bias
            self.b_slow += dna["bias_lr_slow"] * err
            self.b_fast *= 1.0 - dna["bias_decay"]
            self.b_fast += (dna["bias_lr_fast"] * mod) * err

            # Direct Feedback Alignment on block-sparse W_in (ZERO W_out^T weight transport!)
            lr_fa = dna["lr_fa"]
            if lr_fa > 1e-6:
                dh = (err @ self.B_fb) * (h > 1e-5).astype(np.float32)
                self.W_in += (lr_fa * np.outer(x, dh)) * self.elem_mask
                nrm = np.linalg.norm(self.W_in, axis=0, keepdims=True)
                self.W_in *= np.minimum(1.0, dna["w_in_cap"] / (nrm + 1e-6))

            # Bounded contradiction-boosted associative fast weights
            if self.use_assoc and addrs is not None:
                for order in ASSOC_ORDERS:
                    self._update_assoc_head(order, addrs[order], target_b)

        return bpb, pred_b, p
