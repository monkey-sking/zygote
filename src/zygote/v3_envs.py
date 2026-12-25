"""Zygote v0.3 continual learning & loss-of-plasticity stream environments.

1. `Sequential6DomainsEpisode`: 6 strictly disjoint 10-key domains (`60` distinct
   printable ASCII key bytes excluding syntax delimiters `= ? : ; [ ]`). Zero
   revisits during Phases 1..6, followed by Phase 7 explicit Task 1 reversal!
2. `build_sutton_marathon_regimes`: Dohare & Sutton (*Nature* 2024) inspired 150-regime
   non-stationary stream where 12 keys rebind to fresh values every regime with post-wipe exams.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cortex_envs import (
    BYTE_COLON,
    BYTE_EQ,
    BYTE_Q,
    BYTE_SEMI,
    KEYS,
    VAL_POOL,
    _sample_fresh_mapping,
)

# All printable non-space ASCII bytes excluding syntax delimiters `= ? : ; [ ]`
_SYNTAX_BYTES = {BYTE_EQ, BYTE_Q, BYTE_COLON, BYTE_SEMI, ord("["), ord("]")}
DOMAIN_KEY_POOL: list[int] = [b for b in range(33, 127) if b not in _SYNTAX_BYTES]
assert len(DOMAIN_KEY_POOL) >= 60, f"Need >=60 distinct key bytes, got {len(DOMAIN_KEY_POOL)}"

DOMAIN_NAMES: list[str] = [
    "Task 1 (Core)",
    "Task 2 (Net)",
    "Task 3 (Auth)",
    "Task 4 (Cache)",
    "Task 5 (Queue)",
    "Task 6 (Ops)",
]


@dataclass
class PhaseSegment:
    """One wake-learning segment or exam segment in a continual learning stream."""

    bytes_seq: np.ndarray    # [T] int32
    next_bytes: np.ndarray   # [T] int32 (never leaks query answers!)
    target_bytes: np.ndarray # [T] int32
    scored_mask: np.ndarray  # [T] bool
    reset_mask: np.ndarray   # [T] bool
    task_id: int
    is_reversal: bool = False


@dataclass
class Sequential6DomainsEpisode:
    """6 disjoint 10-key domains (60 keys, zero revisit) + Phase 7 Task 1 reversal."""

    domain_keys: list[list[int]]            # 6 x 10 distinct ASCII byte keys
    domain_maps: list[dict[int, int]]       # original Task 1..6 mappings
    task1_reversal_map: dict[int, int]      # Phase 7 inverted/new Task 1 mapping
    train_phases: list[PhaseSegment]        # Phases 1..6 wake streams (no revisit!)
    task1_reversal_phase: PhaseSegment      # Phase 7 explicit Task 1 contradiction stream
    exam_phases: list[PhaseSegment]         # Clean post-wipe query-only exam per domain 0..5
    task1_reversal_exam: PhaseSegment       # Clean post-wipe query-only exam for reversed Task 1


def _build_kv_train_segment(
    rng: np.random.Generator,
    keys: list[int],
    mapping: dict[int, int],
    exposure_passes: int = 2,
    task_id: int = 0,
    is_reversal: bool = False,
) -> PhaseSegment:
    seq: list[int] = []
    nxt: list[int] = []
    tgt: list[int] = []
    scored: list[bool] = []
    resets: list[bool] = []

    first = True
    for _ in range(exposure_passes):
        order = list(keys)
        rng.shuffle(order)
        for k in order:
            v = mapping[k]
            pkt = [BYTE_EQ, k, BYTE_COLON, v, BYTE_SEMI]
            for i in range(4):
                seq.append(pkt[i])
                nxt.append(pkt[i + 1])
                tgt.append(pkt[i + 1])
                scored.append(False)
                resets.append(first)
                first = False
            seq.append(BYTE_SEMI)
            nxt.append(BYTE_EQ)
            tgt.append(BYTE_EQ)
            scored.append(False)
            resets.append(False)

    return PhaseSegment(
        bytes_seq=np.asarray(seq, dtype=np.int32),
        next_bytes=np.asarray(nxt, dtype=np.int32),
        target_bytes=np.asarray(tgt, dtype=np.int32),
        scored_mask=np.asarray(scored, dtype=bool),
        reset_mask=np.asarray(resets, dtype=bool),
        task_id=task_id,
        is_reversal=is_reversal,
    )


def _build_kv_exam_segment(
    keys: list[int],
    mapping: dict[int, int],
    task_id: int = 0,
    is_reversal: bool = False,
) -> PhaseSegment:
    seq: list[int] = []
    nxt: list[int] = []
    tgt: list[int] = []
    scored: list[bool] = []
    resets: list[bool] = []

    first = True
    for k in keys:
        v = mapping[k]
        pkt = [BYTE_Q, k, BYTE_COLON, BYTE_SEMI]
        for i in range(3):
            is_q = i == 2
            seq.append(pkt[i])
            nxt.append(pkt[i + 1])
            tgt.append(v if is_q else pkt[i + 1])
            scored.append(is_q)
            resets.append(first)
            first = False

    return PhaseSegment(
        bytes_seq=np.asarray(seq, dtype=np.int32),
        next_bytes=np.asarray(nxt, dtype=np.int32),
        target_bytes=np.asarray(tgt, dtype=np.int32),
        scored_mask=np.asarray(scored, dtype=bool),
        reset_mask=np.asarray(resets, dtype=bool),
        task_id=task_id,
        is_reversal=is_reversal,
    )


def build_sequential_6domains_episode(
    n_domains: int = 6,
    keys_per_domain: int = 10,
    exposure_passes: int = 2,
    seed: int = 0,
) -> Sequential6DomainsEpisode:
    """Build 6 strictly disjoint domains (60 keys, zero revisit) + Phase 7 Task 1 reversal."""
    rng = np.random.default_rng(seed)
    pool = list(DOMAIN_KEY_POOL)
    rng.shuffle(pool)
    need = n_domains * keys_per_domain
    assert need <= len(pool), f"Requested {need} keys, pool has {len(pool)}"

    domain_keys = [pool[i * keys_per_domain : (i + 1) * keys_per_domain] for i in range(n_domains)]
    domain_maps: list[dict[int, int]] = []
    train_phases: list[PhaseSegment] = []
    exam_phases: list[PhaseSegment] = []

    for d_idx in range(n_domains):
        mp = _sample_fresh_mapping(rng, domain_keys[d_idx], None)
        domain_maps.append(mp)
        train_phases.append(
            _build_kv_train_segment(
                rng,
                domain_keys[d_idx],
                mp,
                exposure_passes=exposure_passes,
                task_id=d_idx,
                is_reversal=False,
            )
        )
        exam_phases.append(_build_kv_exam_segment(domain_keys[d_idx], mp, task_id=d_idx, is_reversal=False))

    # Phase 7: explicit contradiction / reversal of Task 1 (every key gets a strictly DIFFERENT value!)
    t1_rev_map = _sample_fresh_mapping(rng, domain_keys[0], prev_map=domain_maps[0])
    t1_rev_train = _build_kv_train_segment(
        rng,
        domain_keys[0],
        t1_rev_map,
        exposure_passes=exposure_passes,
        task_id=0,
        is_reversal=True,
    )
    t1_rev_exam = _build_kv_exam_segment(domain_keys[0], t1_rev_map, task_id=0, is_reversal=True)

    return Sequential6DomainsEpisode(
        domain_keys=domain_keys,
        domain_maps=domain_maps,
        task1_reversal_map=t1_rev_map,
        train_phases=train_phases,
        task1_reversal_phase=t1_rev_train,
        exam_phases=exam_phases,
        task1_reversal_exam=t1_rev_exam,
    )


@dataclass
class MarathonRegime:
    """One regime of the 150-regime Sutton (Nature 2024) loss-of-plasticity marathon."""

    regime_idx: int
    keys: list[int]
    mapping: dict[int, int]
    train_seg: PhaseSegment
    exam_seg: PhaseSegment


def build_sutton_marathon_regimes(
    n_regimes: int = 150,
    n_keys: int = 12,
    exposure_passes: int = 2,
    seed: int = 0,
) -> list[MarathonRegime]:
    """Generate `n_regimes` non-stationary KV rebinding regimes reusing `n_keys` keys."""
    rng = np.random.default_rng(seed)
    keys = list(KEYS[:n_keys]) if n_keys <= len(KEYS) else list(DOMAIN_KEY_POOL[:n_keys])
    regimes: list[MarathonRegime] = []
    prev_map: dict[int, int] | None = None

    for r in range(n_regimes):
        mp = _sample_fresh_mapping(rng, keys, prev_map=prev_map)
        prev_map = mp
        train_seg = _build_kv_train_segment(rng, keys, mp, exposure_passes=exposure_passes, task_id=r)
        exam_seg = _build_kv_exam_segment(keys, mp, task_id=r)
        regimes.append(
            MarathonRegime(
                regime_idx=r,
                keys=keys,
                mapping=mp,
                train_seg=train_seg,
                exam_seg=exam_seg,
            )
        )
    return regimes
