"""Unit tests for Zygote v0.3 Wake-Sleep CLS, decoupled erase/write & metabolic turnover."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from zygote.cortex_envs import BYTE_COLON, BYTE_EQ, BYTE_Q, BYTE_SEMI
from zygote.v3_envs import build_sequential_6domains_episode, build_sutton_marathon_regimes
from zygote.v3_genome import D_V3_GENOME, decode_v3_genomes, default_v3_genome, v3_genome_bytes
from zygote.v3_organism import WakeSleepCortex


def _run_segment(org: WakeSleepCortex, seg, learn: bool = True) -> float:
    hits = []
    for t in range(len(seg.bytes_seq)):
        if seg.reset_mask[t]:
            org.reset_transient()
        is_sc = bool(seg.scored_mask[t])
        preds, _ = org.forward_byte(int(seg.bytes_seq[t]), return_preds=is_sc)
        if is_sc:
            assert preds is not None
            hits.append(float(preds[0] == int(seg.target_bytes[t])))
        if learn:
            org.plasticity_byte(int(seg.next_bytes[t]))
        else:
            org.advance_relays()
    return float(np.mean(hits)) if hits else 0.0


def test_v3_genome_under_1kb() -> None:
    theta = default_v3_genome("results/cortex_seed_genome.npz")
    assert theta.shape == (D_V3_GENOME,)
    assert v3_genome_bytes(theta) < 1024
    dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=7)
    assert dna.pop_size == 1


def test_blank_brain_sleep_is_idempotent() -> None:
    theta = default_v3_genome("results/cortex_seed_genome.npz")
    dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=11)
    org = WakeSleepCortex(dna, seed=11, use_sleep=True)

    stats = org.sleep_phase(n_ripples=256, dream_seed=99)
    assert stats["replayed"] == 0
    assert float(mx.max(mx.abs(org.w_out_slow)).item()) == 0.0
    assert float(mx.max(mx.abs(org.w_out_fast)).item()) == 0.0
    assert float(mx.max(mx.abs(org.stiffness_out)).item()) == 0.0


def test_shy_sleep_transfers_fast_to_slow_and_clears_fast() -> None:
    theta = default_v3_genome("results/cortex_seed_genome.npz")
    dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=21)
    org = WakeSleepCortex(dna, seed=21, use_sleep=True)

    ep = build_sequential_6domains_episode(seed=5)
    _run_segment(org, ep.train_phases[0], learn=True)
    acc_pre_sleep = _run_segment(org, ep.exam_phases[0], learn=False)
    assert acc_pre_sleep >= 0.8

    stats = org.sleep_phase(n_ripples=256, dream_seed=123)
    assert stats["replayed"] > 0
    assert stats["fast_norm_after"] < stats["fast_norm_before"]
    assert stats["slow_norm_after"] > stats["slow_norm_before"]
    assert stats["mean_stiffness"] > 0.0

    acc_post_sleep = _run_segment(org, ep.exam_phases[0], learn=False)
    assert acc_post_sleep >= 0.8


def test_stiffness_shielding_and_contradiction_unlock() -> None:
    theta = default_v3_genome("results/cortex_seed_genome.npz")
    dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=31)
    org = WakeSleepCortex(dna, seed=31, use_sleep=True)

    ep = build_sequential_6domains_episode(seed=7)
    _run_segment(org, ep.train_phases[0], learn=True)
    org.sleep_phase(n_ripples=256, dream_seed=7)
    stiff_after_t1 = float(mx.mean(org.stiffness_out).item())
    assert stiff_after_t1 > 0.0

    # Novel unrelated domain (Task 2) should keep Task 1 alive
    _run_segment(org, ep.train_phases[1], learn=True)
    org.sleep_phase(n_ripples=256, dream_seed=8)
    t1_after_t2 = _run_segment(org, ep.exam_phases[0], learn=False)
    t2_after_t2 = _run_segment(org, ep.exam_phases[1], learn=False)
    assert t1_after_t2 >= 0.7
    assert t2_after_t2 >= 0.7

    # Contradiction reversal of Task 1 must rewrite Task 1 cleanly to new values
    _run_segment(org, ep.task1_reversal_phase, learn=True)
    t1_rev = _run_segment(org, ep.task1_reversal_exam, learn=False)
    assert t1_rev >= 0.8


def test_metabolic_turnover_preserves_synapse_count() -> None:
    theta = default_v3_genome("results/cortex_seed_genome.npz")
    dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.0, embryo_seed=41)
    org = WakeSleepCortex(dna, seed=41, use_sleep=True)

    before_cnt = int(mx.sum(org.mask_out).item())
    stats = org.metabolic_turnover(turnover_rate=0.03)
    after_cnt = int(mx.sum(org.mask_out).item())
    assert before_cnt == after_cnt
    assert stats["replaced_total"] > 0


def test_envs_disjoint_keys_and_marathon_shape() -> None:
    ep = build_sequential_6domains_episode(seed=99)
    flat_keys = [k for d in ep.domain_keys for k in d]
    assert len(flat_keys) == 60
    assert len(set(flat_keys)) == 60
    for syn in (BYTE_EQ, BYTE_Q, BYTE_COLON, BYTE_SEMI, ord("["), ord("]")):
        assert syn not in flat_keys
    # Reversal strictly flips every key in Task 1
    for k in ep.domain_keys[0]:
        assert ep.task1_reversal_map[k] != ep.domain_maps[0][k]

    regs = build_sutton_marathon_regimes(n_regimes=15, n_keys=12, seed=3)
    assert len(regs) == 15
    for i in range(1, len(regs)):
        for k in regs[i].keys:
            assert regs[i].mapping[k] != regs[i - 1].mapping[k]
