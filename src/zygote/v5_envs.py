"""Zygote v0.5 RAG-impossible benchmarks: 2-Hop Latent Graph World & 120-Regime Continuous Control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TwoHopGraphEpisode:
    """Directed latent graph world: `A -> B` and `B -> C` shown, NEVER `A -> C`!

    Tests true multi-tick cortical propagation + dynamic mid-stream edge mutation
    with zero oracle tags and zero `slot_texts[]`.
    """

    vocab_size: int
    edges_hop1: list[tuple[int, int]]      # A -> B
    edges_hop2: list[tuple[int, int]]      # B -> C
    mutated_hop2: list[tuple[int, int]]    # subset of B -> C_new (dynamic mutation!)
    queries_1hop: list[tuple[int, int]]    # (A, B)
    queries_2hop: list[tuple[int, int]]    # (A, C) — NEVER directly taught!
    queries_2hop_mutated: list[tuple[int, int]]  # (A, C_new) after silent B -> C_new flip!


def build_2hop_graph_episode(
    n_chains: int = 40,
    vocab_size: int = 128,
    mutation_frac: float = 0.35,
    seed: int = 2026,
) -> TwoHopGraphEpisode:
    """Construct `n_chains` disjoint 2-hop chains (`A -> B -> C`) with silent mid-stream mutations."""
    rng = np.random.default_rng(seed)
    need = n_chains * 3
    if need > vocab_size:
        raise ValueError(f"Need {need} unique symbols for {n_chains} 2-hop chains, vocab_size={vocab_size}")
    pool = np.arange(vocab_size, dtype=np.int32)
    rng.shuffle(pool)
    a_nodes = pool[:n_chains].tolist()
    b_nodes = pool[n_chains : 2 * n_chains].tolist()
    c_nodes = pool[2 * n_chains : 3 * n_chains].tolist()

    edges_h1 = list(zip(a_nodes, b_nodes))
    edges_h2 = list(zip(b_nodes, c_nodes))
    q_1h = list(edges_h1)
    q_2h = list(zip(a_nodes, c_nodes))

    # Mutate `mutation_frac` of `B -> C` edges silently to new distinct targets `C_new`
    n_mut = max(1, int(round(n_chains * mutation_frac)))
    mut_idx = rng.choice(n_chains, size=n_mut, replace=False)
    mut_h2: list[tuple[int, int]] = []
    q_2h_mut: list[tuple[int, int]] = []
    spare = pool[3 * n_chains :].tolist()
    for k, i in enumerate(mut_idx):
        ii = int(i)
        if k < len(spare):
            c_new = int(spare[k])
        else:
            # Pick a different existing C node to guarantee genuine conflicting rewiring
            c_new = int(c_nodes[(ii + 1) % n_chains])
        mut_h2.append((b_nodes[ii], c_new))
        q_2h_mut.append((a_nodes[ii], c_new))

    return TwoHopGraphEpisode(
        vocab_size=vocab_size,
        edges_hop1=edges_h1,
        edges_hop2=edges_h2,
        mutated_hop2=mut_h2,
        queries_1hop=q_1h,
        queries_2hop=q_2h,
        queries_2hop_mutated=q_2h_mut,
    )


@dataclass
class ControlRegime:
    """One unannounced nonlinear continuous sensorimotor regime."""

    regime_idx: int
    matrix: np.ndarray     # [obs_dim, act_dim] true optimal feedback transform
    gain: float
    bias: np.ndarray       # [act_dim] drift/wind disturbance


def build_control_marathon_regimes(
    n_regimes: int = 120,
    obs_dim: int = 4,
    act_dim: int = 2,
    seed: int = 2026,
) -> list[ControlRegime]:
    """Generate `n_regimes` non-stationary continuous control shifts (polarity flips, rotations, gain jumps)."""
    rng = np.random.default_rng(seed)
    regimes: list[ControlRegime] = []

    # Start with a random orthonormal projection [obs_dim, act_dim]
    q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(obs_dim, obs_dim)))
    base_m = q[:, :act_dim].astype(np.float32)

    for r in range(n_regimes):
        mode = r % 4
        if mode == 0 and r > 0:
            # Abrupt actuator polarity inversion!
            base_m = -base_m
            gain = float(rng.uniform(0.8, 1.6))
        elif mode == 1:
            # Cross-axis orthogonal rotation shift in sensory space!
            theta = float(rng.uniform(0.6, 1.8))
            rot = np.eye(obs_dim, dtype=np.float32)
            c, s = np.cos(theta), np.sin(theta)
            rot[0, 0], rot[0, 1] = c, -s
            rot[1, 0], rot[1, 1] = s, c
            base_m = (rot @ base_m).astype(np.float32)
            gain = float(rng.uniform(0.7, 1.8))
        elif mode == 2:
            # Gain/drag jump + subtle drift shift
            gain = float(rng.choice([0.55, 1.85]))
        else:
            # Fresh random orthogonal manifold shift (major non-stationarity)
            qr_m, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(obs_dim, obs_dim)))
            base_m = qr_m[:, :act_dim].astype(np.float32)
            gain = float(rng.uniform(0.75, 1.5))

        bias = rng.normal(0.0, 0.25, size=act_dim).astype(np.float32)
        regimes.append(ControlRegime(regime_idx=r, matrix=base_m.copy(), gain=gain, bias=bias))
    return regimes


def sample_control_step(regime: ControlRegime, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(obs [obs_dim], optimal_action [act_dim])` with mild nonlinearity + wind drift."""
    obs = rng.normal(0.0, 1.0, size=regime.matrix.shape[0]).astype(np.float32)
    # Mild nonlinear saturation (`tanh`) + linear gain + wind bias
    lin = obs @ regime.matrix
    tgt = (regime.gain * np.tanh(0.85 * lin) + regime.bias).astype(np.float32)
    return obs, tgt
