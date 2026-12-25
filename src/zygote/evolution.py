"""Separable CMA-ES + elitist evolutionary loop for Zygote on Apple MLX.

Each generation evaluates `pop_size` candidate DNA vectors in parallel across
both habitats (volatile rapid-reversal Habitat A and delayed working-memory
Habitat B) with metabolic penalties on adult active synapse density and
internal deliberation ticks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .envs import DelayedRhythmEnv, ForagingPoisonEnv
from .genome import D_GENOME, decode_genomes, default_genome, genome_byte_size, save_genome
from .organism import BatchedPopulation


def evaluate_population(
    thetas: np.ndarray,
    gen_seed: int,
    steps_a: int = 288,
    rev_a: int = 48,
    session_a: int = 12,
    dev_steps_a: int = 150,
    steps_b: int = 320,
    dev_steps_b: int = 160,
    morph_interval: int = 25,
    lambda_edge: float = 12.0,
    lambda_tick: float = 0.8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate [Pop, D_GENOME] DNA vectors on Habitat A and Habitat B in parallel."""
    P = thetas.shape[0]
    dna = decode_genomes(thetas, embryo_noise_std=0.03, embryo_seed=gen_seed, per_individual_noise=True)

    # --- Habitat A: ForagingPoisonEnv (volatile rule reversals + session resets) ---
    pop_a = BatchedPopulation(dna, seed=gen_seed + 101)
    env_a = ForagingPoisonEnv(
        batch_size=P,
        reversal_interval=rev_a,
        session_len=session_a,
        seed=gen_seed + 202,
        flip_mode="invert",
    )
    sensory_a, info_a = env_a.reset(seed=gen_seed + 202)
    correct_sum_a = np.zeros(P, dtype=np.float32)
    reset_step1_correct_a = np.zeros(P, dtype=np.float32)
    reset_step1_count = 0.0
    ticks_sum_a = np.zeros(P, dtype=np.float32)

    for t in range(steps_a):
        if info_a["reset_transient"]:
            pop_a.reset_transient()
        actions, _, ticks = pop_a.forward_step(sensory_a, sample_actions=True)
        next_sensory, rewards, correct, next_info = env_a.step(actions)
        pop_a.plasticity_step(
            chosen_actions=actions,
            rewards=rewards,
            scored_mask=info_a["scored"],
            is_delay_mask=info_a["is_delay"],
        )
        correct_sum_a += correct.astype(np.float32)
        ticks_sum_a += ticks
        # Track step 1 retention on session resets inside ongoing regimes (not at t=0 or reversal boundary)
        if t > 0 and info_a["reset_transient"] and (not info_a["is_reversal"]):
            reset_step1_correct_a += correct.astype(np.float32)
            reset_step1_count += 1.0

        if (t + 1) < dev_steps_a and (t + 1) % morph_interval == 0:
            pop_a.developmental_remodel()
        if (t + 1) % 24 == 0:
            pop_a.eval_state()

        sensory_a = next_sensory
        info_a = next_info

    pop_a.eval_state()
    stats_a = pop_a.topology_stats()
    acc_a = correct_sum_a / float(steps_a)
    rst1_a = reset_step1_correct_a / max(reset_step1_count, 1.0)
    mean_ticks_a = ticks_sum_a / float(steps_a)

    # --- Habitat B: DelayedRhythmEnv (calm delayed working-memory trials) ---
    pop_b = BatchedPopulation(dna, seed=gen_seed + 303)
    env_b = DelayedRhythmEnv(
        batch_size=P,
        delay_steps=2,
        reversal_interval=200,
        seed=gen_seed + 404,
    )
    sensory_b, info_b = env_b.reset(seed=gen_seed + 404)
    correct_sum_b = np.zeros(P, dtype=np.float32)
    scored_count_b = 0.0
    ticks_sum_b = np.zeros(P, dtype=np.float32)

    for t in range(steps_b):
        if info_b["reset_transient"]:
            pop_b.reset_transient()
        actions, _, ticks = pop_b.forward_step(sensory_b, sample_actions=True)
        next_sensory, rewards, correct, next_info = env_b.step(actions)
        pop_b.plasticity_step(
            chosen_actions=actions,
            rewards=rewards,
            scored_mask=info_b["scored"],
            is_delay_mask=info_b["is_delay"],
        )
        if info_b["scored"][0]:
            correct_sum_b += correct.astype(np.float32)
            scored_count_b += 1.0
        ticks_sum_b += ticks

        if (t + 1) < dev_steps_b and (t + 1) % morph_interval == 0:
            pop_b.developmental_remodel()
        if (t + 1) % 24 == 0:
            pop_b.eval_state()

        sensory_b = next_sensory
        info_b = next_info

    pop_b.eval_state()
    stats_b = pop_b.topology_stats()
    acc_b = correct_sum_b / max(scored_count_b, 1.0)
    mean_ticks_b = ticks_sum_b / float(steps_b)

    # Combined multi-habitat fitness with metabolic synapse & tick penalties
    fitness = (
        100.0 * acc_a
        + 100.0 * acc_b
        + 18.0 * rst1_a
        + 20.0 * np.minimum(acc_a, acc_b)
        - lambda_edge * (stats_a["edge_density"] + stats_b["edge_density"])
        - lambda_tick * (mean_ticks_a + mean_ticks_b)
    )

    summary = {
        "best_fitness": float(fitness.max()),
        "mean_fitness": float(fitness.mean()),
        "acc_a_mean": float(acc_a.mean()),
        "acc_a_best": float(acc_a[np.argmax(fitness)]),
        "rst1_a_best": float(rst1_a[np.argmax(fitness)]),
        "acc_b_mean": float(acc_b.mean()),
        "acc_b_best": float(acc_b[np.argmax(fitness)]),
        "pruning_a_best": float(stats_a["pruning_ratio"][np.argmax(fitness)]),
        "pruning_b_best": float(stats_b["pruning_ratio"][np.argmax(fitness)]),
        "density_a_best": float(stats_a["edge_density"][np.argmax(fitness)]),
        "density_b_best": float(stats_b["edge_density"][np.argmax(fitness)]),
    }
    return fitness.astype(np.float32), summary


class SepCMAES:
    """Separable CMA-ES (Ros & Hansen 2008) — ideal for D ~ 180 compact genomes."""

    def __init__(self, x0: np.ndarray, sigma0: float = 0.35, pop_size: int = 64, seed: int = 0) -> None:
        self.dim = int(x0.size)
        self.mean = x0.astype(np.float64).copy()
        self.sigma = float(sigma0)
        self.lam = int(pop_size)
        self.mu = self.lam // 2
        self.rng = np.random.default_rng(seed)

        # Log recombination weights
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = weights / weights.sum()
        self.mueff = float(1.0 / np.sum(self.weights ** 2))

        n = float(self.dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff),
        )
        # Boost diagonal adaptation speed as in sep-CMA-ES
        scale = (n + 2.0) / 3.0
        self.c1_sep = min(1.0, self.c1 * scale)
        self.cmu_sep = min(1.0 - self.c1_sep, self.cmu * scale)
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.diag_c = np.ones(self.dim, dtype=np.float64)
        self.diag_d = np.ones(self.dim, dtype=np.float64)

        self.best_theta = self.mean.astype(np.float32).copy()
        self.best_fitness = -1e9
        self.elites: list[np.ndarray] = [self.best_theta.copy()]

    def ask(self) -> np.ndarray:
        z = self.rng.normal(0.0, 1.0, size=(self.lam, self.dim))
        pop = self.mean[None, :] + self.sigma * (z * self.diag_d[None, :])
        # Inject top-2 elites for monotonic protection against noisy episode sampling
        pop = np.clip(pop, -6.0, 6.0).astype(np.float32)
        for i, el in enumerate(self.elites[:2]):
            pop[i] = el
        return pop

    def tell(self, pop: np.ndarray, fitness: np.ndarray) -> None:
        order = np.argsort(fitness)[::-1]  # maximize fitness
        if float(fitness[order[0]]) > self.best_fitness:
            self.best_fitness = float(fitness[order[0]])
            self.best_theta = pop[order[0]].astype(np.float32).copy()
        self.elites = [pop[order[0]].astype(np.float32).copy(), pop[order[1]].astype(np.float32).copy()]

        x_sel = pop[order[: self.mu]].astype(np.float64)
        y_sel = (x_sel - self.mean[None, :]) / max(self.sigma, 1e-8)
        y_w = np.sum(self.weights[:, None] * y_sel, axis=0)
        z_w = y_w / np.maximum(self.diag_d, 1e-8)

        self.mean = np.clip(self.mean + self.sigma * y_w, -6.0, 6.0)
        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = float(
            ps_norm / np.sqrt(1.0 - (1.0 - self.cs) ** 2) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        rank_mu = np.sum(self.weights[:, None] * (y_sel ** 2), axis=0)
        self.diag_c = (
            (1.0 - self.c1_sep - self.cmu_sep) * self.diag_c
            + self.c1_sep * (self.pc ** 2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.diag_c)
            + self.cmu_sep * rank_mu
        )
        self.diag_c = np.clip(self.diag_c, 1e-4, 25.0)
        self.diag_d = np.sqrt(self.diag_c)

        self.sigma *= float(np.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)))
        self.sigma = float(np.clip(self.sigma, 0.03, 1.5))


def run_evolution(
    results_dir: str | Path = "results",
    pop_size: int = 64,
    generations: int = 120,
    seed: int = 42,
    log_every: int = 10,
) -> tuple[np.ndarray, list[dict]]:
    """Run cross-generational DNA evolution and persist `seed_genome.npz`."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    x0 = default_genome()
    es = SepCMAES(x0=x0, sigma0=0.40, pop_size=pop_size, seed=seed)
    history: list[dict] = []

    best_eval_score = -1e9
    best_eval_theta = x0.copy()

    print(
        f"[evolve] Device={mx.default_device()} | D_GENOME={D_GENOME} ({genome_byte_size(x0)} B) "
        f"| Pop={pop_size} | Gens={generations}"
    )
    for gen in range(generations):
        pop = es.ask()
        # Use paired common random numbers across generations in small cycles for lower noise
        gen_seed = seed + gen * 37
        fitness, summary = evaluate_population(pop, gen_seed=gen_seed)
        es.tell(pop, fitness)

        summary["gen"] = gen
        summary["sigma"] = float(es.sigma)
        summary["elapsed_s"] = round(time.time() - t0, 2)
        history.append(summary)

        if summary["best_fitness"] > best_eval_score:
            best_eval_score = summary["best_fitness"]
            best_eval_theta = pop[int(np.argmax(fitness))].astype(np.float32).copy()

        if gen == 0 or (gen + 1) % log_every == 0 or gen == generations - 1:
            print(
                f"  Gen {gen+1:3d}/{generations} | fit={summary['best_fitness']:6.1f} (mean {summary['mean_fitness']:5.1f}) "
                f"| HabA={summary['acc_a_best']*100:5.1f}% rst1={summary['rst1_a_best']*100:5.1f}% "
                f"| HabB={summary['acc_b_best']*100:5.1f}% "
                f"| pruneA={summary['pruning_a_best']*100:4.1f}% pruneB={summary['pruning_b_best']*100:4.1f}% "
                f"| σ={es.sigma:.3f} | {summary['elapsed_s']:.1f}s"
            )

    # Multi-seed validation of top candidates to choose the most generalizable DNA seed
    candidates = np.stack([best_eval_theta, es.best_theta, es.mean.astype(np.float32)], axis=0)
    val_scores = np.zeros(3, dtype=np.float64)
    val_seeds = [9001, 9002, 9003, 9004]
    for vs in val_seeds:
        vf, _ = evaluate_population(candidates, gen_seed=vs)
        val_scores += vf
    val_scores /= len(val_seeds)
    winner_idx = int(np.argmax(val_scores))
    winner = candidates[winner_idx]
    print(
        f"[evolve] Multi-seed validation scores: best_eval={val_scores[0]:.1f}, "
        f"es_best={val_scores[1]:.1f}, es_mean={val_scores[2]:.1f} -> selected idx={winner_idx}"
    )

    save_genome(
        out / "seed_genome.npz",
        winner,
        metadata={
            "d_genome": D_GENOME,
            "byte_size": genome_byte_size(winner),
            "generations": generations,
            "pop_size": pop_size,
            "val_fitness": float(val_scores[winner_idx]),
        },
    )
    (out / "evolution_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[evolve] Saved {out / 'seed_genome.npz'} ({genome_byte_size(winner)} bytes) in {time.time() - t0:.1f}s")
    return winner, history
