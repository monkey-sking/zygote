"""Zygote v0.3 evolution, 6-domain continual benchmark & 150-regime Sutton Marathon."""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .cortex_envs import BYTE_COLON, BYTE_EQ, VOCAB_BYTES
from .cortex_genome import decode_cortex_genomes, load_cortex_genome
from .cortex_organism import BatchedCortex
from .evolution import SepCMAES
from .v3_envs import (
    DOMAIN_NAMES,
    PhaseSegment,
    Sequential6DomainsEpisode,
    build_sequential_6domains_episode,
    build_sutton_marathon_regimes,
)
from .v3_genome import (
    D_V3_GENOME,
    decode_v3_genomes,
    default_v3_genome,
    save_v3_genome,
    v3_genome_bytes,
)
from .v3_organism import WakeSleepCortex
from .v3_viz import plot_v3_continual, plot_v3_sutton_marathon


def _run_pop_segment(pop: WakeSleepCortex, seg: PhaseSegment, learn: bool = True) -> np.ndarray:
    """Run one phase segment across batched population `[P]`, returning per-org accuracy `[P]`."""
    P = pop.P
    corr = np.zeros(P, dtype=np.float32)
    cnt = 0.0
    T = len(seg.bytes_seq)
    for t in range(T):
        if seg.reset_mask[t]:
            pop.reset_transient()
        is_sc = bool(seg.scored_mask[t])
        preds, _ = pop.forward_byte(int(seg.bytes_seq[t]), return_preds=is_sc)
        if is_sc:
            assert preds is not None
            corr += (preds == int(seg.target_bytes[t])).astype(np.float32)
            cnt += 1.0
        if learn:
            pop.plasticity_byte(int(seg.next_bytes[t]))
        else:
            pop.advance_relays()
        if (t + 1) % 50 == 0:
            pop.eval_state()
    pop.eval_state()
    return corr / max(cnt, 1.0)


def _run_v2_segment(pop: BatchedCortex, seg: PhaseSegment, learn: bool = True) -> np.ndarray:
    """Run one phase segment on a real `v0.2` `BatchedCortex`, advancing relays during exams."""
    P = pop.P
    corr = np.zeros(P, dtype=np.float32)
    cnt = 0.0
    T = len(seg.bytes_seq)
    for t in range(T):
        if seg.reset_mask[t]:
            pop.reset_transient()
        is_sc = bool(seg.scored_mask[t])
        preds, _ = pop.forward_byte(int(seg.bytes_seq[t]), return_preds=is_sc)
        if is_sc:
            assert preds is not None
            corr += (preds == int(seg.target_bytes[t])).astype(np.float32)
            cnt += 1.0
        if learn:
            pop.plasticity_byte(int(seg.next_bytes[t]))
        else:
            pop.f_lag2 = pop.f_lag1
            pop.has_lag2 = pop.has_lag1
            pop.f_lag1 = pop.f_cur_last
            pop.s_lag1 = pop.s_cur_last
            pop.has_lag1 = mx.ones((pop.P,), dtype=mx.float32)
        if (t + 1) % 50 == 0:
            pop.eval_state()
    pop.eval_state()
    return corr / max(cnt, 1.0)


def _extract_oracle_kv_pairs(seg: PhaseSegment) -> tuple[np.ndarray, np.ndarray]:
    """Extract oracle-gated `(key_byte, val_byte)` pairs from `=K:V;` packets (for strong baselines)."""
    ks, vs = [], []
    seq = seg.bytes_seq
    for i in range(len(seq) - 3):
        if int(seq[i]) == BYTE_EQ and int(seq[i + 2]) == BYTE_COLON:
            ks.append(int(seq[i + 1]))
            vs.append(int(seq[i + 3]))
    return np.asarray(ks, dtype=np.int32), np.asarray(vs, dtype=np.int32)


def evaluate_v3_population(
    thetas: np.ndarray,
    gen_seed: int,
    n_ripples: int = 256,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate `[P, D_V3_GENOME]` on 6 disjoint sequential domains + Phase 7 Task 1 reversal."""
    P = thetas.shape[0]
    dna = decode_v3_genomes(thetas, embryo_noise_std=0.03, embryo_seed=gen_seed, per_individual_noise=True)
    pop = WakeSleepCortex(dna, seed=gen_seed + 17, use_sleep=True)
    ep = build_sequential_6domains_episode(seed=gen_seed + 53)

    # Sequential learning Tasks 1..6 with zero revisits and buffer-free sleep between domains
    t1_after_t1 = np.zeros(P, dtype=np.float32)
    for d_idx, tr_seg in enumerate(ep.train_phases):
        _run_pop_segment(pop, tr_seg, learn=True)
        pop.sleep_phase(n_ripples=n_ripples, dream_seed=gen_seed * 13 + d_idx)
        if d_idx == 0:
            t1_after_t1 = _run_pop_segment(pop, ep.exam_phases[0], learn=False)

    # Retained accuracy across ALL 6 domains after Task 6 + Sleep
    retained = np.stack([_run_pop_segment(pop, ex, learn=False) for ex in ep.exam_phases], axis=0)  # [6, P]
    mean_ret = retained.mean(axis=0)
    t1_ret = retained[0]

    # Phase 7: explicit contradiction / reversal of Task 1
    _run_pop_segment(pop, ep.task1_reversal_phase, learn=True)
    t1_rev = _run_pop_segment(pop, ep.task1_reversal_exam, learn=False)

    st = pop.topology_stats()
    fitness = (
        120.0 * mean_ret
        + 60.0 * t1_ret
        + 45.0 * t1_rev
        + 25.0 * np.minimum(t1_ret, t1_rev)
        - 10.0 * st["synapse_density"]
    )
    best_i = int(np.argmax(fitness))
    summary = {
        "best_fitness": float(fitness[best_i]),
        "mean_fitness": float(fitness.mean()),
        "mean_ret_best": float(mean_ret[best_i]),
        "t1_after_t1_best": float(t1_after_t1[best_i]),
        "t1_ret_best": float(t1_ret[best_i]),
        "t1_forget_best": float(t1_after_t1[best_i] - t1_ret[best_i]),
        "t1_rev_best": float(t1_rev[best_i]),
        "density_best": float(st["synapse_density"][best_i]),
    }
    return fitness.astype(np.float32), summary


def run_v3_evolution(
    results_dir: str | Path = "results",
    pop_size: int = 24,
    generations: int = 30,
    seed: int = 2027,
    log_every: int = 5,
) -> tuple[np.ndarray, list[dict]]:
    """Evolve Zygote v0.3 Wake-Sleep/Metaplasticity DNA warm-started from v0.2 seed."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    v2_seed = out / "cortex_seed_genome.npz"
    x0 = default_v3_genome(v2_seed if v2_seed.exists() else None)
    es = SepCMAES(x0=x0, sigma0=0.22, pop_size=pop_size, seed=seed)
    history: list[dict] = []

    best_score = -1e9
    best_theta = x0.copy()

    print(
        f"[v3-evolve] Device={mx.default_device()} | D_V3_GENOME={D_V3_GENOME} ({v3_genome_bytes(x0)} B) "
        f"| Pop={pop_size} | Gens={generations} | warm_start={v2_seed.exists()}"
    )
    for gen in range(generations):
        pop = es.ask()
        # Keep x0 anchored inside gen 0 so evolution cannot regress below the biological prior
        if gen == 0:
            pop[0] = x0
        fitness, summary = evaluate_v3_population(pop, gen_seed=seed + gen * 41)
        es.tell(pop, fitness)

        summary["gen"] = gen
        summary["sigma"] = float(es.sigma)
        summary["elapsed_s"] = round(time.time() - t0, 2)
        history.append(summary)

        if summary["best_fitness"] > best_score:
            best_score = summary["best_fitness"]
            best_theta = pop[int(np.argmax(fitness))].astype(np.float32).copy()

        if gen == 0 or (gen + 1) % log_every == 0 or gen == generations - 1:
            print(
                f"  Gen {gen+1:2d}/{generations} | fit={summary['best_fitness']:6.1f} (mean {summary['mean_fitness']:5.1f}) "
                f"| ret6={summary['mean_ret_best']*100:5.1f}% | T1={summary['t1_ret_best']*100:5.1f}% "
                f"(forget={summary['t1_forget_best']*100:+5.1f}%) | P7rev={summary['t1_rev_best']*100:5.1f}% "
                f"| σ={es.sigma:.3f} | {summary['elapsed_s']:.1f}s"
            )

    # Multi-seed validation among initial prior, best observed, es_best, es_mean
    cands = np.stack([x0, best_theta, es.best_theta, es.mean.astype(np.float32)], axis=0)
    val_scores = np.zeros(len(cands), dtype=np.float64)
    for vs in (9101, 9102, 9103, 9104):
        vf, _ = evaluate_v3_population(cands, gen_seed=vs)
        val_scores += vf
    val_scores /= 4.0
    win_i = int(np.argmax(val_scores))
    winner = cands[win_i]

    print(
        f"[v3-evolve] Validation scores: prior={val_scores[0]:.1f}, best_eval={val_scores[1]:.1f}, "
        f"es_best={val_scores[2]:.1f}, es_mean={val_scores[3]:.1f} -> selected idx={win_i}"
    )
    save_v3_genome(
        out / "v3_seed_genome.npz",
        winner,
        metadata={
            "d_genome": D_V3_GENOME,
            "byte_size": v3_genome_bytes(winner),
            "generations": generations,
            "pop_size": pop_size,
            "val_fitness": float(val_scores[win_i]),
        },
    )
    (out / "v3_evolution_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[v3-evolve] Saved {out / 'v3_seed_genome.npz'} ({v3_genome_bytes(winner)} B) in {time.time() - t0:.1f}s")
    return winner, history


# ---------------------------------------------------------------------------
# Fair Opponent Baselines (sharing exact same 64D receptor feature bottleneck)
# ---------------------------------------------------------------------------

class _TTTLinearBaseline:
    """Fast-weight linear delta-rule baseline over shared 64D receptor features."""

    def __init__(self, rec64: np.ndarray, lr: float = 1.2, use_oracle_gate: bool = True) -> None:
        self.rec64 = rec64.astype(np.float32)  # [256, 64]
        self.lr = float(lr)
        self.use_oracle_gate = bool(use_oracle_gate)
        self.W = np.zeros((64, VOCAB_BYTES), dtype=np.float32)

    def _step_update(self, x_feat: np.ndarray, target_b: int) -> None:
        logits = x_feat @ self.W
        logits = logits - logits.max()
        p = np.exp(logits)
        p /= p.sum() + 1e-8
        err = -p
        err[target_b] += 1.0
        self.W += self.lr * np.outer(x_feat, err)

    def train_segment(self, seg: PhaseSegment) -> None:
        if self.use_oracle_gate:
            ks, vs = _extract_oracle_kv_pairs(seg)
            for k, v in zip(ks, vs):
                self._step_update(self.rec64[int(k)], int(v))
        else:
            # Blind stream update on every (b_{t-1}, b_t) pair using lagged byte as key
            seq, nxt = seg.bytes_seq, seg.next_bytes
            for t in range(1, len(seq)):
                if seg.reset_mask[t]:
                    continue
                self._step_update(self.rec64[int(seq[t - 1])], int(nxt[t]))

    def eval_segment(self, seg: PhaseSegment) -> float:
        hits = []
        seq = seg.bytes_seq
        prev_b = 0
        for t in range(len(seq)):
            cur_b = int(seq[t])
            if seg.reset_mask[t]:
                prev_b = 0
            if seg.scored_mask[t]:
                x = self.rec64[prev_b]
                pred = int(np.argmax(x @ self.W))
                hits.append(float(pred == int(seg.target_bytes[t])))
            if not self.use_oracle_gate:
                # Stream TTT blindly updates even during unrevealed exam queries!
                self._step_update(self.rec64[prev_b], int(seg.next_bytes[t]))
            prev_b = cur_b
        return float(np.mean(hits)) if hits else 0.0


class _ReLUMLP(nn.Module):
    def __init__(self, in_dim: int = 64, hidden: int = 128, out_dim: int = VOCAB_BYTES) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = nn.relu(self.fc1(x))
        return self.fc2(h), h


class _OnlineAdamMLPBaseline:
    """2-layer ReLU-MLP trained online with Adam on oracle-gated `(rec64[K], V)` pairs."""

    def __init__(self, rec64: np.ndarray, lr: float = 0.015, hidden: int = 128, seed: int = 0) -> None:
        mx.random.seed(seed)
        self.rec64 = rec64.astype(np.float32)
        self.model = _ReLUMLP(in_dim=rec64.shape[1], hidden=hidden, out_dim=VOCAB_BYTES)
        self.opt = optim.Adam(learning_rate=lr)
        self.last_dead_frac = 0.0

        def loss_fn(model: _ReLUMLP, x: mx.array, y: mx.array) -> mx.array:
            logits, _ = model(x)
            return mx.mean(nn.losses.cross_entropy(logits, y))

        self._loss_and_grad = nn.value_and_grad(self.model, loss_fn)

    def train_segment(self, seg: PhaseSegment, n_steps: int = 8) -> None:
        ks, vs = _extract_oracle_kv_pairs(seg)
        if len(ks) == 0:
            return
        x = mx.array(self.rec64[ks])
        y = mx.array(vs)
        for _ in range(n_steps):
            _, grads = self._loss_and_grad(self.model, x, y)
            self.opt.update(self.model, grads)
            mx.eval(self.model.parameters(), self.opt.state)
        # Measure dead ReLU fraction across the batch of active regime keys
        _, h = self.model(x)
        dead = mx.mean((mx.max(h, axis=0) <= 1e-6).astype(mx.float32))
        self.last_dead_frac = float(dead.item())

    def eval_segment(self, seg: PhaseSegment) -> float:
        ks, vs = [], []
        seq = seg.bytes_seq
        prev_b = 0
        for t in range(len(seq)):
            cur_b = int(seq[t])
            if seg.reset_mask[t]:
                prev_b = 0
            if seg.scored_mask[t]:
                ks.append(prev_b)
                vs.append(int(seg.target_bytes[t]))
            prev_b = cur_b
        if not ks:
            return 0.0
        logits, _ = self.model(mx.array(self.rec64[np.asarray(ks, dtype=np.int32)]))
        preds = np.argmax(np.array(logits), axis=-1)
        return float(np.mean(preds == np.asarray(vs, dtype=np.int32)))


def _load_or_default_v3(results_dir: Path) -> tuple[np.ndarray, dict]:
    p = results_dir / "v3_seed_genome.npz"
    if p.exists():
        return load_v3_genome_compat(p)
    theta = default_v3_genome(results_dir / "cortex_seed_genome.npz")
    return theta, {"d_genome": D_V3_GENOME, "byte_size": v3_genome_bytes(theta), "source": "default_warm_start"}


def load_v3_genome_compat(path: Path) -> tuple[np.ndarray, dict]:
    data = np.load(path, allow_pickle=False)
    theta = data["theta"].astype(np.float32)
    meta = {k[5:]: data[k].tolist() for k in data.files if k.startswith("meta_")}
    return theta, meta


def run_v3_continual_benchmark(
    results_dir: str | Path = "results",
    n_seeds: int = 8,
) -> dict:
    """Benchmark 5 models on 6 disjoint sequential domains (60 keys) + Phase 7 Task 1 reversal."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, meta = _load_or_default_v3(out)
    v2_seed_path = out / "cortex_seed_genome.npz"
    theta_v2, _ = load_cortex_genome(v2_seed_path)

    model_keys = ["zygote_v3", "no_sleep", "stream_ttt", "ttt_linear", "online_adam_mlp"]
    acc_ret: dict[str, list[np.ndarray]] = {m: [] for m in model_keys}
    t1_init: dict[str, list[float]] = {m: [] for m in model_keys}
    t1_rev: dict[str, list[float]] = {m: [] for m in model_keys}

    print(f"[v3-benchmark] Running 6-domain continual benchmark ({n_seeds} seeds, 60 disjoint keys + Phase 7 reversal)...")
    for s_idx in range(n_seeds):
        seed = 7100 + s_idx * 29
        ep = build_sequential_6domains_episode(seed=seed)

        # Decode once per seed so ALL models share the exact same 64D receptor bottleneck!
        dna_ws = decode_v3_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=seed, per_individual_noise=True)
        dna_v2 = decode_cortex_genomes(theta_v2[None, :], embryo_noise_std=0.03, embryo_seed=seed, per_individual_noise=True)
        rec64_np = np.array(dna_ws.base.rec64[0])

        # 1. Zygote v0.3 (Wake-Sleep CLS)
        z_ws = WakeSleepCortex(dna_ws, seed=seed + 1, use_sleep=True)
        # 2. Zygote v0.2 (No-Sleep real baseline from cortex_seed_genome.npz)
        z_ns = BatchedCortex(dna_v2, seed=seed + 1)
        # 3. Stream Online-TTT (blind stream updates, no oracle gate)
        st_ttt = _TTTLinearBaseline(rec64_np, lr=1.2, use_oracle_gate=False)
        # 4. Oracle-Gated TTT-Linear (strong delta-rule baseline over same 64D receptors)
        or_ttt = _TTTLinearBaseline(rec64_np, lr=1.6, use_oracle_gate=True)
        # 5. Oracle-Gated Online Adam ReLU-MLP (same 64D receptors)
        adam_mlp = _OnlineAdamMLPBaseline(rec64_np, lr=0.02, hidden=128, seed=seed)

        for d_idx, tr_seg in enumerate(ep.train_phases):
            _run_pop_segment(z_ws, tr_seg, learn=True)
            z_ws.sleep_phase(n_ripples=256, dream_seed=seed * 7 + d_idx)

            _run_v2_segment(z_ns, tr_seg, learn=True)
            st_ttt.train_segment(tr_seg)
            or_ttt.train_segment(tr_seg)
            adam_mlp.train_segment(tr_seg, n_steps=10)

            if d_idx == 0:
                t1_init["zygote_v3"].append(float(_run_pop_segment(z_ws, ep.exam_phases[0], learn=False)[0]))
                t1_init["no_sleep"].append(float(_run_v2_segment(z_ns, ep.exam_phases[0], learn=False)[0]))
                t1_init["stream_ttt"].append(st_ttt.eval_segment(ep.exam_phases[0]))
                t1_init["ttt_linear"].append(or_ttt.eval_segment(ep.exam_phases[0]))
                t1_init["online_adam_mlp"].append(adam_mlp.eval_segment(ep.exam_phases[0]))

        # Exam across all 6 domains after Task 6 + Sleep (no learning during exam!)
        acc_ret["zygote_v3"].append(np.array([_run_pop_segment(z_ws, ex, learn=False)[0] for ex in ep.exam_phases]))
        acc_ret["no_sleep"].append(np.array([_run_v2_segment(z_ns, ex, learn=False)[0] for ex in ep.exam_phases]))
        acc_ret["stream_ttt"].append(np.array([st_ttt.eval_segment(ex) for ex in ep.exam_phases]))
        acc_ret["ttt_linear"].append(np.array([or_ttt.eval_segment(ex) for ex in ep.exam_phases]))
        acc_ret["online_adam_mlp"].append(np.array([adam_mlp.eval_segment(ex) for ex in ep.exam_phases]))

        # Phase 7: explicit Task 1 contradiction reversal
        _run_pop_segment(z_ws, ep.task1_reversal_phase, learn=True)
        t1_rev["zygote_v3"].append(float(_run_pop_segment(z_ws, ep.task1_reversal_exam, learn=False)[0]))

        _run_v2_segment(z_ns, ep.task1_reversal_phase, learn=True)
        t1_rev["no_sleep"].append(float(_run_v2_segment(z_ns, ep.task1_reversal_exam, learn=False)[0]))

        st_ttt.train_segment(ep.task1_reversal_phase)
        t1_rev["stream_ttt"].append(st_ttt.eval_segment(ep.task1_reversal_exam))

        or_ttt.train_segment(ep.task1_reversal_phase)
        t1_rev["ttt_linear"].append(or_ttt.eval_segment(ep.task1_reversal_exam))

        adam_mlp.train_segment(ep.task1_reversal_phase, n_steps=10)
        t1_rev["online_adam_mlp"].append(adam_mlp.eval_segment(ep.task1_reversal_exam))

    models_out: dict[str, dict] = {}
    for m in model_keys:
        mat = np.stack(acc_ret[m], axis=0)  # [n_seeds, 6]
        task_means = mat.mean(axis=0)
        t1_i = float(np.mean(t1_init[m]))
        t1_r = float(task_means[0])
        models_out[m] = {
            "task_labels": DOMAIN_NAMES,
            "task_retained_acc": [round(float(x), 4) for x in task_means],
            "mean_retained_acc": round(float(task_means.mean()), 4),
            "task1_after_task1": round(t1_i, 4),
            "task1_forgetting": round(float(t1_i - t1_r), 4),
            "phase7_t1_reversal_acc": round(float(np.mean(t1_rev[m])), 4),
        }
        print(
            f"  {m:16s} | mean6={task_means.mean()*100:5.1f}% | "
            f"T1={t1_r*100:5.1f}% (forget={ (t1_i - t1_r)*100:+5.1f}%) | "
            f"P7rev={np.mean(t1_rev[m])*100:5.1f}% | "
            f"tasks={[round(float(x)*100, 1) for x in task_means]}"
        )

    return {
        "n_seeds": n_seeds,
        "n_domains": 6,
        "keys_per_domain": 10,
        "total_distinct_keys": 60,
        "task_labels": DOMAIN_NAMES,
        "genome_meta": meta,
        "models": models_out,
    }


def run_v3_sutton_marathon(
    results_dir: str | Path = "results",
    n_regimes: int = 150,
    n_seeds: int = 4,
    turnover_rate: float = 0.03,
) -> dict:
    """Dohare & Sutton (*Nature* 2024) 150-regime loss-of-plasticity marathon."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, _ = _load_or_default_v3(out)

    z_curves = np.zeros((n_seeds, n_regimes), dtype=np.float32)
    a_curves = np.zeros((n_seeds, n_regimes), dtype=np.float32)
    a_dead = np.zeros((n_seeds, n_regimes), dtype=np.float32)
    st_curves = np.zeros((n_seeds, n_regimes), dtype=np.float32)

    print(f"[v3-marathon] Running {n_regimes}-regime Sutton Loss-of-Plasticity Marathon ({n_seeds} seeds)...")
    t0 = time.time()
    for s_idx in range(n_seeds):
        seed = 8200 + s_idx * 37
        regimes = build_sutton_marathon_regimes(n_regimes=n_regimes, n_keys=12, exposure_passes=2, seed=seed)
        dna = decode_v3_genomes(theta[None, :], embryo_noise_std=0.03, embryo_seed=seed, per_individual_noise=True)
        rec64_np = np.array(dna.base.rec64[0])

        z_org = WakeSleepCortex(dna, seed=seed + 5, use_sleep=True)
        adam_mlp = _OnlineAdamMLPBaseline(rec64_np, lr=0.025, hidden=128, seed=seed)
        st_ttt = _TTTLinearBaseline(rec64_np, lr=1.2, use_oracle_gate=False)

        for r_idx, reg in enumerate(regimes):
            # Zygote v0.3: wake learning -> exam -> sleep homeostasis -> 3% metabolic turnover
            _run_pop_segment(z_org, reg.train_seg, learn=True)
            z_curves[s_idx, r_idx] = float(_run_pop_segment(z_org, reg.exam_seg, learn=False)[0])
            z_org.sleep_phase(n_ripples=256, dream_seed=seed * 31 + r_idx)
            if (r_idx + 1) < n_regimes:
                z_org.metabolic_turnover(turnover_rate=turnover_rate)

            # Online Adam ReLU-MLP (30 steps per regime, realistic online gradient adaptation)
            adam_mlp.train_segment(reg.train_seg, n_steps=30)
            a_curves[s_idx, r_idx] = adam_mlp.eval_segment(reg.exam_seg)
            a_dead[s_idx, r_idx] = adam_mlp.last_dead_frac

            # Stream Online-TTT (blind stream updates)
            st_ttt.train_segment(reg.train_seg)
            st_curves[s_idx, r_idx] = st_ttt.eval_segment(reg.exam_seg)

        print(
            f"  Seed {s_idx+1}/{n_seeds} | Zygote R1..5={z_curves[s_idx,:5].mean()*100:5.1f}% -> R130..150={z_curves[s_idx,-21:].mean()*100:5.1f}% "
            f"| AdamMLP R1..5={a_curves[s_idx,:5].mean()*100:5.1f}% -> R130..150={a_curves[s_idx,-21:].mean()*100:5.1f}% (dead={a_dead[s_idx,-21:].mean()*100:5.1f}%) "
            f"| StreamTTT R130..150={st_curves[s_idx,-21:].mean()*100:5.1f}% | {time.time()-t0:.1f}s"
        )

    def _summarize(curve: np.ndarray, dead: np.ndarray | None = None) -> dict:
        mean_c = curve.mean(axis=0)
        d_out = {
            "acc_curve": [round(float(x), 4) for x in mean_c],
            "early_mean": round(float(mean_c[:10].mean()), 4),
            "mid_mean": round(float(mean_c[65:85].mean()), 4),
            "late_mean": round(float(mean_c[-21:].mean()), 4),
        }
        if dead is not None:
            mean_d = dead.mean(axis=0)
            d_out["dead_relu_curve"] = [round(float(x), 4) for x in mean_d]
            d_out["dead_relu_late"] = round(float(mean_d[-21:].mean()), 4)
        return d_out

    return {
        "n_regimes": n_regimes,
        "n_seeds": n_seeds,
        "turnover_rate": turnover_rate,
        "regime_indices": list(range(1, n_regimes + 1)),
        "models": {
            "zygote_v3": _summarize(z_curves),
            "online_adam_mlp": _summarize(a_curves, a_dead),
            "stream_ttt": _summarize(st_curves),
        },
    }


def save_v3_metrics(
    results_dir: str | Path = "results",
    continual: dict | None = None,
    marathon: dict | None = None,
) -> Path:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "v3_metrics.json"
    payload: dict = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload["d_genome"] = D_V3_GENOME
    payload["genome_bytes"] = D_V3_GENOME * 4
    if continual is not None:
        payload["continual_benchmark"] = continual
        plot_v3_continual(continual, out / "v3_wake_sleep_continual.png")
    if marathon is not None:
        payload["sutton_marathon"] = marathon
        plot_v3_sutton_marathon(marathon, out / "v3_sutton_marathon.png")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
