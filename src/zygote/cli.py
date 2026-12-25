"""CLI entrypoint: `zygote evolve|twins|benchmark|all`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .cortex_evolution import run_cortex_evolution
from .cortex_experiments import run_cortex_benchmark, run_cortex_twins, save_cortex_metrics
from .evolution import run_evolution
from .experiments import run_benchmark, run_twins, save_metrics_json
from .v3_experiments import (
    run_v3_continual_benchmark,
    run_v3_evolution,
    run_v3_sutton_marathon,
    save_v3_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="zygote", description="Zygote bio-developmental neural architecture (MLX)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("evolve", help="Evolve v0.1 pluripotent DNA seed across dual habitats")
    p_ev.add_argument("--results-dir", type=str, default="results")
    p_ev.add_argument("--pop-size", type=int, default=64)
    p_ev.add_argument("--generations", type=int, default=140)
    p_ev.add_argument("--seed", type=int, default=42)

    p_bm = sub.add_parser("benchmark", help="Benchmark v0.1 Zygote vs frozen MiniTransformer & StaticRNN")
    p_bm.add_argument("--results-dir", type=str, default="results")
    p_bm.add_argument("--seeds", type=int, default=10)

    p_tw = sub.add_parser("twins", help="Run v0.1 identical-DNA twin differentiation and cross-habitat swap")
    p_tw.add_argument("--results-dir", type=str, default="results")
    p_tw.add_argument("--pairs", type=int, default=16)
    p_tw.add_argument("--dev-steps", type=int, default=400)

    p_all = sub.add_parser("all", help="Run v0.1 evolve -> benchmark -> twins pipeline")
    p_all.add_argument("--results-dir", type=str, default="results")
    p_all.add_argument("--pop-size", type=int, default=64)
    p_all.add_argument("--generations", type=int, default=140)
    p_all.add_argument("--seed", type=int, default=42)

    # v0.2 microcolumnar cortex (256-byte streams)
    p_cev = sub.add_parser("cortex-evolve", help="Evolve v0.2 microcolumnar DNA seed on dual 256-byte habitats")
    p_cev.add_argument("--results-dir", type=str, default="results")
    p_cev.add_argument("--pop-size", type=int, default=36)
    p_cev.add_argument("--generations", type=int, default=75)
    p_cev.add_argument("--seed", type=int, default=2026)

    p_cbm = sub.add_parser("cortex-benchmark", help="Benchmark v0.2 vs iso-parameter ByteTransformer & ByteGRU")
    p_cbm.add_argument("--results-dir", type=str, default="results")
    p_cbm.add_argument("--seeds", type=int, default=8)

    p_ctw = sub.add_parser("cortex-twins", help="Run v0.2 identical-DNA 24-microcolumn twin differentiation")
    p_ctw.add_argument("--results-dir", type=str, default="results")
    p_ctw.add_argument("--pairs", type=int, default=16)

    p_call = sub.add_parser("cortex-all", help="Run v0.2 cortex-evolve -> cortex-benchmark -> cortex-twins")
    p_call.add_argument("--results-dir", type=str, default="results")
    p_call.add_argument("--pop-size", type=int, default=36)
    p_call.add_argument("--generations", type=int, default=75)
    p_call.add_argument("--seed", type=int, default=2026)

    # v0.3 Wake-Sleep CLS & 150-regime Sutton Marathon
    p_v3e = sub.add_parser("v3-evolve", help="Evolve v0.3 Wake-Sleep/Metaplasticity DNA (<1 KB)")
    p_v3e.add_argument("--results-dir", type=str, default="results")
    p_v3e.add_argument("--pop-size", type=int, default=24)
    p_v3e.add_argument("--generations", type=int, default=30)
    p_v3e.add_argument("--seed", type=int, default=2027)

    p_v3b = sub.add_parser("v3-benchmark", help="Run v0.3 6-domain continual benchmark + Phase 7 reversal")
    p_v3b.add_argument("--results-dir", type=str, default="results")
    p_v3b.add_argument("--seeds", type=int, default=8)

    p_v3m = sub.add_parser("v3-marathon", help="Run v0.3 150-regime Sutton loss-of-plasticity marathon")
    p_v3m.add_argument("--results-dir", type=str, default="results")
    p_v3m.add_argument("--regimes", type=int, default=150)
    p_v3m.add_argument("--seeds", type=int, default=4)

    p_v3a = sub.add_parser("v3-all", help="Run v0.3 v3-evolve -> v3-benchmark -> v3-marathon")
    p_v3a.add_argument("--results-dir", type=str, default="results")
    p_v3a.add_argument("--pop-size", type=int, default=24)
    p_v3a.add_argument("--generations", type=int, default=30)
    p_v3a.add_argument("--seed", type=int, default=2027)
    p_v3a.add_argument("--regimes", type=int, default=150)
    p_v3a.add_argument("--seeds", type=int, default=8)
    p_v3a.add_argument("--marathon-seeds", type=int, default=4)

    # v0.4 hardware block sparsity (`COL_DIM=32`) & real local LLM / RAG showdown
    p_v4sp = sub.add_parser("v4-sparse", help="Benchmark v0.4 COL_DIM=32 mx.block_masked_mm on MLX GPU")
    p_v4sp.add_argument("--out", type=str, default="results/v4_sparse_bench.json")

    p_v4sd = sub.add_parser("v4-showdown", help="Run v0.4 Qwen3-4B living sidecar vs RAG & Summary showdown")
    p_v4sd.add_argument("--results-dir", type=str, default="results")
    p_v4sd.add_argument("--eval-queries", type=int, default=100)
    p_v4sd.add_argument("--lme-items", type=int, default=20)

    # v0.5 native COL_DIM=32 block-sparse cortex scaling, 2-hop world & 120-regime control
    p_v5 = sub.add_parser("v5-all", help="Run v0.5 scaling law (N=512..4096), 2-hop world & 120-regime control")
    p_v5.add_argument("--results-dir", type=str, default="results")
    p_v5.add_argument("--n-chains", type=int, default=100)
    p_v5.add_argument("--n-regimes", type=int, default=120)

    # v0.6 zero-loophole evolutionary discovery of local plasticity laws
    p_v6 = sub.add_parser("v6-all", help="Run v0.6 evolutionary plasticity law discovery + held-out/OOD eval")
    p_v6.add_argument("--results-dir", type=str, default="results")
    p_v6.add_argument("--graph-pop", type=int, default=16)
    p_v6.add_argument("--graph-gens", type=int, default=22)
    p_v6.add_argument("--ctrl-pop", type=int, default=20)
    p_v6.add_argument("--ctrl-gens", type=int, default=28)

    # v0.7 bounded OOD graph law, real Lagrangian 2-link arm & real multi-domain byte stream
    p_v7 = sub.add_parser("v7-all", help="Run v0.7 bounded graph law, real 2-link arm & real byte stream")
    p_v7.add_argument("--results-dir", type=str, default="results")
    p_v7.add_argument("--graph-pop", type=int, default=16)
    p_v7.add_argument("--graph-gens", type=int, default=20)
    p_v7.add_argument("--arm-pop", type=int, default=18)
    p_v7.add_argument("--arm-gens", type=int, default=24)

    # v0.8 ZygoteSeq multi-timescale block-sparse sequence model
    p_v8 = sub.add_parser("v8-all", help="Run v0.8 ZygoteSeq evolution, Eval A & Eval B")
    p_v8.add_argument("--results-dir", type=str, default="results")
    p_v8.add_argument("--evo-pop", type=int, default=12)
    p_v8.add_argument("--evo-gens", type=int, default=10)
    p_v8.add_argument("--seg-len", type=int, default=1536)

    # v0.9 Zygote-Evolve symbolic program discovery engine
    p_v9 = sub.add_parser("v9-all", help="Run v0.9 Zygote-Evolve symbolic search & public benchmarks")
    p_v9.add_argument("--results-dir", type=str, default="results")
    p_v9.add_argument("--cache-dir", type=str, default="data/v9_cache")
    p_v9.add_argument("--rounds", type=int, default=5)
    p_v9.add_argument("--no-gemini", action="store_true")

    args = parser.parse_args()
    out = Path(args.results_dir)

    if args.cmd == "evolve":
        run_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
    elif args.cmd == "benchmark":
        bm = run_benchmark(results_dir=out, n_seeds=args.seeds)
        save_metrics_json(out, benchmark=bm)
    elif args.cmd == "twins":
        tw = run_twins(results_dir=out, n_pairs=args.pairs, dev_steps=args.dev_steps)
        save_metrics_json(out, twins=tw)
    elif args.cmd == "all":
        run_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
        bm = run_benchmark(results_dir=out, n_seeds=10)
        tw = run_twins(results_dir=out, n_pairs=16, dev_steps=400)
        metrics_path = save_metrics_json(out, benchmark=bm, twins=tw)
        print(f"[zygote] All complete -> {metrics_path}")
    elif args.cmd == "cortex-evolve":
        run_cortex_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
    elif args.cmd == "cortex-benchmark":
        cbm = run_cortex_benchmark(results_dir=out, n_seeds=args.seeds)
        save_cortex_metrics(out, benchmark=cbm)
    elif args.cmd == "cortex-twins":
        ctw = run_cortex_twins(results_dir=out, n_pairs=args.pairs)
        save_cortex_metrics(out, twins=ctw)
    elif args.cmd == "cortex-all":
        run_cortex_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
        cbm = run_cortex_benchmark(results_dir=out, n_seeds=8)
        ctw = run_cortex_twins(results_dir=out, n_pairs=16)
        metrics_path = save_cortex_metrics(out, benchmark=cbm, twins=ctw)
        print(f"[zygote] v0.2 cortex-all complete -> {metrics_path}")
    elif args.cmd == "v3-evolve":
        run_v3_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
    elif args.cmd == "v3-benchmark":
        cb = run_v3_continual_benchmark(results_dir=out, n_seeds=args.seeds)
        save_v3_metrics(out, continual=cb)
    elif args.cmd == "v3-marathon":
        sm = run_v3_sutton_marathon(results_dir=out, n_regimes=args.regimes, n_seeds=args.seeds)
        save_v3_metrics(out, marathon=sm)
    elif args.cmd == "v3-all":
        run_v3_evolution(results_dir=out, pop_size=args.pop_size, generations=args.generations, seed=args.seed)
        cb = run_v3_continual_benchmark(results_dir=out, n_seeds=args.seeds)
        sm = run_v3_sutton_marathon(results_dir=out, n_regimes=args.regimes, n_seeds=args.marathon_seeds)
        metrics_path = save_v3_metrics(out, continual=cb, marathon=sm)
        print(f"[zygote] v0.3 v3-all complete -> {metrics_path}")
    elif args.cmd == "v4-sparse":
        from .v4_sparse_kernel import main as v4_sparse_main

        v4_sparse_main(["--out", str(args.out)])
    elif args.cmd == "v4-showdown":
        from .v4_showdown import main as v4_showdown_main

        v4_showdown_main(
            [
                "--results-dir",
                str(args.results_dir),
                "--eval-queries",
                str(args.eval_queries),
                "--lme-items",
                str(args.lme_items),
            ]
        )
    elif args.cmd == "v5-all":
        from .v5_experiments import main as v5_main

        v5_main(
            [
                "--results-dir",
                str(args.results_dir),
                "--n-chains",
                str(args.n_chains),
                "--n-regimes",
                str(args.n_regimes),
            ]
        )
    elif args.cmd == "v6-all":
        from .v6_evolved_plasticity import main as v6_main

        v6_main(
            [
                "--results-dir",
                str(args.results_dir),
                "--graph-pop",
                str(args.graph_pop),
                "--graph-gens",
                str(args.graph_gens),
                "--ctrl-pop",
                str(args.ctrl_pop),
                "--ctrl-gens",
                str(args.ctrl_gens),
            ]
        )
    elif args.cmd == "v7-all":
        from .v7_runner import main as v7_main

        v7_main(
            [
                "--results-dir",
                str(args.results_dir),
                "--graph-pop",
                str(args.graph_pop),
                "--graph-gens",
                str(args.graph_gens),
                "--arm-pop",
                str(args.arm_pop),
                "--arm-gens",
                str(args.arm_gens),
            ]
        )
    elif args.cmd == "v8-all":
        from .v8_runner import main as v8_main

        v8_main(
            [
                "--results-dir",
                str(args.results_dir),
                "--evo-pop",
                str(args.evo_pop),
                "--evo-gens",
                str(args.evo_gens),
                "--seg-len",
                str(args.seg_len),
            ]
        )
    elif args.cmd == "v9-all":
        from .v9_evolve import main as v9_main

        argv9 = [
            "--results-dir",
            str(args.results_dir),
            "--cache-dir",
            str(args.cache_dir),
            "--rounds",
            str(args.rounds),
        ]
        if args.no_gemini:
            argv9.append("--no-gemini")
        v9_main(argv9)


if __name__ == "__main__":
    main()
