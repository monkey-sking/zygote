"""CLI entrypoint: `zygote evolve|twins|benchmark|all`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .cortex_evolution import run_cortex_evolution
from .cortex_experiments import run_cortex_benchmark, run_cortex_twins, save_cortex_metrics
from .evolution import run_evolution
from .experiments import run_benchmark, run_twins, save_metrics_json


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


if __name__ == "__main__":
    main()
