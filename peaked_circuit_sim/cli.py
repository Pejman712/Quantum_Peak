"""Command-line interface for the peaked-circuit benchmark and solvers.

Installed as ``peaked-sim``. Subcommands:

* ``bench``      -- gate-vs-tensor-network benchmark for one circuit (the per-circuit worker).
* ``unswap``     -- MPO iterative-cancellation + unswapping solve for one circuit.
* ``climb``      -- run a worker over a whole dataset, each circuit subprocess-isolated + capped.
* ``report``     -- aggregate per-circuit JSONs into comparison tables.
* ``multiblock`` -- multi-inner-point cancellation experiment, validated against known answers.

The single-circuit workers (``bench`` / ``unswap``) are what ``climb`` spawns per circuit, so they
are runnable standalone too.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import __version__
from .bench import compression as bc
from .bench import report, runner
from .bench.data import default_answers_dir, default_qasm_dir, ordered_files


def cmd_bench(args: argparse.Namespace) -> None:
    """Run the single-circuit gate-vs-tensor-network benchmark.

    Args:
        args (argparse.Namespace): Parsed CLI arguments (``qasm``, ``out``, ``soft_budget``, ``mode``).

    Returns:
        None.
    """
    runner.bench_worker(args.qasm, args.out, soft_budget=args.soft_budget, mode=args.mode)


def cmd_unswap(args: argparse.Namespace) -> None:
    """Run the single-circuit MPO unswapping solve.

    Args:
        args (argparse.Namespace): Parsed CLI arguments (``qasm``, ``out``, and unswap knobs).

    Returns:
        None.
    """
    answers_dir = str(args.answers_dir) if args.answers_dir else None
    runner.unswap_worker(
        args.qasm,
        args.out,
        max_bond=args.max_bond,
        cutoff=args.cutoff,
        unswap_threshold=args.unswap_threshold,
        max_its=args.max_its,
        seed=args.seed,
        shots=args.shots,
        answers_dir=answers_dir,
    )


def cmd_climb(args: argparse.Namespace) -> None:
    """Run a worker over the whole dataset, simplest-first, each circuit subprocess-capped.

    Args:
        args (argparse.Namespace): Parsed CLI arguments (data/results dirs, method, caps, parallelism).

    Returns:
        None.
    """
    runner.climb(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        method=args.method,
        per_file=args.per_file,
        max_qubits=args.max_qubits,
        parallel=args.parallel,
        workers=args.workers,
        mode=args.mode,
    )


def cmd_report(args: argparse.Namespace) -> None:
    """Print the per-circuit comparison tables (per-dir summary or consolidated master table).

    Args:
        args (argparse.Namespace): Parsed CLI arguments (``results_dir``, ``unswap_dir``,
            ``consolidated``).

    Returns:
        None.
    """
    if args.consolidated:
        report.print_consolidated(Path(args.results_dir), Path(args.unswap_dir))
    else:
        report.print_summary(Path(args.results_dir))


def cmd_multiblock(args: argparse.Namespace) -> None:
    """Run the multi-block cancellation experiment across block counts, validated against answers.

    Args:
        args (argparse.Namespace): Parsed CLI arguments (data/answers dirs, caps, block counts).

    Returns:
        None.
    """
    answers = bc.load_answers(str(args.answers_dir))
    files = [
        (d, p, nq)
        for d, p, nq in ordered_files(Path(args.data_dir))
        if nq <= args.max_qubits and p.stem in answers
    ]
    blocks = [int(x) for x in args.blocks.split(",")]

    print(f"{'circuit':16} {'nq':>3} | " + " | ".join(f"nb={b}: ok/maxbond/t" for b in blocks), flush=True)
    print("-" * (24 + 26 * len(blocks)), flush=True)
    for _diff, path, nq in files:
        qc = bc.load_circuit(str(path))
        ans = answers[path.stem]
        cells: list[str] = []
        for nb in blocks:
            t0 = time.perf_counter()
            status, r = bc.run_bounded(
                bc.multi_block_compression, (qc, nb, args.max_bond, 1e-8, ans), timeout=120.0
            )
            if status == "ok" and isinstance(r, dict):
                ok = {True: "Y", False: "N", None: "?"}[r["peak_correct"]]
                sat = "*" if r["saturated"] else ""
                cells.append(f"{ok} {r['max_state_bond']}{sat} {r['seconds']:.0f}s")
            elif status == "timeout":
                cells.append(f"timeout {time.perf_counter() - t0:.0f}s")
            else:
                cells.append(f"ERR {str(r)[:18]}")
        print(f"{path.stem:16} {nq:>3} | " + " | ".join(f"{c:>22}" for c in cells), flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``peaked-sim`` argument parser.

    Args:
        None.

    Returns:
        argparse.ArgumentParser: The configured top-level parser with all subcommands.
    """
    p = argparse.ArgumentParser(prog="peaked-sim", description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=f"peaked-circuit-simulation {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bench", help="benchmark one circuit (gate-level + tensor-network)")
    b.add_argument("qasm")
    b.add_argument("out")
    b.add_argument("--soft-budget", type=float, default=runner.SOFT_BUDGET_DEFAULT)
    b.add_argument("--mode", choices=["full", "gate"], default="full")
    b.set_defaults(func=cmd_bench)

    u = sub.add_parser("unswap", help="MPO unswapping solve for one circuit")
    u.add_argument("qasm")
    u.add_argument("out")
    u.add_argument("--max-bond", type=int, default=1024)
    u.add_argument("--cutoff", type=float, default=0.002)
    u.add_argument("--unswap-threshold", type=float, default=1e5)
    u.add_argument("--max-its", type=int, default=20)
    u.add_argument("--seed", type=int, default=123)
    u.add_argument("--shots", type=int, default=200)
    u.add_argument(
        "--answers-dir",
        default=str(default_answers_dir()),
        help="dir of *_bitstrings.csv to set peak_correct (empty string to disable)",
    )
    u.set_defaults(func=cmd_unswap)

    c = sub.add_parser("climb", help="run a worker over the whole dataset, simplest first")
    c.add_argument("--method", choices=["bench", "unswap"], default="bench")
    c.add_argument("--data-dir", default=str(default_qasm_dir()))
    c.add_argument("--results-dir", default="bench_results")
    c.add_argument("--per-file", type=float, default=600.0, help="hard wall-clock cap per circuit (s)")
    c.add_argument("--max-qubits", type=int, default=None)
    c.add_argument("--parallel", action="store_true")
    c.add_argument("--workers", type=int, default=5)
    c.add_argument("--mode", choices=["full", "gate"], default="full")
    c.set_defaults(func=cmd_climb)

    r = sub.add_parser("report", help="aggregate per-circuit JSONs into comparison tables")
    r.add_argument("--results-dir", default="bench_results")
    r.add_argument("--unswap-dir", default="bench_results_unswap")
    r.add_argument("--consolidated", action="store_true", help="print the merged gate+unswap master table")
    r.set_defaults(func=cmd_report)

    m = sub.add_parser("multiblock", help="multi-block cancellation experiment vs known answers")
    m.add_argument("--data-dir", default=str(default_qasm_dir()))
    m.add_argument("--answers-dir", default=str(default_answers_dir()))
    m.add_argument("--max-qubits", type=int, default=24)
    m.add_argument("--max-bond", type=int, default=128)
    m.add_argument("--blocks", default="1,3,6", help="comma-separated block counts to compare")
    m.set_defaults(func=cmd_multiblock)

    return p


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the selected subcommand.

    Args:
        argv (list[str] | None): Argument list (defaults to ``sys.argv[1:]`` when ``None``).

    Returns:
        None.
    """
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
