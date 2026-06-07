"""Single-circuit workers and the multi-circuit climb driver.

Consolidates the old ``run_bench.py`` / ``run_unswap.py`` workers and the
``run_all.py`` / ``run_gate_sweep.py`` / ``run_unswap.py`` climb loops into one place:

* :func:`bench_worker` -- the full gate-vs-tensor-network benchmark for one circuit.
* :func:`unswap_worker` -- the MPO iterative-cancellation + unswapping method for one circuit.
* :func:`climb` -- run a worker over a whole tier/dataset, each circuit in its own subprocess
  (via the ``peaked-sim`` CLI) with a hard wall-clock cap so a runaway circuit is killed and the
  climb skips on. Sequential or thread-parallel.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from qiskit import QuantumCircuit

from . import compression as bc
from .data import ordered_files

# Bench-worker time budgets (seconds); mirrors the original run_bench.py tuning.
SOFT_BUDGET_DEFAULT = 560.0
QCEC_TOTAL_BUDGET = 150.0
QCEC_PER_CHECK_MAX = 90.0
PYZX_TIMEOUT = 150.0
PYZX_QCEC_MAX = 30.0
TNO_TIMEOUT = 30.0
TNO_MAX_QUBITS = 16


def save_json(obj: object, path: Path | str) -> None:
    """Write an object to disk as indented UTF-8 JSON.

    Args:
        obj (object): A JSON-serialisable value.
        path (Path | str): Output file path.

    Returns:
        None.
    """
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def bench_worker(
    qasm_path: str,
    out_path: str,
    soft_budget: float = SOFT_BUDGET_DEFAULT,
    mode: str = "full",
) -> dict[str, object]:
    """Run the single-circuit gate-vs-tensor-network benchmark, saving incrementally.

    Stages run reliability-and-value-first and each is saved to ``out_path`` as it completes,
    so a hard wall-clock kill still leaves the headline data on disk: original metrics; qiskit
    transpile L1/2/3 + QCEC equivalence; PyZX reduction + QCEC; TNO contraction (<= 16 qubits);
    low-bond MPS distillation (last, unbounded). A prior JSON at ``out_path`` is reused
    incrementally (``gate`` mode preserves prior tensor-network data).

    Args:
        qasm_path (str): Input ``.qasm`` path.
        out_path (str): Output JSON path.
        soft_budget (float): Informational soft budget in seconds (the hard cap is the climb's
            subprocess timeout).
        mode (str): ``"full"`` runs the tensor-network simulation stages; ``"gate"`` skips them.

    Returns:
        dict[str, object]: The accumulated result record (also written to ``out_path``).
    """
    run_tn = mode != "gate"
    pyzx_timeout = PYZX_TIMEOUT if run_tn else 60.0
    pyzx_qcec_max = PYZX_QCEC_MAX if run_tn else 15.0

    prior_stages: dict[str, Any] = {}
    prior_verif: dict[str, Any] = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as fh:
                prior = json.load(fh)
            prior_stages = prior.get("stages", {})
            prior_verif = prior.get("verification", {})
        except Exception:  # noqa: BLE001 - missing/partial prior file is fine
            prior_stages, prior_verif = {}, {}
    prior_tn = prior_stages

    def _reusable(stage: object) -> bool:
        return isinstance(stage, dict) and "skipped" not in stage

    t0 = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - t0

    result: dict[str, Any] = {"qasm_path": qasm_path, "mode": mode, "stages": {}}
    stages: dict[str, Any] = result["stages"]

    # --- 1. original ---
    original = bc.strip_measurements(bc.load_circuit(qasm_path))
    orig_metrics = bc.circuit_metrics(original)
    result["original"] = {**orig_metrics, "raw_ops": {k: int(v) for k, v in original.count_ops().items()}}
    save_json(result, out_path)
    print(
        f"[orig] n={orig_metrics['n_qubits']} 1q={orig_metrics['gates_1q']} "
        f"2q={orig_metrics['gates_2q']} depth={orig_metrics['depth']}",
        flush=True,
    )

    compressed: dict[str, QuantumCircuit] = {}

    # --- 2. qiskit transpile levels 1/2/3 ---
    for level in (1, 2, 3):
        name = f"qiskit_L{level}"
        try:
            ts = time.perf_counter()
            qc_t = bc.transpile_circuit(original, level=level)
            m = bc.circuit_metrics(qc_t)
            stages[name] = {**m, **bc.compression_ratio(orig_metrics, m), "seconds": time.perf_counter() - ts}
            compressed[name] = qc_t
            print(
                f"[{name}] 1q={m['gates_1q']} 2q={m['gates_2q']} depth={m['depth']} "
                f"({stages[name]['seconds']:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            stages[name] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            print(f"[{name}] ERROR {exc}", flush=True)
        save_json(result, out_path)

    # --- 3. QCEC verify the transpiled circuits ---
    verifications: dict[str, Any] = {}
    result["verification"] = verifications

    def verify(name: str, qc_c: QuantumCircuit, budget_left: float) -> float:
        if budget_left < 10:
            verifications[name] = {"skipped": "qcec budget exhausted"}
            save_json(result, out_path)
            return 0.0
        vt = min(QCEC_PER_CHECK_MAX, budget_left)
        try:
            print(f"[verify {name}] running (timeout {vt:.0f}s)...", flush=True)
            v = bc.verify_equivalent(original, qc_c, timeout=vt)
            verifications[name] = v
            print(f"[verify {name}] {v['criterion']} eq={v['equivalent']} ({v['seconds']:.1f}s)", flush=True)
            save_json(result, out_path)
            return float(v["seconds"])  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            verifications[name] = {"error": f"{type(exc).__name__}: {exc}"}
            save_json(result, out_path)
            return 0.0

    qcec_left = QCEC_TOTAL_BUDGET
    for name in ("qiskit_L1", "qiskit_L2", "qiskit_L3"):
        if name not in compressed:
            continue
        if _reusable(prior_verif.get(name)):
            verifications[name] = prior_verif[name]
            print(f"[verify {name}] reused prior ({prior_verif[name].get('criterion')})", flush=True)
            save_json(result, out_path)
        else:
            qcec_left -= verify(name, compressed[name], qcec_left)

    # --- 4. PyZX (bounded subprocess; reuse a valid prior result) ---
    if _reusable(prior_stages.get("pyzx")):
        stages["pyzx"] = prior_stages["pyzx"]
        if _reusable(prior_verif.get("pyzx")):
            verifications["pyzx"] = prior_verif["pyzx"]
        print(f"[pyzx] reused prior result (2q={stages['pyzx'].get('gates_2q')})", flush=True)
        save_json(result, out_path)
    else:
        print(f"[pyzx] running (timeout {pyzx_timeout:.0f}s)...", flush=True)
        pts = time.perf_counter()
        status, val = bc.run_bounded(bc.pyzx_optimize, (original,), pyzx_timeout)
        if status == "ok" and isinstance(val, QuantumCircuit):
            m = bc.circuit_metrics(val)
            stages["pyzx"] = {
                **m,
                **bc.compression_ratio(orig_metrics, m),
                "seconds": time.perf_counter() - pts,
            }
            compressed["pyzx"] = val
            print(
                f"[pyzx] 1q={m['gates_1q']} 2q={m['gates_2q']} depth={m['depth']} "
                f"({stages['pyzx']['seconds']:.1f}s)",
                flush=True,
            )
        else:
            stages["pyzx"] = {
                "status": status,
                "detail": val if status != "ok" else "bad-return",
                "seconds": time.perf_counter() - pts,
            }
            print(f"[pyzx] {status} ({stages['pyzx']['seconds']:.1f}s)", flush=True)
        save_json(result, out_path)

    # --- 5. QCEC verify PyZX (tight cap) ---
    if "pyzx" in compressed:
        verify("pyzx", compressed["pyzx"], min(pyzx_qcec_max, max(0.0, qcec_left)))

    # --- 6. TNO contraction (bounded; small circuits only) ---
    nq = int(orig_metrics["n_qubits"])
    if not run_tn:
        stages["tno_compression"] = prior_tn.get("tno_compression", {"skipped": "gate-only mode"})
        save_json(result, out_path)
    elif nq <= TNO_MAX_QUBITS:
        print(f"[tno] running (timeout {TNO_TIMEOUT:.0f}s)...", flush=True)
        tts = time.perf_counter()
        status, val = bc.run_bounded(bc.tno_compression, (original,), TNO_TIMEOUT)
        if status == "ok" and isinstance(val, dict):
            stages["tno_compression"] = val
            print(
                f"[tno] max_bond={val['max_bond']} (cap {val['max_bond_cap']}, "
                f"sat={val['saturated']}) elems={val['total_elems']} ({val['seconds']:.1f}s)",
                flush=True,
            )
        else:
            stages["tno_compression"] = {
                "status": status,
                "detail": val if status != "ok" else "bad-return",
                "seconds": time.perf_counter() - tts,
            }
            print(f"[tno] {status} ({stages['tno_compression']['seconds']:.1f}s)", flush=True)
    else:
        stages["tno_compression"] = {
            "skipped": f"TNO contraction does not scale to dense all-to-all circuits "
            f"beyond ~{TNO_MAX_QUBITS} qubits on CPU (n={nq})"
        }
        print(f"[tno] skipped (n={nq} > {TNO_MAX_QUBITS})", flush=True)
    save_json(result, out_path)

    # --- 7. low-bond MPS distillation (last, unbounded) ---
    if run_tn:
        try:
            print("[mps] running...", flush=True)
            stages["mps_distillation"] = bc.mps_distillation(original)
            s = stages["mps_distillation"]
            print(
                f"[mps] max_bond={s['max_bond']} (cap {s['max_bond_cap']}, sat={s['saturated']}) "
                f"({s['seconds']:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            stages["mps_distillation"] = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[mps] ERROR {exc}", flush=True)
    else:
        stages["mps_distillation"] = prior_tn.get("mps_distillation", {"skipped": "gate-only mode"})
    save_json(result, out_path)

    result["total_seconds"] = elapsed()
    save_json(result, out_path)
    print(f"[done] total {elapsed():.1f}s", flush=True)
    return result


def unswap_worker(
    qasm_path: str,
    out_path: str,
    max_bond: int = 1024,
    cutoff: float = 0.002,
    unswap_threshold: float = 1e5,
    max_its: int = 20,
    seed: int = 123,
    shots: int = 200,
    answers_dir: str | None = None,
) -> dict[str, object]:
    """Run the MPO iterative-cancellation + unswapping method on one circuit and write its JSON.

    Args:
        qasm_path (str): Input ``.qasm`` path.
        out_path (str): Output JSON path.
        max_bond (int): Bond-dimension cap for the MPO/MPS.
        cutoff (float): Singular-value cutoff.
        unswap_threshold (float): Element budget that triggers an unswapping pass.
        max_its (int): Maximum unswapping iterations per pass.
        seed (int): RNG seed for rewiring and sampling.
        shots (int): Samples drawn from the final MPS for the peak estimate.
        answers_dir (Optional[str]): If given, the directory of ``*_bitstrings.csv`` files used to
            look up the known answer for this circuit and set ``peak_correct``.

    Returns:
        dict[str, object]: The result record (also written to ``out_path``).
    """
    qc = bc.strip_measurements(bc.load_circuit(qasm_path))
    metrics = bc.circuit_metrics(qc)
    answer: str | None = None
    if answers_dir is not None:
        answer = bc.load_answers(str(answers_dir)).get(Path(qasm_path).stem)

    result: dict[str, object] = {"qasm_path": qasm_path, "original": metrics}
    print(f"[orig] n={metrics['n_qubits']} 1q={metrics['gates_1q']} 2q={metrics['gates_2q']}", flush=True)
    try:
        res = bc.unswap_compression(
            qc,
            max_bond=max_bond,
            cutoff=cutoff,
            unswap_threshold=unswap_threshold,
            max_its=max_its,
            seed=seed,
            shots=shots,
            answer=answer,
        )
        result["unswap"] = res
        print(
            f"[unswap] core_max_bond={res['core_max_bond']} elems={res['core_total_elems']} "
            f"leftover=({res['leftover_layers_left']},{res['leftover_layers_right']}) "
            f"peak_correct={res['peak_correct']} ({res['seconds']:.1f}s)",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        result["unswap"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(f"[unswap] ERROR {exc}", flush=True)
    save_json(result, out_path)
    return result


def climb(
    data_dir: Path | str,
    results_dir: Path | str,
    method: str = "bench",
    per_file: float = 600.0,
    max_qubits: int | None = None,
    parallel: bool = False,
    workers: int = 5,
    mode: str = "full",
) -> list[dict[str, object]]:
    """Run a worker over every circuit (simplest first), each in its own subprocess.

    Each circuit is run by spawning ``peaked-sim <method> <qasm> <out>`` with a hard wall-clock
    cap (``per_file`` seconds). A circuit that exceeds the cap is killed and recorded as
    ``timed_out``; the climb skips to the next (difficulty is not monotonic in qubit count). A
    running summary is written to ``summary.json`` (``unswap_summary.json`` for the unswap method).

    Args:
        data_dir (Path | str): Root of difficulty-tiered ``.qasm`` files.
        results_dir (Path | str): Where per-circuit JSONs and the summary are written.
        method (str): Worker subcommand to spawn -- ``"bench"`` or ``"unswap"``.
        per_file (float): Hard wall-clock cap per circuit, in seconds.
        max_qubits (Optional[int]): Skip circuits wider than this (``None`` = no limit).
        parallel (bool): Run circuits concurrently in a thread pool instead of sequentially.
        workers (int): Worker threads when ``parallel`` is True.
        mode (str): For the ``bench`` method, ``"full"`` or ``"gate"`` (forwarded to the worker).

    Returns:
        list[dict[str, object]]: The per-circuit summary entries.
    """
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    files = ordered_files(data_dir)
    if max_qubits is not None:
        files = [(d, p, nq) for d, p, nq in files if nq <= max_qubits]
    summary_name = "unswap_summary.json" if method == "unswap" else "summary.json"
    py = sys.executable

    def cmd_for(path: Path, out: Path) -> list[str]:
        base = [py, "-m", "peaked_circuit_sim.cli", method, str(path), str(out)]
        if method == "bench":
            base += ["--soft-budget", str(max(0.0, per_file - 40.0)), "--mode", mode]
        return base

    def run_one(diff: str, path: Path, nq: int) -> dict[str, object]:
        out = results_dir / f"{diff}__{path.stem}.json"
        t0 = time.perf_counter()
        timed_out = False
        try:
            subprocess.run(cmd_for(path, out), timeout=per_file, check=False, capture_output=parallel)
        except subprocess.TimeoutExpired:
            timed_out = True
        return {
            "difficulty": diff,
            "file": path.name,
            "num_qubits": nq,
            "wall_seconds": round(time.perf_counter() - t0, 1),
            "timed_out": timed_out,
            "result_json": str(out),
        }

    summary: list[dict[str, object]] = []
    head = (
        f"Climb: {len(files)} circuits, method={method}, per-file cap={per_file:.0f}s"
        + (f", {workers} workers" if parallel else "")
        + ".\n"
    )
    print(head, flush=True)

    if parallel:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_one, d, p, nq): (d, p, nq) for d, p, nq in files}
            for fut in as_completed(futs):
                entry = fut.result()
                summary.append(entry)
                save_json(summary, results_dir / summary_name)
                print(
                    f"[{len(summary)}/{len(files)}] {entry['difficulty']}/{entry['file']} "
                    f"({entry['num_qubits']}q): {entry['wall_seconds']}s"
                    f"{' (TIMED OUT)' if entry['timed_out'] else ''}",
                    flush=True,
                )
    else:
        for diff, path, nq in files:
            print(f"=== {diff}/{path.name} ({nq}q) ===", flush=True)
            entry = run_one(diff, path, nq)
            summary.append(entry)
            save_json(summary, results_dir / summary_name)
            tag = " (TIMED OUT -> skipped)" if entry["timed_out"] else ""
            print(f"--- {diff}/{path.name}: {entry['wall_seconds']}s{tag}\n", flush=True)

    n_to = sum(1 for e in summary if e["timed_out"])
    print(f"\nClimb done: {len(summary)} circuits ({n_to} timed out). -> {results_dir}", flush=True)
    return summary
