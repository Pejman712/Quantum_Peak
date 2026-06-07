"""Helpers for measuring how much the peaked challenge circuits compress.

Two complementary notions of "compression" are measured here:

* **Gate-level compression** -- standard optimizers that emit an *equivalent circuit*:
  Qiskit :func:`~qiskit.transpile` at optimization levels 1/2/3 and PyZX ZX-calculus
  reduction. Measured by 1-qubit / 2-qubit gate counts and depth, and checked for unitary
  equivalence against the original with MQT QCEC (``mqt.qcec.verify``).

* **Tensor-network compression** -- the methods shipped in this repo (TNO contraction in
  :mod:`utils`, low-bond ``CircuitPermMPS`` distillation). Measured by the bond dimension
  and tensor-element count of the compressed representation of the circuit's unitary /
  evolved state. The bond dimension is the honest measure of how compressible a circuit
  is: chi close to 1 means the unitary has collapsed to an essentially product / permutation
  operator (the ``A A^dagger P1 B B^dagger P2 C C^dagger`` cancellation is real and near-total),
  while chi growing toward ``2**(N/2)`` means the circuit is genuinely entangling.

The functions are deliberately framework-light so they can be driven file-by-file from a
runner that enforces a wall-clock budget per circuit.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from typing import TYPE_CHECKING

from qiskit import QuantumCircuit, qasm2, transpile

if TYPE_CHECKING:
    from quimb.tensor import MatrixProductOperator

# rx / rz / cx is the gate set the challenge QASM files already use and the basis PyZX
# extraction and the qiskit comparisons all normalise to, so gate counts are comparable.
BASIS_GATES: list[str] = ["rx", "rz", "cx"]

# Ops that are not unitary gates and must be excluded from gate counts / depth.
_NON_GATE_OPS: frozenset[str] = frozenset({"barrier", "measure", "snapshot", "delay", "reset"})

# QCEC criteria that mean "same operation". Global / relative phase is unobservable, so
# those count as equivalent (a transpiled or ZX-reduced circuit matches its original).
EQUIVALENT_CRITERIA: frozenset[str] = frozenset(
    {"equivalent", "equivalent_up_to_global_phase", "equivalent_up_to_phase"}
)


# ------------------------------------------------------------------
#  Loading / metrics
# ------------------------------------------------------------------


def load_circuit(path: str) -> QuantumCircuit:
    """Load an OpenQASM 2.0 circuit from disk.

    Args:
        path (str): Filesystem path to a ``.qasm`` file.

    Returns:
        QuantumCircuit: The parsed circuit.
    """
    return QuantumCircuit.from_qasm_file(path)


def strip_measurements(qc: QuantumCircuit) -> QuantumCircuit:
    """Return a copy of ``qc`` with all final measurements (and clbits) removed.

    Equivalence checking and gate counting operate on the pure unitary, so any trailing
    measurements are dropped first. The challenge circuits are already measurement-free,
    so this is usually a no-op, but it makes the helpers robust to circuits that are not.

    When ``qc`` already has no classical bits this is a true no-op that returns ``qc``
    unchanged, which crucially preserves any transpiler ``.layout`` needed for layout-aware
    equivalence checking.

    Args:
        qc (QuantumCircuit): Circuit that may contain final measurements.

    Returns:
        QuantumCircuit: ``qc`` itself if it has no clbits, else a measurement-free copy.
    """
    if qc.num_clbits == 0:
        return qc
    out = qc.remove_final_measurements(inplace=False)
    return out if out is not None else qc


def circuit_metrics(qc: QuantumCircuit) -> dict[str, int]:
    """Compute gate-count and depth metrics for a circuit.

    Gates are bucketed by their qubit arity (1-qubit vs 2-qubit vs higher), ignoring
    non-gate ops (barriers, measurements, ...). ``depth`` is the total circuit depth over
    gates only, and ``depth_2q`` is the depth counting only 2-qubit gates (the usual proxy
    for two-qubit-gate critical path / hardware cost).

    Args:
        qc (QuantumCircuit): Circuit to measure.

    Returns:
        dict[str, int]: Keys ``n_qubits``, ``gates_1q``, ``gates_2q``, ``gates_other``,
        ``gates_total``, ``depth`` and ``depth_2q``.
    """
    n1 = n2 = nother = 0
    for instruction in qc.data:
        op = instruction.operation
        if op.name in _NON_GATE_OPS:
            continue
        nq = op.num_qubits
        if nq == 1:
            n1 += 1
        elif nq == 2:
            n2 += 1
        else:
            nother += 1
    return {
        "n_qubits": qc.num_qubits,
        "gates_1q": n1,
        "gates_2q": n2,
        "gates_other": nother,
        "gates_total": n1 + n2 + nother,
        "depth": qc.depth(lambda instr: instr.operation.name not in _NON_GATE_OPS),
        "depth_2q": qc.depth(
            lambda instr: instr.operation.num_qubits == 2 and instr.operation.name not in _NON_GATE_OPS
        ),
    }


def compression_ratio(original: dict[str, int], compressed: dict[str, int]) -> dict[str, float]:
    """Compute compressed/original ratios for the size metrics.

    A ratio below 1.0 means the metric shrank (compression); above 1.0 means it grew. The
    "saving" is ``1 - ratio`` expressed as a fraction.

    Args:
        original (dict[str, int]): Metrics of the original circuit (from :func:`circuit_metrics`).
        compressed (dict[str, int]): Metrics of the compressed circuit.

    Returns:
        dict[str, float]: Ratio (compressed / original) for ``gates_1q``, ``gates_2q``,
        ``gates_total``, ``depth`` and ``depth_2q``. A ratio is ``float('nan')`` where the
        original metric is 0.
    """
    keys = ("gates_1q", "gates_2q", "gates_total", "depth", "depth_2q")
    out: dict[str, float] = {}
    for k in keys:
        denom = original.get(k, 0)
        out[f"{k}_ratio"] = (compressed.get(k, 0) / denom) if denom else float("nan")
    return out


# ------------------------------------------------------------------
#  Gate-level compressors (emit an equivalent circuit)
# ------------------------------------------------------------------


def transpile_circuit(qc: QuantumCircuit, level: int, basis: list[str] | None = None) -> QuantumCircuit:
    """Transpile ``qc`` into the basis gate set at a given optimization level.

    The raw transpiler output is returned with its ``.layout`` intact. At
    ``optimization_level >= 2`` the transpiler may *elide* SWAP gates (a real CX saving) and
    record the resulting qubit permutation in the layout instead of in the gate list. Gate
    counts and depth are unaffected by that relabelling, and MQT QCEC reads the layout to
    account for the permutation during equivalence checking, so keeping the raw output is
    both faithful to the gate savings and correct to verify.

    Args:
        qc (QuantumCircuit): Circuit to transpile.
        level (int): Optimization level forwarded to :func:`qiskit.transpile` (1, 2 or 3).
        basis (Optional[list[str]]): Target basis gates; ``None`` uses :data:`BASIS_GATES`.

    Returns:
        QuantumCircuit: A new equivalent circuit in the basis gate set (layout preserved).
    """
    return transpile(
        qc,
        basis_gates=basis or BASIS_GATES,
        optimization_level=level,
    )


def pyzx_optimize(qc: QuantumCircuit, basis: list[str] | None = None) -> QuantumCircuit:
    """Reduce ``qc`` with PyZX's ZX-calculus simplification and return a Qiskit circuit.

    The circuit is normalised into ``rx``/``rz``/``cx``, round-tripped through PyZX as
    OpenQASM 2.0 (``Circuit.from_qasm`` -> ``to_graph`` -> ``simplify.full_reduce`` ->
    ``extract_circuit``), optionally cleaned with ``optimize.basic_optimization``, and
    transpiled back into the basis. ``full_reduce`` preserves the linear map (unitary up to
    global phase). On circuits dominated by arbitrary continuous rotations (like these) ZX
    extraction frequently *grows* the gate count -- that is reported faithfully, not hidden.

    Args:
        qc (QuantumCircuit): Circuit to reduce.
        basis (Optional[list[str]]): Basis to transpile the result back into; ``None`` uses
            :data:`BASIS_GATES`.

    Returns:
        QuantumCircuit: A circuit implementing the same unitary as ``qc`` up to global phase.

    Raises:
        ImportError: If PyZX is not installed.
    """
    import pyzx as zx

    unitary = strip_measurements(qc)
    unitary = transpile(unitary, basis_gates=basis or BASIS_GATES, optimization_level=0)

    graph = zx.Circuit.from_qasm(qasm2.dumps(unitary)).to_graph()
    zx.simplify.full_reduce(graph)
    graph.normalize()
    reduced = zx.extract_circuit(graph.copy()).to_basic_gates()
    try:
        reduced = zx.optimize.basic_optimization(reduced).to_basic_gates()
    except Exception:  # noqa: BLE001 - peephole pass is best-effort
        pass
    result = qasm2.loads(reduced.to_qasm())
    return transpile(result, basis_gates=basis or BASIS_GATES, optimization_level=0)


# ------------------------------------------------------------------
#  Equivalence verification (MQT QCEC), with a hard wall-clock timeout
# ------------------------------------------------------------------


def _call_worker(fn: object, args: tuple, result_q: mp.Queue) -> None:
    """Child-process entry point: call ``fn(*args)`` and push its result (or error).

    Args:
        fn (object): A module-level callable (picklable by reference).
        args (tuple): Positional arguments for ``fn``.
        result_q (mp.Queue): Queue that ``("ok", value)`` or ``("err", msg)`` is put on.

    Returns:
        None: Result is delivered via ``result_q``.
    """
    try:
        result_q.put(("ok", fn(*args)))  # type: ignore[operator]
    except Exception as exc:  # noqa: BLE001 - report to parent
        result_q.put(("err", f"{type(exc).__name__}: {exc}"))


def run_bounded(fn: object, args: tuple, timeout: float) -> tuple[str, object]:
    """Run a picklable callable in a spawned subprocess with a hard wall-clock timeout.

    Used to sandbox stages (TNO contraction, PyZX) that can blow up in time or memory on the
    larger circuits, so a single runaway stage cannot hang the whole benchmark. The callable
    must be importable by reference (a module-level function) and return a picklable value.

    Args:
        fn (object): Module-level callable to run.
        args (tuple): Positional arguments passed to ``fn``.
        timeout (float): Maximum seconds to wait before killing the subprocess.

    Returns:
        tuple[str, object]: ``("ok", value)`` on success, ``("timeout", timeout)`` if it ran
        out of time, or ``("err", message)`` if the callable raised.
    """
    ctx = mp.get_context("spawn")
    result_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_call_worker, args=(fn, args, result_q))
    proc.start()
    try:
        status, value = result_q.get(timeout=timeout)
    except queue.Empty:
        status, value = "timeout", timeout
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
    return status, value


def _qcec_worker(qc1: QuantumCircuit, qc2: QuantumCircuit, result_q: mp.Queue) -> None:
    """Child-process entry point: verify two circuits with QCEC and push the criterion name.

    Runs in a spawned process so a runaway QCEC decision-diagram blow-up can be killed by
    the parent without taking down the whole benchmark. The circuits are passed as objects
    (pickled by the spawn) so a transpiled circuit's ``.layout`` survives and QCEC can use
    it to account for any elided-SWAP qubit permutation.

    Args:
        qc1 (QuantumCircuit): First circuit (layout preserved if present).
        qc2 (QuantumCircuit): Second circuit (layout preserved if present).
        result_q (mp.Queue): Queue the criterion name (str) or ``"error:<msg>"`` is put on.

    Returns:
        None: Result is delivered via ``result_q``.
    """
    try:
        from mqt.qcec import verify

        crit = verify(qc1, qc2).equivalence
        result_q.put(getattr(crit, "name", str(crit)))
    except Exception as exc:  # noqa: BLE001 - report the failure to the parent
        result_q.put(f"error:{type(exc).__name__}: {exc}")


def verify_equivalent(qc1: QuantumCircuit, qc2: QuantumCircuit, timeout: float = 120.0) -> dict[str, object]:
    """Check unitary equivalence of two circuits via MQT QCEC, with a wall-clock timeout.

    The check runs in a spawned subprocess; if it exceeds ``timeout`` seconds the process is
    terminated and the result is reported as a timeout rather than hanging the benchmark.
    The circuits are passed as objects so a transpiled circuit's ``.layout`` is preserved and
    QCEC can account for elided-SWAP qubit permutations. Equivalence up to global / relative
    phase counts as equivalent.

    Args:
        qc1 (QuantumCircuit): First circuit (typically the original).
        qc2 (QuantumCircuit): Second circuit (typically the compressed one).
        timeout (float): Maximum seconds to wait for QCEC before killing it.

    Returns:
        dict[str, object]: Keys ``equivalent`` (bool | None), ``criterion`` (str:
        QCEC criterion name, ``"timeout"``, or ``"error:..."``) and ``seconds`` (float).
    """
    qc1 = strip_measurements(qc1)
    qc2 = strip_measurements(qc2)

    ctx = mp.get_context("spawn")
    result_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_qcec_worker, args=(qc1, qc2, result_q))
    t0 = time.perf_counter()
    proc.start()
    try:
        criterion = result_q.get(timeout=timeout)
    except queue.Empty:
        criterion = "timeout"
    finally:
        # Force-kill the worker so a runaway QCEC computation cannot hang the benchmark:
        # terminate(), then a bounded join, then kill() if it is still alive on Windows.
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
    elapsed = time.perf_counter() - t0

    if criterion == "timeout" or criterion.startswith("error:"):
        equivalent: bool | None = None
    else:
        equivalent = criterion in EQUIVALENT_CRITERIA
    return {"equivalent": equivalent, "criterion": criterion, "seconds": elapsed}


# ------------------------------------------------------------------
#  Tensor-network compression (this repo's methods)
# ------------------------------------------------------------------


def full_unitary_mpo_bond(n_qubits: int) -> int:
    """Maximum MPO bond dimension of a *generic* N-qubit unitary.

    A dense N-qubit unitary written as a matrix-product operator has bond dimension
    ``min(4**k, 4**(N-k))`` across the k-th cut, maximised at the centre to ``2**N``. This
    is the reference against which a measured bond dimension shows compressibility.

    Args:
        n_qubits (int): Number of qubits.

    Returns:
        int: ``2**n_qubits``, the worst-case central bond of an N-qubit unitary MPO.
    """
    return 2**n_qubits


def tno_compression(
    qc: QuantumCircuit,
    max_bond: int = 32,
    cutoff: float = 1e-8,
    chunk_size: int = 2,
) -> dict[str, object]:
    """Compress a circuit's unitary with this repo's TNO contraction and report its size.

    Wraps :func:`utils.contract_core`: the circuit is split at its centre and layers are
    absorbed outward into a central tensor-network operator that is repeatedly compressed
    (SVD truncation with ``cutoff`` / ``max_bond``). The resulting ``max_bond`` and element
    count quantify how compressible the unitary is. A peak bitstring is also extracted as a
    correctness sanity check (it is reversed to match ``peaked-circuit-tno.ipynb`` and may
    be permuted for circuits with hidden permutations, which TNO does not resolve -- that is
    a known limitation, not a bug).

    Interpreting the result: ``max_bond`` is the *truncated* bond. When ``saturated`` is
    ``True`` the compression hit the ``max_bond`` cap, so the reported value is a *lower
    bound* on the true bond dimension (the unitary may be far less compressible than the cap
    suggests). Only when ``saturated`` is ``False`` is ``max_bond`` the bond the SVD chose on
    its own (down to ``cutoff``), and hence a faithful measure of compressibility.

    Args:
        qc (QuantumCircuit): Circuit to compress (measurements are ignored by the layering).
        max_bond (int): Bond-dimension cap for the TNO compression.
        cutoff (float): Singular-value cutoff for the TNO compression.
        chunk_size (int): Number of layers absorbed per compression step.

    Returns:
        dict[str, object]: Keys ``method``, ``max_bond``, ``max_bond_cap``, ``saturated``
        (bool: whether the cap was hit), ``total_elems``, ``num_tensors``, ``ref_full_bond``
        (generic-unitary bond for context), ``peak_bitstring`` (str | None) and ``seconds``.
    """
    from ..core.utils import contract_core, extract_bitstring, get_tn_info, iter_layers, tno_to_tne

    t0 = time.perf_counter()
    layers = list(iter_layers(strip_measurements(qc)))
    tno, _stats = contract_core(
        layers,
        chunk_size=chunk_size,
        method="local-late",
        max_bond=max_bond,
        cutoff=cutoff,
        to_backend=None,
    )
    info = get_tn_info(tno)
    peak: str | None = None
    try:
        tne = tno_to_tne(tno, max_bond=max(8, max_bond // 4), cutoff=cutoff, to_backend=None)
        peak, _p0s = extract_bitstring(tne)
        peak = peak[::-1]
    except Exception:  # noqa: BLE001 - peak extraction is a bonus, not the metric
        peak = None
    return {
        "method": "tno_contract_core",
        "max_bond": int(info["max_bond"]),
        "max_bond_cap": max_bond,
        "saturated": int(info["max_bond"]) >= max_bond,
        "total_elems": int(info["total_elems"]),
        "num_tensors": int(info["num_tensors"]),
        "ref_full_bond": full_unitary_mpo_bond(qc.num_qubits),
        "peak_bitstring": peak,
        "seconds": time.perf_counter() - t0,
    }


def mps_distillation(
    qc: QuantumCircuit,
    max_bond: int = 128,
    cutoff: float = 1e-10,
    shots: int = 400,
    seed: int = 1234,
) -> dict[str, object]:
    """Simulate a circuit as a low-bond ``CircuitPermMPS`` and report state compressibility.

    Builds the output state as a permutation-aware MPS with a bond cap, then majority-votes
    the per-qubit marginals over ``shots`` samples to distil the peak bitstring (the method
    of ``peaked-circuit-distillation.ipynb``, including its qubit remapping). The final MPS
    bond dimension measures how entangled -- hence how compressible -- the evolved state is.
    As with :func:`tno_compression`, when ``saturated`` is ``True`` the reported ``max_bond``
    equals the cap and is only a lower bound on the true bond dimension.

    Args:
        qc (QuantumCircuit): Circuit to simulate (measurements are ignored).
        max_bond (int): Bond-dimension cap for the MPS simulation.
        cutoff (float): Singular-value cutoff for the MPS simulation.
        shots (int): Number of samples used for the majority-vote peak estimate.
        seed (int): RNG seed for sampling (reproducibility).

    Returns:
        dict[str, object]: Keys ``method``, ``max_bond``, ``max_bond_cap``, ``saturated``,
        ``ref_full_bond`` (generic-state bond ``2**(N//2)`` for context), ``peak_bitstring``
        (str), ``top_sample`` (str) and ``seconds``.
    """
    import numpy as np
    import quimb.tensor as qtn
    from qiskit_quimb import quimb_circuit

    t0 = time.perf_counter()
    # Decompose SWAP -> CX first: quimb 1.14's numpy MPS swap path
    # (swap_sites_with_compress_) leaks a 'swap_back' kwarg into svd_truncated_numpy and
    # crashes. The decomposition is unitary-preserving, so the final-state bond dimension
    # (the compressibility metric) is unchanged, and the long-range CX path works fine.
    qc_u = transpile(strip_measurements(qc), basis_gates=BASIS_GATES, optimization_level=0)
    qmps = quimb_circuit(
        qc_u,
        quimb_circuit_class=qtn.CircuitPermMPS,
        max_bond=max_bond,
        cutoff=cutoff,
    )
    qubit_mapping = [qmps.qubits.index(q) for q in range(qmps.N)]
    qubit_mapping = [qubit_mapping[q] for q in qubit_mapping]
    samples = ["".join(bs[q] for q in qubit_mapping) for bs in qmps.sample(shots, seed=seed)]
    bit_probs = np.array([[int(s) for s in ss] for ss in samples]).mean(axis=0)
    peak = "".join(str(b) for b in (bit_probs > 0.5).astype(int).tolist())
    from collections import Counter

    top_sample = Counter(samples).most_common(1)[0][0]
    chi = int(qmps.psi.max_bond())
    half = qc.num_qubits // 2
    return {
        "method": "perm_mps_distillation",
        "max_bond": chi,
        "max_bond_cap": max_bond,
        "saturated": chi >= max_bond,
        "ref_full_bond": 2**half,
        "peak_bitstring": peak,
        "top_sample": top_sample,
        "seconds": time.perf_counter() - t0,
    }


def load_answers(results_dir: str) -> dict[str, str]:
    """Load the known peak bitstrings from the answer CSVs.

    Reads every ``*_bitstrings.csv`` in ``results_dir`` (columns
    ``challenge,qubits,method,bitstring,probability,status``) and returns the best known
    answer per challenge: rows with ``status == "success"``, keeping the highest probability.

    Args:
        results_dir (str): Directory containing the ``*_bitstrings.csv`` answer files.

    Returns:
        dict[str, str]: Mapping of challenge name (e.g. ``"challenge-8_1"``) to its peak
        bitstring (as written in the CSV, qiskit/big-endian order).
    """
    import csv
    import glob
    import os

    best: dict[str, tuple[float, str]] = {}
    for path in glob.glob(os.path.join(results_dir, "*_bitstrings.csv")):
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("status") != "success":
                    continue
                try:
                    prob = float(row.get("probability", 0) or 0)
                except ValueError:
                    prob = 0.0
                name = row["challenge"]
                if name not in best or prob > best[name][0]:
                    best[name] = (prob, row["bitstring"])
    return {k: v[1] for k, v in best.items()}


def validate_peak(peak: str | None, answer: str | None) -> bool | None:
    """Check a predicted peak against a known answer, allowing for bit-order convention.

    The repo's methods emit the peak in site order (q0..q(n-1)); the answer CSVs use qiskit's
    measurement order (q(n-1)..q0). These differ by a string reversal for the same physical
    bitstring, so a match in *either* orientation counts as correct.

    Args:
        peak (Optional[str]): Predicted peak bitstring (or ``None``).
        answer (Optional[str]): Known-correct bitstring from the CSVs (or ``None``).

    Returns:
        Optional[bool]: ``True``/``False`` if both inputs are present, else ``None``.
    """
    if not peak or not answer:
        return None
    return peak == answer or peak[::-1] == answer


def exact_peak(qc: QuantumCircuit) -> str:
    """Compute the exact peak bitstring of a circuit via full statevector simulation.

    Only feasible for small circuits (statevector is 2**n complex numbers). Returned in
    qubit order q0..q(n-1) -- the same convention the unswapping method's permutation maps
    its prediction back to -- so it can be compared directly to
    :func:`unswap_compression`'s ``peak_bitstring``.

    Args:
        qc (QuantumCircuit): Circuit to simulate (measurements ignored).

    Returns:
        str: The most-probable output bitstring in q0..q(n-1) order.
    """
    import numpy as np
    from qiskit.quantum_info import Statevector

    sv = Statevector(strip_measurements(qc)).data
    idx = int(np.argmax(np.abs(sv) ** 2))
    big_endian = format(idx, f"0{qc.num_qubits}b")  # q(n-1)..q0
    return big_endian[::-1]  # q0..q(n-1)


def unswap_compression(
    qc: QuantumCircuit,
    max_bond: int = 1024,
    cutoff: float = 0.002,
    unswap_threshold: float = 1e5,
    center_ratio: float = 0.5,
    max_its: int = 20,
    seed: int = 123,
    shots: int = 200,
    answer: str | None = None,
) -> dict[str, object]:
    """Compress a circuit with the repo's MPO iterative-cancellation + unswapping method.

    This is the method in :mod:`unswap` designed for large all-to-all circuits with *hidden
    permutations* (the ``A A^dagger P1 B B^dagger P2 C C^dagger`` structure of the challenge
    circuits) -- the case TNO contraction cannot handle. The circuit is first consolidated
    into 2-qubit ``unitary`` blocks (``Collect2qBlocks`` + ``ConsolidateBlocks``), then
    :func:`unswap.mpo_compress_unswap` splits it at ``center_ratio``, contracts both halves
    into a central MPO with iterative cancellation, and greedily "unswaps" to extract the
    permutations and keep the MPO bounded. The compressed MPO's bond dimension / element
    count quantify the compression; the output state is then sampled for the peak bitstring.

    Runs on CPU (``to_backend=None``). The repo targets a GPU (~1h on an A100 for 56 qubits),
    so on a laptop keep to small circuits and modest ``max_bond``.

    Args:
        qc (QuantumCircuit): Circuit to compress (measurements ignored).
        max_bond (int): Bond-dimension cap for the MPO and the final MPS.
        cutoff (float): Singular-value cutoff for the MPO/MPS compression.
        unswap_threshold (float): Element-count budget above which an unswapping pass is
            triggered to shrink the MPO before absorbing more layers.
        center_ratio (float): Fraction of the gate list used as the split point.
        max_its (int): Maximum unswapping iterations per pass.
        seed (int): RNG seed for SabreSwap rewiring and sampling.
        shots (int): Samples drawn from the final MPS for the majority/peak estimate.
        answer (Optional[str]): Known-correct peak bitstring (from the answer CSVs) to check
            against; if given, ``peak_correct`` is set via :func:`validate_peak`.

    Returns:
        dict[str, object]: Keys ``method``, ``n_2q_blocks`` (consolidated 2-qubit unitaries),
        ``core_max_bond``, ``core_total_elems``, ``core_num_tensors`` (compressed MPO size),
        ``leftover_layers_left``/``leftover_layers_right`` (un-absorbed layers),
        ``peak_bitstring`` (str | None, in q0..q(n-1) order), ``peak_correct`` (bool | None)
        and ``seconds``.
    """
    import logging
    from collections import Counter

    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import Collect2qBlocks, ConsolidateBlocks

    from ..core.unswap import mpo_compress_unswap, mpo_to_mps
    from ..core.utils import get_tn_info

    logging.disable(logging.INFO)  # silence the method's verbose per-step INFO logging
    t0 = time.perf_counter()
    qc_u = strip_measurements(qc)
    qc_c = PassManager([Collect2qBlocks(), ConsolidateBlocks(force_consolidate=True)]).run(qc_u)
    n_blocks = int(qc_c.count_ops().get("unitary", 0))

    mpo, layers_left, layers_right, _stats = mpo_compress_unswap(
        qc_c,
        seed=seed,
        to_backend=None,
        cutoff=cutoff,
        max_bond=max_bond,
        unswap_threshold=unswap_threshold,
        center_ratio=center_ratio,
        max_its=max_its,
        early_stopping_gates=0,
        hows=("both", "left", "right"),
    )
    info = get_tn_info(mpo)

    peak: str | None = None
    peak_correct: bool | None = None
    try:
        mps, perm = mpo_to_mps(
            mpo, layers_left[:-2], layers_right, max_bond=max_bond, cutoff=cutoff, to_backend=None
        )
        raw = [p for p, _ in list(mps.sample(shots, seed=seed))]
        samples = ["".join(str(b) for b in bs) for bs in raw]
        pred = Counter(samples).most_common()[0][0]
        peak = "".join(pred[i] for i in perm)
        peak_correct = validate_peak(peak, answer)
    except Exception:  # noqa: BLE001 - peak extraction is a bonus on top of the size metric
        peak = None

    return {
        "method": "mpo_unswap",
        "n_2q_blocks": n_blocks,
        "core_max_bond": int(info["max_bond"]),
        "core_total_elems": int(info["total_elems"]),
        "core_num_tensors": int(info["num_tensors"]),
        "leftover_layers_left": len(layers_left),
        "leftover_layers_right": len(layers_right),
        "peak_bitstring": peak,
        "peak_correct": peak_correct,
        "seconds": time.perf_counter() - t0,
    }


def _block_mpo_center_out(seg: list, max_bond: int, cutoff: float) -> MatrixProductOperator:
    """Build a circuit segment's operator as an MPO by contracting from its centre outward.

    Absorbs the segment's layers alternately from the centre toward the ends, SVD-compressing
    each step. For a segment whose two halves are near-inverse (an ``X X^dagger`` block) this
    cancellation collapses the bond; otherwise it just yields the segment's exact operator.

    Args:
        seg (list): The segment's layer circuits (from :func:`utils.iter_layers`).
        max_bond (int): Bond-dimension cap for the intermediate MPO compression.
        cutoff (float): Singular-value cutoff.

    Returns:
        MatrixProductOperator: The segment's operator as a compressed MPO.
    """
    from qiskit_quimb import quimb_circuit
    from quimb.tensor import Circuit

    from ..core.circuit_mpo import apply_mpo, mpo_from_circuit

    def q2c(qc: QuantumCircuit):
        return quimb_circuit(qc.decompose("unitary"), Circuit, to_backend=None)

    m = len(seg)
    mid = m // 2
    core = mpo_from_circuit(q2c(seg[mid]))
    off = 1
    while mid - off >= 0 or mid + off < m:
        if mid - off >= 0:  # earlier gate -> right of the running operator product
            core = apply_mpo(
                core,
                mpo_from_circuit(q2c(seg[mid - off])),
                side="right",
                compress=True,
                max_bond=max_bond,
                cutoff=cutoff,
            )
        if mid + off < m:  # later gate -> left
            core = apply_mpo(
                core,
                mpo_from_circuit(q2c(seg[mid + off])),
                side="left",
                compress=True,
                max_bond=max_bond,
                cutoff=cutoff,
            )
        off += 1
    return core


def multi_block_compression(
    qc: QuantumCircuit,
    n_blocks: int = 3,
    max_bond: int = 256,
    cutoff: float = 1e-8,
    answer: str | None = None,
) -> dict[str, object]:
    """Multi-inner-point variant: cancel each circuit block around its own centre, then chain.

    Motivated by the ``A A^dagger P1 B B^dagger P2 C C^dagger`` picture: rather than one central
    cancellation seam (as :func:`unswap_compression` / the single-centre method), the circuit is
    split into ``n_blocks`` equal segments and each is compressed into an operator MPO by
    contracting from its *own* centre outward (seams at, e.g., 1/6, 1/2, 5/6 for 3 blocks). The
    block operators are then applied in order to the |0...0> MPS. If the blocks genuinely cancel
    (each ``X X^dagger`` near identity) the intermediate state stays low-bond; if not, the state
    entangles just as in plain forward simulation -- the per-block ``state_bonds`` reveal which.

    The peak is read from the final state (dense argmax for small circuits) and, if ``answer`` is
    given, checked against it via :func:`validate_peak`.

    Args:
        qc (QuantumCircuit): Circuit to compress (measurements ignored).
        n_blocks (int): Number of blocks / inner cancellation points.
        max_bond (int): Bond-dimension cap for the block MPOs and the evolving state.
        cutoff (float): Singular-value cutoff.
        answer (Optional[str]): Known-correct peak bitstring to validate against.

    Returns:
        dict[str, object]: Keys ``method``, ``n_blocks``, ``state_bonds`` (per-block evolving
        MPS bond), ``max_state_bond``, ``saturated``, ``peak_bitstring``, ``peak_correct`` and
        ``seconds``.
    """
    import numpy as np
    from qiskit_quimb import quimb_circuit
    from quimb.tensor import CircuitMPS

    from ..core.utils import iter_layers

    t0 = time.perf_counter()
    qc_u = strip_measurements(qc)
    nq = qc_u.num_qubits
    layers = list(iter_layers(qc_u))
    n_layers = len(layers)
    bounds = [round(k * n_layers / n_blocks) for k in range(n_blocks + 1)]

    psi = quimb_circuit(QuantumCircuit(nq), quimb_circuit_class=CircuitMPS, to_backend=None).psi
    state_bonds: list[int] = []
    for i in range(n_blocks):
        seg = layers[bounds[i] : bounds[i + 1]]
        if not seg:
            continue
        block = _block_mpo_center_out(seg, max_bond, cutoff)
        psi = block.apply(psi, compress=True, max_bond=max_bond, cutoff=cutoff)
        state_bonds.append(int(psi.max_bond()))

    peak: str | None = None
    if nq <= 24:  # dense argmax is tractable here
        vec = np.asarray(psi.to_dense()).flatten()
        idx = int(np.argmax(np.abs(vec) ** 2))
        peak = format(idx, f"0{nq}b")
    max_bond_seen = max(state_bonds) if state_bonds else 0
    return {
        "method": "multi_block",
        "n_blocks": n_blocks,
        "state_bonds": state_bonds,
        "max_state_bond": max_bond_seen,
        "saturated": max_bond_seen >= max_bond,
        "peak_bitstring": peak,
        "peak_correct": validate_peak(peak, answer),
        "seconds": time.perf_counter() - t0,
    }
