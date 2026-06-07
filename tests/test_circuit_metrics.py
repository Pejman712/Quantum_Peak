"""Tests for the gate-count / depth metrics in :mod:`peaked_circuit_sim.bench.compression`.

These pin the *correct* behaviour of :func:`circuit_metrics`, :func:`compression_ratio` and
:func:`transpile_circuit` using qiskit only (no PyZX, no MQT QCEC):

* gates bucketed by qubit arity, SWAP counting as a single 2-qubit gate pre-transpile;
* non-gate ops (barrier / measure / ...) never altering gate counts or depth;
* ``depth_2q`` excluding 2-qubit *non-gate* ops;
* the NaN-on-zero-denominator contract of :func:`compression_ratio`;
* SWAP decomposing into 3 CX after transpiling to the ``rx``/``rz``/``cx`` basis.
"""

from __future__ import annotations

import math

from qiskit import QuantumCircuit

from peaked_circuit_sim.bench.compression import (
    circuit_metrics,
    compression_ratio,
    transpile_circuit,
)


def _mixed_circuit() -> QuantumCircuit:
    """Build the canonical 3-qubit mixed-arity circuit used across several tests.

    Args:
        None.

    Returns:
        QuantumCircuit: A 3-qubit circuit with ``rx(0)``, ``rz(1)``, ``cx(0, 1)`` and
        ``swap(1, 2)``.
    """
    qc = QuantumCircuit(3)
    qc.rx(0.5, 0)
    qc.rz(0.5, 1)
    qc.cx(0, 1)
    qc.swap(1, 2)
    return qc


def test_arity_bucketing() -> None:
    """rx + rz + cx + swap buckets as 2 one-qubit, 2 two-qubit, 0 other gates.

    Args:
        None.

    Returns:
        None.
    """
    metrics = circuit_metrics(_mixed_circuit())
    assert metrics["gates_1q"] == 2
    assert metrics["gates_2q"] == 2  # SWAP is ONE 2q gate pre-transpile
    assert metrics["gates_other"] == 0
    assert metrics["gates_total"] == 4


def test_non_gate_ops_do_not_change_gate_counts() -> None:
    """A trailing barrier leaves gates_1q / gates_2q / gates_total unchanged.

    Args:
        None.

    Returns:
        None.
    """
    base = _mixed_circuit()
    with_barrier = _mixed_circuit()
    with_barrier.barrier()

    m_base = circuit_metrics(base)
    m_barrier = circuit_metrics(with_barrier)
    assert m_barrier["gates_1q"] == m_base["gates_1q"]
    assert m_barrier["gates_2q"] == m_base["gates_2q"]
    assert m_barrier["gates_total"] == m_base["gates_total"]


def test_depth_2q_excludes_two_qubit_non_gate_ops() -> None:
    """depth_2q counts only 2-qubit gates, ignoring 2-qubit barriers.

    rx(0) + barrier([1,2]) + cx(1,2) has one 2-qubit *gate* -> depth_2q == 1.
    cx(0,1) + barrier([0,1]) + cx(0,1) has two 2-qubit gates on the same wires
    separated by a barrier -> depth_2q == 2 (the barrier is not counted but does not
    merge the two CX layers either).

    Args:
        None.

    Returns:
        None.
    """
    qc1 = QuantumCircuit(3)
    qc1.rx(0.5, 0)
    qc1.barrier([1, 2])
    qc1.cx(1, 2)
    assert circuit_metrics(qc1)["depth_2q"] == 1

    qc2 = QuantumCircuit(2)
    qc2.cx(0, 1)
    qc2.barrier([0, 1])
    qc2.cx(0, 1)
    assert circuit_metrics(qc2)["depth_2q"] == 2


def test_depth_2q_unaffected_by_barrier_arity() -> None:
    """A barrier over 1, 2 or 3 qubits after a single CX keeps depth_2q == 1.

    Args:
        None.

    Returns:
        None.
    """
    for barrier_width in (1, 2, 3):
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.barrier(list(range(barrier_width)))
        assert circuit_metrics(qc)["depth_2q"] == 1, f"barrier over {barrier_width} qubit(s) changed depth_2q"


def test_depth_excludes_non_gate_ops() -> None:
    """An all-barrier / all-measure circuit has depth == 0 and depth_2q == 0.

    Args:
        None.

    Returns:
        None.
    """
    qc = QuantumCircuit(2, 2)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    qc.barrier()
    metrics = circuit_metrics(qc)
    assert metrics["depth"] == 0
    assert metrics["depth_2q"] == 0
    assert metrics["gates_total"] == 0


def test_one_qubit_only_circuit() -> None:
    """Three single-qubit rotations on distinct qubits have no 2q gates or depth.

    Args:
        None.

    Returns:
        None.
    """
    qc = QuantumCircuit(3)
    qc.rx(0.1, 0)
    qc.rz(0.2, 1)
    qc.rx(0.3, 2)
    metrics = circuit_metrics(qc)
    assert metrics["gates_2q"] == 0
    assert metrics["gates_other"] == 0
    assert metrics["depth_2q"] == 0
    assert metrics["gates_1q"] == 3


def test_return_type_contract() -> None:
    """Every value returned by circuit_metrics is a plain Python int.

    Args:
        None.

    Returns:
        None.
    """
    metrics = circuit_metrics(_mixed_circuit())
    for key, value in metrics.items():
        assert type(value) is int, f"{key} -> {value!r} is {type(value)}, expected int"


def test_compression_ratio_nan_on_zero_denominator() -> None:
    """Ratios are NaN where the original metric is 0, else compressed/original.

    For a 1q-only original (gates_2q == 0, depth_2q == 0) the gates_2q_ratio and
    depth_2q_ratio are NaN; a non-zero metric yields the exact compressed/original ratio.

    Args:
        None.

    Returns:
        None.
    """
    original = QuantumCircuit(3)
    original.rx(0.1, 0)
    original.rz(0.2, 1)
    original.rx(0.3, 2)  # gates_1q == 3, gates_2q == 0, depth_2q == 0

    compressed = QuantumCircuit(3)
    compressed.rx(0.1, 0)  # gates_1q == 1

    orig_m = circuit_metrics(original)
    comp_m = circuit_metrics(compressed)
    ratios = compression_ratio(orig_m, comp_m)

    assert math.isnan(ratios["gates_2q_ratio"])
    assert math.isnan(ratios["depth_2q_ratio"])
    # Non-zero denominator: 1 one-qubit gate out of 3.
    assert ratios["gates_1q_ratio"] == 1 / 3
    assert ratios["gates_total_ratio"] == 1 / 3


def test_transpile_grows_two_qubit_gates_via_swap_decomposition() -> None:
    """Transpiling a SWAP to rx/rz/cx at level 1 turns it into 3 CX, raising gates_2q.

    Args:
        None.

    Returns:
        None.
    """
    qc = _mixed_circuit()
    pre = circuit_metrics(qc)["gates_2q"]  # == 2 (cx + swap)

    transpiled = transpile_circuit(qc, level=1, basis=["rx", "rz", "cx"])
    post = circuit_metrics(transpiled)["gates_2q"]

    # SWAP -> 3 CX, so the single CX plus the decomposed SWAP give at least 3 two-qubit gates.
    assert post >= 3
    assert post > pre
