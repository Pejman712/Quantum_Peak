"""Tests for peak validation and exact-peak computation in
:mod:`peaked_circuit_sim.bench.compression`.

:func:`validate_peak` accepts a predicted peak in either bit-order convention (the repo's
site order or its reversal), returning ``None`` when either input is missing.
:func:`exact_peak` computes the most-probable bitstring of a small circuit by full
statevector simulation, in q0..q(n-1) order.
"""

from __future__ import annotations

from qiskit import QuantumCircuit

from peaked_circuit_sim.bench.compression import exact_peak, validate_peak


def test_validate_peak_exact_match() -> None:
    """An exact match in the same orientation is True.

    Args:
        None.

    Returns:
        None.
    """
    assert validate_peak("1010", "1010") is True


def test_validate_peak_reversed_match() -> None:
    """A match only after reversal is still True.

    Args:
        None.

    Returns:
        None.
    """
    # "1100"[::-1] == "0011" -> matches the answer.
    assert validate_peak("1100", "0011") is True


def test_validate_peak_no_match() -> None:
    """When neither orientation matches, the result is False.

    Args:
        None.

    Returns:
        None.
    """
    assert validate_peak("1010", "1111") is False


def test_validate_peak_none_or_empty_inputs() -> None:
    """A None or empty peak/answer yields None.

    Args:
        None.

    Returns:
        None.
    """
    none_str: str | None = None
    assert validate_peak(none_str, "1010") is None
    assert validate_peak("1010", none_str) is None
    assert validate_peak("", "1010") is None
    assert validate_peak("1010", "") is None
    assert validate_peak(none_str, none_str) is None


def test_exact_peak_returns_bitstring_of_length_n() -> None:
    """exact_peak on QuantumCircuit(2) with x(0) returns a length-2 0/1 string.

    The state is |q0=1, q1=0>; in q0..q(n-1) order the peak is "10".

    Args:
        None.

    Returns:
        None.
    """
    qc = QuantumCircuit(2)
    qc.x(0)
    peak = exact_peak(qc)
    assert isinstance(peak, str)
    assert len(peak) == qc.num_qubits
    assert set(peak) <= {"0", "1"}
    assert peak == "10"  # q0 == 1, q1 == 0, in q0..q(n-1) order
