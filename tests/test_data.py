"""Tests for the dataset-location helpers in :mod:`peaked_circuit_sim.bench.data`.

Pins the difficulty ordering, the total number of committed QASM files and their
simplest-first ordering, and the qubit-count parser against the shipped dataset.
"""

from __future__ import annotations

from peaked_circuit_sim.bench.data import (
    DIFFICULTY_ORDER,
    default_qasm_dir,
    num_qubits_of,
    ordered_files,
)


def test_difficulty_order() -> None:
    """DIFFICULTY_ORDER is the canonical simplest-first ranking.

    Args:
        None.

    Returns:
        None.
    """
    assert DIFFICULTY_ORDER == ["very_easy", "easy", "moderate", "hard", "very_hard"]


def test_ordered_files_count_and_first_tier() -> None:
    """ordered_files enumerates all 50 circuits, simplest tier first.

    Args:
        None.

    Returns:
        None.
    """
    files = ordered_files(default_qasm_dir())
    assert len(files) == 50
    assert files[0][0] == "very_easy"


def test_num_qubits_of_challenge_8_1() -> None:
    """num_qubits_of reads the qreg width of challenge-8_1.qasm as 8.

    Args:
        None.

    Returns:
        None.
    """
    path = default_qasm_dir() / "very_easy" / "challenge-8_1.qasm"
    assert num_qubits_of(path) == 8
