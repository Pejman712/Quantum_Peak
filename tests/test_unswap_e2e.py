"""End-to-end correctness of the MPO unswapping solve on the committed dataset.

These run :func:`peaked_circuit_sim.bench.compression.unswap_compression` on small
``very_easy`` challenge circuits shipped under :func:`peaked_circuit_sim.bench.data.default_qasm_dir`
and assert the predicted peak bitstring equals the exact statevector peak and matches the
known answer. Kept to circuits with at most 8 qubits so the whole module runs in a couple of
seconds on CPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from peaked_circuit_sim.bench.compression import (
    exact_peak,
    load_answers,
    load_circuit,
    strip_measurements,
    unswap_compression,
)
from peaked_circuit_sim.bench.data import (
    default_answers_dir,
    default_qasm_dir,
    num_qubits_of,
)

# Circuit stems the e2e check is allowed to consider, smallest first. Only those that exist
# on disk and are small enough to stay fast (<= 8 qubits) are exercised; "challenge-8_1" is
# always present, so the parametrization is never empty (which would register as a skip).
_CANDIDATE_STEMS: tuple[str, ...] = ("challenge-8_1", "challenge-8_11", "challenge-16_2")
_MAX_QUBITS_FOR_E2E: int = 8


def _fast_very_easy_circuits() -> list[str]:
    """Select the candidate ``very_easy`` circuit stems that exist and are small/fast.

    A stem is included only if its ``.qasm`` file is present under the ``very_easy`` tier and
    declares at most :data:`_MAX_QUBITS_FOR_E2E` qubits, so the parametrized e2e stays fast.

    Args:
        None.

    Returns:
        list[str]: Existing, small candidate circuit stems (always non-empty).
    """
    tier = default_qasm_dir() / "very_easy"
    selected: list[str] = []
    for stem in _CANDIDATE_STEMS:
        path = tier / f"{stem}.qasm"
        if path.exists() and num_qubits_of(path) <= _MAX_QUBITS_FOR_E2E:
            selected.append(stem)
    assert selected, "expected at least challenge-8_1 to be present and small"
    return selected


def _assert_peak_matches(stem: str) -> None:
    """Run the unswap solve on a circuit and assert its peak is exact and correct.

    Args:
        stem (str): The challenge stem (e.g. ``"challenge-8_1"``) under the ``very_easy`` tier.

    Returns:
        None.
    """
    path: Path = default_qasm_dir() / "very_easy" / f"{stem}.qasm"
    qc = strip_measurements(load_circuit(str(path)))
    answers = load_answers(str(default_answers_dir()))
    answer = answers.get(stem)

    result = unswap_compression(qc, max_bond=256, cutoff=0.002, shots=200, seed=123, answer=answer)

    assert result["peak_bitstring"] == exact_peak(qc)
    assert result["peak_correct"] is True


def test_unswap_e2e_challenge_8_1() -> None:
    """challenge-8_1: the unswap peak equals the exact peak and matches the answer.

    Args:
        None.

    Returns:
        None.
    """
    _assert_peak_matches("challenge-8_1")


@pytest.mark.parametrize("stem", _fast_very_easy_circuits())
def test_unswap_e2e_fast_very_easy(stem: str) -> None:
    """Each small ``very_easy`` circuit's unswap peak is exact and matches its answer.

    Args:
        stem (str): The challenge stem provided by the parametrization.

    Returns:
        None.
    """
    _assert_peak_matches(stem)
