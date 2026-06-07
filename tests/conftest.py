"""Shared pytest fixtures and policy hooks for the test suite.

This project's policy forbids skipped tests: a skipped or xfail-without-run test hides
missing coverage. The :func:`pytest_runtest_makereport` hook below rewrites any ``skipped``
outcome into a hard failure so the suite cannot silently pass with un-run tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from qiskit import QuantumCircuit

if TYPE_CHECKING:
    from collections.abc import Iterator

    from _pytest.nodes import Item
    from _pytest.reports import TestReport
    from _pytest.runner import CallInfo


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: Item, call: CallInfo[None]) -> Iterator[None]:
    """Turn any SKIPPED test outcome into a FAILURE.

    The project policy forbids skipped/xfail tests. This wrapper inspects each phase's
    report and, when the outcome is ``"skipped"``, rewrites it to ``"failed"`` with an
    explanatory longrepr so the run fails loudly instead of reporting a skip.

    Args:
        item (Item): The test item being reported on.
        call (CallInfo[None]): The result of the test phase call.

    Returns:
        Iterator[None]: The hookwrapper generator; the produced report is mutated in place.
    """
    outcome = yield
    report: TestReport = outcome.get_result()
    if report.skipped:
        report.outcome = "failed"
        reason = ""
        if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
            reason = report.longrepr[2]
        report.longrepr = (
            f"Test was SKIPPED but the project policy forbids skipped tests "
            f"(reason: {reason!r}). Treating as a FAILURE."
        )


@pytest.fixture()
def bell_circuit() -> QuantumCircuit:
    """A tiny 2-qubit Bell-state circuit.

    Args:
        None.

    Returns:
        QuantumCircuit: A 2-qubit circuit applying ``h(0)`` then ``cx(0, 1)``.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


@pytest.fixture()
def mixed_arity_circuit() -> QuantumCircuit:
    """A 3-qubit circuit mixing 1-qubit and 2-qubit gates (including a SWAP).

    Args:
        None.

    Returns:
        QuantumCircuit: A 3-qubit circuit with ``rx(0)``, ``rz(1)``, ``cx(0, 1)`` and
        ``swap(1, 2)`` -- two 1-qubit gates and two 2-qubit gates pre-transpile.
    """
    qc = QuantumCircuit(3)
    qc.rx(0.5, 0)
    qc.rz(0.5, 1)
    qc.cx(0, 1)
    qc.swap(1, 2)
    return qc
