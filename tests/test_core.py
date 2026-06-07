"""Tests for the tensor-network core helpers.

Covers the pure permutation algebra of :func:`peaked_circuit_sim.core.unswap.swap_perm`,
the MPO construction round-trip of :func:`peaked_circuit_sim.core.circuit_mpo.mpo_from_circuit`
(via :func:`qiskit_quimb.quimb_circuit`), and the shape of
:func:`peaked_circuit_sim.core.utils.get_tn_info`.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit_quimb import quimb_circuit
from quimb.tensor import Circuit

from peaked_circuit_sim.core.circuit_mpo import mpo_from_circuit
from peaked_circuit_sim.core.unswap import swap_perm
from peaked_circuit_sim.core.utils import get_tn_info


def test_swap_perm_composition() -> None:
    """swap_perm applies a list of transpositions to a permutation.

    Swapping positions (0,1) then (2,3) on [0,1,2,3] gives [1,0,3,2].

    Args:
        None.

    Returns:
        None.
    """
    assert swap_perm([0, 1, 2, 3], [(0, 1), (2, 3)]) == [1, 0, 3, 2]


def test_mpo_from_circuit_site_count() -> None:
    """mpo_from_circuit yields an MPO with one site per qubit.

    Args:
        None.

    Returns:
        None.
    """
    for num_qubits in (2, 3):
        qc = QuantumCircuit(num_qubits)
        qc.h(0)
        for q in range(num_qubits - 1):
            qc.cx(q, q + 1)
        circ = quimb_circuit(qc, Circuit, to_backend=None)
        mpo = mpo_from_circuit(circ)
        assert len(mpo.sites) == num_qubits


def test_get_tn_info_keys() -> None:
    """get_tn_info returns a dict with the size-summary keys.

    Args:
        None.

    Returns:
        None.
    """
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    mpo = mpo_from_circuit(quimb_circuit(qc, Circuit, to_backend=None))

    info = get_tn_info(mpo)
    assert isinstance(info, dict)
    for key in ("max_bond", "total_elems", "num_tensors"):
        assert key in info
    assert info["num_tensors"] == 3
