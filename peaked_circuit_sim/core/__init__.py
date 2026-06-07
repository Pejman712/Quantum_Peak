"""Core simulation methods.

* :mod:`~peaked_circuit_sim.core.circuit_mpo` -- MPO construction and composition primitives.
* :mod:`~peaked_circuit_sim.core.unswap` -- MPO iterative cancellation + unswapping.
* :mod:`~peaked_circuit_sim.core.utils` -- circuit layering, TNO contraction, sampling, backends.

``get_bond_sizes`` is re-exported from :mod:`~peaked_circuit_sim.core.unswap` (the MPO chain-bond
helper). The like-named all-pairs helper in :mod:`~peaked_circuit_sim.core.utils` is intentionally
*not* re-exported here to avoid the name collision; access it as ``core.utils.get_bond_sizes``.
"""

from __future__ import annotations

from .circuit_mpo import apply_circuit, apply_mpo, apply_swaps, mpo_from_circuit
from .unswap import (
    get_bond_sizes,
    get_good_swaps,
    mpo_compress_unswap,
    mpo_to_mps,
    rewire_layers,
    swap_perm,
    unswap,
)
from .utils import (
    DEVICE,
    bitstring_probability,
    contract_core,
    elem_counts,
    extract_bitstring,
    get_tn_info,
    iter_layers,
    merge_gates,
    merge_layers,
    sample_tns,
    tno_to_tne,
    to_backend_cuda,
)

__all__ = [
    "DEVICE",
    "apply_circuit",
    "apply_mpo",
    "apply_swaps",
    "bitstring_probability",
    "contract_core",
    "elem_counts",
    "extract_bitstring",
    "get_bond_sizes",
    "get_good_swaps",
    "get_tn_info",
    "iter_layers",
    "merge_gates",
    "merge_layers",
    "mpo_compress_unswap",
    "mpo_from_circuit",
    "mpo_to_mps",
    "rewire_layers",
    "sample_tns",
    "swap_perm",
    "tno_to_tne",
    "to_backend_cuda",
    "unswap",
]
