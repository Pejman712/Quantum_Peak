"""Classical simulation of peaked quantum circuits.

Reference implementation of the methods in Kremer & Dupuis, *Efficient Classical
Simulation of Heuristic Peaked Quantum Circuits*. Three approaches live under
:mod:`peaked_circuit_sim.core`:

* **MPO iterative cancellation + unswapping** -- :func:`mpo_compress_unswap` / :func:`mpo_to_mps`
* **TNO contraction** -- :func:`contract_core` / :func:`tno_to_tne` / :func:`extract_bitstring`
* shared circuit-layering and tensor-network helpers

The benchmark harness lives in :mod:`peaked_circuit_sim.bench` and the LUMI/SLURM worker in
:mod:`peaked_circuit_sim.hpc`. A command-line entry point is installed as ``peaked-sim``.
"""

from __future__ import annotations

from .core import (
    apply_circuit,
    apply_mpo,
    apply_swaps,
    bitstring_probability,
    contract_core,
    extract_bitstring,
    get_tn_info,
    iter_layers,
    merge_gates,
    merge_layers,
    mpo_compress_unswap,
    mpo_from_circuit,
    mpo_to_mps,
    sample_tns,
    tno_to_tne,
    to_backend_cuda,
    unswap,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "apply_circuit",
    "apply_mpo",
    "apply_swaps",
    "bitstring_probability",
    "contract_core",
    "extract_bitstring",
    "get_tn_info",
    "iter_layers",
    "merge_gates",
    "merge_layers",
    "mpo_compress_unswap",
    "mpo_from_circuit",
    "mpo_to_mps",
    "sample_tns",
    "tno_to_tne",
    "to_backend_cuda",
    "unswap",
]
