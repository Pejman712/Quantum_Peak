"""LUMI / SLURM execution helpers for the MPO unswapping solver.

:mod:`~peaked_circuit_sim.hpc.lumi_solve` is the per-circuit worker the SLURM job array
(``hpc/lumi_unswap.slurm``) launches inside the CSC Qiskit Singularity container. Run it as a
module: ``python -m peaked_circuit_sim.hpc.lumi_solve <circuit.qasm> <out.json> [--gpu] ...``.
"""

from __future__ import annotations
