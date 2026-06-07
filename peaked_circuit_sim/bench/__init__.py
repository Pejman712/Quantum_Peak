"""Benchmark harness: gate-level vs tensor-network compression of peaked circuits.

* :mod:`~peaked_circuit_sim.bench.compression` -- per-circuit measurement primitives.
* :mod:`~peaked_circuit_sim.bench.data` -- circuit ordering and default data locations.
* :mod:`~peaked_circuit_sim.bench.runner` -- single-circuit workers and the climb driver.
* :mod:`~peaked_circuit_sim.bench.report` -- aggregate the per-circuit JSONs into tables.
"""

from __future__ import annotations

from .compression import (
    BASIS_GATES,
    circuit_metrics,
    compression_ratio,
    exact_peak,
    load_answers,
    load_circuit,
    mps_distillation,
    multi_block_compression,
    pyzx_optimize,
    run_bounded,
    strip_measurements,
    tno_compression,
    transpile_circuit,
    unswap_compression,
    validate_peak,
    verify_equivalent,
)

__all__ = [
    "BASIS_GATES",
    "circuit_metrics",
    "compression_ratio",
    "exact_peak",
    "load_answers",
    "load_circuit",
    "mps_distillation",
    "multi_block_compression",
    "pyzx_optimize",
    "run_bounded",
    "strip_measurements",
    "tno_compression",
    "transpile_circuit",
    "unswap_compression",
    "validate_peak",
    "verify_equivalent",
]
