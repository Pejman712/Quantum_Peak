# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Restructured the project from a loose collection of top-level scripts into an
  installable Python package, `peaked_circuit_sim`, organized into `core`,
  `bench`, and `hpc` subpackages.
- A unified `peaked-sim` command-line interface (console script) exposing the
  `bench`, `unswap`, `climb`, `report`, and `multiblock` subcommands, which
  consolidate the behavior previously spread across the standalone
  `run_all.py`, `run_bench.py`, `run_gate_sweep.py`, `run_unswap.py`,
  `summarize_results.py`, and `consolidate.py` scripts.
- The 50 QMill challenge circuits (10 very_easy, 17 easy, 8 moderate, 7 hard,
  8 very_hard) under `data/qasm/<tier>/`, together with the answer-bitstring
  CSVs under `data/answers/` (very_easy, easy, moderate, hard; very_hard has no
  published answers).
- A `pytest` test suite covering the core tensor-network and benchmarking code.
- GitHub Actions CI (lint, format check, type check, tests across Python
  3.10/3.11/3.12) that fails the build on any failing or skipped test, a
  changelog-enforcement workflow, Dependabot configuration for `pip` and
  GitHub Actions, a pull request template, and a `pre-commit` configuration.

### Changed

- Promoted the experimental notebook/script code into a typed, importable API:
  `peaked_circuit_sim` now re-exports the stable entry points
  (`mpo_compress_unswap`, `mpo_to_mps`, `unswap`, `contract_core`, `tno_to_tne`,
  `extract_bitstring`, `sample_tns`, `bitstring_probability`, `iter_layers`,
  `merge_layers`, `merge_gates`, `get_tn_info`, `to_backend_cuda`, `apply_mpo`,
  `apply_circuit`, `apply_swaps`, `mpo_from_circuit`).

### Removed

- The import-time logging side effect and unused/dead imports from the core
  modules, so importing the package no longer mutates global logging state.
