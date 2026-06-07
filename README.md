# Classical Simulation of Peaked Quantum Circuits

Code for classically simulating the peaked quantum circuits described in [Gharibyan et al. (arXiv:2510.25838)](https://arxiv.org/abs/2510.25838). This repository contains the methods used in our paper *Efficient Classical Simulation of Heuristic Peaked Quantum Circuits*.

The peaked circuit QASM files are available from the [BlueQubit Peak Portal](https://app.bluequbit.io/hackathons/oEOtLSSrPSVH60Ah?tab=problems) and the [Quantum Advantage Tracker](https://quantum-advantage-tracker.github.io).

## Methods

Three simulation approaches are included, each targeting different circuit types and sizes:

### Low-Bond MPS with Bitstring Distillation

Runs a low-bond-dimension MPS simulation that does not resolve the peak directly, then distills the peak bitstring from samples via majority voting on individual bit probabilities. Useful as a fast heuristic for circuits where exact contraction is not needed.

- **Notebook**: `notebooks/peaked-circuit-distillation.ipynb`
- **Target**: Moderate-depth circuits (e.g., `P4_golden_mountain`, 48 qubits, 5096 CZ gates)
- **Hardware**: Single GPU, ~6 minutes

### Tensor Network Operator (TNO) Contraction

A TNO-based contraction. Iteratively absorbs circuit layers from both sides of the midpoint and compresses using tensor network methods. Works well for circuits that have no hidden permutations.

- **Notebooks**: `notebooks/peaked-circuit-tno.ipynb` (GPU), `notebooks/peaked-circuit-tno-cpu.ipynb` (CPU)
- **Target**: Peak circuits without permutations (e.g., `peaked_circuit_heavy_hex_49x4020`, `peaked_circuit_heavy_hex_49x5072`).
- **Hardware**: Single GPU or CPU, seconds to minutes


### MPO Iterative Cancellation with Unswapping

Splits the circuit at the midpoint and transpiles it to linear connectivity. Then contracts both halves into a central Matrix Product Operator (MPO), and uses a greedy "unswapping" procedure to extract hidden permutation structure and keep the MPO size bounded. Produces near-exact samples from the circuit output distribution.

- **Notebook**: `notebooks/peaked-circuit-unswapping.ipynb`
- **Target**: Large all-to-all circuits (e.g., `peaked_circuit_P9_Hqap_56x1917`, 56 qubits, 1917 gates) with hidden permutations.
- **Hardware**: Single GPU (Nvidia A100 80 GB), ~1 hour runtime


## Installation

The methods are packaged as `peaked_circuit_sim`. Install editable from the repo root:

```bash
pip install -e .                # core methods + CLI (peaked-sim)
pip install -e ".[bench]"       # + pyzx and mqt-qcec for the gate-level compression benchmark
pip install -e ".[notebooks]"   # + jupyter, matplotlib, pandas to run the example notebooks
pip install -e ".[dev]"         # + pytest, ruff, mypy, pre-commit for development
```

Python 3.10+ is required. The core depends on numpy, qiskit, quimb, qiskit-quimb, autoray,
cotengra, and torch (the TN backends default to `cuda`; pass `to_backend=None` to force CPU).

## Quickstart (CLI)

Installing the package exposes the `peaked-sim` console script. It drives the benchmark workers and
solvers over the bundled dataset under `data/qasm/<tier>/`:

```bash
# Solve one circuit with the MPO unswapping method
peaked-sim unswap data/qasm/very_easy/challenge-8_1.qasm out.json --max-bond 1024 --cutoff 0.002

# Gate-vs-tensor-network benchmark for one circuit
peaked-sim bench data/qasm/very_easy/challenge-8_1.qasm out.json --mode full

# Climb the whole dataset simplest-first, each circuit subprocess-isolated and wall-clock capped
peaked-sim climb --method bench --parallel --mode gate     # fast gate-level sweep over all tiers
peaked-sim climb --method bench                            # full benchmark (gate-level + TN)
peaked-sim climb --method unswap --max-qubits 32          # unswapping climb, laptop-bounded

# Aggregate the per-circuit JSONs into comparison tables
peaked-sim report --results-dir bench_results --consolidated

# Multi-block cancellation experiment, validated against the known answers
peaked-sim multiblock --max-qubits 24 --blocks 1,3,6
```

The dataset location can be overridden with the `PEAKED_DATA_DIR` environment variable (a root
holding `qasm/` and `answers/`). On HPC the GPU unswapping worker is run as a module:
`python -m peaked_circuit_sim.hpc.lumi_solve <qasm> <out> --gpu ...` (see [docs/LUMI_UNSWAP.md](docs/LUMI_UNSWAP.md)).

## Code Structure

```
peaked_circuit_sim/
  core/
    unswap.py        MPO iterative cancellation + unswapping, rewiring, adaptive side selection
    circuit_mpo.py   MPO construction from circuits, MPO-MPO composition, swap application
    utils.py         circuit layering, TNO contraction, MPS sampling, bitstring extraction
  bench/             compression benchmark: metrics, transpile/PyZX/QCEC, TN methods, runners, report
  hpc/lumi_solve.py  per-circuit GPU unswapping worker (run as a module on LUMI)
  cli.py             the `peaked-sim` command-line interface
data/                QMill challenge circuits (qasm/<tier>/) and peak answers (answers/*.csv)
notebooks/           the three example notebooks (now import from peaked_circuit_sim)
docs/                benchmark report and the LUMI runbook
tests/               test suite
```

The three example notebooks (`peaked-circuit-distillation.ipynb`, `peaked-circuit-tno.ipynb` /
`peaked-circuit-tno-cpu.ipynb`, and `peaked-circuit-unswapping.ipynb`) live in `notebooks/` and now
import from the installed `peaked_circuit_sim` package.

## Dataset

The peaked challenge circuits under `data/` are the QMill challenge circuits (courtesy of QMill);
see [data/README.md](data/README.md) for the tier layout and answer-CSV schema.

## Citation

If you use this code, please cite:

```bibtex
@article{kremer2026peaked,
    title   = {Efficient Classical Simulation of Heuristic Peaked Quantum Circuits},
    author  = {Kremer, David and Dupuis, Nicolas},
    year    = {2026},
    eprint  = {2604.21908},
    archivePrefix = {arXiv},
    primaryClass  = {quant-ph},
    url     = {https://arxiv.org/abs/2604.21908}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
