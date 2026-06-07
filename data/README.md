# Dataset

The peaked challenge circuits in this directory are the **QMill challenge circuits** (courtesy of
QMill). They are also available from the [BlueQubit Peak Portal](https://app.bluequbit.io/hackathons/oEOtLSSrPSVH60Ah?tab=problems)
and the [Quantum Advantage Tracker](https://quantum-advantage-tracker.github.io).

## Layout

```
data/
  qasm/
    very_easy/   10 circuits
    easy/        17 circuits
    moderate/     8 circuits
    hard/         7 circuits
    very_hard/    8 circuits
  answers/
    very_easy_bitstrings.csv
    easy_bitstrings.csv
    moderate_bitstrings.csv
    hard_bitstrings.csv
```

`qasm/` holds 50 OpenQASM 2.0 circuits across five difficulty tiers, named
`challenge-<nqubits>_<idx>.qasm`. Gates are in the `rx/rz/cx/swap` family with no measurements, over
8–104 qubits. Difficulty is **not** monotonic in qubit count — a circuit's hardness is driven by its
permutation/entanglement structure, not its width.

The default data root is `<repo>/data`. Set the `PEAKED_DATA_DIR` environment variable to a root
holding `qasm/` and `answers/` subdirectories to override it (useful for an installed package whose
`data/` is not co-located).

## Answers CSV schema

Each `answers/<tier>_bitstrings.csv` lists the known peak bitstring per circuit, with columns:

| column | meaning |
|--------|---------|
| `challenge` | circuit name (matches the `.qasm` stem, e.g. `challenge-8_1`) |
| `qubits` | number of qubits |
| `method` | how the answer was obtained (e.g. `statevector`) |
| `bitstring` | the peak bitstring |
| `probability` | probability mass on the peak |
| `status` | `success` if the peak was resolved |

There is **no answer CSV for the `very_hard` tier** — those circuits are unsolved here, so peaks
computed by the methods cannot be validated against a reference.

## Bitstring ordering

The `bitstring` values follow **qiskit / big-endian** order (qubit `n-1` first, qubit `0` last). The
tensor-network methods sample in MPS site order and map back to qubit order via the final
permutation. The site-order ↔ qiskit-order reversal is handled by
`peaked_circuit_sim.bench.compression.validate_peak`, which accepts a peak that matches the answer
either directly or reversed (`peak[::-1] == answer`).
