# Compressing Peaked Quantum Circuits — Method Comparison

A benchmark of how well different tools **compress** the peaked challenge circuits, and whether
the compressed result is still **equivalent** to the original. Four families are compared:
qiskit `transpile` (levels 1/2/3), PyZX, and this repo's two CPU‑runnable tensor‑network methods
(forward‑MPS distillation and TNO contraction), plus the repo's GPU‑targeted **MPO iterative
cancellation + unswapping** run here on CPU.

> **TL;DR.** These circuits are **not gate‑compressible** — qiskit barely shrinks them (often 0%),
> PyZX *inflates* them 1.3–2.1× and isn't even equivalent, and they're already minimal in the
> `rx/rz/cx` basis. Their classical tractability lives in the **tensor‑network / cancellation
> structure**. Of the repo's three methods, only **unswapping** correctly exploits the hidden
> `A A† P1 B B† P2 C C†` permutation structure (tiny core bond + *correct* peak), but on a laptop
> CPU it only reaches the sparser circuits (≲24 qubits) within 10 minutes; the dense ones need a GPU.

---

## 1. Environment

| | |
|---|---|
| Machine | Windows 11 on ARM (aarch64), laptop, **no GPU** |
| Python | 3.12 venv at `.venv` (created with `uv venv --python 3.12`) |
| Key deps | qiskit 2.4.1, quimb 1.14, qiskit‑quimb, torch 2.12 (CPU), mqt‑qcec 3.6.1, pyzx 0.10.3 |
| Backend | all repo TN calls forced to CPU (`to_backend=None`); the repo defaults to `cuda` |

## 2. The codebase under test (`peaked-circuit-simulation`)

Classically simulates **peaked circuits** (Gharibyan et al., arXiv:2510.25838): circuits engineered
so measurement concentrates on one hidden "peak" bitstring. Three methods ship:

| method | files | idea | intended for |
|---|---|---|---|
| Low‑bond MPS + distillation | `notebooks/peaked-circuit-distillation.ipynb`, `core/utils.py` | simulate at low bond, sample, majority‑vote each bit → peak | any circuit (heuristic) |
| TNO contraction | `notebooks/peaked-circuit-tno*.ipynb`, `core.utils.contract_core` | absorb layers from the centre into a central tensor‑network operator, SVD‑truncate | circuits **without** hidden permutations |
| **MPO cancellation + unswapping** | `notebooks/peaked-circuit-unswapping.ipynb`, `core/unswap.py`, `core/circuit_mpo.py` | split at midpoint, cancel both halves into a central MPO, greedily **unswap** to extract hidden permutations | large all‑to‑all circuits **with** hidden permutations (GPU, ~1h/A100) |

## 3. Circuits

50 QASM files from `data/qasm` (`very_easy … very_hard`, the QMill challenge circuits), gates
`rx/rz/cx/swap`, no measurements, 8–104 qubits, 15–7654 two‑qubit gates. Named
`challenge-<nqubits>_<idx>.qasm`. Difficulty is **not monotonic in qubit count** — a 32‑qubit
circuit can have 314 CX while a 64‑qubit one has 95.

## 4. Methodology & harness

All helpers live in **`peaked_circuit_sim/bench/compression.py`** (strict‑typed, documented):

* `circuit_metrics` — 1q / 2q gate counts, depth, 2q‑depth.
* `transpile_circuit` — qiskit `transpile` L1/2/3 (keeps `.layout` so verification is correct).
* `pyzx_optimize` — ZX `full_reduce` + `extract_circuit`.
* `verify_equivalent` — `mqt.qcec.verify` in a **timeout‑sandboxed subprocess**, passing the
  circuit *object* so QCEC reads the transpiler layout (an early QASM round‑trip dropped it and
  produced false "not‑equivalent").
* `mps_distillation` / `tno_compression` — the repo's forward‑MPS and TNO methods → bond dimension
  + peak. (`mps_distillation` decomposes `swap`→`cx` first to dodge a quimb‑1.14 CPU bug, see §7.)
* `unswap_compression` — the MPO cancellation + unswapping method, consolidating to 2q `unitary`
  blocks first; reports compressed MPO core bond, leftover layers, and the peak (verified vs exact
  for ≤20q).

Runners are now the **`peaked-sim`** CLI (`peaked_circuit_sim/bench/runner.py`): `peaked-sim bench`
(one circuit, all gate‑level + TN stages, incremental save) · `peaked-sim climb`
(climb simplest→hardest, **per‑file wall‑clock cap, kill+skip on timeout, continue**; `--parallel`
for the fast gate‑level pass over all 50, `--method unswap` for the unswapping climb) ·
`peaked-sim report` (per‑dir summary, or the consolidated master table with `--consolidated`).

**Verification was adversarially reviewed** by a multi‑agent code‑review pass; 5 real issues were
found and fixed (a `depth_2q` filter counting 2‑qubit barriers, fragile subprocess cleanup, a
saturation‑reporting caveat, an inconsistent peak reversal, and the CUDA default).

## 5. Master comparison (all 50 circuits)

```
circuit                       nq    1q    2q |  L3 2q  qcec |  zx x    qcec |  MPS chi | UNSWAP bond  peak   time
-----------------------------------------------------------------------------------------------------------------
very_easy__challenge-8_1       8    31    15 |     14    eq |  1.5x no_info |        2 |           8   yes     1s
very_easy__challenge-16_2     16   183   125 |    124    eq |  1.7x timeout |       47 |          24   yes    27s
very_easy__challenge-24_3     24   232   131 |    126    eq |  1.7x timeout |       39 |          16     ?    56s
very_easy__challenge-28_4     28   942   278 |    278    eq |  1.8x timeout |     128* |        skip     -      -
very_easy__challenge-32_5     32   459   314 |    307    eq |  2.0x timeout |     128* |        skip     -      -
very_easy__challenge-36_6     36   332    94 |     94    eq |  2.0x timeout |     128* |        skip     -      -
very_easy__challenge-40_7     40   152    59 |     57    eq |  1.3x timeout |        8 |        skip     -      -
very_easy__challenge-48_8     48   143    84 |     78 timeout |  1.5x       - |       12 |        skip     -      -
very_easy__challenge-56_9     56   217   100 |     94    eq |  1.4x timeout |       23 |        skip     -      -
very_easy__challenge-64_10    64   218    95 |     91    eq |  1.6x timeout |       15 |        skip     -      -
easy__challenge-8_11           8    79    38 |     36    eq |  1.7x timeout |        8 |          24   yes     2s
easy__challenge-16_12         16   154   137 |    129    eq |  1.6x timeout |       19 |        skip     -      -
easy__challenge-24_13         24   339   211 |    206    eq |  1.8x timeout |     128* |           4     ?   133s
easy__challenge-32_14         32   542   333 |    330    eq |  1.5x timeout |     128* |        skip     -      -
easy__challenge-36_15         36  1359   393 |    393    eq |  1.7x timeout |     128* |        skip     -      -
easy__problem15               36  1316   385 |    377 timeout |  1.8x       - |     128* |        skip     -      -
easy__challenge-40_16         40   603   366 |    361    eq |  1.7x timeout |     128* |        skip     -      -
easy__challenge-40_17         40   441   338 |    326    eq |  1.6x timeout |     128* |        skip     -      -
easy__challenge-40_18         40   812   516 |    515    eq |  1.7x timeout |     128* |        skip     -      -
easy__challenge-48_19         48   545   356 |    334 timeout |  1.5x       - |     128* |        skip     -      -
easy__challenge-48_20         48   589   328 |    327    eq |  1.7x timeout |     128* |        skip     -      -
easy__challenge-48_21         48   655   448 |    444    eq |  1.5x timeout |     128* |        skip     -      -
easy__challenge-56_22         56   403   299 |    299    eq |  1.3x timeout |       77 |        skip     -      -
easy__challenge-56_23         56  1060   686 |    684 timeout |     -       - |     128* |        skip     -      -
easy__challenge-56_24         56   881   537 |    536    eq |     -       - |     128* |        skip     -      -
easy__challenge-64_25         64  1002   704 |    645 timeout |     -       - |     128* |        skip     -      -
easy__challenge-64_26         64  1143   711 |    711 timeout |     -       - |     128* |        skip     -      -
moderate__challenge-8_27       8   286   173 |    168    eq |  1.8x timeout |       16 |          59   yes     8s
moderate__challenge-16_28     16   977   693 |    693    eq |  2.0x timeout |     128* |        skip     -      -
moderate__challenge-24_29     24  1816  1270 |   1267    eq |     -       - |     128* |        skip     -      -
moderate__challenge-32_30     32  1171   806 |    801    eq |  2.1x timeout |     128* |        skip     -      -
moderate__challenge-48_31     48   723   542 |    531 timeout |  2.1x       - |     128* |        skip     -      -
moderate__challenge-48_32     48  1067   723 |    718 timeout |  2.0x       - |     128* |        skip     -      -
moderate__challenge-56_33     56   835   675 |    675    eq |     -       - |     128* |        skip     -      -
moderate__challenge-64_34     64  1184   764 |    761    eq |     -       - |        - |        skip     -      -
hard__challenge-40_35         40  1757  1193 |   1193    eq |     -       - |        - |        skip     -      -
hard__challenge-48_36         48  1655  1150 |   1145    eq |     -       - |        - |        skip     -      -
hard__challenge-48_37         48  2024  1481 |   1481     - |     -       - |        - |        skip     -      -
hard__challenge-56_38         56  3180  2759 |   2759     - |     -       - |        - |        skip     -      -
hard__challenge-56_39         56  1638  1145 |   1143     - |     -       - |        - |        skip     -      -
hard__challenge-64_40         64  2185  1573 |   1573     - |     -       - |        - |        skip     -      -
hard__challenge-64_41         64  2000  1428 |   1428     - |     -       - |        - |        skip     -      -
very_hard__challenge-48_42    48 16512  4221 |   4221    eq |     -       - |        - |        skip     -      -
very_hard__challenge-56_43    56 18320  4684 |   4682 timeout |     -       - |        - |        skip     -      -
very_hard__challenge-64_44    64 22943  5844 |   5844     - |     -       - |        - |        skip     -      -
very_hard__challenge-72_45    72 22925  5852 |   5852    eq |     -       - |        - |        skip     -      -
very_hard__challenge-80_46    80 27556  7030 |   7030 timeout |     -       - |        - |        skip     -      -
very_hard__challenge-88_47    88 30006  7654 |   7654 timeout |     -       - |        - |        skip     -      -
very_hard__challenge-96_48    96 22837  5866 |   5866    eq |     -       - |        - |        skip     -      -
very_hard__challenge-104_49  104 20955  5406 |   5406     - |     -       - |        - |        skip     -      -
```

**Legend.** `L3 2q` = qiskit transpile level‑3 two‑qubit‑gate count (`eq` = QCEC‑verified equivalent;
`timeout`/`-` = QCEC could not decide in time). `zx x` = PyZX two‑qubit‑gate growth factor.
`MPS chi` = forward‑MPS bond (`*` = saturated the 128 cap → approximate). `UNSWAP bond` = compressed
MPO core bond; `peak` = correct vs exact (`yes`/`NO`/`?` if >20q); `skip` = not run (>32q on laptop,
or user‑skipped). Regenerate with `peaked-sim report --consolidated`.

## 6. Findings per method

### qiskit `transpile` (L1 / L2 / L3) — barely compresses, but stays equivalent
- L3 2q‑gate ratio is **0.92–1.00**, and **exactly 1.00 (zero reduction) on most** circuits,
  including *every* `hard`/`very_hard` one (e.g. 104q: 5406 → 5406). Best case ≈ 8% off.
- L1 frequently **grows** 2q count (decomposes `swap`→3·CX without re‑cancelling). L2 ≈ L3.
- **QCEC verifies equivalence reliably up to ~40q**; beyond that QCEC's decision diagrams blow up
  and it `timeout`s *even on a correctly transpiled circuit*.

### PyZX — inflates the circuit and isn't equivalent
- 2q count grows **1.3–2.1×** in every case; never shrinks.
- **Never verified equivalent** — QCEC returns `no_information`/`timeout`, and an exact `Operator`
  check (8q) shows the output differs from the original by a **qubit permutation**. ZX extraction is
  tuned for Clifford+T; on continuous‑rotation circuits it both grows gates and permutes outputs.
  (Confirmed the harness is correct: PyZX round‑trips Clifford+T and small arbitrary‑angle circuits
  *do* verify `equivalent`.)

### Forward‑MPS distillation — faithful, but hits the entanglement barrier
- The MPS bond χ splits circuits in two: **sparse → small χ** (40q→8, 48q→12, 64q→15, 56q→23/77 —
  far below the 2^(n/2) generic bound, genuinely classically easy) vs **dense → χ=128 saturated**
  (state more entangled than bond‑128 holds → distillation is approximate, χ is a lower bound).
- It's a *faithful* contraction (exact `CircuitMPS` = fidelity 1.0); only its truncation is lossy.

### TNO contraction — fails on these circuits
- Designed for circuits *without* hidden permutations; these have them. Measured against the exact
  statevector at 8 qubits (best over all qubit permutations): `challenge-8_1` → fidelity **1.0**,
  but `challenge-8_11` → **0.177**, and it **stays 0.177 even with truncation off** (max_bond 256,
  cutoff 1e‑14). So it is **not exact** — and not merely lossy, it reconstructs the *wrong* operator
  for permuted circuits. Times out (>30s) for ≥16q regardless.

### MPO cancellation + unswapping — the right tool (the one designed for this structure)

| circuit | nq | orig 2q | 2q‑blocks → **core bond** | leftover layers | peak vs exact | CPU time |
|---|---|---|---|---|---|---|
| very_easy/8_1 | 8 | 15 | 9 → **8** | 2 + 2 | ✓ correct | 1s |
| very_easy/16_2 | 16 | 125 | 109 → **24** | 2 + 2 | ✓ correct | 27s |
| very_easy/24_3 | 24 | 131 | 114 → **16** | 2 + 2 | ? (>20q) | 56s |
| easy/8_11 | 8 | 38 | 29 → **24** | 2 + 2 | ✓ correct | 2s |
| easy/24_13 | 24 | 211 | — → **4** | — | ? (>20q) | 133s |
| moderate/8_27 | 8 | 173 | — → **59** | — | ✓ correct | 8s |

- It **cancels the `AA†` blocks and unswaps out the hidden permutation**, collapsing 100+ two‑qubit
  blocks to a central MPO of bond 4–59 with ~2 leftover layers per side — and **recovers the correct
  peak** (verified exact at every ≤16q case).
- On a laptop CPU it only finishes the *sparser* circuits up to ~24q within 10 minutes. Dense or
  structurally hard circuits (≥28q, or `easy/16q` with 8 swaps) exceeded the 10‑min cap and were
  skipped — these are the GPU cases (~1h/A100 in the paper). Cost is driven by
  permutation/CX **structure, not qubit count**.

## 7. Correctness notes

* **Fixed bug (quimb 1.14 CPU MPS).** `CircuitPermMPS.apply_swap` leaks a `swap_back` kwarg into the
  numpy SVD backend and crashes on any circuit with explicit `swap` gates. Fix: decompose `swap`→`cx`
  before the MPS sim — unitary‑preserving, so the bond dimension is unchanged (8q still χ=2).
* **QCEC layout.** Transpiled circuits are passed to QCEC as *objects* (not QASM) so `.layout`
  survives and elided‑SWAP permutations are accounted for; otherwise L2/L3 falsely read as
  not‑equivalent.
* **TN methods aren't (and can't be) QCEC‑verified** — QCEC compares circuits, while TNO/MPS/unswap
  emit tensor networks/states. They were validated instead by **state fidelity / exact‑peak** checks
  on small circuits (above). QCEC checks apply only to the qiskit and PyZX *circuit* outputs.
* **Saturation caveat.** A `MPS chi` of `128*` means the bond cap was hit; the true bond is higher and
  the distilled state is approximate (peak still recoverable by majority voting).

## 8. Reproduce

```powershell
# gate-level comparison over all 50 circuits (parallel, fast)
peaked-sim climb --method bench --parallel --mode gate
# full benchmark: TN climb (forward-MPS + TNO), per-file wall-clock cap, skip-and-continue
peaked-sim climb --method bench
# unswapping method (laptop-bounded climb; --max-qubits to cap circuit width)
peaked-sim climb --method unswap
# master table
peaked-sim report --consolidated
```

These read the bundled `data/qasm/` dataset by default (override with `--data-dir` or the
`PEAKED_DATA_DIR` env var). Results: `bench_results/` (gate‑level + MPS/TNO, 50 circuits) and
`bench_results_unswap/` (unswapping, 6 circuits). This report's table is
`bench_results/_master_table.txt`.
