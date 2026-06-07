# Running the unswapping solver on LUMI

How to run **this repo's** MPO iterative-cancellation + unswapping method
(`peaked_circuit_sim.core.unswap`) on LUMI's AMD MI250X GPUs. This is a different method from the
sibling project's Aer-GPU solver in `Quantum_hack_unction/Lumi.md` — that one runs forward
MPS/statevector; this one cancels in operator space and is the right tool for circuits with hidden
permutations where forward MPS saturates (typically the `hard`/`very_hard` tiers).

Two pieces drive a run:
- `peaked_circuit_sim/hpc/lumi_solve.py` — per-circuit worker (load → consolidate → unswap → sample
  → JSON), invoked as a module: `$PY -m peaked_circuit_sim.hpc.lumi_solve <qasm> <out> ...`.
- [../hpc/lumi_unswap.slurm](../hpc/lumi_unswap.slurm) — job array, one circuit per task on one GCD.

Substitute your own project/user for `project_465003017` / `zuhaikha` below.

---

## 0. The make-or-break check first

The unswapping code uses a torch `device="cuda"` backend. LUMI is **AMD/ROCm**; ROCm PyTorch
aliases the device as `"cuda"`, so the code runs unchanged **iff a ROCm `torch` is importable in
the container**. The CSC Qiskit container ships `qiskit-aer-gpu-rocm` but **not necessarily torch**,
so verify this before anything else (in a GPU allocation, since `torch.cuda.is_available()` needs a
GPU):

```bash
srun --account=project_465003017 --partition=small-g --gpus=1 --cpus-per-task=7 --time=00:15:00 --pty bash
/appl/local/quantum/qiskit/run-singularity /appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif \
    python -c "import torch; print('torch', torch.__version__, 'gpu:', torch.cuda.is_available())"
```

- **`gpu: True`** → you're good; continue. The GPU is the whole point — the repo reports ~1 h on an
  A100 for 56 qubits, versus a laptop CPU that stalls around 24 qubits.
- **`ModuleNotFoundError: No module named 'torch'`** — this is the **actual state** of the CSC
  container (`qiskit_2.3.0_csc2.sif`); it ships ROCm **6.4.2** + aer but no torch. You install torch
  yourself, but **not** with `pip --user`: this container has user site-packages disabled (`Can not
  perform a '--user' install`) and a read-only filesystem, so the only writable install location is a
  venv on `/scratch`. Build it with `--system-site-packages` (so it still sees the container's
  qiskit/aer) and pip torch + the quimb stack into it. Two gotchas: (a) put the venv on `/scratch`,
  not `$HOME` (tiny LUMI quota; the torch wheel is ~3 GB); (b) PyTorch's ROCm wheels lag the system
  but bundle their own ROCm userspace and target `gfx90a`, so the **rocm6.3** wheel works against the
  6.4.2 driver.

  ```bash
  # reuse these three; drop them in env.sh and `source` it at the top of every new shell (§2)
  SIF=/appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif
  WRAP=/appl/local/quantum/qiskit/run-singularity
  VENV=/scratch/project_465003017/peaked-unswap/venv

  # build the venv on /scratch (sees the container's qiskit/aer), then pip the deps into it
  $WRAP $SIF bash -lc "python -m venv --system-site-packages $VENV"
  $WRAP $SIF bash -lc "$VENV/bin/pip install --index-url https://download.pytorch.org/whl/rocm6.3 torch"
  $WRAP $SIF bash -lc "$VENV/bin/pip install quimb qiskit-quimb cotengra autoray"
  # install THIS repo's package into the venv (editable) so `-m peaked_circuit_sim.hpc.lumi_solve` resolves
  $WRAP $SIF bash -lc "$VENV/bin/pip install -e /scratch/project_465003017/peaked-unswap"
  # re-check (run inside a GPU allocation, else cuda.is_available() is False)
  $WRAP $SIF bash -lc "$VENV/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'"
  ```

  At **run time** always call the venv's python — `$VENV/bin/python ...`, never the bare `python`
  (that's the container's torch-less system python). The venv was built from the container's python,
  so it only works invoked **through the same container**. The job script honors a `VENV` env var, so
  pass it on the `sbatch` line (see §4) or leave the default `<repo>/venv`. If no `rocm6.3` index is
  found, try `rocm6.2.4`; if a `rocm6.4` index exists, prefer it.

- **Install fails / `gpu: False`** → fall back to `USE_GPU=0` (CPU/numpy — needs **no torch**, just
  the quimb stack). Correct, but only practical for the small tiers (≈≤24q), i.e. no speedup over a
  laptop. The GPU is the whole value here, so it hinges on this ROCm-torch install working.

---

## 1. Copy this repo (package + data) to /scratch

Run **from your laptop** (not inside ssh). The whole repo travels now — the package, its
`pyproject.toml` (needed for the editable install), the `hpc/` job script, and the `data/` circuits
all live in this one repo:

```powershell
# in PowerShell, from c:\dev\peaked-circuit-simulation (these are all the job needs)
scp -i C:\Users\khanm\.ssh\id_ed25519_personal -r `
    peaked_circuit_sim pyproject.toml hpc data `
    zuhaikha@lumi.csc.fi:/scratch/project_465003017/peaked-unswap/
```

Skip `.venv` and `.git` (Windows-only / huge). The job script defaults `QASM_DIR` to
`./data/qasm/$TIER` and writes results to `./results_unswap/$TIER` under the repo root (override the
data root with the `PEAKED_DATA_DIR` env var if it lives elsewhere).

## 2. Make the venv easy to reuse

§0 already put torch + the quimb stack **and the editable `peaked_circuit_sim` package** in the venv;
it persists on `/scratch` across jobs, so there's nothing more to install (re-run the
`pip install -e /scratch/.../peaked-unswap` step only if the package source changes). The recurring
snag is that `$SIF`/`$WRAP`/`$VENV` don't survive a new shell
(every `srun --pty bash` is fresh), and an empty `$VENV` silently degrades a `$WRAP $SIF
$VENV/bin/python ...` line into *executing the .sif directly* — exit 0, no output, no result. Drop
them in a file once and `source` it at the top of every new shell:

```bash
cat > /scratch/project_465003017/peaked-unswap/env.sh <<'EOF'
export SIF=/appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif
export WRAP=/appl/local/quantum/qiskit/run-singularity
export VENV=/scratch/project_465003017/peaked-unswap/venv
EOF
source /scratch/project_465003017/peaked-unswap/env.sh
```

(Or pass `INSTALL_DEPS=1` once via `--export` to build the venv in-job on the first task.)

## 3. Smoke-test the worker

Assumes you've `source`d `env.sh` (so `$SIF`/`$WRAP`/`$VENV` are set). CPU, on the login node, on the
smallest circuit (no GPU needed — fast, proves imports work):

```bash
$WRAP $SIF $VENV/bin/python \
    -m peaked_circuit_sim.hpc.lumi_solve data/qasm/very_easy/challenge-8_1.qasm /tmp/test.json
cat /tmp/test.json   # expect core_max_bond ~8 and a peak_bitstring
```

Then GPU, inside a `small-g` allocation, on a bigger circuit:

```bash
srun --account=project_465003017 --partition=small-g --gpus=1 --cpus-per-task=7 --time=00:30:00 --pty bash
source /scratch/project_465003017/peaked-unswap/env.sh   # vars don't survive the new shell
$WRAP $SIF bash -lc "$VENV/bin/python -m peaked_circuit_sim.hpc.lumi_solve data/qasm/moderate/challenge-24_29.qasm /tmp/test_gpu.json --gpu; echo EXIT=\$?"
```

Under `srun --pty`, paste multi-line commands **one line at a time** (bracketed paste mangles the
`\`-continuations), and if a container call returns with **no `/pfs,/appl,...` bind banner**, the
allocation is wedged — `exit` and grab a fresh one rather than debugging the command.

## 4. Submit a tier

Array size = (circuits in the tier − 1). The unswapping solve runs **inline** and can only be
stopped by the SLURM wall clock (its torch/C++ kernels ignore signals), so give a generous
`--time`. The big tiers are the point of using a GPU:

```bash
# hard tier: 7 circuits, GPU, bond 8192, 1.5 h wall clock per task
sbatch --array=0-6 --account=project_465003017 --time=01:30:00 \
    --export=ALL,LUMI_QISKIT_SINGULARITY_CONTAINER_PATH=/appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif,TIER=hard,USE_GPU=1,MAX_BOND=8192,CUTOFF=0.002,SHOTS=1000 \
    hpc/lumi_unswap.slurm
```

Tier sizes: `very_easy` 10 (`0-9`), `easy` 17 (`0-16`), `moderate` 8 (`0-7`), `hard` 7 (`0-6`),
`very_hard` 8 (`0-7`).

## 5. Monitor, then retrieve

```bash
squeue --me                                      # PD queued, R running, gone = done
ls results_unswap/hard/*.json | wc -l            # solved-so-far count (trust this, not sacct State)
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

Pull results back **from your laptop**:

```powershell
scp -i C:\Users\khanm\.ssh\id_ed25519_personal -r `
    zuhaikha@lumi.csc.fi:/scratch/project_465003017/peaked-unswap/results_unswap `
    c:\dev\peaked-circuit-simulation\results_unswap
```

Each JSON has `peak_bitstring`, `peak_majority`, `core_max_bond`, and `seconds`. Validate against
the answer CSVs with `peaked_circuit_sim.bench.compression.load_answers` / `validate_peak` (which
allows the site-order ↔ qiskit-order reversal). The permutation convention used for `peak_bitstring`
is verified correct on non-involution permutations (challenge-8_1/8_11/16_2 match their CSV answers).

---

## Caveats & pitfalls (LUMI-specific)

- **Container path.** Use the world-readable `qiskit_2.3.0_csc2.sif` and set it explicitly via
  `--export=ALL,LUMI_QISKIT_SINGULARITY_CONTAINER_PATH=...` (the bare `...csc.sif` is group-only and
  errors "not readable").
- **Launch the wrapper through a shell under `srun`.** `run-singularity` is a no-shebang script, so
  `srun run-singularity ...` dies with `execve(): ... Exec format error` (exit 8) — `srun` can't exec
  it directly. The job script uses `srun bash "$WRAPPER_PATH" ...`; interactive shells hide this
  because they fall back to `sh` automatically.
- **No hard kill.** Unlike the Aer batch solver, there is no per-circuit timeout here — the solve is
  inline so the wall clock is the only bound. Size `--time` accordingly; a task that hits the wall
  clock leaves no JSON and is retried on resubmit (idempotent).
- **Out of GPU memory.** A bond cap of 8192 on a wide circuit can exceed a GCD's 64 GB. If a task
  dies with a memory error, lower `MAX_BOND` (e.g. 4096/2048) and/or raise `CUTOFF` (e.g. 0.005).
  Note `MaxRSS` reports host RAM only, not VRAM.
- **`COMPLETED` ≠ solved.** Trust the JSON count in `results_unswap/<tier>/`, not the SLURM state.
- **Don't expect a win on the easy tiers.** `very_easy`/`easy`/`moderate` are already solved by the
  sibling Aer-GPU pipeline (their `results/*_bitstrings.csv`). The unswapping method's advantage is
  on circuits where forward MPS saturates — focus the GPU time on `hard`/`very_hard`.
- **Use the venv python, never bare `python`.** The container's system `python` has no torch/quimb;
  always invoke `$VENV/bin/python` (the job script does this via `$PY`). An empty `$VENV` silently
  degrades a `$WRAP $SIF $VENV/bin/python ...` line into *executing the .sif directly* — it exits 0
  with no output and no result file. If a run produces no bind banner, `echo "[$VENV]"` first.
- **Wedged interactive allocations.** A flaky `srun --pty bash` step can reach a state where shell
  builtins work but launching the container silently no-ops (no banner, instant return). `exit` and
  request a fresh allocation; batch (`sbatch`) jobs don't hit this.
- **Account.** Pass `--account=project_465003017` on the `sbatch` line (the script ships a
  placeholder).
