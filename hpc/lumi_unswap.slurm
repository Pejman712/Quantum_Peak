#!/bin/bash
# Run the MPO iterative-cancellation + unswapping solver on LUMI's AMD MI250X GPUs.
#
# This drives THIS repo's method (peaked_circuit_sim.core.unswap via the
# peaked_circuit_sim.hpc.lumi_solve module), NOT the Aer solver in hpc/lumi_batch.slurm of the
# sibling project. Submit as a job array: one task per
# circuit, each solving one circuit on one GCD and writing results_unswap/<tier>/<name>.json.
# Re-running is idempotent (existing JSONs are skipped). After a tier finishes, copy the JSONs
# back to your laptop.
#
# Tunables (override on the sbatch line with --export=ALL,NAME=VALUE,...):
#   TIER              tier name, used for the QASM/results subdirs (default: very_easy)
#   QASM_DIR          directory of .qasm files            (default: ./data/qasm/$TIER)
#   RESULTS_DIR       where per-circuit JSONs are written (default: ./results_unswap/$TIER)
#   USE_GPU           1 = torch GPU (ROCm) backend, 0 = CPU/numpy (default: 1)
#   MAX_BOND          MPO/MPS bond cap                    (default: 8192)
#   CUTOFF            SVD cutoff                          (default: 0.002)
#   UNSWAP_THRESHOLD  element budget that triggers unswap (default: 1000000)
#   SHOTS             samples for the peak estimate       (default: 1000)
#   SEED              RNG seed                            (default: 123)
#   INSTALL_DEPS      1 = build venv + pip deps in-job    (default: 0; do it once beforehand)
#   VENV              container venv with torch + quimb   (default: ./venv; see LUMI_UNSWAP.md)
#
# Example (hard tier = 7 circuits -> --array=0-6; long wall clock, the method can't be hard-killed):
#   sbatch --array=0-6 --account=project_465003017 --time=01:30:00 \
#       --export=ALL,LUMI_QISKIT_SINGULARITY_CONTAINER_PATH=/appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif,TIER=hard,MAX_BOND=8192 \
#       hpc/lumi_unswap.slurm
#
# Docs: see LUMI_UNSWAP.md in this repo, and the sibling project's Lumi.md.

#SBATCH --job-name=peak-unswap
#SBATCH --account=project_465XXXXXX     # <-- set your LUMI project (or pass --account on sbatch)
#SBATCH --partition=small-g             # partial-node GPU (1 GCD); standard-g bills whole nodes
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:30:00                 # wall clock PER array task; the unswapping solve runs
                                        # inline and can only be stopped by this wall clock.
#SBATCH --output=slurm-%x-%A_%a.out

set -uo pipefail

# World-readable CSC Qiskit container + its launcher wrapper (override the path on the sbatch line).
export LUMI_QISKIT_SINGULARITY_CONTAINER_PATH=${LUMI_QISKIT_SINGULARITY_CONTAINER_PATH:-/appl/local/quantum/qiskit/qiskit_2.3.0_csc2.sif}
WRAPPER_PATH=${WRAPPER_PATH:-/appl/local/quantum/qiskit/run-singularity}

# Run from the repo root (this repo, which holds the peaked_circuit_sim package + pyproject.toml).
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Python interpreter INSIDE the container. The container's system python lacks torch + quimb, and
# --user installs are disabled, so deps live in a venv built with --system-site-packages on /scratch
# (see LUMI_UNSWAP.md). Always call this, never the bare `python`. Defaults to <repo>/venv.
VENV="${VENV:-$REPO_ROOT/venv}"
PY="$VENV/bin/python"

TIER="${TIER:-very_easy}"
QASM_DIR="${QASM_DIR:-$REPO_ROOT/data/qasm/$TIER}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results_unswap/$TIER}"
USE_GPU="${USE_GPU:-1}"
MAX_BOND="${MAX_BOND:-8192}"
CUTOFF="${CUTOFF:-0.002}"
UNSWAP_THRESHOLD="${UNSWAP_THRESHOLD:-1000000}"
SHOTS="${SHOTS:-1000}"
SEED="${SEED:-123}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"

mkdir -p "$RESULTS_DIR"

# One-time dependency install into the /scratch venv (persists across jobs). Prefer doing this once in
# an interactive shell (see LUMI_UNSWAP.md); set INSTALL_DEPS=1 to do it in-job on the first run.
# --user is disabled in this container, so build a venv with --system-site-packages (reusing the
# container's qiskit/aer) and pip torch (ROCm) + the quimb stack into it.
if [ "$INSTALL_DEPS" = "1" ]; then
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/rocm6.3}"
    [ -x "$PY" ] || "$WRAPPER_PATH" "$LUMI_QISKIT_SINGULARITY_CONTAINER_PATH" \
        bash -lc "python -m venv --system-site-packages '$VENV'"
    "$WRAPPER_PATH" "$LUMI_QISKIT_SINGULARITY_CONTAINER_PATH" \
        bash -lc "'$VENV/bin/pip' install --index-url '$TORCH_INDEX' torch && '$VENV/bin/pip' install quimb qiskit-quimb cotengra autoray"
    # Editable-install this repo's package into the venv so `-m peaked_circuit_sim.hpc.lumi_solve` resolves.
    "$WRAPPER_PATH" "$LUMI_QISKIT_SINGULARITY_CONTAINER_PATH" \
        bash -lc "'$VENV/bin/pip' install -e '$REPO_ROOT'"
fi

# Pick this task's circuit (array index into the sorted tier listing).
mapfile -t FILES < <(ls "$QASM_DIR"/*.qasm 2>/dev/null | sort)
if [ "${#FILES[@]}" -eq 0 ]; then echo "No .qasm files in $QASM_DIR" >&2; exit 1; fi
IDX="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$IDX" -ge "${#FILES[@]}" ]; then echo "Array index $IDX >= ${#FILES[@]} circuits; nothing to do."; exit 0; fi
QASM="${FILES[$IDX]}"
NAME="$(basename "$QASM" .qasm)"
OUT="$RESULTS_DIR/$NAME.json"

GPU_FLAG=""
[ "$USE_GPU" = "1" ] && GPU_FLAG="--gpu"

echo "[$TIER] task $IDX/${#FILES[@]}: $NAME  gpu=$USE_GPU bond=$MAX_BOND cutoff=$CUTOFF on $(hostname)"

# `run-singularity` is a no-shebang script, so `srun` can't execve it directly (Exec format error).
# Launch it through `bash` so srun execs a real binary that then interprets the wrapper.
srun bash "$WRAPPER_PATH" "$LUMI_QISKIT_SINGULARITY_CONTAINER_PATH" \
    "$PY" -m peaked_circuit_sim.hpc.lumi_solve "$QASM" "$OUT" \
        $GPU_FLAG --max-bond "$MAX_BOND" --cutoff "$CUTOFF" \
        --unswap-threshold "$UNSWAP_THRESHOLD" --shots "$SHOTS" --seed "$SEED"
