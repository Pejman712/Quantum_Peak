"""Solve a single peaked circuit with MPO iterative cancellation + unswapping (LUMI entry point).

This is the per-circuit worker the LUMI job array calls. It loads one OpenQASM file, consolidates
it into 2-qubit ``unitary`` blocks, runs :func:`unswap.mpo_compress_unswap` (the cancellation +
unswapping method), reconstructs the output MPS with :func:`unswap.mpo_to_mps`, samples it for the
peak bitstring, and writes a per-circuit JSON checkpoint. It is idempotent: an existing output is
left untouched unless ``--overwrite`` is given.

Backend:
  * ``--gpu`` puts every tensor on the accelerator via a torch ``device="cuda"`` backend. On LUMI
    the MI250X is AMD, but ROCm PyTorch aliases the device as ``"cuda"``, so the same code path runs
    unchanged -- provided a ROCm-enabled ``torch`` is importable (see LUMI_UNSWAP.md).
  * Without ``--gpu`` it runs on CPU (numpy), matching a laptop.

Usage:
    python lumi_unswap_solve.py <circuit.qasm> <out.json> [--gpu] [--max-bond N] [--cutoff C]
                                [--unswap-threshold T] [--shots S] [--seed S] [--center-ratio R]
                                [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from collections.abc import Callable


def make_backend(use_gpu: bool) -> Callable[[object], object] | None:
    """Build the array backend for quimb: a torch GPU caster, or ``None`` for CPU/numpy.

    Args:
        use_gpu (bool): If ``True``, return a backend that moves arrays onto the accelerator
            (``device="cuda"``, which ROCm PyTorch also uses for AMD GPUs); else ``None``.

    Returns:
        Optional[Callable[[object], object]]: The ``to_backend`` callable, or ``None`` for CPU.

    Raises:
        RuntimeError: If ``use_gpu`` is set but no CUDA/ROCm-capable torch device is available.
    """
    if not use_gpu:
        return None
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "--gpu set but torch.cuda.is_available() is False: no ROCm/CUDA PyTorch device. "
            "Install a ROCm torch in the container or run on a GPU node (see LUMI_UNSWAP.md)."
        )

    def to_backend(x: object) -> object:
        return torch.tensor(x, dtype=torch.complex128, device="cuda")

    return to_backend


def solve(
    qasm_path: str,
    out_path: str,
    use_gpu: bool,
    max_bond: int,
    cutoff: float,
    unswap_threshold: float,
    shots: int,
    seed: int,
    center_ratio: float,
) -> dict[str, object]:
    """Run the unswapping solver on one circuit and write its result JSON.

    Args:
        qasm_path (str): Path to the OpenQASM 2.0 circuit.
        out_path (str): Path to write the result JSON to.
        use_gpu (bool): Whether to use the torch GPU backend.
        max_bond (int): Bond-dimension cap for the MPO and the final MPS.
        cutoff (float): Singular-value cutoff for compression.
        unswap_threshold (float): Element-count budget that triggers an unswapping pass.
        shots (int): Samples drawn from the final MPS for the peak estimate.
        seed (int): RNG seed for SabreSwap rewiring and sampling.
        center_ratio (float): Split point as a fraction of the gate list.

    Returns:
        dict[str, object]: The result record (also written to ``out_path``).
    """
    from qiskit import QuantumCircuit
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import Collect2qBlocks, ConsolidateBlocks

    from peaked_circuit_sim.core.unswap import mpo_compress_unswap, mpo_to_mps
    from peaked_circuit_sim.core.utils import get_tn_info

    t0 = time.perf_counter()
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    if qc.num_clbits:
        stripped = qc.remove_final_measurements(inplace=False)
        qc = stripped if stripped is not None else qc
    qc = PassManager([Collect2qBlocks(), ConsolidateBlocks(force_consolidate=True)]).run(qc)
    to_backend = make_backend(use_gpu)

    mpo, layers_left, layers_right, _stats = mpo_compress_unswap(
        qc,
        seed=seed,
        to_backend=to_backend,
        cutoff=cutoff,
        max_bond=max_bond,
        unswap_threshold=unswap_threshold,
        center_ratio=center_ratio,
        max_its=20,
        early_stopping_gates=0,
        hows=("both", "left", "right"),
    )
    info = get_tn_info(mpo)

    mps, perm = mpo_to_mps(
        mpo, layers_left[:-2], layers_right, max_bond=max_bond, cutoff=cutoff, to_backend=to_backend
    )
    try:
        raw = [p for p, _ in list(mps.sample(shots, seed=seed))]
    except TypeError:  # older quimb: sample() takes no seed
        raw = [p for p, _ in list(mps.sample(shots))]
    samples = ["".join(str(b) for b in bs) for bs in raw]
    counts = Counter(samples)
    pred = counts.most_common()[0][0]

    import numpy as np

    arr = np.array([[int(c) for c in s] for s in samples])
    majority = "".join(str(int(b)) for b in (arr.mean(axis=0) > 0.5).astype(int))

    # Map the sampled (MPS-site-order) bitstring back to qubit order with the final permutation.
    # The DIRECT form (pred[i] for i in perm) is the repo notebook's convention and is empirically
    # verified correct: on challenge-8_1 / 8_11 / 16_2 -- all with *non-involution* permutations --
    # it matches the known answer CSVs while the textbook-inverse (np.argsort) does not. The
    # convention is fixed by how mpo_to_mps builds perm, so it holds at all sizes.
    peak = "".join(pred[i] for i in perm)
    peak_majority = "".join(majority[i] for i in perm)

    result: dict[str, object] = {
        "qasm": os.path.basename(qasm_path),
        "num_qubits": qc.num_qubits,
        "backend": "gpu" if use_gpu else "cpu",
        "core_max_bond": int(info["max_bond"]),
        "core_total_elems": int(info["total_elems"]),
        "leftover_layers": [len(layers_left), len(layers_right)],
        "peak_bitstring": peak,
        "peak_majority": peak_majority,
        "top_count": counts.most_common()[0][1],
        "shots": shots,
        "max_bond": max_bond,
        "cutoff": cutoff,
        "seconds": time.perf_counter() - t0,
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    os.replace(tmp, out_path)  # atomic: a partial file never looks "cached"
    return result


def main() -> None:
    """Parse arguments and solve one circuit (idempotent unless ``--overwrite``).

    Returns:
        None
    """
    ap = argparse.ArgumentParser(description="Unswapping solver for one peaked circuit (LUMI worker).")
    ap.add_argument("qasm")
    ap.add_argument("out")
    ap.add_argument("--gpu", action="store_true", help="Use the torch GPU (ROCm 'cuda') backend.")
    ap.add_argument("--max-bond", type=int, default=8192)
    ap.add_argument("--cutoff", type=float, default=0.002)
    ap.add_argument("--unswap-threshold", type=float, default=1e6)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--center-ratio", type=float, default=0.5)
    ap.add_argument("--overwrite", action="store_true", help="Re-solve even if the output exists.")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.overwrite:
        print(f"[skip] {args.out} exists (use --overwrite to redo)", flush=True)
        return

    print(
        f"[solve] {args.qasm} -> {args.out} backend={'gpu' if args.gpu else 'cpu'} "
        f"max_bond={args.max_bond} cutoff={args.cutoff}",
        flush=True,
    )
    r = solve(
        args.qasm,
        args.out,
        args.gpu,
        args.max_bond,
        args.cutoff,
        args.unswap_threshold,
        args.shots,
        args.seed,
        args.center_ratio,
    )
    print(
        f"[done] n={r['num_qubits']} core_bond={r['core_max_bond']} peak={r['peak_bitstring']} "
        f"({r['seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
