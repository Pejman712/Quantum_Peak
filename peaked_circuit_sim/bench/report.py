"""Aggregate per-circuit benchmark JSONs into comparison tables.

Folds the old ``summarize_results.py`` (gate-level + tensor-network + peak tables for one results
directory) and ``consolidate.py`` (a master table merging gate results with the unswapping results)
into one module with shared loading / safe-fetch / QCEC-verdict helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data import DIFFICULTY_ORDER

_ORDER = {name: i for i, name in enumerate(DIFFICULTY_ORDER)}


def _load_list(results_dir: Path) -> list[dict[str, Any]]:
    """Load and difficulty/qubit-sort all per-circuit result JSONs in a directory.

    Args:
        results_dir (Path): Directory of per-circuit ``*.json`` result files.

    Returns:
        list[dict[str, object]]: Parsed result dicts (each tagged with ``_diff``/``_name``),
        ordered simplest-first.
    """
    rows: list[dict[str, Any]] = []
    if not results_dir.is_dir():
        return rows
    for jf in results_dir.glob("*.json"):
        if jf.name in ("summary.json", "unswap_summary.json") or jf.name.startswith("_"):
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - skip unreadable/partial files
            continue
        data["_diff"] = jf.stem.split("__", 1)[0]
        data["_name"] = jf.stem.split("__", 1)[-1]
        rows.append(data)
    rows.sort(
        key=lambda d: (_ORDER.get(str(d.get("_diff")), 9), int(d.get("original", {}).get("n_qubits", 0)))
    )  # type: ignore[union-attr]
    return rows


def _load_map(results_dir: Path) -> dict[str, dict]:
    """Load all per-circuit JSONs in a directory keyed by ``difficulty__stem``.

    Args:
        results_dir (Path): Directory of per-circuit ``*.json`` files.

    Returns:
        dict[str, dict]: Mapping of ``"<difficulty>__<stem>"`` to the parsed result dict.
    """
    out: dict[str, dict] = {}
    if not results_dir.is_dir():
        return out
    for jf in results_dir.glob("*.json"):
        if jf.name in ("summary.json", "unswap_summary.json") or jf.name.startswith("_"):
            continue
        try:
            out[jf.stem] = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    return out


def _g(stage: object, key: str) -> object:
    """Safely fetch a metric from a stage dict, returning ``'-'`` if unavailable.

    Args:
        stage (object): A stage result dict (or anything if absent).
        key (str): Metric key to fetch.

    Returns:
        object: The value, or ``'-'`` if the stage is missing, errored, skipped, or sandboxed.
    """
    if not isinstance(stage, dict) or "error" in stage or "skipped" in stage or stage.get("status"):
        return "-"
    return stage.get(key, "-")


def _verdict(verifications: object, name: str) -> str:
    """Render a compact QCEC verdict string for a compressed circuit.

    Args:
        verifications (object): The ``verification`` sub-dict of a result.
        name (str): Stage name (e.g. ``"qiskit_L2"``).

    Returns:
        str: ``"yes"`` / ``"no"`` / criterion / ``"skip"`` / ``"-"`` summarising equivalence.
    """
    if not isinstance(verifications, dict):
        return "-"
    v = verifications.get(name)
    if not isinstance(v, dict):
        return "-"
    if "skipped" in v:
        return "skip"
    if v.get("equivalent") is True:
        return "yes"
    if v.get("equivalent") is False:
        return str(v.get("criterion", "no"))
    return str(v.get("criterion", "-"))


def print_summary(results_dir: Path) -> int:
    """Print the gate-level, tensor-network, and peak-bitstring tables for one results dir.

    Args:
        results_dir (Path): Directory of per-circuit ``*.json`` result files.

    Returns:
        int: Number of circuits summarised.
    """
    rows = _load_list(results_dir)

    print("\n=== GATE-LEVEL COMPRESSION (1q / 2q / depth ; 2q-ratio ; QCEC) ===\n")
    hdr = (
        f"{'circuit':22} {'nq':>3} {'orig 1q/2q/d':>16} "
        f"{'L1 2q':>6} {'L2 2q':>6} {'L3 2q':>6} {'zx 2q':>6} "
        f"{'L3 2qR':>7} {'L1':>5} {'L2':>5} {'L3':>5} {'zx':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for d in rows:
        o = d.get("original", {})
        st = d.get("stages", {})
        ver = d.get("verification", {})
        name = f"{d['_diff'][:4]}/{d['_name']}"[:22]
        orig = f"{_g(o, 'gates_1q')}/{_g(o, 'gates_2q')}/{_g(o, 'depth')}"
        l3ratio = _g(st.get("qiskit_L3"), "gates_2q_ratio")
        l3r = f"{l3ratio:.2f}" if isinstance(l3ratio, (int, float)) else "-"
        print(
            f"{name:22} {str(_g(o, 'n_qubits')):>3} {orig:>16} "
            f"{str(_g(st.get('qiskit_L1'), 'gates_2q')):>6} "
            f"{str(_g(st.get('qiskit_L2'), 'gates_2q')):>6} "
            f"{str(_g(st.get('qiskit_L3'), 'gates_2q')):>6} "
            f"{str(_g(st.get('pyzx'), 'gates_2q')):>6} "
            f"{l3r:>7} "
            f"{_verdict(ver, 'qiskit_L1'):>5} {_verdict(ver, 'qiskit_L2'):>5} "
            f"{_verdict(ver, 'qiskit_L3'):>5} {_verdict(ver, 'pyzx'):>5}"
        )

    print("\n=== TENSOR-NETWORK COMPRESSION (this repo's methods) ===\n")
    hdr2 = (
        f"{'circuit':22} {'nq':>3} {'TNO chi':>8} {'cap?':>5} {'TNO elems':>11} "
        f"{'MPS chi':>8} {'cap?':>5} {'2^(n/2) ref':>12} {'t_tno':>7} {'t_mps':>7}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for d in rows:
        o = d.get("original", {})
        st = d.get("stages", {})
        tno = st.get("tno_compression", {})
        mps = st.get("mps_distillation", {})
        name = f"{d['_diff'][:4]}/{d['_name']}"[:22]

        def sat(stage: object) -> str:
            return "SAT" if isinstance(stage, dict) and stage.get("saturated") else ""

        def secs(stage: object) -> str:
            s = _g(stage, "seconds")
            return f"{s:.1f}" if isinstance(s, (int, float)) else "-"

        print(
            f"{name:22} {str(_g(o, 'n_qubits')):>3} "
            f"{str(_g(tno, 'max_bond')):>8} {sat(tno):>5} {str(_g(tno, 'total_elems')):>11} "
            f"{str(_g(mps, 'max_bond')):>8} {sat(mps):>5} "
            f"{str(_g(mps, 'ref_full_bond')):>12} {secs(tno):>7} {secs(mps):>7}"
        )

    print("\n=== EXTRACTED PEAK BITSTRINGS (informational; conventions differ) ===\n")
    for d in rows:
        st = d.get("stages", {})
        tno_pk = _g(st.get("tno_compression"), "peak_bitstring")
        mps_pk = _g(st.get("mps_distillation"), "peak_bitstring")
        name = f"{d['_diff'][:4]}/{d['_name']}"[:22]
        print(f"{name:22} TNO={tno_pk}   MPS={mps_pk}")

    print(f"\n[{len(rows)} circuits summarised from {results_dir}]")
    return len(rows)


def print_consolidated(gate_dir: Path, unswap_dir: Path) -> int:
    """Print the master table merging gate-level results with the unswapping results.

    Args:
        gate_dir (Path): Directory of gate-level + tensor-network per-circuit JSONs.
        unswap_dir (Path): Directory of unswapping per-circuit JSONs.

    Returns:
        int: Number of circuits in the table.
    """
    gate = _load_map(gate_dir)
    uns = _load_map(unswap_dir)
    keys = sorted(
        gate.keys(),
        key=lambda k: (
            _ORDER.get(k.split("__", 1)[0], 9),
            int(gate[k].get("original", {}).get("n_qubits", 0)),
        ),
    )

    hdr = (
        f"{'circuit':28} {'nq':>3} {'1q':>5} {'2q':>5} | {'L3 2q':>6} {'qcec':>5} | "
        f"{'zx x':>5} {'qcec':>7} | {'MPS chi':>8} | {'UNSWAP bond':>11} {'peak':>5} {'time':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k in keys:
        g = gate[k]
        o = g.get("original", {})
        st = g.get("stages", {})
        verif = g.get("verification", {})
        nq = o.get("n_qubits", "?")
        o1, o2 = o.get("gates_1q", "?"), o.get("gates_2q", 0)

        l3 = _g(st.get("qiskit_L3"), "gates_2q")
        zx = _g(st.get("pyzx"), "gates_2q")
        zxx = f"{zx / o2:.1f}x" if isinstance(zx, (int, float)) and o2 else "-"
        mps = _g(st.get("mps_distillation"), "max_bond")
        mps_s = (
            f"{mps}{'*' if _g(st.get('mps_distillation'), 'saturated') else ''}"
            if isinstance(mps, (int, float))
            else "-"
        )

        u = uns.get(k, {}).get("unswap") if k in uns else None
        if isinstance(u, dict) and "error" not in u:
            ub = str(u.get("core_max_bond", "-"))
            pc = {True: "yes", False: "NO", None: "?"}.get(u.get("peak_correct"), "?")
            ut = f"{u.get('seconds', 0):.0f}s"
        elif k in uns:
            ub, pc, ut = "err", "-", "-"
        else:
            ub, pc, ut = "skip", "-", "-"

        print(
            f"{k[:28]:28} {str(nq):>3} {str(o1):>5} {str(o2):>5} | {str(l3):>6} "
            f"{_verdict(verif, 'qiskit_L3'):>5} | {zxx:>5} {_verdict(verif, 'pyzx'):>7} | "
            f"{mps_s:>8} | {ub:>11} {pc:>5} {ut:>6}"
        )

    print("\nLegend: L3 2q = qiskit transpile lvl-3 two-qubit-gate count (eq=QCEC-verified equivalent).")
    print("        zx x = pyzx two-qubit-gate growth factor.  MPS chi: * = saturated bond cap (approx).")
    print("        UNSWAP bond = compressed MPO core bond; peak = correct vs known answer (yes/NO/?);")
    print("        skip = unswap not run for this circuit.")
    return len(keys)
