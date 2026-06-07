"""Locating and ordering the peaked-circuit QASM dataset.

The challenge circuits (courtesy of QMill) live under ``<repo>/data/qasm/<tier>/*.qasm`` and the
known peak bitstrings under ``<repo>/data/answers/*_bitstrings.csv``. Set the ``PEAKED_DATA_DIR``
environment variable to a data root holding ``qasm/`` and ``answers/`` subdirectories to override
the defaults (useful for an installed package, where the repo's ``data/`` is not co-located).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

#: Canonical difficulty ranking, simplest first. The single source of truth for ordering.
DIFFICULTY_ORDER: list[str] = ["very_easy", "easy", "moderate", "hard", "very_hard"]


def _data_root() -> Path:
    """Return the dataset root that contains the ``qasm/`` and ``answers/`` subdirectories.

    Args:
        None.

    Returns:
        Path: ``$PEAKED_DATA_DIR`` if set, otherwise ``<repo>/data`` resolved relative to this
        package file.
    """
    env = os.environ.get("PEAKED_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def default_qasm_dir() -> Path:
    """Return the default directory of difficulty-tiered ``.qasm`` files.

    Args:
        None.

    Returns:
        Path: ``<data root>/qasm``.
    """
    return _data_root() / "qasm"


def default_answers_dir() -> Path:
    """Return the default directory of ``*_bitstrings.csv`` answer files.

    Args:
        None.

    Returns:
        Path: ``<data root>/answers``.
    """
    return _data_root() / "answers"


def num_qubits_of(path: Path) -> int:
    """Read a QASM file's ``qreg`` declaration to get its qubit count (for ordering).

    Args:
        path (Path): Path to a ``.qasm`` file.

    Returns:
        int: The declared number of qubits, or 0 if no ``qreg`` line is found.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"qreg\s+\w+\[(\d+)\]", text)
    return int(m.group(1)) if m else 0


def ordered_files(data_dir: Path) -> list[tuple[str, Path, int]]:
    """Enumerate QASM files ordered simplest-first.

    Ordered by (difficulty-folder rank, qubit count, file size). Folders not in
    :data:`DIFFICULTY_ORDER` are placed last.

    Args:
        data_dir (Path): Root directory containing difficulty subfolders of ``.qasm`` files.

    Returns:
        list[tuple[str, Path, int]]: Tuples of (difficulty, path, num_qubits), sorted.
    """
    items: list[tuple[int, int, int, str, Path]] = []
    for sub in sorted(data_dir.iterdir()):
        if not sub.is_dir():
            continue
        rank = DIFFICULTY_ORDER.index(sub.name) if sub.name in DIFFICULTY_ORDER else 99
        for qf in sub.glob("*.qasm"):
            items.append((rank, num_qubits_of(qf), qf.stat().st_size, sub.name, qf))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(diff, path, nq) for _rank, nq, _sz, diff, path in items]
