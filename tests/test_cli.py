"""Tests for the argument parser in :mod:`peaked_circuit_sim.cli`.

Exercises :func:`build_parser` to confirm each subcommand is dispatched correctly and that
the typed options (``--max-bond``, ``--consolidated``, ``--method``) parse as expected.
"""

from __future__ import annotations

from peaked_circuit_sim.cli import build_parser


def test_bench_subcommand() -> None:
    """The ``bench`` subcommand records command, qasm and out positionals.

    Args:
        None.

    Returns:
        None.
    """
    args = build_parser().parse_args(["bench", "a.qasm", "o.json"])
    assert args.command == "bench"
    assert args.qasm == "a.qasm"
    assert args.out == "o.json"


def test_unswap_max_bond_option() -> None:
    """The ``unswap`` subcommand parses ``--max-bond`` as an int.

    Args:
        None.

    Returns:
        None.
    """
    args = build_parser().parse_args(["unswap", "a.qasm", "o.json", "--max-bond", "64"])
    assert args.command == "unswap"
    assert args.max_bond == 64


def test_report_consolidated_flag() -> None:
    """The ``report`` subcommand sets ``consolidated`` True when the flag is given.

    Args:
        None.

    Returns:
        None.
    """
    args = build_parser().parse_args(["report", "--consolidated"])
    assert args.command == "report"
    assert args.consolidated is True


def test_climb_method_option() -> None:
    """The ``climb`` subcommand parses ``--method unswap``.

    Args:
        None.

    Returns:
        None.
    """
    args = build_parser().parse_args(["climb", "--method", "unswap"])
    assert args.command == "climb"
    assert args.method == "unswap"
