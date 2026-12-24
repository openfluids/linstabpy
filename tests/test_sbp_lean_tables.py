# SPDX-License-Identifier: GPL-3.0-only
"""Tie the assembled SBP matrices to the tables that proofs/sbp_lean.py proves."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from linstabpy.mesh.sbp import build_sbp_matrix

_SCRIPT = Path(__file__).resolve().parents[1] / "proofs" / "sbp_lean.py"
_spec = importlib.util.spec_from_file_location("sbp_lean", _SCRIPT)
sbp_lean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbp_lean)


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_assembled_matrices_hold_the_proved_tables(order: int) -> None:
    table = sbp_lean.read_stencils()[order]
    n = 40
    D1, D2 = build_sbp_matrix(n, 1.0, order)[:2]
    for name, matrix, sign in (("1", D1, -1.0), ("2", D2, 1.0)):
        boundary = np.array(table[f"a_b{name}"], dtype=float)
        interior = np.array(table[f"a_i{name}"], dtype=float)
        rows, cols = boundary.shape
        half = interior.size // 2
        expected = np.zeros((n, n))
        for i in range(rows, n - rows):
            expected[i, i - half : i + half + 1] = interior
        expected[:rows, :cols] = boundary
        expected[-rows:, -cols:] = sign * boundary[::-1, ::-1]
        np.testing.assert_array_equal(matrix.toarray(), expected)


def _exact_line(order: int, entry: tuple[int, int] | None = None):
    """Return the norm, D1 and D2 of a short line as fractions, spacing 1."""
    table, weights = sbp_lean.read_stencils()[order], sbp_lean.read_norms()[order]
    rows, cols, half = len(weights), len(table["a_b1"][0]), len(table["a_i1"]) // 2
    n = 2 * cols + 3
    if entry is not None:
        # The row still sums to zero: the older tests of the tables accept this error.
        row, col = entry
        table["a_b2"][row][col] += Fraction(1, 1000)
        table["a_b2"][row][col + 1] -= Fraction(1, 1000)
    H = np.array([Fraction(1)] * n, dtype=object)
    H[:rows], H[-rows:] = weights, weights[::-1]
    matrices = []
    for name, sign in (("1", -1), ("2", 1)):
        D = np.full((n, n), Fraction(0), dtype=object)
        for i in range(rows, n - rows):
            D[i, i - half : i + half + 1] = table[f"a_i{name}"]
        boundary = np.array(table[f"a_b{name}"], dtype=object)
        D[:rows, :cols] = boundary
        D[-rows:, -cols:] = sign * boundary[::-1, ::-1]
        matrices.append(D)
    return H, *matrices


def _is_exact(D: np.ndarray, derivative: int, i: int, degree: int) -> bool:
    offsets = np.array([Fraction(j - i) for j in range(len(D))], dtype=object)
    return all(
        D[i] @ offsets**k == (derivative if k == derivative else 0) for k in range(degree + 1)
    )


def _second_derivative_holds(order: int, H: np.ndarray, D2: np.ndarray) -> bool:
    """H D2 = -M + B S: M is symmetric, S is a first derivative, D2 has its accuracy."""
    HD2 = H[:, None] * D2
    skew = HD2 - HD2.T
    n, rows = len(H), len(sbp_lean.read_norms()[order])
    # The end rows of S are what breaks the symmetry. Each row of a derivative sums to zero.
    S = np.full((n, n), Fraction(0), dtype=object)
    S[0], S[-1] = -skew[0], skew[-1]
    S[0, 0], S[-1, -1] = -S[0].sum(), -S[-1].sum()
    return (
        bool((skew[1:-1, 1:-1] == 0).all())
        and all(_is_exact(S, 1, i, order // 2 + 1) for i in (0, n - 1))
        and all(
            _is_exact(D2, 2, i, order + 1 if rows <= i < n - rows else order // 2 + 1)
            for i in range(n)
        )
    )


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_tables_are_exact_without_lean(order: int) -> None:
    """The statements that Lean proves, in fractions on one short line."""
    H, D1, D2 = _exact_line(order)
    n, rows = len(H), len(sbp_lean.read_norms()[order])
    assert min(H) > 0
    Q = H[:, None] * D1
    B = np.full((n, n), Fraction(0), dtype=object)
    B[0, 0], B[-1, -1] = Fraction(-1), Fraction(1)
    assert (Q + Q.T == B).all()
    for i in range(n):
        assert _is_exact(D1, 1, i, order if rows <= i < n - rows else order // 2)
    assert _second_derivative_holds(order, H, D2)


@pytest.mark.parametrize(("order", "entry"), [(4, (1, 1)), (6, (4, 1)), (8, (7, 2))])
def test_a_wrong_second_derivative_table_is_refused(order: int, entry: tuple[int, int]) -> None:
    H, _, D2 = _exact_line(order, entry)
    assert not _second_derivative_holds(order, H, D2)


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_second_derivative_only_damps(order: int) -> None:
    """M in H D2 = -M + (boundary terms) has no negative eigenvalue. Lean does not prove this."""
    n = 80
    weights = np.array(sbp_lean.read_norms()[order], dtype=float)
    H = np.ones(n)
    H[: weights.size], H[-weights.size :] = weights, weights[::-1]
    M = -H[:, None] * build_sbp_matrix(n, 1.0, order)[1].toarray()
    M[0], M[-1] = M[:, 0], M[:, -1]  # the end rows also hold the boundary derivative
    M[0, 0], M[-1, -1] = -M[0, 1:].sum(), -M[-1, :-1].sum()
    np.testing.assert_allclose(M, M.T, atol=1e-13)
    assert np.linalg.eigvalsh(M).min() > -1e-13


@pytest.mark.skipif(shutil.which("lean") is None, reason="lean is not installed")
def test_lean_accepts_the_tables_and_refuses_a_changed_entry() -> None:
    assert subprocess.run([sys.executable, str(_SCRIPT)]).returncode == 0
    planted = subprocess.run(
        [sys.executable, str(_SCRIPT), "--plant"], capture_output=True, text=True
    )
    assert planted.returncode == 1
    # Lean itself refuses the changed entry; another failure does not count.
    assert "theorems FAILED" in planted.stdout
    assert "proposition" in planted.stdout
