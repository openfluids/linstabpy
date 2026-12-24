# SPDX-License-Identifier: GPL-3.0-only
"""Tie the assembled SBP matrices to the tables that proofs/sbp_lean.py proves."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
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


@pytest.mark.skipif(shutil.which("lean") is None, reason="lean is not installed")
def test_lean_accepts_the_tables_and_refuses_a_changed_entry() -> None:
    assert subprocess.run([sys.executable, str(_SCRIPT)]).returncode == 0
    assert subprocess.run([sys.executable, str(_SCRIPT), "--plant"]).returncode == 1
