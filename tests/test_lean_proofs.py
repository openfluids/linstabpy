# SPDX-License-Identifier: GPL-3.0-only
"""Tie the statements in proofs/ to the functions of the package. Most tests need no Lean.

Both sides of each comparison are the same formula in double precision with another order of
the operations. The tolerances leave room for the rounding of its
largest terms, which can cancel.
"""

from __future__ import annotations

import inspect
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from linstabpy.mesh.sbp import _build_bp_diag, _build_dp_matrix, build_sbp_dissipation_matrices
from linstabpy.operators.coefficients import (
    compute_cartesian_coefficients,
    compute_cylindrical_coefficients,
)
from linstabpy.operators.energy_norm import compute_chu_norm
from linstabpy.stability._eigenvalues import _build_adjoint_operator

PROOFS = Path(__file__).resolve().parents[1] / "proofs"
sys.path.insert(0, str(PROOFS))
import damping_lean
import equations_lean
import sbp_lean


def _value(text: str, point: dict[str, complex]) -> complex:
    """Evaluate the text of a Lean expression at one point."""
    return eval(text.replace("^", "**"), {"__builtins__": {}}, dict(point))


@pytest.fixture
def point() -> dict[str, complex]:
    """One random value for each symbol."""
    rng = np.random.default_rng(20261224)
    names = f"{equations_lean.CONSTANTS} {equations_lean.BASE} y".split()
    return dict(zip(names, rng.uniform(0.3, 1.7, len(names)), strict=True)) | {"i": 1j, "ka": 1.4}


@pytest.mark.parametrize(
    ("symbolic", "function"),
    [
        (equations_lean.cartesian, compute_cartesian_coefficients),
        (equations_lean.cylindrical, compute_cylindrical_coefficients),
    ],
)
def test_the_proved_coefficients_are_those_of_the_package(
    symbolic, function, point, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The symbols in the theorems give the numbers that the solver uses."""
    arguments: dict[str, str] = {}
    monkeypatch.setattr(equations_lean, "_call", lambda name, args: arguments.update(args) or name)
    assert symbolic() == function.__name__
    monkeypatch.undo()
    proved = symbolic()
    values = {k: np.array([_value(v, point)]) for k, v in arguments.items()}
    scalars = {"Re", "Ma", "Pr", "kappa"} | {
        name
        for name, p in inspect.signature(function).parameters.items()
        if p.annotation == "float"
    }
    scalars = scalars & set(values) | {"kx", "m"} & set(values)
    values |= {k: float(values[k][0]) for k in scalars}
    values |= {k: point[v] for k, v in (("Re", "Re"), ("Ma", "Ma"), ("Pr", "Pr"), ("kappa", "ka"))}
    actual = function(**values)
    for block in (*equations_lean.BLOCKS, "B"):
        expected = np.array(
            [
                [_value(equations_lean.Expr.of(e).text, point) for e in row]
                for row in getattr(proved, block)[:, :, 0]
            ],
            dtype=complex,
        )
        np.testing.assert_allclose(
            getattr(actual, block)[:, :, 0], expected, rtol=1e-11, atol=1e-12
        )


def test_the_proved_norm_is_that_of_the_package(point) -> None:
    chu = equations_lean.load(equations_lean.SRC / "operators" / "energy_norm.py")
    symbols = map(equations_lean.Expr, ("1", "r", "T", "ka", "Ma"))
    proved = [_value(w.text, point) for w in chu["compute_chu_norm"](*symbols, 1)[0]]
    one = np.ones(1)
    actual = compute_chu_norm(one, one * point["r"], one * point["T"], point["ka"], point["Ma"], 1)
    np.testing.assert_allclose(actual[0], proved, rtol=1e-14, atol=0)


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_the_second_derivative_is_a_sum_of_squares(order: int) -> None:
    """The factorization behind the Lean proof, in exact fractions. It raises on failure."""
    table, norm = sbp_lean.read_stencils()[order], sbp_lean.read_norms()[order]
    assert "second_derivative_only_damps" in damping_lean.lean_source(order, table, norm)
    row, col = len(norm) - 1, 1
    table["a_b2"][row][col] += 1
    with pytest.raises(ValueError, match="not symmetric|grows"):
        damping_lean.lean_source(order, table, norm)


@pytest.mark.parametrize("order", [4, 6, 8])
def test_the_dissipation_has_the_proved_form(order: int) -> None:
    """Q = c H⁻¹ Dᵀ B D with B >= 0, as in Operators.lean."""
    n, h, p = 60, 0.05, order // 2
    Q, H = build_sbp_dissipation_matrices(n, h, order)
    B = _build_bp_diag(n, h, 1 / 20, 2.0, 1.0)
    if p == 3:
        B = 0.5 * (B[1:-2] + B[2:-1])
    D = _build_dp_matrix(n, h, p)
    assert B.min() >= 0
    proved = h ** (2 * p + 1) * (sp.diags(1 / H.diagonal()) @ D.T @ sp.diags(B) @ D)
    np.testing.assert_allclose(Q.toarray(), proved.toarray(), rtol=0, atol=1e-14 * abs(Q).max())


def test_the_adjoint_operator_has_the_proved_form() -> None:
    """W⁻¹ Lᴴ W, as in Operators.lean, and the identity that Lean proves for it."""
    rng = np.random.default_rng(5)
    L, x, y = (rng.normal(size=s) + 1j * rng.normal(size=s) for s in ((7, 7), 7, 7))
    W = rng.uniform(0.5, 2.0, 7)
    adjoint = _build_adjoint_operator(sp.csc_matrix(L), W, 1 / W).toarray()
    np.testing.assert_allclose(adjoint, L.conj().T * W / W[:, None], rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        np.vdot(y, W * (L @ x)), np.vdot(adjoint @ y, W * x), rtol=1e-12, atol=0
    )


@pytest.mark.skipif(shutil.which("lean") is None, reason="lean is not installed")
@pytest.mark.parametrize(
    ("script", "options"),
    [
        ("equations_lean.py", ["--only", "curved", "--only", "norm"]),
        ("equations_lean.py", ["--only", "cartesian"]),
        ("damping_lean.py", ["--only", "2", "--only", "4"]),
    ],
)
def test_lean_accepts_the_proofs(script: str, options: list[str]) -> None:
    assert subprocess.run([sys.executable, str(PROOFS / script), *options]).returncode == 0


@pytest.mark.skipif(shutil.which("lean") is None, reason="lean is not installed")
@pytest.mark.parametrize(
    ("script", "options", "refused"),
    [
        ("equations_lean.py", ["--only", "cartesian"], "Cart_momx_r: 2 theorems FAILED"),
        ("equations_lean.py", ["--only", "curved"], "Curved: 4 theorems FAILED"),
        ("equations_lean.py", ["--only", "norm"], "Norm: 30 theorems FAILED"),
        ("damping_lean.py", ["--only", "2"], "D2_2: 10 theorems FAILED"),
    ],
)
def test_lean_refuses_a_planted_error(script: str, options: list[str], refused: str) -> None:
    run = subprocess.run(
        [sys.executable, str(PROOFS / script), *options, "--plant"], capture_output=True, text=True
    )
    assert run.returncode == 1
    assert refused in run.stdout
    assert run.stdout.count("FAILED") == 1
