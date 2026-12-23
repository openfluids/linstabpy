# SPDX-License-Identifier: GPL-3.0-only
"""Preallocation and insertion of PETSc matrix rows.

The assembled operator must not depend on how its entries are inserted.
``_insert_rows_one_by_one`` and ``_neumann_rows_one_by_one`` handle one row at a
time. They are slow and easy to check by eye, so they serve as the reference: the
library must give the same stored pattern and the same bits.
"""

from __future__ import annotations

import textwrap
from importlib.util import find_spec
from shutil import which
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import scipy.sparse as sp

from linstabpy.boundary_conditions.neumann import (
    _build_neumann_rows,
    _collect_neumann_indices,
    apply_neumann_petsc,
)
from linstabpy.operators.assembly import _prepare_coefficients
from linstabpy.utils.petsc_core import create_distributed_aij, insert_local_csr_rows
from tests.mpi_helpers import parse_mpi_reports, run_mpi_python

if TYPE_CHECKING:
    from petsc4py import PETSc

    from linstabpy.baseflow import BaseFlow
    from linstabpy.mesh import Mesh

pytestmark = pytest.mark.skipif(find_spec("petsc4py") is None, reason="missing PETSc stack")


def _case(fd_order: int = 4, nx: int = 13, ny: int = 11) -> tuple[Mesh, BaseFlow]:
    """Return a mesh and a base flow whose gradients are nonzero in x and y."""
    from linstabpy.baseflow import BaseFlow, sutherland_air
    from linstabpy.mesh import Mesh

    mesh = Mesh.create(xrange=(0.0, 2.0), yrange=(0.0, 1.0), nx=nx, ny=ny, fd_order=fd_order)
    X, Y = mesh.X, mesh.Y
    bf = BaseFlow(
        Re=8e3,
        Ma=0.3,
        Pr=0.7,
        kappa=1.4,
        T_0=290.0,
        RHO=1.0 + 0.02 * np.cos(np.pi * X) * np.cos(0.75 * np.pi * Y),
        U=0.9 + 0.09 * np.sin(np.pi * X) * np.exp(-0.5 * Y),
        V=0.02 * np.cos(0.5 * np.pi * X) * np.sin(np.pi * Y),
        W=0.01 * np.sin(np.pi * X) * np.cos(0.5 * np.pi * Y),
        T=1.0 + 0.02 * np.cos(0.8 * np.pi * X) * np.exp(-0.3 * Y),
    )
    sutherland_air(bf)
    return mesh, bf


def _insert_rows_one_by_one(prep: dict[str, Any]) -> PETSc.Mat:
    """Assemble the raw block operator with one ``setValues`` call per row and term."""
    from petsc4py import PETSc

    ngp, coeffs = prep["ngp"], prep["coeffs"]
    matrix = PETSc.Mat().create(comm=PETSc.COMM_WORLD)
    matrix.setType(PETSc.Mat.Type.AIJ)
    matrix.setSizes((5 * ngp, 5 * ngp))
    matrix.setUp()
    add = PETSc.InsertMode.ADD_VALUES
    terms = [
        (coeffs.Ay, "DR"),
        (coeffs.Ax, "DZ"),
        (coeffs.Ayy, "D2R"),
        (coeffs.Axx, "D2Z"),
        (coeffs.Axy, "D2RZ"),
    ]
    ops = {}
    for _, name in terms:
        # Copy: ``sum_duplicates`` sorts in place and must not touch ``prep``.
        ops[name] = sp.csr_matrix(prep[name], dtype=complex, copy=True)
        ops[name].sum_duplicates()
    r0, r1 = matrix.getOwnershipRange()
    for row in range(r0, r1):
        i, k = divmod(row, ngp)
        for j in range(5):
            if coeffs.A0[i, j, k] != 0:
                matrix.setValue(row, j * ngp + k, coeffs.A0[i, j, k], addv=add)
            for tensor, name in terms:
                if tensor[i, j, k] == 0:
                    continue
                op = ops[name]
                part = slice(op.indptr[k], op.indptr[k + 1])
                matrix.setValues(
                    row, j * ngp + op.indices[part], tensor[i, j, k] * op.data[part], addv=add
                )
    matrix.assemble()
    return matrix


def _raw_operator(prep: dict[str, Any], mode: str = "distributed") -> PETSc.Mat:
    from linstabpy.operators.assembly import _assemble_block_operator_petsc

    return _assemble_block_operator_petsc(
        prep["ngp"],
        prep["coeffs"],
        *(prep[name] for name in ("DR", "D2R", "DZ", "D2Z", "D2RZ")),
        solver_cfg={"petsc_matrix_mode": mode},
    )


def _assert_same_bits(candidate: PETSc.Mat, reference: PETSc.Mat) -> None:
    for got, want in zip(candidate.getValuesCSR(), reference.getValuesCSR(), strict=True):
        np.testing.assert_array_equal(got, want)
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("fd_order", [2, 4, 6, 8])
@pytest.mark.parametrize("kx", [0.0, 0.7])
def test_distributed_operator_has_the_bits_of_row_by_row_insertion(
    fd_order: int, kx: float
) -> None:
    mesh, bf = _case(fd_order, nx=19, ny=17)
    prep = _prepare_coefficients(mesh, bf, kx=kx, model="2D")
    candidate, reference = _raw_operator(prep), _insert_rows_one_by_one(prep)
    try:
        assert reference.getInfo()["nz_used"] > 5 * prep["ngp"]
        _assert_same_bits(candidate, reference)
    finally:
        candidate.destroy()
        reference.destroy()


def test_preallocation_leaves_the_callers_counts_unchanged() -> None:
    counts = np.full(200, 60, dtype=np.int64)
    before = counts.copy()
    create_distributed_aij((200, 200), nnz_diag=counts, nnz_offdiag=counts).destroy()
    np.testing.assert_array_equal(counts, before)


def test_preallocation_keeps_the_diagonal_count_when_one_array_serves_both_blocks() -> None:
    from petsc4py import PETSc

    if PETSc.COMM_WORLD.getSize() != 1:
        pytest.skip("checks the one-rank layout")
    counts = np.full(200, 60, dtype=np.int64)
    matrix = create_distributed_aij((200, 200), nnz_diag=counts, nnz_offdiag=counts)
    try:
        assert matrix.getInfo()["nz_allocated"] >= 200 * 60
    finally:
        matrix.destroy()


def test_distributed_assembly_does_not_reallocate() -> None:
    """Each reallocation copies the whole matrix, so one per row is quadratic."""
    mesh, bf = _case()
    matrix = _raw_operator(_prepare_coefficients(mesh, bf, kx=0.7, model="2D"))
    try:
        assert matrix.getInfo()["mallocs"] == 0
    finally:
        matrix.destroy()


def test_csr_rows_with_gaps_and_unsorted_columns_are_inserted_exactly() -> None:
    rng = np.random.default_rng(3)
    dense = rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))
    dense[rng.random((40, 40)) < 0.8] = 0.0
    dense[[0, 7, 8, 39]] = 0.0
    want = sp.csr_matrix(dense)
    shuffled = want.copy()
    for a, b in zip(want.indptr[:-1], want.indptr[1:], strict=True):
        order = rng.permutation(b - a) + a
        shuffled.indices[a:b] = want.indices[order]
        shuffled.data[a:b] = want.data[order]
    shuffled.has_sorted_indices = False

    matrix = create_distributed_aij((40, 40))
    try:
        insert_local_csr_rows(matrix, shuffled, row_start=0)
        matrix.assemble()
        indptr, indices, data = matrix.getValuesCSR()
        np.testing.assert_array_equal(indptr, want.indptr)
        np.testing.assert_array_equal(indices, want.indices)
        assert data.tobytes() == want.data.tobytes()
    finally:
        matrix.destroy()


def _bent_mesh() -> Mesh:
    """Return a mesh with no edge normal along x or y."""
    mesh, _ = _case(nx=17, ny=13)
    X, Y = mesh.X, mesh.Y
    return mesh.deform(
        X_new=X + 0.3 * Y + 0.05 * np.sin(np.pi * Y), Y_new=Y * (1.0 + 0.1 * np.sin(X))
    )


def _neumann_rows_one_by_one(
    mesh: Mesh,
    dofs: np.ndarray,
    points: np.ndarray,
    borders: np.ndarray,
    penalty: float,
    curvilinear: bool,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Build each row as ``penalty * (scale_x * Dx + scale_y * Dy)`` at its point."""
    if curvilinear:
        x_xi, x_eta, y_xi, y_eta = mesh.J11, mesh.J12, mesh.J21, mesh.J22
    else:
        x, y = (f.ravel(order="F")[mesh.used_ind] for f in (mesh.X, mesh.Y))
        x_xi, x_eta, y_xi, y_eta = mesh.Dx @ x, mesh.Dy @ x, mesh.Dx @ y, mesh.Dy @ y
    inward = {"l": 1.0, "r": -1.0, "b": 1.0, "t": -1.0}
    rows = []
    for dof, k, border in zip(dofs, points, borders, strict=True):
        if border in "lr":
            scale_x, scale_y = inward[border] * y_eta[k], inward[border] * -y_xi[k]
        else:
            scale_x, scale_y = inward[border] * -x_eta[k], inward[border] * x_xi[k]
        row = mesh.Dx.tocsr()[[k]] * scale_x + mesh.Dy.tocsr()[[k]] * scale_y
        row = (row * penalty).tocoo()
        rows.append((dof, row.col + dof // mesh.ngp * mesh.ngp, row.data.astype(complex)))
    return rows


@pytest.mark.parametrize("border", ["l", "r", "b", "t"])
@pytest.mark.parametrize("curvilinear", [False, True])
def test_neumann_rows_have_the_bits_of_the_row_by_row_formula(
    border: str, curvilinear: bool
) -> None:
    mesh = _bent_mesh()
    assert mesh.J11 is not None
    picked = _collect_neumann_indices(mesh.idx, border, "rvT", mesh.ngp)
    got = _build_neumann_rows(mesh, *picked, mesh.ngp, 3.7, curvilinear_normals=curvilinear)
    want = _neumann_rows_one_by_one(mesh, *picked, 3.7, curvilinear)
    assert len(got) == len(want) == picked[0].size
    for (dof, cols, vals), (dof_ref, cols_ref, vals_ref) in zip(got, want, strict=True):
        assert dof == dof_ref
        np.testing.assert_array_equal(cols, cols_ref)
        assert vals.tobytes() == vals_ref.tobytes()


def _neumann_pair() -> tuple[PETSc.Mat, PETSc.Mat]:
    """Apply one Neumann rule with the library and with one insertion per row."""
    from petsc4py import PETSc

    mesh, bf = _case(nx=17, ny=13)
    prep = _prepare_coefficients(mesh, bf, kx=0.7, model="2D")
    idx, rule = mesh.idx, ("r", "ruvwT", 1e6)
    candidate, reference = _raw_operator(prep), _raw_operator(prep)
    candidate, dofs = apply_neumann_petsc(candidate, mesh, idx, *rule)

    picked = _collect_neumann_indices(idx, *rule[:2], mesh.ngp)
    np.testing.assert_array_equal(dofs, picked[0])
    reference.zeroRows(dofs.astype(PETSc.IntType), diag=0.0)
    reference.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    for row, cols, vals in _neumann_rows_one_by_one(mesh, *picked, rule[2], False):
        reference.setValues(int(row), cols.astype(PETSc.IntType), vals)
    reference.assemble()
    return candidate, reference


def test_neumann_rows_replace_the_operator_rows_without_moving_the_matrix() -> None:
    candidate, reference = _neumann_pair()
    try:
        _assert_same_bits(candidate, reference)
        # One insertion per row does reallocate, so the check below can fail.
        assert reference.getInfo()["mallocs"] > 0
        assert candidate.getInfo()["mallocs"] == 0
    finally:
        candidate.destroy()
        reference.destroy()


@pytest.mark.skipif(which("mpiexec") is None, reason="mpiexec not available")
@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_mpi_operator_has_the_bits_of_row_by_row_insertion(ranks: int) -> None:
    script = textwrap.dedent(
        """
        import json
        from petsc4py import PETSc
        from linstabpy.operators.assembly import _prepare_coefficients
        from tests.test_petsc_insertion import (
            _assert_same_bits, _case, _insert_rows_one_by_one, _neumann_pair, _raw_operator
        )

        prep = _prepare_coefficients(*_case(), kx=0.7, model="2D")
        reference = _insert_rows_one_by_one(prep)
        candidate = _raw_operator(prep)
        _assert_same_bits(candidate, reference)
        _assert_same_bits(*_neumann_pair())
        report = {"rank": PETSc.COMM_WORLD.getRank(), "rows": reference.getLocalSize()[0]}
        reports = PETSc.COMM_WORLD.tompi4py().gather(report)
        if reports:
            for item in reports:
                print(json.dumps(item))
        """
    )
    proc = run_mpi_python(ranks, script, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    reports = parse_mpi_reports(proc.stdout)
    assert sorted(r["rank"] for r in reports) == list(range(ranks))
    assert sum(r["rows"] for r in reports) == 5 * 13 * 11


@pytest.mark.skipif(which("mpiexec") is None, reason="mpiexec not available")
@pytest.mark.parametrize("ranks", [2, 3])
def test_mpi_blocks_and_neumann_rows_follow_the_row_distribution(ranks: int) -> None:
    """Compare with one-rank results; the Neumann operator has uneven row counts."""
    script = textwrap.dedent(
        """
        import json
        import numpy as np
        from petsc4py import PETSc
        from linstabpy.boundary_conditions.neumann import apply_neumann_petsc
        from linstabpy.operators.assembly import _prepare_coefficients
        from linstabpy.operators.spatial import _assemble_block_matrix_petsc
        from tests.test_petsc_insertion import _case, _raw_operator

        comm = PETSc.COMM_WORLD
        rank, size = comm.getRank(), comm.getSize()

        def same_rows(matrix, whole):
            r0, r1 = matrix.getOwnershipRange()
            indptr, indices, data = matrix.getValuesCSR()
            p0, p1 = whole[0][r0], whole[0][r1]
            return bool(
                np.array_equal(indptr, whole[0][r0 : r1 + 1] - p0)
                and np.array_equal(indices, whole[1][p0:p1])
                and data.tobytes() == whole[2][p0:p1].tobytes()
            )

        def whole_csr(matrix):
            local = matrix.getValuesCSR()
            parts = comm.tompi4py().allgather(local)
            indptr = np.concatenate([[0], np.cumsum(np.concatenate([np.diff(p[0]) for p in parts]))])
            return indptr, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])

        def on_self(csr, n):
            csr = (csr[0].astype(PETSc.IntType), *csr[1:])
            return PETSc.Mat().createAIJ((n, n), csr=csr, comm=PETSc.COMM_SELF)

        mesh, bf = _case()
        operator = _raw_operator(_prepare_coefficients(mesh, bf, kx=0.7, model="2D"))
        n = operator.getSize()[0]
        csr = whole_csr(operator)

        alone = on_self(csr, n)
        blocks = _assemble_block_matrix_petsc([[None, operator], [operator, operator]])
        blocks_alone = _assemble_block_matrix_petsc([[None, alone], [alone, alone]])
        blocks_ok = same_rows(blocks, blocks_alone.getValuesCSR())

        # Rank 0 owns seven rows more than an even split gives it.
        r0, r1 = operator.getOwnershipRange()
        r0, r1 = r0 + 7 * (rank == 1), r1 + 7 * (rank == 0)
        rows = PETSc.IS().createStride(r1 - r0, first=r0, comm=comm)
        uneven = operator.createSubMatrix(rows, rows)
        uneven, _ = apply_neumann_petsc(uneven, mesh, mesh.idx, "r", "ruvwT", 1e6)
        alone, _ = apply_neumann_petsc(alone, mesh, mesh.idx, "r", "ruvwT", 1e6)
        report = {
            "rank": rank,
            "blocks": blocks_ok,
            "uneven": uneven.getOwnershipRange() == (r0, r1),
            "neumann": same_rows(uneven, alone.getValuesCSR()),
        }
        for item in comm.tompi4py().gather(report) or []:
            print(json.dumps(item))
        """
    )
    proc = run_mpi_python(ranks, script, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    reports = parse_mpi_reports(proc.stdout)
    assert sorted(r["rank"] for r in reports) == list(range(ranks))
    assert all(r["blocks"] and r["uneven"] and r["neumann"] for r in reports), reports
