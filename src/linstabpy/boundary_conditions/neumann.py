# SPDX-License-Identifier: GPL-3.0-only
"""Neumann boundary-condition enforcement for the LNSE operator.

Translates ``BC_Neumann.m`` from the MATLAB LinStab2D codebase.
This applies derivative-normal operator rows to boundary DOFs in
curvilinear coordinates while preserving sparse structure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from ..mesh.mesh import Mesh
from .dirichlet import _BORDER_MAP, _VARIABLE_MAP, _zero_rows_csr

if TYPE_CHECKING:  # pragma: no cover - typing-only optional dependency
    from petsc4py import PETSc

# Inward normal on every edge. The row reads lambda * q_i = penalty * (dq/dn)_i, so its
# one-sided stencil puts -c * penalty / h on the diagonal only for the inward normal.
# An outward normal (as on l and r before) adds a spurious mode with
# Im(omega) ~ penalty / h, measured 6e4 for penalty 1e4.
_NEUMANN_BORDER_SIGNS: dict[str, float] = {
    "l": 1.0,
    "r": -1.0,
    "b": 1.0,
    "t": -1.0,
}


def _collect_neumann_indices(
    idx: dict[str, np.ndarray],
    borders: str,
    variables: str,
    ngp: int,
    *,
    exclude_corners: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect boundary dof indices, mesh indices, and normals for Neumann BC.

    Return:

    - index_set: unique BC dofs.
    - index_mesh: unique mesh point ids for those dofs.
    - border_tags: border character associated with each unique BC dof.
    """
    raw_index_set: list[np.ndarray] = []
    raw_index_mesh: list[np.ndarray] = []
    raw_borders: list[np.ndarray] = []

    for b in borders:
        if b not in _NEUMANN_BORDER_SIGNS:
            raise ValueError("Neumann B.C. are currently only supported for b, t, l and r.")

        border_key = _BORDER_MAP.get(b)
        if border_key is None:
            raise ValueError(f"Unknown border character '{b}'; expected one of 'l', 'r', 'b', 't'")
        boundary_points = np.asarray(idx[border_key], dtype=int)
        if exclude_corners and boundary_points.size:
            if b in ("l", "r"):
                corner_points = np.concatenate(
                    (np.asarray(idx["bi"], dtype=int), np.asarray(idx["ti"], dtype=int))
                )
            else:
                corner_points = np.concatenate(
                    (np.asarray(idx["li"], dtype=int), np.asarray(idx["ri"], dtype=int))
                )
            boundary_points = np.setdiff1d(
                boundary_points,
                np.unique(corner_points),
                assume_unique=False,
            )
        boundary_count = boundary_points.size
        if boundary_count == 0:
            continue

        for v in variables:
            variable_offset = _VARIABLE_MAP.get(v)
            if variable_offset is None:
                raise ValueError(
                    f"Unknown variable character '{v}'; expected one of 'r', 'u', 'v', 'w', 'T'"
                )

            dof_idx = variable_offset * ngp + boundary_points
            raw_index_set.append(dof_idx)
            raw_index_mesh.append(boundary_points)
            raw_borders.append(np.full(boundary_count, b, dtype="<U1"))

    if not raw_index_set:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype="<U1"),
        )

    raw_index_set_array = np.concatenate(raw_index_set)
    raw_index_mesh_array = np.concatenate(raw_index_mesh)
    raw_borders_array = np.concatenate(raw_borders)

    # A corner shared by two Neumann borders has two possible outward normals.
    # Treat that as ambiguous instead of silently choosing whichever border was
    # listed first in the recipe.
    order = np.argsort(raw_index_set_array, kind="mergesort")
    sorted_index_set = raw_index_set_array[order]
    sorted_borders = raw_borders_array[order]
    group_starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_index_set)) + 1))
    group_stops = np.concatenate((group_starts[1:], [sorted_index_set.size]))
    ambiguous_borders: dict[int, tuple[str, ...]] = {}
    for start, stop in zip(group_starts, group_stops):
        border_group = np.unique(sorted_borders[start:stop])
        if border_group.size > 1:
            ambiguous_borders[int(sorted_index_set[start])] = tuple(str(b) for b in border_group)
    if ambiguous_borders:
        preview = ", ".join(
            f"dof {dof}: borders={''.join(borders)}"
            for dof, borders in list(sorted(ambiguous_borders.items()))[:5]
        )
        raise ValueError(
            "Ambiguous Neumann BC at shared corner DOFs; a single rule cannot span multiple "
            f"normal directions for the same variable ({preview}). Split the boundary recipe "
            "or exclude corners from overlapping Neumann borders."
        )

    index_set, unique_pos = np.unique(raw_index_set_array, return_index=True)
    index_mesh = raw_index_mesh_array[unique_pos]
    border_tags = raw_borders_array[unique_pos]
    return index_set, index_mesh, border_tags


def _build_neumann_rows(
    mesh: Mesh,
    index_set: np.ndarray,
    index_mesh: np.ndarray,
    border_tags: np.ndarray,
    ngp: int,
    penalty: float,
    curvilinear_normals: bool = False,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Build replacement sparse rows for Neumann boundary conditions."""
    if index_set.size == 0:
        return []

    if curvilinear_normals and mesh.J11 is not None:
        # On mapped grids, use the metric terms already carried by the
        # mesh. These rows follow the computational-boundary normal, not a
        # Cartesian shortcut through X/Y gradients.
        x_xi, x_eta, y_xi, y_eta = mesh.J11, mesh.J12, mesh.J21, mesh.J22
    else:
        # mesh.Dx and mesh.Dy are physical derivatives, so these terms are the
        # identity (zero on a masked line that is too short for a stencil) and
        # the rows impose dq/dx or dq/dy. On a sloped boundary that
        # is not the normal derivative: use curvilinear_normals=True there.
        x_flat = mesh.X.ravel(order="F")[mesh.used_ind]
        y_flat = mesh.Y.ravel(order="F")[mesh.used_ind]
        x_xi, x_eta = mesh.Dx @ x_flat, mesh.Dy @ x_flat
        y_xi, y_eta = mesh.Dx @ y_flat, mesh.Dy @ y_flat

    sign = np.array([_NEUMANN_BORDER_SIGNS[str(border)] for border in border_tags])
    vertical = np.isin(border_tags, ("l", "r"))
    scale_x = sign * np.where(vertical, y_eta[index_mesh], -x_eta[index_mesh])
    scale_y = sign * np.where(vertical, -y_xi[index_mesh], x_xi[index_mesh])

    def scaled_rows(derivative: sp.spmatrix, scale: np.ndarray) -> sp.csr_matrix:
        rows = derivative.tocsr()[index_mesh]
        rows.data = rows.data * np.repeat(scale, np.diff(rows.indptr))
        return rows

    rows = (scaled_rows(mesh.Dx, scale_x) + scaled_rows(mesh.Dy, scale_y)) * penalty
    cols = rows.indices.astype(int) + np.repeat(index_set // ngp * ngp, np.diff(rows.indptr))
    vals = np.asarray(rows.data, dtype=complex)
    return [
        (int(dof), cols[start:stop], vals[start:stop])
        for dof, start, stop in zip(index_set, rows.indptr[:-1], rows.indptr[1:], strict=True)
        if stop > start
    ]


def _neumann_rows_csr(
    row_entries: list[tuple[int, np.ndarray, np.ndarray]],
    shape: tuple[int, int],
) -> sp.csr_matrix:
    """Return prebuilt Neumann rows as a CSR matrix that is empty elsewhere."""
    if not row_entries:
        return sp.csr_matrix(shape, dtype=complex)

    bc_rows = np.concatenate(
        [np.full(cols.size, row_id, dtype=int) for row_id, cols, _ in row_entries]
    )
    bc_cols = np.concatenate([cols for _, cols, _ in row_entries])
    bc_vals = np.concatenate([vals for _, _, vals in row_entries])
    return sp.csr_matrix((bc_vals, (bc_rows, bc_cols)), shape=shape)


def _apply_neumann_csr(
    L0: sp.csr_matrix,
    mesh: Mesh,
    idx: dict[str, np.ndarray],
    borders: str,
    variables: str,
    penalty: float = 1e4,
    *,
    exclude_corners: bool = False,
    curvilinear_normals: bool = False,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Apply Neumann boundary conditions to a CSR LNSE operator."""
    ngp = mesh.ngp
    index_set, index_mesh, border_tags = _collect_neumann_indices(
        idx, borders, variables, ngp, exclude_corners=exclude_corners
    )

    if index_set.size == 0:
        return L0, np.array([], dtype=int)

    _zero_rows_csr(L0, index_set)

    row_entries = _build_neumann_rows(
        mesh,
        index_set,
        index_mesh,
        border_tags,
        ngp,
        penalty,
        curvilinear_normals=curvilinear_normals,
    )
    if row_entries:
        L0 = L0 + _neumann_rows_csr(row_entries, L0.shape)
    return L0, index_set


def apply_neumann(
    L0: sp.csc_matrix,
    mesh: Mesh,
    idx: dict[str, np.ndarray],
    borders: str,
    variables: str,
    penalty: float = 1e4,
    *,
    exclude_corners: bool = False,
    curvilinear_normals: bool = False,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Apply Neumann boundary conditions to the LNSE operator.

    For each selected border, replace the corresponding row by a
    curvilinear normal-derivative row (scaled by ``penalty``).
    Apply it to the same variable block.
    """
    L0_csr, index_set = _apply_neumann_csr(
        L0.tocsr(),
        mesh,
        idx,
        borders,
        variables,
        penalty,
        exclude_corners=exclude_corners,
        curvilinear_normals=curvilinear_normals,
    )
    if index_set.size == 0:
        return L0.tocsc(), index_set

    L0 = L0_csr.tocsc()
    L0.eliminate_zeros()
    return L0, index_set


def apply_neumann_petsc(
    L0: "PETSc.Mat",
    mesh: Mesh,
    idx: dict[str, np.ndarray],
    borders: str,
    variables: str,
    penalty: float = 1e4,
    *,
    exclude_corners: bool = False,
    curvilinear_normals: bool = False,
) -> tuple["PETSc.Mat", np.ndarray]:
    """Apply Neumann boundary conditions directly to a PETSc matrix."""
    from petsc4py import PETSc

    from ..utils.petsc_core import (
        assemble_matrix,
        insert_local_csr_rows,
        ownership_range,
    )

    ngp = mesh.ngp
    index_set, index_mesh, border_tags = _collect_neumann_indices(
        idx, borders, variables, ngp, exclude_corners=exclude_corners
    )

    if index_set.size == 0:
        return L0, np.array([], dtype=int)
    if L0.getSize()[0] != L0.getSize()[1]:
        raise ValueError("L0 must be square")
    if index_set.min() < 0 or index_set.max() >= L0.getSize()[0]:
        raise ValueError("Neumann indices are out of bounds for the PETSc matrix")

    # Neumann replaces rows only. Columns stay coupled because the boundary
    # equation is a derivative condition on the same variable block.
    L0.zeroRows(np.asarray(index_set, dtype=np.int32), diag=0.0)
    L0.assemble()
    row_entries = _build_neumann_rows(
        mesh,
        index_set,
        index_mesh,
        border_tags,
        ngp,
        penalty,
        curvilinear_normals=curvilinear_normals,
    )
    # Add the rows as a matrix. Inserting them into the assembled operator would
    # shift all later rows for each new entry, which is quadratic in its size.
    r0, r1 = ownership_range(L0)
    bc_rows = PETSc.Mat().create(comm=L0.getComm())
    bc_rows.setType(PETSc.Mat.Type.AIJ)
    bc_rows.setSizes(L0.getSizes())  # same row distribution as L0
    bc_rows.setUp()
    try:
        rows_csr = _neumann_rows_csr(row_entries, L0.getSize())
        insert_local_csr_rows(bc_rows, rows_csr[r0:r1], row_start=r0)
        assemble_matrix(bc_rows)
        L0.axpy(1.0, bc_rows, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    finally:
        bc_rows.destroy()
    return L0, index_set
