<!-- SPDX-License-Identifier: GPL-3.0-only -->
# Proofs

These scripts read formulas from the source of linstabpy, write them as
[Lean 4](https://lean-lang.org) theorems and run Lean on them. The page
[What is proved](https://linstabpy.vercel.app/verified/) lists the statements
in words, and what they do not cover.

```bash
python proofs/sbp_lean.py          # derivative tables: 20 s
python proofs/damping_lean.py      # damping, dissipation, adjoint: 3 min
python proofs/equations_lean.py    # equations, curved meshes, norm: 10 min
```

| Option | Effect |
|---|---|
| `--plant` | Change one number of the generated formulas by 1e-9. Lean must refuse it, and the exit code is 1. |
| `--only NAME` | Prove one part: an order for `damping_lean.py`; `cartesian`, `cylindrical`, `curved` or `norm` for `equations_lean.py`. |
| `--jobs N` | Lean processes at a time (default 2). One process can need 6 GB for the cylindrical energy equation. |
| `--keep DIR` | Also write the Lean files to `DIR`. |
| `--lean PATH` | Use this Lean program. |

They need the `lean` program and the Python environment of linstabpy (NumPy).
Mathlib is not used. Install
Lean with [elan](https://github.com/leanprover/elan), or with
`conda create -n lean -c conda-forge lean4`. Tested with Lean 4.33.

A script exits with 0 only when Lean accepts every theorem and no theorem uses
an axiom outside the three standard ones of Lean.

## Files

| File | Content |
|---|---|
| `NavierStokes.lean` | The nonlinear compressible equations, Cartesian and cylindrical, and the rules that linearize them. Read this file first. |
| `equations_lean.py` | Runs `coefficients.py`, `energy_norm.py` and the mesh transform with symbols, and states the theorems. The whole equations are `Cart_mass` to `Cart_energy` and `Cyl_mass` to `Cyl_energy`; `_t` marks the time derivative. |
| `Operators.lean` | The dissipation and the adjoint, for matrices of any size. |
| `damping_lean.py` | Writes `-x' H D2 x` as a sum of squares and a boundary term. The script finds the squares; Lean checks them. |
| `sbp_lean.py` | Norm, summation by parts and accuracy of the tables. |
| `lean_run.py` | Runs Lean and checks the axioms. |

## Limits of the statements

- The theorems on the tables hold for each line on which the two boundary blocks
  do not overlap: at least 3, 8, 12 and 16 points for the orders 2, 4, 6 and 8.
  The code refuses shorter lines. The theorem on the damping of `D2` needs 4, 12,
  20 and 28 points.
- The proofs on the tables treat the low end of the line. The high end is its
  mirror image.
- `equations_lean.py` proves the time terms with `B = i M`, the scaling that the
  code uses: `M` is the mass matrix.
- The dissipation and the adjoint in `Operators.lean` are written by hand from
  the docstrings. Tests compare both with the matrices of the package.

`tests/test_lean_proofs.py` and `tests/test_sbp_lean_tables.py` tie the proofs
to the package. Except for the runs of Lean itself, they need no Lean.
