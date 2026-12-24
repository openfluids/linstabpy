<!-- SPDX-License-Identifier: GPL-3.0-only -->
# Proofs of the SBP operators

`sbp_lean.py` proves the derivative tables of `src/linstabpy/mesh/sbp.py` with
[Lean 4](https://lean-lang.org). It reads the tables from the source as exact
fractions, so there is no second copy to keep in step.

```bash
python proofs/sbp_lean.py           # 88 theorems, about 20 s
python proofs/sbp_lean.py --plant   # one entry changed by 1e-9: must fail
```

It needs the `lean` program and nothing else. Mathlib is not used. Install Lean
with [elan](https://github.com/leanprover/elan), or with
`conda create -n lean -c conda-forge lean4`. Tested with Lean 4.33.

For each of the orders 2, 4, 6 and 8, Lean proves:

| Statement | Valid for |
|---|---|
| All weights of the norm `H` are positive | a line of any length |
| `H D1 + (H D1)ᵀ = B`: summation by parts | a line of any length |
| `H D2 = -M + B S` with `M` symmetric | a line of any length |
| Interior rows of `D1` and `D2` are exact on polynomials up to degree `order` and `order + 1` | any rational position and spacing (each floating-point number is rational) |
| Boundary rows of `D1` and `D2` are exact up to degree `order/2` and `order/2 + 1` | every boundary row |

"A line of any length" means that the two boundary blocks do not overlap. The
code refuses shorter lines. The proof treats the low end of the line; the high
end is its mirror image.

The most useful statements are those about `D2`. Its boundary tables have 177
entries, and the older tests compared them with a copy of themselves. `S` comes
from the table, and Lean proves that it is a first derivative at the boundary.
The interior rows are textbook results.

The proofs cover the tables, not the program around them.
`tests/test_sbp_lean_tables.py` closes that gap: it checks that the matrices
that `build_sbp_matrix` returns hold exactly these tables, at both ends of the
line. It also checks the same statements in exact fractions, so the test suite
needs no Lean.

The proofs do not cover the sign of `M` (a numerical test does), the mapping of
curved meshes, the axis rows, the dissipation, or rounding.
