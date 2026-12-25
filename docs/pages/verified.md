# What is proved

The linearized equations in linstabpy are machine-checked against the compressible Navier-Stokes equations. The proofs are in [`proofs/`](https://github.com/openfluids/linstabpy/tree/main/proofs) and use [Lean 4](https://lean-lang.org), a program that accepts a theorem only when each step follows from the one before.

A test shows that the code is right at the points it tries. A proof covers all flows, Mach numbers and Reynolds numbers in its scope at once. The scripts read the formulas from the source of the package, so a changed sign or factor in the code makes the proof fail. The formulas of the dissipation and the adjoint are the exception: they are written by hand, and tests compare them with the code.

## Statements

| Part of the code | What is proved | Valid for |
|---|---|---|
| `compute_cartesian_coefficients` | The coefficients are the exact derivative of the nonlinear equations for mass, momentum and temperature, with viscosity that depends on temperature | any steady 2D base flow with nonzero density and temperature, any perturbation $\propto e^{i\beta z}$, any nonzero $\mathrm{Re}$, $\mathrm{Ma}$, $\mathrm{Pr}$ and any $\kappa$ except 0 and 1 |
| `compute_cylindrical_coefficients` | The same for the conservative equations in cylindrical coordinates, with total energy | the same, away from the axis |
| `_transform_second_derivatives`, which `Mesh.deform` calls | The second derivatives on a curved mesh are the physical ones | any map with a nonzero Jacobian |
| `compute_chu_norm` | Without viscosity, the matrices of the $x$, $y$ and $z$ derivatives are symmetric in the Chu norm: a uniform flow neither creates nor removes energy in the interior | Cartesian equations |
| SBP tables of $D_1$ and $D_2$ | Summation by parts, positive norm, order of accuracy | orders 2, 4, 6, 8; lines of at least 3, 8, 12, 16 points (the code refuses shorter ones) |
| SBP second derivative | $x^T H D_2 x$ is at most the boundary terms: only the ends of a line can add energy | orders 2, 4, 6, 8; lines of at least 4, 12, 20, 28 points |
| `build_sbp_dissipation_matrices` | $x^T H Q x \ge 0$: the dissipation never adds energy | orders 4, 6, 8; every line that the code accepts |
| Adjoint operator $W^{-1} L^H W$ | $\langle y, L x\rangle_W = \langle W^{-1} L^H W y, x\rangle_W$ | any matrix, any real nonzero weights |

## How the equations are checked

`proofs/NavierStokes.lean` holds the nonlinear equations in about 100 lines that you can compare with a textbook. Each quantity carries a second number for its perturbation, with the rule $\varepsilon^2 = 0$. The second number of an equation is then its exact linearization: nobody derives it by hand.

The script runs the Python functions with symbols in place of arrays. Lean proves that the two results are equal for each equation, with density, velocity and temperature perturbed together. The viscosity law stays free: only its value and its first two temperature derivatives enter.

## What the proofs do not cover

- **Rounding.** The proofs use exact numbers. The solver uses 64-bit floating point.
- **The libraries.** PETSc, SLEPc, MUMPS, NumPy and SciPy are outside the proofs.
- **The computed eigenvalues and gains.** A proof says that the equations are right, not that a mode is converged. Check the residual, the grid and the domain as before.
- **The base flow.** Its derivatives and its pressure must be consistent with the ideal gas law $p = \rho T / (\kappa\,\mathrm{Ma}^2)$. If it does not solve the steady equations, the result is the linearization about that field.
- **Boundary conditions, sponges, filters, masks and the axis rows.** Tests cover these.
- **The option `matlab_parity_dmudt`.** It keeps terms of LinStab2D that differ from the exact linearization.

Tests tie the proofs to the package. They compare the proved formulas with the numbers that the functions return, and they run without Lean.

## Run the proofs

The scripts need the Python environment of linstabpy and Lean. Mathlib is not used. Install Lean with [elan](https://github.com/leanprover/elan) or with `conda create -n lean -c conda-forge lean4`.

```bash
python proofs/sbp_lean.py          # tables: 20 s
python proofs/damping_lean.py      # damping, dissipation, adjoint: 3 min
python proofs/equations_lean.py    # equations, curved meshes, norm: 10 min
```

Add `--plant` to put one small error in the generated formulas. Lean must then refuse the proof.
