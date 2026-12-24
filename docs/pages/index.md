---
title: LinStabPy — Compressible Hydrodynamic Stability and Resolvent Analysis
description: Sparse linear stability and resolvent analysis of compressible viscous flows using summation-by-parts finite differences and PETSc/SLEPc.
---

# LinStabPy

**LinStabPy** builds the discrete linearized compressible [Navier–Stokes](https://grokipedia.com/page/Navier–Stokes_equations) operator about a given base flow and solves the eigenvalue and [resolvent](https://grokipedia.com/page/Resolvent_formalism) problems on it at HPC scale.

Intuition first. You bring a steady flow field computed elsewhere. LinStabPy answers two questions. **Stability**: does a small disturbance grow on its own, at what frequency, and with what spatial shape? **Resolvent**: at a given frequency, which steady harmonic forcing produces the largest response, and how large is that amplification?

The discrete state is the primitive perturbation vector \( \mathbf{q}' \) at each grid point, giving 5 unknowns per point before boundary elimination (\( \rho', u', v', w', T' \)). The code assembles the [sparse](https://grokipedia.com/page/Sparse_matrix) matrix \( \mathcal{L}_0 \) such that \( \partial_t \mathbf{q}' = \mathcal{L}_0 \mathbf{q}' \) in the undisturbed interior, then applies sponge, dissipation, and boundary recipes in a fixed order. Everything downstream consumes that one operator family.

From that operator the code computes:

* **Temporal** eigenvalues, \( \omega = \mathrm{eig}(i\mathcal{L}_0) \), near a target
* **Spatial** eigenvalues, the generalized problem for the streamwise [wavenumber](https://grokipedia.com/page/Wavenumber)
* **[Adjoint](https://grokipedia.com/page/Adjoint)** modes and structural sensitivity (wavemaker) maps
* **Resolvent** gains with forcing and response modes, at one frequency or over a \( (\beta, \omega) \) grid

Inputs are a base flow stored as `.npy` or `.npz` arrays on a structured grid, and a YAML case file. LinStabPy does not compute the base flow, does not plot, and does not handle unstructured or full 3-D grids. It runs on [PETSc](https://en.wikipedia.org/wiki/PETSc) and SLEPc with MPI; the default sparse direct factorization is [MUMPS](https://en.wikipedia.org/wiki/MUMPS_(software)), with an optional [cuDSS](https://docs.nvidia.com/cuda/cudss/) GPU path. Every result is stored with the config hash, git SHA, backend, and cost.


## Governing Equations & Mathematical Formulation

### Perturbation Decomposition

A two-dimensional steady [compressible](https://grokipedia.com/page/Compressible_flow) base flow \( \bar{\mathbf{q}}(x,y) \) is perturbed by small three-dimensional unsteady fluctuations:

\[
\mathbf{q}(x, y, z, t) = \bar{\mathbf{q}}(x, y) + \mathbf{q}'(x, y, z, t)
\]

Assuming periodicity in the spanwise direction \( z \) and harmonic time dependence with spanwise [wavenumber](https://grokipedia.com/page/Wavenumber) \( \beta \) and frequency \( \omega \):

\[
\mathbf{q}'(x, y, z, t) = \hat{\mathbf{q}}(x, y) \exp\left( i (\beta z - \omega t) \right)
\]

where the state vector of primitive perturbation variables is:

\[
\hat{\mathbf{q}} = \begin{bmatrix} \hat{\rho} & \hat{u} & \hat{v} & \hat{w} & \hat{T} \end{bmatrix}^T
\]

### Linearized Dynamical System (LNSE)

Linearizing the compressible Navier–Stokes equations around \( \bar{\mathbf{q}} \) yields the semi-discrete linear dynamical system:

\[
\frac{\partial \mathbf{q}'}{\partial t} = \mathcal{L}_0(\beta) \mathbf{q}' + \mathbf{B} \mathbf{f}'
\]

where \( \mathcal{L}_0 \) incorporates [summation-by-parts](https://grokipedia.com/page/Summation_by_parts) (SBP) [finite differences](https://grokipedia.com/page/Finite_difference_method) (orders 2, 4, 6, 8), coordinate metrics, characteristic [sponge layers](https://grokipedia.com/page/Perfectly_matched_layer), artificial dissipation, and boundary conditions (with mass/descriptor inversion applied during assembly).

### Modal Stability: Temporal Eigenvalue Problem

Under harmonic time dependence \( \mathbf{q}'(t) = \hat{\mathbf{q}} \exp(-i\omega t) \), the unforced homogeneous system reduces to:

\[
i \mathcal{L}_0(\beta) \hat{\mathbf{q}} = \omega \hat{\mathbf{q}}
\]

* **Angular frequency**: \( \operatorname{Re}(\omega) \)
* **[Temporal growth rate](core-concepts.md)**: \( \operatorname{Im}(\omega) > 0 \) denotes exponential instability (\( \propto \exp(\operatorname{Im}(\omega) t) \))
* Solved via [SLEPc](https://en.wikipedia.org/wiki/SLEPc) `EPS` using [Krylov–Schur](solver-glossary.md) with spectral [shift-invert](solver-glossary.md) transformation.
* For spatial stability at real \( \omega \), the system rearranges into the generalized pencil \( (L_c + \omega L_w) \hat{\mathbf{q}} = \alpha R \hat{\mathbf{q}} \) for complex streamwise wavenumber \( \alpha \).

### Input–Output Resolvent Analysis

Under external harmonic forcing \( \mathbf{f}'(t) = \mathbf{B} \hat{\mathbf{f}} \exp(-i\omega t) \), the resolvent operator \( \mathcal{H}(\beta, \omega) \) maps inputs to linear responses \( \hat{\mathbf{q}} = \mathcal{H}(\beta, \omega) \hat{\mathbf{f}} \):

\[
\mathcal{H}(\beta, \omega) = \mathbf{C} \mathbf{F} \left( (\gamma - i\omega) \mathbf{I} - \mathcal{L}_0(\beta) \right)^{-1} \mathbf{F} \mathbf{B}
\]

where \( \mathbf{B} \) and \( \mathbf{C} \) are input and output restriction masks, \( \mathbf{F} \) is an optional spatial filter placed inside the masks, and \( \gamma \ge 0 \) is an optional real discount.

The optimal energy [gain](core-concepts.md) \( \sigma_1^2 \) is defined as the supremum over all forcing shapes under the [Chu](core-concepts.md) compressible energy norm:

\[
\sigma_1^2(\beta, \omega) = \max_{\hat{\mathbf{f}} \neq 0} \frac{\| \mathcal{H} \hat{\mathbf{f}} \|_E^2}{\| \hat{\mathbf{f}} \|_F^2} = \max_{\hat{\mathbf{f}} \neq 0} \frac{\langle \hat{\mathbf{q}}, \mathbf{W}_q \hat{\mathbf{q}} \rangle}{\langle \hat{\mathbf{f}}, \mathbf{W}_f \hat{\mathbf{f}} \rangle}
\]

Computed as \( \sigma = \sqrt{\operatorname{Re}(\lambda)} \) from the weighted normal eigenproblem on a PETSc `MatShell`. Large gains when all modes are stable (\( \operatorname{Im}(\omega) < 0 \)) quantify [non-normal](https://en.wikipedia.org/wiki/Defective_matrix) convective amplification, receptivity to environmental disturbances, and flow-control sensitivity.

---

!!! tip "Reading guide"
    This wiki keeps solver language exact and explains the fluids side alongside:

    * **Base flow**: A steady solution of the compressible Navier–Stokes equations, loaded from `.npz` files. We linearize about it; the code never computes it.
    * **Temporal stability**: [Eigenvalues](https://grokipedia.com/page/Eigenvalues_and_eigenvectors) \( \omega = \operatorname{eig}(i \mathcal{L}_0) \). Growth in time is \( \operatorname{Im}(\omega) > 0 \). The shift-invert target you pass in YAML lives in \( \omega \) space.
    * **Spatial stability**: Same physics, swapped role of axes. Frequency is prescribed real, streamwise wavenumber is the eigenvalue.
    * **Resolvent**: For fixed \( (\beta, \omega) \), the gain is the leading weighted [singular value](https://grokipedia.com/page/Singular_value_decomposition) of \( \mathcal{R} \). High gain with all \( \operatorname{Im}(\omega) < 0 \) indicates transient or convective amplification.
    * **Chu norm**: The compressible energy inner product. Diagonal in our discretization, built from quadrature weights, base density and temperature, \( \gamma \), and [Mach number](https://grokipedia.com/page/Mach_number).
    * **Solver objects**: `KSP`, `PC`, `EPS`, `ST`, and `MatShell` are defined in the [solver glossary](solver-glossary.md), with links to the official [PETSc](https://en.wikipedia.org/wiki/PETSc) and SLEPc docs.

---

<div class="grid cards" markdown>

- :material-chart-bell-curve-cumulative:{ .lg .middle } __Spectra & Sensitivity__

    ---

    Growth rates, frequencies, [adjoint](https://grokipedia.com/page/Adjoint) modes, and where the flow is most sensitive to a structural perturbation.

    [:octicons-arrow-right-24: Core concepts](core-concepts.md)

- :material-layers-triple-outline:{ .lg .middle } __LNSE Discretization__

    ---

    Grids, SBP difference stencils (orders 2, 4, 6, 8), metric invariants, and energy-stable boundary condition recipes.

    [:octicons-arrow-right-24: Architecture](architecture.md)

- :material-console-line:{ .lg .middle } __Run order__

    ---

    End-to-end staged pipeline from mean-flow ingest and YAML config to [MPI](https://grokipedia.com/page/Message_Passing_Interface) execution and contract-stable NPZ payloads.

    [:octicons-arrow-right-24: Run order](architecture.md#run-order)

- :material-tune-vertical:{ .lg .middle } __Resolvent & Solvers__

    ---

    Cost-aware parametric sweeps across \( (\beta, \omega) \) with anchor factorizations, [preconditioner](https://grokipedia.com/page/Preconditioner) reuse, and residual gates.

    [:octicons-arrow-right-24: Module Guide](modules/index.md)

</div>


## Quick Example

You can run a case from the terminal with MPI, or import the package in Python. Import stays lightweight and does not start MPI or PETSc until a solver stage is invoked.

```bash
# Run one case on 4 MPI ranks. Config and output travel by env vars (see Getting started).
export LINSTABPY_CASE_CONFIG=case.yaml LINSTABPY_CASE_OUTPUT_NPZ=results/out.npz
mpirun -n 4 linstabpy
```

```python
# Load and validate a case configuration without pulling PETSc
import linstabpy
from linstabpy.config.typed import load_case_config

config = load_case_config("case.yaml")
print(f"Case: {config.meta.case_name}, Mode: {config.solver.mode}")
```

The YAML file is the case definition. It names the base flow files, the [Reynolds](https://grokipedia.com/page/Reynolds_number) and Mach numbers, the grid and boundary choices, and what to compute. Keep it next to the results for reproducible scientific provenance.

Results land in contract-stable `.npz` files. Load them with `numpy.load()`:

```python
import numpy as np

data = np.load("results/case_temporal.npz")
omega = data["omega"]  # Complex eigenvalues
modes = data["direct_modes"]  # Eigenvectors, shape (5 * n_points, n_modes)
print(f"Computed {len(omega)} eigenvalues. Leading growth rate: {np.max(np.imag(omega)):.4e}")
```


## Documentation Directory

| Section | Core Focus | Target Audience |
|---|---|---|
| [**Getting started**](getting-started/index.md) | Install, first runs, examples, your first case | Start here |
| [**Architecture**](architecture.md) | Packages, ownership of policy, run order, stored data, quality gates | Contributors, running and orchestrating cases |
| [**Modules**](modules/index.md) | Per-package derivations and code notes | Advanced customization, algorithms |
| [**Boundaries**](boundaries.md) | YAML schema, CLI flags, env vars, NPZ contract | Reference when building cases |
| [**Solver glossary**](solver-glossary.md) | Every KSP, PC, EPS, ST, and MatShell term defined and linked | Open beside any solver page |
| [**Core concepts**](core-concepts.md) | Base flow, growth rate, gain, Chu norm, wavemaker, sponge, and friends | Open beside any science page |


## For AI coding agents

The repository ships an agent skill, [`skills/linstabpy`](https://github.com/openfluids/linstabpy/tree/main/skills/linstabpy). It is a folder that an AI coding agent, such as Claude Code or Codex, loads to learn the install gate, the environment-variable CLI, the YAML case schema, and the NPZ output contract.

To install it, copy or symlink the folder into the skills folder of your agent. For Claude Code, link it to `~/.claude/skills/linstabpy`. [Use with Claude Code](claude-code.md) walks through a full session with the skill.

An agent that reads web pages can start from [llms.txt](https://linstabpy.vercel.app/llms.txt), an index of this site. [llms-full.txt](https://linstabpy.vercel.app/llms-full.txt) holds the same pages in one file.


## Cite linstabpy

If this software contributed to published work, please cite the linstabpy paper together with the LinStab2D methodology paper:

> Hamada, G. Y. R., Wolf, W. R., Junqueira-Junior, C., Robinet, J.-C. and Frantz, R. A. S. LinStabPy: an efficient Python framework for compressible stability and resolvent analysis. *Theor. Comput. Fluid Dyn.* 41, 1 (2027). doi:10.1007/s00162-026-00806-z.

> Martini, E. and Schmidt, O. T. (2024). LinStab2D: stability and resolvent analysis of compressible viscous flows in MATLAB. *Theor. Comput. Fluid Dyn.* 38, 665–685. doi:10.1007/s00162-024-00706-0.

The full bibliography lives on the [references](references.md) page, and `CITATION.cff` carries the machine-readable entry (the preferred citation is the paper; there is no software DOI).
