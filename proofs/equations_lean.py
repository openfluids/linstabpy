# SPDX-License-Identifier: GPL-3.0-only
"""Prove in Lean 4 that the coefficients of linstabpy linearize the Navier-Stokes equations.

    python proofs/equations_lean.py                       # everything
    python proofs/equations_lean.py --only cartesian      # one part: see PARTS below
    python proofs/equations_lean.py --plant               # add 1e-9 to one formula per part: must fail
    python proofs/equations_lean.py --keep DIR            # also write the .lean files to DIR

The script runs the functions of the package with symbols in place of arrays,
so each statement holds what the source computes, with exact numbers. The
nonlinear equations are in ``NavierStokes.lean``. See ``proofs/README.md``.
"""

from __future__ import annotations

import ast
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean_run

SRC = Path(__file__).resolve().parents[1] / "src" / "linstabpy"
PARTS = ("cartesian", "cylindrical", "curved", "norm")
HEADER = """import NavierStokes
open Lean.Grind
set_option maxHeartbeats 0
set_option maxRecDepth 100000
set_option linter.all false
namespace NS
variable {K : Type} [Field K] [IsCharP K 0]
"""
PLANTED = Fraction(1, 10**9)
GRIND = "grind (ringSteps := 10000000)"


class Expr:
    """An expression in Lean text. Numbers are exact; zeros and ones are folded."""

    shape = (1,)

    def __init__(self, text: str, number: Fraction | None = None):
        self.text, self.number = text, number

    @staticmethod
    def of(x) -> Expr:
        if isinstance(x, Expr):
            return x
        if isinstance(x, float) and not x.is_integer():
            raise TypeError(f"{x} is not exact")
        x = Fraction(x)
        return Expr(f"({x})", x)

    def _with(self, other, op, compute) -> Expr:
        a, b = self, Expr.of(other)
        if a.number is not None and b.number is not None:
            return Expr.of(compute(a.number, b.number))
        if (op == "*" and 0 in (a.number, b.number)) or (op == "/" and a.number == 0):
            return Expr.of(0)
        if (op in "+-" and b.number == 0) or (op in "*/" and b.number == 1):
            return a
        if (op == "+" and a.number == 0) or (op == "*" and a.number == 1):
            return b
        return Expr(f"({a.text} {op} {b.text})")

    def __add__(self, other):
        return self._with(other, "+", lambda x, y: x + y)

    def __sub__(self, other):
        return self._with(other, "-", lambda x, y: x - y)

    def __mul__(self, other):
        return self._with(other, "*", lambda x, y: x * y)

    def __truediv__(self, other):
        return self._with(other, "/", lambda x, y: x / y)

    def __radd__(self, other):
        return Expr.of(other) + self

    def __rsub__(self, other):
        return Expr.of(other) - self

    def __rmul__(self, other):
        return Expr.of(other) * self

    def __rtruediv__(self, other):
        return Expr.of(other) / self

    def __neg__(self):
        return Expr.of(-self.number) if self.number is not None else Expr(f"(-{self.text})")

    def __pow__(self, k: int):
        return Expr.of(self.number**k) if self.number is not None else Expr(f"({self.text}^{k})")

    def __le__(self, other) -> bool:
        return False  # the guards for bad input (R <= 0) let a symbol pass


class _ExactNumbers(ast.NodeTransformer):
    """Turn each decimal number of the source into a fraction, and 1j into the symbol i."""

    def __init__(self, src: str):
        self.src = src

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, complex):
            if node.value != 1j:
                raise ValueError(f"unexpected complex number {node.value}")
            return ast.Name("_i", ast.Load())
        if isinstance(node.value, float):
            text = ast.Constant(ast.get_source_segment(self.src, node))
            return ast.Call(ast.Name("_Fraction", ast.Load()), [text], [])
        return node


def load(path: Path) -> dict[str, object]:
    """Execute a module of the package on one symbolic grid point."""
    src = path.read_text(encoding="utf-8")
    tree = ast.fix_missing_locations(_ExactNumbers(src).visit(ast.parse(src)))
    module = types.ModuleType(f"symbolic_{path.stem}")
    sys.modules[module.__name__] = module  # dataclasses look their module up
    names = vars(module)
    names |= {"_Fraction": Fraction, "_i": Expr("i")}
    exec(compile(tree, str(path), "exec"), names)
    names["complex"] = lambda value: value
    names["np"] = types.SimpleNamespace(
        ndarray=object,
        zeros=lambda n, dtype=None: Expr.of(0) if isinstance(n, int) else np.full(n, Expr.of(0)),
        ones=lambda n: Expr.of(1),
        array=lambda v: v,
        asarray=lambda v, dtype=None: v,
        concatenate=lambda v: np.array(v, dtype=object),
        any=bool,
    )
    return names


# The names of a field and its derivatives: r = density, u, v, w = velocity, T = temperature.
FIELDS = "ruvwT"
EQUATIONS = ("mass", "momx", "momy", "momz", "energy")
SLOTS = ("", "x", "y", "xx", "yy", "xy")
BLOCKS = {"A0": "", "Ax": "x", "Ay": "y", "Axx": "xx", "Ayy": "yy", "Axy": "xy"}
# A perturbation in seven pieces. The temperature is cut in three to keep each proof short.
PIECES = {f: (f, SLOTS) for f in "ruvw"} | {
    "T": ("T", ("",)),
    "Tx": ("T", ("x", "xx")),
    "Ty": ("T", ("y", "yy", "xy")),
}
CONSTANTS = "i be Re Ma Pr ka mu mu1 mu2"
BASE = " ".join(f + s for f in FIELDS for s in SLOTS)
PERTURBATION = " ".join(f"q{f}{s}" for f in FIELDS for s in (*SLOTS, "t"))
NOT_ZERO = " ".join(
    f"({h} : {v} ≠ 0)"
    for h, v in dict(hR="Re", hM="Ma", hP="Pr", hk="ka", hk1="ka - 1", hr="r", hT="T").items()
)


def cartesian() -> object:
    """The coefficients of ``compute_cartesian_coefficients`` in the names above."""
    names = {"U": "u", "V": "v", "W": "w", "RHO": "r", "T": "T"}
    pressure = {k: f"((1/(ka*Ma^2))*{v})" for k, v in {
        "P": "(r*T)", "dPdx": "(rx*T + r*Tx)", "dPdy": "(ry*T + r*Ty)"}.items()}  # fmt: skip
    args = names | pressure | {"kx": "be", "MU": "mu", "dmudT": "mu1", "d2mudT2": "mu2"}
    for a, f in names.items():
        args |= {f"d{a}dx": f"{f}x", f"d{a}dy": f"{f}y"}
        if a != "RHO":
            args |= {f"d2{a}dx2": f"{f}xx", f"d2{a}dy2": f"{f}yy"}
        if a in "UVW":
            args[f"d2{a}dxdy"] = f"{f}xy"
    return _call("compute_cartesian_coefficients", args)


def cylindrical() -> object:
    """The same for ``compute_cylindrical_coefficients``: x axial, y radius, z azimuth."""
    names = {"U": "v", "V": "w", "W": "u", "RHO": "r", "T": "T"}
    args = names | {"R": "y", "m": "be", "MU": "mu", "dmudT": "mu1", "d2mudT2": "mu2"}
    for a, f in names.items():
        args |= {f"d{a}dr": f"{f}y", f"d{a}dz": f"{f}x"}
        if a != "RHO":
            args |= {f"d2{a}dr2": f"{f}yy", f"d2{a}dz2": f"{f}xx"}
        if a in "UVW":
            args[f"d2{a}drz"] = f"{f}xy"
    return _call("compute_cylindrical_coefficients", args)


def _call(function: str, args: dict[str, str]) -> object:
    args = args | {"Re": "Re", "Ma": "Ma", "Pr": "Pr", "kappa": "ka"}
    symbols = {k: Expr(v) for k, v in args.items()}
    return load(SRC / "operators" / "coefficients.py")[function](**symbols)


def code_side(coefficients, row: int, piece: str, time: bool) -> str:
    """The row of A q (or B dq/dt) in the package, for one piece of the perturbation."""
    field, slots = PIECES[piece]
    blocks = {"B": "t"} if time else {b: s for b, s in BLOCKS.items() if s in slots}
    total = Expr.of(0)
    for block, slot in blocks.items():
        entry = getattr(coefficients, block)[row, FIELDS.index(field), 0]
        total = total + Expr.of(entry) * Expr(f"q{field}{slot}")
    return total.text


def state(pieces: list[str]) -> str:
    """Base flow plus ε times the pieces. A z derivative of the perturbation is i be."""
    active = {f"q{PIECES[p][0]}{s}" for p in pieces for s in PIECES[p][1]}
    active |= {f"q{PIECES[p][0]}t" for p in pieces if "" in PIECES[p][1]}

    def field(f: str) -> str:
        q = lambda s: f"q{f}{s}" if f"q{f}{s}" in active else "0"
        z = lambda s: f"(i*be*q{f}{s})" if f"q{f}{s}" in active else "0"
        zz = f"(-(be^2)*q{f})" if f"q{f}" in active else "0"
        return (
            f"⟨⟨{f},{q('')}⟩, ⟨{f}x,{q('x')}⟩, ⟨{f}y,{q('y')}⟩, ⟨0,{z('')}⟩, ⟨{f}xx,{q('xx')}⟩, "
            f"⟨{f}xy,{q('xy')}⟩, ⟨0,{z('x')}⟩, ⟨{f}yy,{q('yy')}⟩, ⟨0,{z('y')}⟩, ⟨0,{zz}⟩, "
            f"⟨0,{q('t')}⟩⟩"
        )

    return "⟨" + ",\n    ".join(field(f) for f in FIELDS) + "⟩"


def _statement(space: str, name: str, equation: str, pieces: list[str], right: str) -> str:
    cyl = space == "Cyl"
    left = f"({space}.{equation} ⟨Re, Ma, Pr, ka⟩ ⟨mu, mu1, mu2⟩ {'y ' if cyl else ''}{state(pieces)}).ep"
    if equation.endswith("_t"):
        left = f"i * {left}"
    return (
        f"theorem {name} ({CONSTANTS} {BASE}\n    {PERTURBATION} : K){' (y : K) (hy : y ≠ 0)' if cyl else ''}\n"
        f"    (hi : i*i = -1) {NOT_ZERO} :\n    {left}\n    = {right} := by\n"
    )


def equation_files(space: str, coefficients) -> list[dict[str, str]]:
    """Stage 1: each equation for each piece. Stage 2: each equation, all pieces together.

    ``code_*`` is what the package computes for one piece. Lean needs up to a minute
    to read the longest of them, so stage 2 uses the name and not the formula.
    """
    tactic = "ns_prove" if space == "Cyl" else f"ns_unfold; all_goals {GRIND}"
    y = " y" if space == "Cyl" else ""
    symbols = f"{CONSTANTS} {BASE} {PERTURBATION}{y}"
    arguments = f"{symbols}{' hy' if y else ''} hi hR hM hP hk hk1 hr hT"
    single: dict[str, str] = {}
    whole: dict[str, str] = {}
    for row, equation in enumerate(EQUATIONS):
        text = "".join(f"import {space}_{equation}_{p}\n" for p in PIECES) + HEADER
        for time in (False, True):
            name = equation + ("_t" if time else "")
            pieces = [p for p in PIECES if not time or p in FIELDS]
            code = {p: f"code_{space}_{name}_{p} {symbols}" for p in pieces}
            for p in pieces:
                file = f"{space}_{equation}_{p}"
                formula = code_side(coefficients, row, p, time)
                single[file] = single.get(file, HEADER) + (
                    f"noncomputable def code_{space}_{name}_{p} ({symbols} : K) : K :=\n    {formula}\n"
                    + _statement(space, f"{space}_{name}_{p}", name, [p], code[p])
                    + f"  unfold code_{space}_{name}_{p}\n  {tactic}\n"
                )
            total = code[pieces[0]]
            for p in pieces[1:]:
                total = f"({total}\n      + {code[p]})"
            text += _statement(space, f"{space}_{name}", name, pieces, total)
            text += _add_up(space, name, pieces, arguments)
        whole[f"{space}_{equation}"] = text
    return [{k: v + "end NS\n" for k, v in files.items()} for files in (single, whole)]


def _add_up(space: str, name: str, pieces: list[str], arguments: str) -> str:
    """The derivative is linear (``*_add`` in NavierStokes.lean), so the pieces add up."""
    out, y = [], " y" if space == "Cyl" else ""
    join = "join_t" if name.endswith("_t") else "join"
    proof = {p: f"{space}_{name}_{p} {arguments}" for p in pieces}
    out.append(f"  have e0 := {proof[pieces[0]]}\n")
    for k in range(1, len(pieces)):
        out.append(
            f"  have s{k} : SSum (K := K) {state(pieces[:k])}\n    {state([pieces[k]])}\n"
            f"    {state(pieces[: k + 1])} := by ssum\n"
            f"  have e{k} := ({space}.{name}_add s{k} ⟨Re, Ma, Pr, ka⟩ ⟨mu, mu1, mu2⟩{y}).{join}"
            f" e{k - 1} ({proof[pieces[k]]})\n"
        )
    return "".join(out) + f"  exact e{len(pieces) - 1}\n"


class _Grid:
    """x, y or u on the computational grid; an operator adds its letters: x_qp = x_pq."""

    def __init__(self, name: str):
        self.name = name[0] + "".join(sorted(name[1:]))

    def __mul__(self, other):
        return Expr(self.name) * other


class _Operator:
    def __init__(self, letters: str):
        self.letters = letters

    def __matmul__(self, grid: _Grid) -> _Grid:
        return _Grid(grid.name + self.letters)


class _Row:
    """A sum of scaled operators, applied to u."""

    def __init__(self, value: Expr):
        self.value = value

    def __add__(self, other):
        return _Row(self.value + other.value)

    def tocsr(self):
        return self


def curved_file(plant: bool = False) -> dict[str, str]:
    """Second derivatives after ``Mesh.deform`` are the physical ones, by the chain rule."""
    path = SRC / "mesh" / "mesh.py"
    wanted = ("_transform_second_derivatives", "_transform_second_block")
    body = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    names: dict[str, object] = {"_axm_diag": lambda a, op: _Row(a * Expr("u" + op.letters))}
    exec(compile(ast.Module(body, []), str(path), "exec"), names)
    operators = map(_Operator, ("pp", "qq", "pq", "pq", "p", "q"))
    rows = names[wanted[0]](*map(Expr, "abcd"), *operators, _Grid("x"), _Grid("y"))
    if plant:
        rows[0].value = rows[0].value + PLANTED * Expr("up")
    text = HEADER
    for name, row, physical in zip(
        ("xx", "xy", "yx", "yy"), rows, ("Uxx", "Uxy", "Uxy", "Uyy"), strict=True
    ):
        text += f"""
theorem curved_{name} (xp xq xpp xpq xqq yp yq ypp ypq yqq Ux Uy Uxx Uxy Uyy up uq upp upq uqq a b c d J : K)
    (hJ : J = xp*yq - yp*xq) (h0 : J ≠ 0)
    (ha : a = yq*(1/J)) (hb : b = -yp*(1/J)) (hc : c = -xq*(1/J)) (hd : d = xp*(1/J))
    (h1 : up = Ux*xp + Uy*yp) (h2 : uq = Ux*xq + Uy*yq)
    (h3 : upp = Uxx*xp^2 + 2*Uxy*xp*yp + Uyy*yp^2 + Ux*xpp + Uy*ypp)
    (h4 : upq = Uxx*xp*xq + Uxy*(xp*yq + xq*yp) + Uyy*yp*yq + Ux*xpq + Uy*ypq)
    (h5 : uqq = Uxx*xq^2 + 2*Uxy*xq*yq + Uyy*yq^2 + Ux*xqq + Uy*yqq) :
    {row.value.text} = {physical} := by
  have e1 : a*xp + b*xq = 1 := by grind
  have e2 : a*yp + b*yq = 0 := by grind
  have e3 : c*xp + d*xq = 0 := by grind
  have e4 : c*yp + d*yq = 1 := by grind
  clear ha hb hc hd hJ h0
  subst h1 h2 h3 h4 h5
  {GRIND}
"""
    return {"Curved": text + "end NS\n"}


def norm_file(coefficients) -> dict[str, str]:
    """Without viscosity, the Chu norm makes the first derivatives symmetric.

    A0 holds the z derivative, i be times a matrix. The statement on it is for a uniform flow.
    """
    chu = load(SRC / "operators" / "energy_norm.py")["compute_chu_norm"]
    weight = chu(*map(Expr, ("1", "r", "T", "ka", "Ma")), 1)[0]
    mass = [Expr.of(coefficients.B[k, k, 0]).text for k in range(5)]
    if any(
        Expr.of(coefficients.B[k, m, 0]).number != 0 for k in range(5) for m in range(5) if k != m
    ):
        raise ValueError("the time matrix is not diagonal")
    text = HEADER
    gradients = [f + s for f in FIELDS for s in SLOTS if s]
    uniform = " ".join(f"(z{g} : {g} = 0)" for g in gradients)
    for block in ("Ax", "Ay", "A0"):
        for k in range(5):
            for m in range(k):
                km, mk = (
                    Expr.of(getattr(coefficients, block)[e]).text for e in ((k, m, 0), (m, k, 0))
                )
                text += (
                    f"theorem chu_{block}_{FIELDS[k]}{FIELDS[m]} ({CONSTANTS} {BASE} : K) (hi : i*i = -1)\n"
                    f"    {NOT_ZERO} (h0 : mu = 0) (h1 : mu1 = 0) (h2 : mu2 = 0)\n"
                    f"    {uniform if block == 'A0' else ''} :\n"
                    f"    {weight[k].text} * ({km} / {mass[k]})\n"
                    f"    = {weight[m].text} * ({mk} / {mass[m]}) := by\n"
                    f"  {'subst ' + ' '.join('z' + g for g in gradients) if block == 'A0' else 'skip'}\n"
                    f"  subst h0 h1 h2; have : i ≠ 0 := by grind\n  {GRIND}\n"
                )
    return {"Norm": text + "end NS\n"}


def _plant(coefficients) -> None:
    """Change the density gradient term of the x momentum. The equations and the norm use it."""
    coefficients.Ax[1, 0, 0] = coefficients.Ax[1, 0, 0] + PLANTED


def stages(args) -> list[dict[str, str]]:
    head = Path(__file__).with_name("NavierStokes.lean").read_text(encoding="utf-8")
    only = args.only or PARTS
    out = [{"NavierStokes": head}]
    if {"cartesian", "norm"} & set(only):
        flat = cartesian()
        if args.plant:
            _plant(flat)
    singles: dict[str, str] = {}
    wholes: dict[str, str] = {}
    if "curved" in only:
        singles |= curved_file(args.plant)
    if "norm" in only:
        singles |= norm_file(flat)
    systems = []
    if "cartesian" in only:
        systems.append(("Cart", flat))
    if "cylindrical" in only:
        polar = cylindrical()
        if args.plant:
            _plant(polar)
        systems.append(("Cyl", polar))
    for space, coefficients in systems:
        single, whole = equation_files(space, coefficients)
        singles |= single
        wholes |= whole
    return [stage for stage in (*out, singles, wholes) if stage]


def _options(parser) -> None:
    parser.add_argument(
        "--only", action="append", choices=PARTS, help="prove one part (repeat for more)"
    )


if __name__ == "__main__":
    sys.exit(lean_run.main(__doc__, stages, _options))
