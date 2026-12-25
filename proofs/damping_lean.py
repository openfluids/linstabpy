# SPDX-License-Identifier: GPL-3.0-only
"""Prove in Lean 4 that the second derivatives and the dissipation of linstabpy only damp.

    python proofs/damping_lean.py                 # orders 2, 4, 6 and 8, and Operators.lean
    python proofs/damping_lean.py --only 4        # one order
    python proofs/damping_lean.py --plant         # change one entry by 1e-9: must fail

For each order the statement is x' H D2 x <= -x_0 (S x)_0 + x_n (S x)_n on a
line of any length: only the two ends can add energy. The proof writes
-x' H D2 x as a sum of squares: squares of undivided differences ("windows")
in the interior, and an exact LDL factorization of the rest ("corner") at each
end. The script finds the squares; Lean checks them. See ``proofs/README.md``.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean_run
import sbp_lean

RING = "grind (ringSteps := 10000000)"
ORDERED = "[LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]"
HEADER = """import Operators
open Lean.Grind Operators
set_option maxHeartbeats 0
set_option maxRecDepth 100000
set_option linter.all false
"""


def difference(k: int) -> list[F]:
    """The undivided k-th difference."""
    return [F((-1) ** (k + m) * math.comb(k, m)) for m in range(k + 1)]


def window_weights(stencil: list[F]) -> dict[int, F]:
    """Write minus the interior stencil as a sum of weight_k * (k-th difference)²."""
    w, rest, weights = len(stencil) // 2, [-v for v in stencil], {}
    for k in range(w, 0, -1):
        weights[k] = rest[w - k] * (-1) ** k
        for m in range(2 * k + 1):
            rest[w - k + m] -= weights[k] * (-1) ** (m + k) * math.comb(2 * k, m)
    if any(rest) or min(weights.values()) <= 0:
        raise ValueError("the interior stencil is not a sum of squares of differences")
    return weights


def factorize(corner: list[list[F]]) -> tuple[list[tuple[F, list[F]]], list[list[list[F]]]]:
    """Exact LDL: corner = sum d l l'. Also return what is left after each step."""
    size, squares, left = len(corner), [], [corner]
    for m in range(size):
        pivot = corner[m][m]
        if pivot == 0 and not any(corner[m]):
            continue
        if pivot <= 0:
            raise ValueError("the corner block has a direction that grows")
        row = [v / pivot for v in corner[m]]
        corner = [
            [corner[i][j] - pivot * row[i] * row[j] for j in range(size)] for i in range(size)
        ]
        squares.append((pivot, row))
        left.append(corner)
    return squares, left


def linear(row, shift: int = 0, tail: str = "") -> str:
    """The sum of c_j x_(shift+j), in Lean."""
    terms = [f"{number(c)} * {point(shift + j, tail)}" for j, c in enumerate(row) if c]
    return " + ".join(terms) or "0"


def point(j: int, tail: str) -> str:
    return f"x ({j}{tail})" if tail else f"x {j}"


def number(v: F) -> str:
    return f"({v})"


def square(row, shift: int = 0, tail: str = "") -> str:
    return f"({linear(row, shift, tail)}) * ({linear(row, shift, tail)})"


def quadratic(form: list[list[F]]) -> str:
    """x' A x with A given by its upper triangle, one row at a time."""
    rows = [f"x {i} * ({linear(row)})" for i, row in enumerate(form) if any(row)]
    return " + ".join(rows) or "0"


def upper(size: int, products) -> list[list[F]]:
    """Add up f (l·x)(m·x), given as (f, l, m) with l and m as {index: value}."""
    out = [[F(0)] * size for _ in range(size)]
    for f, left, right in products:
        for i, u in left.items():
            for j, v in right.items():
                out[min(i, j)][max(i, j)] += f * u * v
    return out


def nonneg(squares: list[str]) -> str:
    """Tell Lean that each square is not negative, then hide its content behind one letter."""
    lines = [f"have p{i} := square_nonneg ({s})" for i, s in enumerate(squares)]
    lines += [f"generalize ({s}) * ({s}) = z{i} at *" for i, s in enumerate(squares)]
    return "\n    ".join(lines)


def lean_source(order: int, table: dict, norm: list[F]) -> str:
    """Write the definitions and theorems of one order."""
    r, cols, a = len(norm), len(table["a_b2"][0]), table["a_i2"]
    w = len(a) // 2
    first = order - 2  # windows start here; the points before belong to the corner
    size = 40
    H = norm + [F(1)] * (size - r)
    D = [row + [F(0)] * (size - cols) for row in table["a_b2"]]
    D += [[a[j - i + w] if abs(j - i) <= w else F(0) for j in range(size)] for i in range(r, size)]
    S = [F(0)] + [H[j] * D[j][0] - H[0] * D[0][j] for j in range(1, cols)]
    S[0] = -sum(S)
    weights = window_weights(a)

    # corner = -H D2 - e0 S - windows; it is zero away from the end
    reach = size - 2 * w
    corner = [[-H[i] * D[i][j] for j in range(reach)] for i in range(reach)]
    for j, v in enumerate(S):
        corner[0][j] -= v
    for k, v in weights.items():
        d = difference(k)
        for p in range(first, size):
            for i in range(p, min(p + k + 1, reach)):
                for j in range(p, min(p + k + 1, reach)):
                    corner[i][j] -= v * d[i - p] * d[j - p]
    b = 1 + max((max(i, j) for i in range(reach) for j in range(reach) if corner[i][j]), default=-1)
    corner = [row[:b] for row in corner[:b]]
    if any(corner[i][j] != corner[j][i] for i in range(b) for j in range(b)):
        raise ValueError("H D2 + e0 S is not symmetric")
    squares, left = factorize(corner)

    n0 = max(r, b, w)  # the first n0 points hold everything that is special at the end
    top = max(n0 + w, cols)
    at = lambda shift, row: {shift + j: v for j, v in enumerate(row) if v}
    half0 = [(H[i], {i: F(1)}, at(0, D[i])) for i in range(n0)] + [(F(1), {0: F(1)}, at(0, S))]
    wins0 = [(v, at(p, difference(k)), at(p, difference(k))) for p in range(first, n0) for k, v in weights.items()]  # fmt: skip
    # A window that starts at n0+p with p < 0 crosses the cut at n0. The points before the cut
    # hold the part A < -p of it: this is the flux through the cut.
    crossing = [
        (k, v, p, m)
        for k, v in weights.items()
        for p in range(-k, 0)
        for m in range(k + 1)
        if p + m >= 0
    ]
    flux0 = [
        (v * difference(k)[m], {n0 + p + m: F(1)}, at(n0 + p, difference(k)))
        for k, v, p, m in crossing
    ]

    def step(m: int) -> str:
        return "corner" + (str(m) if m else "")

    def triangle(form):
        return [
            [form[i][j] * (0 if j < i else 1 if i == j else 2) for j in range(b)] for i in range(b)
        ]

    rows = " +\n    ".join(f"{number(H[i])} * x {i} * ({linear(D[i])})" for i in range(n0))
    interior = f"x ({n0}+t) * ({linear(a, n0 - w, '+t')})"
    window = " + ".join(
        f"{number(v)} * ({square(difference(k), n0, '+t')})" for k, v in weights.items()
    )
    windows = [(v, difference(k), p) for p in range(first, n0) for k, v in weights.items()]
    first_windows = " + ".join(f"{number(v)} * ({square(d, p)})" for v, d, p in windows) or "0"
    flux = " + ".join(
        f"{number(v * difference(k)[m])} * x ({n0 + p + m}+t) * ({linear(difference(k), n0 + p, '+t')})"
        for k, v, p, m in crossing
    )
    cut = [
        (v, linear(difference(k), n0 + w + p, "+t"))
        for k, v in weights.items()
        for p in range(-k, 0)
    ]
    crossed = "(" + " + ".join(f"{number(v)} * (({s}) * ({s}))" for v, s in cut) + ")"
    last = [linear(difference(k), n0 + w + p, "+t") for k in weights for p in range(-w, 0)]
    corners = "\n".join(
        f"def {step(m)} (x : Nat → K) : K := {quadratic(triangle(form))}"
        for m, form in enumerate(left)
    )
    steps = "\n".join(
        f"theorem step{m} (x : Nat → K) : {step(m)} x = {number(d)} * ({square(row)}) + {step(m + 1)} x := by\n"
        f"  simp only [{step(m)}, {step(m + 1)}]; {RING}"
        for m, (d, row) in enumerate(squares)
    )
    peel = f"rw [{', '.join(f'step{m}' for m in range(len(squares)))}]" if squares else "skip"
    glued = "; ".join(
        f"have g{m} := hg ({n0 + m}+t) ({n0 + 2 * w - 1 - m}+s) (by omega)" for m in range(2 * w)
    )
    return f"""{HEADER}
namespace D2_{order}
variable {{K : Type}} [Field K] {ORDERED}
/-- The sum of H_i x_i (D2 x)_i over the first {n0}+t points, counted from one end. -/
def half (x : Nat → K) : Nat → K
  | 0 => {rows}
  | t+1 => half x t + {interior}
/-- The boundary derivative S of the table, times the spacing. -/
def slope (x : Nat → K) : K := {linear(S)}
{corners}
def win (x : Nat → K) (t : Nat) : K := {window}
def wins (x : Nat → K) : Nat → K
  | 0 => {first_windows}
  | t+1 => wins x t + win x t
def flux (x : Nat → K) (t : Nat) : K := {flux}
theorem base_half (x : Nat → K) : half x 0 + x 0 * slope x = {quadratic(upper(top, half0))} := by
  simp only [half, slope]; {RING}
theorem base_wins (x : Nat → K) : wins x 0 = {quadratic(upper(top, wins0))} := by
  simp only [wins]; {RING}
theorem base_flux (x : Nat → K) : flux x 0 = {quadratic(upper(top, flux0))} := by
  simp only [flux, Nat.add_zero]; {RING}
theorem split (x : Nat → K) (t : Nat) :
    half x t + x 0 * slope x = -(corner x + wins x t) + flux x t := by
  induction t with
  | zero => rw [base_half, base_wins, base_flux]; simp only [corner]; {RING}
  | succ t ih =>
    have e : half x (t+1) + x 0 * slope x = (half x t + x 0 * slope x) + {interior} := by
      simp only [half]; grind
    rw [e, ih]; simp only [wins, win, flux]
    have n : ∀ k, k + (t+1) = (k+1) + t := by omega
    simp only [n, Nat.reduceAdd]; {RING}
{steps}
theorem corner_nonneg (x : Nat → K) : 0 ≤ corner x := by
    have z : {step(len(squares))} x = 0 := by simp only [{step(len(squares))}]
    {peel}
    {nonneg([linear(row) for _, row in squares])}
    rw [z]; grind
theorem win_nonneg (x : Nat → K) (t : Nat) : 0 ≤ win x t := by
    simp only [win]
    {nonneg([linear(difference(k), n0, "+t") for k in weights])}
    grind
theorem wins_nonneg (x : Nat → K) (t : Nat) : 0 ≤ wins x t := by
  induction t with
  | zero =>
    simp only [wins]
    {nonneg([linear(d, p) for _, d, p in windows])}
    grind
  | succ t ih => have := win_nonneg x t; simp only [wins]; grind
/-- The windows that cross a cut are part of the last {w} windows. -/
theorem cross_le (x : Nat → K) (t : Nat) : {crossed} ≤ wins x (t+{w}) := by
    have h0 := wins_nonneg x t
    have e : wins x (t+{w}) = wins x t{"".join(f" + win x (t+{m})" for m in range(w))} := rfl
    rw [e]; simp only [win]
    have n : ∀ k m, k + (t+m) = (k+m) + t := by omega
    simp only [n, Nat.reduceAdd, Nat.add_zero]
    {nonneg(last)}
    grind
theorem glue (x y : Nat → K) (t s : Nat)
    (hg : ∀ i j, i + j + 1 = ({n0}+(t+{w})) + ({n0}+(s+{w})) → x i = y j) :
    flux x (t+{w}) + flux y (s+{w}) = {crossed} := by
  simp only [flux]
  have n : ∀ k, k + (t+{w}) = (k+{w}) + t := by omega
  have n' : ∀ k, k + (s+{w}) = (k+{w}) + s := by omega
  simp only [n, n', Nat.reduceAdd]
  {glued}
  simp only [{", ".join(f"← g{m}" for m in range(2 * w))}]
  {RING}
/-- x' H D2 x is at most the boundary terms, on a line of any length from {2 * (n0 + w)} points.
y is the same line read from the other end, where the outward slope is the same formula. -/
theorem second_derivative_only_damps (x y : Nat → K) (t s : Nat)
    (hg : ∀ i j, i + j + 1 = ({n0}+(t+{w})) + ({n0}+(s+{w})) → x i = y j) :
    half x (t+{w}) + half y (s+{w}) ≤ -(x 0 * slope x) - y 0 * slope y := by
  have a := split x (t+{w}); have b := split y (s+{w}); have c := glue x y t s hg
  have d := cross_le x t; have e := wins_nonneg y (s+{w})
  have f := corner_nonneg x; have g := corner_nonneg y
  grind
end D2_{order}
"""


def stages(args) -> list[dict[str, str]]:
    stencils, norms = sbp_lean.read_stencils(), sbp_lean.read_norms()
    orders = args.only or sorted(stencils)
    sources = {o: lean_source(o, stencils[o], norms[o]) for o in orders}
    if args.plant:
        text = sources[orders[0]]
        start = text.index("def half")
        sources[orders[0]] = text[:start] + text[start:].replace(
            "  | 0 => ", "  | 0 => (1/1000000000) * x 0 * x 0 + ", 1
        )
    operators = Path(__file__).with_name("Operators.lean").read_text(encoding="utf-8")
    return [{"Operators": operators}, {f"D2_{o}": text for o, text in sources.items()}]


def _options(parser) -> None:
    parser.add_argument(
        "--only", action="append", type=int, choices=(2, 4, 6, 8), help="prove one order"
    )


if __name__ == "__main__":
    sys.exit(lean_run.main(__doc__, stages, _options))
