# SPDX-License-Identifier: GPL-3.0-only
"""Prove the SBP tables of linstabpy in Lean 4.

    python proofs/sbp_lean.py                 # prove orders 2, 4, 6 and 8
    python proofs/sbp_lean.py --plant         # change one entry by 1e-9; Lean must refuse it
    python proofs/sbp_lean.py --keep DIR      # also write the .lean files to DIR

The script reads the tables from the source of ``linstabpy.mesh`` as exact
fractions, writes one Lean file per order, and runs Lean on it. It needs
only Lean 4 itself (``lean`` on PATH, or ``--lean``), not Mathlib.
The exit code is 0 only when Lean accepts every theorem and no theorem uses
an axiom outside the three standard ones. See ``proofs/README.md``.
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as F
from pathlib import Path

MESH = Path(__file__).resolve().parents[1] / "src" / "linstabpy" / "mesh"
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def exact(node: ast.AST, src: str):
    """Return a literal table of the source as fractions, without a float step."""
    if isinstance(node, ast.Constant):
        return F(ast.get_source_segment(src, node))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -exact(node.operand, src)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return exact(node.left, src) / exact(node.right, src)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [exact(item, src) for item in node.elts]
    raise ValueError(f"not a literal table: {ast.dump(node)}")


def read_stencils(path: Path = MESH / "sbp.py") -> dict[int, dict[str, list]]:
    """Read a_i1, a_i2 (interior rows) and a_b1, a_b2 (boundary rows) per order."""
    src = path.read_text(encoding="utf-8")
    function = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "sbp_stencils"
    )
    tables = {}
    for node in ast.walk(function):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.ops[0], ast.Eq)
        ):
            tables[node.test.comparators[0].value] = {
                s.targets[0].id: exact(s.value.args[0], src)
                for s in node.body
                if isinstance(s, ast.Assign)
            }
    return tables


def read_norms(path: Path = MESH / "sbp_generator.py") -> dict[int, list[F]]:
    """Read the boundary weights of the diagonal norm H per order."""
    src = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_known_norms":
            return {
                k.value: exact(v.args[0], src)
                for k, v in zip(node.value.keys, node.value.values, strict=True)
            }
    raise ValueError(f"_known_norms not found in {path}")


def q(x):
    return (
        str(x)
        if x.denominator == 1 and x >= 0
        else f"({x.numerator}/{x.denominator} : Rat)"
        if x.denominator != 1
        else f"({x})"
    )


def lst(v):
    return "[" + ", ".join(map(q, v)) + "]"


def mat(A):
    return "[" + ",\n   ".join(map(lst, A)) + "]"


def poly(a, w, d, name, top):
    out = []
    for k in range(top + 1):
        s = " + ".join(f"{q(c)} * (x + {q(F(i - w))} * h)^{k}" for i, c in enumerate(a) if c)
        rhs = (
            "0"
            if k < d
            else (f"{k} * x^{k - 1} * h" if d == 1 else f"{k * (k - 1)} * x^{k - 2} * h^2")
        )
        out.append(f"theorem {name}_deg{k} (x h : Rat) : {s} = {rhs} := by grind")
    return "\n".join(out)


def lean_source(o, t, h):
    """Write the definitions and theorems of order o."""
    r, m, w = len(t["a_b1"]), len(t["a_b1"][0]), len(t["a_i1"]) // 2
    # boundary derivative row S, read from the table: (H D2)_0j - (H D2)_j0 = -S_j for j > 0, S_0 = -sum
    H = lambda i: h[i] if i < r else F(1)
    D2 = lambda i, j: (
        t["a_b2"][i][j] if i < r else (t["a_i2"][j - i + w] if abs(j - i) <= w else F(0))
    )
    S = [F(0)] + [H(j) * D2(j, 0) - H(0) * D2(0, j) for j in range(1, m)]
    S[0] = -sum(S)
    return f"""set_option maxRecDepth 100000
set_option maxHeartbeats 0
namespace SBP{o}
def a1 : List Rat := {lst(t["a_i1"])}
def a2 : List Rat := {lst(t["a_i2"])}
def hb : List Rat := {lst(h)}
def b1 : List (List Rat) := {mat(t["a_b1"])}
def b2 : List (List Rat) := {mat(t["a_b2"])}
def S  : List Rat := {lst(S)}
/-- quadrature weight of point i (grid spacing 1) -/
def H (i : Nat) : Rat := if i < {r} then hb.getD i 0 else 1
/-- entry (i, j) of the banded interior operator -/
def band (a : List Rat) (i j : Nat) : Rat := if j ≤ i + {w} ∧ i ≤ j + {w} then a.getD (j + {w} - i) 0 else 0
/-- entry (i, j) of the operator that the Python code assembles at the low end of a line -/
def D (b : List (List Rat)) (a : List Rat) (i j : Nat) : Rat :=
  if i < {r} then (if j < {m} then (b.getD i []).getD j 0 else 0) else band a i j

theorem weights_positive (i : Nat) : 0 < H i := by
  by_cases h : i < {r}
  · exact (by decide +kernel : ∀ i < {r}, 0 < H i) i h
  · simp only [H, h, if_false]; decide +kernel

theorem band_anti (i j : Nat) : band a1 i j + band a1 j i = 0 := by
  unfold band
  by_cases h : j ≤ i + {w} ∧ i ≤ j + {w}
  · have e : i + {w} - j = {2 * w} - (j + {w} - i) := by omega
    have k : j + {w} - i < {2 * w + 1} := by omega
    rw [if_pos h, if_pos h.symm, e]
    exact (by decide +kernel : ∀ k < {2 * w + 1}, a1.getD k 0 + a1.getD ({2 * w} - k) 0 = 0) _ k
  · rw [if_neg h, if_neg (fun g => h g.symm)]; decide +kernel

theorem band_sym (i j : Nat) : band a2 i j = band a2 j i := by
  unfold band
  by_cases h : j ≤ i + {w} ∧ i ≤ j + {w}
  · have e : i + {w} - j = {2 * w} - (j + {w} - i) := by omega
    have k : j + {w} - i < {2 * w + 1} := by omega
    rw [if_pos h, if_pos h.symm, e]
    exact (by decide +kernel : ∀ k < {2 * w + 1}, a2.getD k 0 = a2.getD ({2 * w} - k) 0) _ k
  · rw [if_neg h, if_neg (fun g => h g.symm)]

theorem far (b : List (List Rat)) (a : List Rat) (i j : Nat) (hi : i < {r}) (hj : {m} ≤ j) :
    D b a i j = 0 ∧ D b a j i = 0 := by
  have h1 : ¬ j < {m} := by omega
  have h2 : ¬ j < {r} := by omega
  have h3 : ¬ (i ≤ j + {w} ∧ j ≤ i + {w}) := by omega
  constructor
  · simp only [D, hi, h1, if_true, if_false]
  · simp only [D, h2, band, h3, if_false]

/-- Summation by parts, on a line of any length: Q + Qᵀ = B with Q = H D1. -/
theorem summation_by_parts (i j : Nat) :
    H i * D b1 a1 i j + H j * D b1 a1 j i = if i = 0 ∧ j = 0 then -1 else 0 := by
  have near : ∀ i < {m}, ∀ j < {m}, H i * D b1 a1 i j + H j * D b1 a1 j i = if i = 0 ∧ j = 0 then -1 else 0 := by
    decide +kernel
  by_cases hi : i < {m} <;> by_cases hj : j < {m}
  · exact near i hi j hj
  all_goals
    rw [if_neg (by omega)]
    by_cases ri : i < {r}
    · obtain ⟨e, f⟩ := far b1 a1 i j ri (by omega); rw [e, f]; grind
    by_cases rj : j < {r}
    · obtain ⟨e, f⟩ := far b1 a1 j i rj (by omega); rw [e, f]; grind
    have p := band_anti i j
    simp only [H, D, ri, rj, if_false]; grind

/-- H D2 = -M + B S with M symmetric, on a line of any length. S is the boundary derivative. -/
theorem second_derivative_symmetric (i j : Nat) :
    H i * D b2 a2 i j + (if i = 0 then S.getD j 0 else 0) = H j * D b2 a2 j i + (if j = 0 then S.getD i 0 else 0) := by
  have near : ∀ i < {m}, ∀ j < {m}, H i * D b2 a2 i j + (if i = 0 then S.getD j 0 else 0)
      = H j * D b2 a2 j i + (if j = 0 then S.getD i 0 else 0) := by decide +kernel
  have z : ∀ k, {m} ≤ k → S.getD k 0 = 0 := by
    intro k hk; have g : S.length ≤ k := hk
    simp [List.getD, List.getElem?_eq_none g]
  by_cases hi : i < {m} <;> by_cases hj : j < {m}
  · exact near i hi j hj
  all_goals
    have s1 : (if i = 0 then S.getD j 0 else 0) = 0 := by split <;> first | rfl | (apply z; omega)
    have s2 : (if j = 0 then S.getD i 0 else 0) = 0 := by split <;> first | rfl | (apply z; omega)
    rw [s1, s2]
    by_cases ri : i < {r}
    · obtain ⟨e, f⟩ := far b2 a2 i j ri (by omega); rw [e, f]; grind
    by_cases rj : j < {r}
    · obtain ⟨e, f⟩ := far b2 a2 j i rj (by omega); rw [e, f]; grind
    have p := band_sym i j
    simp only [H, D, ri, rj, if_false]; grind

def moment (row : List Rat) (i k : Nat) : Rat :=
  (List.range row.length).foldl (fun s j => s + row.getD j 0 * ((j : Rat) - (i : Rat))^k) 0
/-- every boundary row of D1 is exact to degree {o // 2} -/
theorem d1_boundary_accuracy : ∀ i < {r}, ∀ k < {o // 2 + 1}, moment (b1.getD i []) i k = if k = 1 then 1 else 0 := by decide +kernel
/-- every boundary row of D2 is exact to degree {o // 2 + 1} -/
theorem d2_boundary_accuracy : ∀ i < {r}, ∀ k < {o // 2 + 2}, moment (b2.getD i []) i k = if k = 2 then 2 else 0 := by decide +kernel
/-- S is a first derivative at the boundary, exact to degree {o // 2 + 1 if o > 2 else 2} -/
theorem boundary_derivative_accuracy : ∀ k < {o // 2 + 2}, moment S 0 k = if k = 1 then 1 else 0 := by decide +kernel
{poly(t["a_i1"], w, 1, "d1_interior", o)}
{poly(t["a_i2"], w, 2, "d2_interior", o + 1)}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lean", default=shutil.which("lean"), help="path of the lean program")
    parser.add_argument("--keep", type=Path, help="write the .lean files to this directory")
    parser.add_argument("--plant", action="store_true", help="change one table entry by 1e-9")
    args = parser.parse_args()
    if args.lean is None:
        parser.error("lean is not on PATH; install Lean 4 or pass --lean")
    stencils, norms = read_stencils(), read_norms()
    if args.plant:
        stencils[8]["a_b1"][5][2] += F(1, 10**9)
    failed = False
    with tempfile.TemporaryDirectory() as scratch:
        folder = args.keep or Path(scratch)
        folder.mkdir(parents=True, exist_ok=True)
        for order, table in sorted(stencils.items()):
            text = lean_source(order, table, norms[order])
            names = re.findall(r"^theorem (\w+)", text, re.M)
            asks = "\n".join(f"#print axioms {name}" for name in names)
            path = folder / f"SBP{order}.lean"
            path.write_text(f"{text}\n{asks}\nend SBP{order}\n", encoding="utf-8")
            start = time.perf_counter()
            run = subprocess.run([args.lean, str(path)], capture_output=True, text=True)
            seconds = time.perf_counter() - start
            errors = [line for line in run.stdout.splitlines() if "error" in line]
            lists = re.findall(r"axioms: \[(.*?)\]", run.stdout, re.S)
            axioms = {name.strip() for found in lists for name in found.split(",")}
            answered = len(re.findall(r"axiom", run.stdout))
            ok = run.returncode == 0 and axioms <= STANDARD_AXIOMS and answered >= len(names)
            failed |= not ok
            state = "proved" if ok else "FAILED"
            print(f"order {order}: {len(names)} theorems {state} in {seconds:.1f} s")
            for line in errors[:3] or ([run.stderr[:300]] if not ok else []):
                print(f"    {line[:200]}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
