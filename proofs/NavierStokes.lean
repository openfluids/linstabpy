set_option maxHeartbeats 0
set_option maxRecDepth 100000
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false
open Lean.Grind
namespace NS
variable {K : Type} [Field K] [IsCharP K 0]

/-- a + ε b with ε² = 0: `ep` is the exact derivative in the direction of the perturbation. -/
structure Dual (K : Type) where
  re : K
  ep : K
namespace Dual
instance : Add (Dual K) := ⟨fun a b => ⟨a.re + b.re, a.ep + b.ep⟩⟩
instance : Sub (Dual K) := ⟨fun a b => ⟨a.re - b.re, a.ep - b.ep⟩⟩
instance : Neg (Dual K) := ⟨fun a => ⟨-a.re, -a.ep⟩⟩
instance : Mul (Dual K) := ⟨fun a b => ⟨a.re * b.re, a.re * b.ep + a.ep * b.re⟩⟩
def c (k : K) : Dual K := ⟨k, 0⟩
end Dual

/-- A value with its first derivatives. The product follows the product rule. -/
structure Jet (K : Type) where
  v : Dual K
  x : Dual K
  y : Dual K
  z : Dual K
namespace Jet
instance : Add (Jet K) := ⟨fun a b => ⟨a.v + b.v, a.x + b.x, a.y + b.y, a.z + b.z⟩⟩
instance : Sub (Jet K) := ⟨fun a b => ⟨a.v - b.v, a.x - b.x, a.y - b.y, a.z - b.z⟩⟩
instance : Mul (Jet K) :=
  ⟨fun a b => ⟨a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y, a.z * b.v + a.v * b.z⟩⟩
def c (k : K) : Jet K := ⟨.c k, .c 0, .c 0, .c 0⟩
end Jet

/-- A field: value, derivatives in x, y, z up to second order, and the time derivative. -/
structure Fld (K : Type) where
  v : Dual K
  x : Dual K
  y : Dual K
  z : Dual K
  xx : Dual K
  xy : Dual K
  xz : Dual K
  yy : Dual K
  yz : Dual K
  zz : Dual K
  t : Dual K
def Fld.j (f : Fld K) : Jet K := ⟨f.v, f.x, f.y, f.z⟩
def Fld.dx (f : Fld K) : Jet K := ⟨f.x, f.xx, f.xy, f.xz⟩
def Fld.dy (f : Fld K) : Jet K := ⟨f.y, f.xy, f.yy, f.yz⟩
def Fld.dz (f : Fld K) : Jet K := ⟨f.z, f.xz, f.yz, f.zz⟩

structure State (K : Type) where
  r : Fld K
  u : Fld K
  v : Fld K
  w : Fld K
  T : Fld K
structure Par (K : Type) where
  Re : K
  Ma : K
  Pr : K
  ka : K
/-- Viscosity law: μ, dμ/dT and d²μ/dT² at the base temperature. The law itself is free. -/
structure Visc (K : Type) where
  m0 : K
  m1 : K
  m2 : K
def visc (m : Visc K) (T : Fld K) : Jet K :=
  let d : Dual K := ⟨m.m1, m.m2 * T.v.ep⟩
  ⟨⟨m.m0, m.m1 * T.v.ep⟩, d * T.x, d * T.y, d * T.z⟩
def pres (p : Par K) (q : State K) : Jet K := .c (1 / (p.ka * p.Ma^2)) * q.r.j * q.T.j

namespace Cart
def dvg (q : State K) : Jet K := q.u.dx + q.v.dy + q.w.dz
def normal (m : Visc K) (q : State K) (g : Jet K) : Jet K := visc m q.T * (.c 2 * g - .c (2/3) * dvg q)
def shear (m : Visc K) (q : State K) (g h : Jet K) : Jet K := visc m q.T * (g + h)
def conv (q : State K) (f : Fld K) : Dual K := q.r.v * (q.u.v * f.x + q.v.v * f.y + q.w.v * f.z)
def mass (_ : Par K) (_ : Visc K) (q : State K) : Dual K := -((q.r.j * q.u.j).x + (q.r.j * q.v.j).y + (q.r.j * q.w.j).z)
def momx (p : Par K) (m : Visc K) (q : State K) : Dual K := -conv q q.u - (pres p q).x + .c (1/p.Re) *
  ((normal m q q.u.dx).x + (shear m q q.u.dy q.v.dx).y + (shear m q q.u.dz q.w.dx).z)
def momy (p : Par K) (m : Visc K) (q : State K) : Dual K := -conv q q.v - (pres p q).y + .c (1/p.Re) *
  ((shear m q q.u.dy q.v.dx).x + (normal m q q.v.dy).y + (shear m q q.v.dz q.w.dy).z)
def momz (p : Par K) (m : Visc K) (q : State K) : Dual K := -conv q q.w - (pres p q).z + .c (1/p.Re) *
  ((shear m q q.u.dz q.w.dx).x + (shear m q q.v.dz q.w.dy).y + (normal m q q.w.dz).z)
def heating (m : Visc K) (q : State K) : Dual K :=
  (normal m q q.u.dx).v * q.u.x + (normal m q q.v.dy).v * q.v.y + (normal m q q.w.dz).v * q.w.z
  + (shear m q q.u.dy q.v.dx).v * (q.u.y + q.v.x) + (shear m q q.u.dz q.w.dx).v * (q.u.z + q.w.x)
  + (shear m q q.v.dz q.w.dy).v * (q.v.z + q.w.y)
def energy (p : Par K) (m : Visc K) (q : State K) : Dual K := -conv q q.T
  - .c (p.ka * (p.ka - 1) * p.Ma^2) * ((pres p q).v * (dvg q).v)
  + .c (p.ka * (p.ka - 1) * p.Ma^2 / p.Re) * heating m q
  + .c (p.ka / (p.Re * p.Pr)) *
    ((visc m q.T * q.T.dx).x + (visc m q.T * q.T.dy).y + (visc m q.T * q.T.dz).z)
def mass_t (_ : Par K) (_ : Visc K) (q : State K) : Dual K := q.r.t
def momx_t (_ : Par K) (_ : Visc K) (q : State K) : Dual K := q.r.v * q.u.t
def momy_t (_ : Par K) (_ : Visc K) (q : State K) : Dual K := q.r.v * q.v.t
def momz_t (_ : Par K) (_ : Visc K) (q : State K) : Dual K := q.r.v * q.w.t
def energy_t (_ : Par K) (_ : Visc K) (q : State K) : Dual K := q.r.v * q.T.t
end Cart

/- Cylindrical, conservative: x axial, y radius, z azimuth angle, total energy. -/
namespace Cyl
def rad (y : K) : Jet K := ⟨.c y, .c 0, .c 1, .c 0⟩
def inv (y : K) : Jet K := ⟨.c (1/y), .c 0, .c (-(1/y^2)), .c 0⟩
def dvg (y : K) (q : State K) : Jet K := q.u.dx + q.v.dy + inv y * (q.v.j + q.w.dz)
def txx (m : Visc K) (y : K) (q : State K) : Jet K := visc m q.T * (.c 2 * q.u.dx - .c (2/3) * dvg y q)
def tyy (m : Visc K) (y : K) (q : State K) : Jet K := visc m q.T * (.c 2 * q.v.dy - .c (2/3) * dvg y q)
def tzz (m : Visc K) (y : K) (q : State K) : Jet K :=
  visc m q.T * (.c 2 * (inv y * (q.v.j + q.w.dz)) - .c (2/3) * dvg y q)
def txy (m : Visc K) (q : State K) : Jet K := visc m q.T * (q.u.dy + q.v.dx)
def txz (m : Visc K) (y : K) (q : State K) : Jet K := visc m q.T * (q.w.dx + inv y * q.u.dz)
def tyz (m : Visc K) (y : K) (q : State K) : Jet K := visc m q.T * (q.w.dy + inv y * (q.v.dz - q.w.j))
/-- Divergence of a vector (fx, fy, fz) in cylindrical coordinates. -/
def div (y : K) (fx fy fz : Jet K) : Dual K := fx.x + .c (1/y) * ((rad y * fy).y + fz.z)
def mass (_ : Par K) (_ : Visc K) (y : K) (q : State K) : Dual K :=
  -div y (q.r.j * q.u.j) (q.r.j * q.v.j) (q.r.j * q.w.j)
def momx (p : Par K) (m : Visc K) (y : K) (q : State K) : Dual K :=
  -div y (q.r.j * q.u.j * q.u.j) (q.r.j * q.u.j * q.v.j) (q.r.j * q.u.j * q.w.j) - (pres p q).x
  + .c (1/p.Re) * div y (txx m y q) (txy m q) (txz m y q)
def momy (p : Par K) (m : Visc K) (y : K) (q : State K) : Dual K :=
  -div y (q.r.j * q.v.j * q.u.j) (q.r.j * q.v.j * q.v.j) (q.r.j * q.v.j * q.w.j)
  + .c (1/y) * (q.r.v * q.w.v * q.w.v) - (pres p q).y
  + .c (1/p.Re) * (div y (txy m q) (tyy m y q) (tyz m y q) - .c (1/y) * (tzz m y q).v)
def momz (p : Par K) (m : Visc K) (y : K) (q : State K) : Dual K :=
  -div y (q.r.j * q.w.j * q.u.j) (q.r.j * q.w.j * q.v.j) (q.r.j * q.w.j * q.w.j)
  - .c (1/y) * (q.r.v * q.v.v * q.w.v) - .c (1/y) * (pres p q).z
  + .c (1/p.Re) * (div y (txz m y q) (tyz m y q) (tzz m y q) + .c (1/y) * (tyz m y q).v)
def etot (p : Par K) (q : State K) : Jet K :=
  q.r.j * (.c (1 / (p.ka * (p.ka - 1) * p.Ma^2)) * q.T.j
    + .c (1/2) * (q.u.j * q.u.j + q.v.j * q.v.j + q.w.j * q.w.j))
def work (u v w a b d : Jet K) : Jet K := u * a + v * b + w * d
def energy (p : Par K) (m : Visc K) (y : K) (q : State K) : Dual K :=
  let h := etot p q + pres p q;
  -div y (h * q.u.j) (h * q.v.j) (h * q.w.j)
  + .c (1/p.Re) * div y (work q.u.j q.v.j q.w.j (txx m y q) (txy m q) (txz m y q))
      (work q.u.j q.v.j q.w.j (txy m q) (tyy m y q) (tyz m y q))
      (work q.u.j q.v.j q.w.j (txz m y q) (tyz m y q) (tzz m y q))
  + .c (1 / ((p.ka - 1) * p.Re * p.Pr * p.Ma^2)) *
      div y (visc m q.T * q.T.dx) (visc m q.T * q.T.dy) (visc m q.T * (inv y * q.T.dz))
def mass_t (_ : Par K) (_ : Visc K) (_ : K) (q : State K) : Dual K := q.r.t
def momx_t (_ : Par K) (_ : Visc K) (_ : K) (q : State K) : Dual K := q.r.t * q.u.v + q.r.v * q.u.t
def momy_t (_ : Par K) (_ : Visc K) (_ : K) (q : State K) : Dual K := q.r.t * q.v.v + q.r.v * q.v.t
def momz_t (_ : Par K) (_ : Visc K) (_ : K) (q : State K) : Dual K := q.r.t * q.w.v + q.r.v * q.w.t
def energy_t (p : Par K) (_ : Visc K) (_ : K) (q : State K) : Dual K :=
  let cv := Dual.c (1 / (p.ka * (p.ka - 1) * p.Ma^2));
  q.r.t * (cv * q.T.v + .c (1/2) * (q.u.v * q.u.v + q.v.v * q.v.v + q.w.v * q.w.v))
  + q.r.v * (cv * q.T.t + q.u.v * q.u.t + q.v.v * q.v.t + q.w.v * q.w.t)
end Cyl

theorem dadd (a b : Dual K) : a + b = ⟨a.re + b.re, a.ep + b.ep⟩ := rfl
theorem dsub (a b : Dual K) : a - b = ⟨a.re - b.re, a.ep - b.ep⟩ := rfl
theorem dneg (a : Dual K) : -a = ⟨-a.re, -a.ep⟩ := rfl
theorem dmul (a b : Dual K) : a * b = ⟨a.re * b.re, a.re * b.ep + a.ep * b.re⟩ := rfl
theorem jadd (a b : Jet K) : a + b = ⟨a.v + b.v, a.x + b.x, a.y + b.y, a.z + b.z⟩ := rfl
theorem jsub (a b : Jet K) : a - b = ⟨a.v - b.v, a.x - b.x, a.y - b.y, a.z - b.z⟩ := rfl
theorem jmul (a b : Jet K) : a * b =
  ⟨a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y, a.z * b.v + a.v * b.z⟩ := rfl

omit [IsCharP K 0] in
theorem inv_prod (a b : K) : (a * b)⁻¹ = a⁻¹ * b⁻¹ := by
  by_cases ha : a = 0
  · subst ha; rw [Semiring.zero_mul, Field.inv_zero, Semiring.zero_mul]
  by_cases hb : b = 0
  · subst hb; rw [Semiring.mul_zero, Field.inv_zero, Semiring.mul_zero]
  have hab : a * b ≠ 0 := by grind
  grind
omit [IsCharP K 0] in
theorem inv_sq (a : K) : (a^2)⁻¹ = a⁻¹ * a⁻¹ := by
  rw [← inv_prod]; congr 1; grind

omit [IsCharP K 0] in
theorem zadd (a : K) : 0 + a = a := by grind
macro "ns_unfold" : tactic => `(tactic| simp only [Cart.mass, Cart.momx, Cart.momy, Cart.momz, Cart.energy,
  Cart.mass_t, Cart.momx_t, Cart.momy_t, Cart.momz_t, Cart.energy_t,
  Cart.dvg, Cart.normal, Cart.shear, Cart.conv, Cart.heating, visc, pres,
  Cyl.rad, Cyl.inv, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.mass, Cyl.momx, Cyl.momy, Cyl.momz, Cyl.etot, Cyl.work, Cyl.energy, Cyl.mass_t, Cyl.momx_t, Cyl.momy_t, Cyl.momz_t, Cyl.energy_t,
  Fld.j, Fld.dx, Fld.dy, Fld.dz, Jet.c, Dual.c, dadd, dsub, dneg, dmul, jadd, jsub, jmul,
  Field.div_eq_mul_inv, inv_prod, inv_sq, Semiring.zero_mul, Semiring.mul_zero, Semiring.add_zero, zadd, Semiring.mul_one, Semiring.one_mul])
-- Each inverse becomes a variable with one relation, so only a polynomial identity is left.
set_option hygiene false in
macro "ns_prove" : tactic => `(tactic| first | (ns_unfold; done) | (
  have h3 : (3 : K) * 3⁻¹ = 1 := by grind
  have h2 : (2 : K) * 2⁻¹ = 1 := by grind
  have h6 : (6 : K)⁻¹ = 2⁻¹ * 3⁻¹ := by grind
  ns_unfold
  try rw [h6]
  have hR' := Field.mul_inv_cancel hR
  have hM' := Field.mul_inv_cancel hM
  have hP' := Field.mul_inv_cancel hP
  have hk' := Field.mul_inv_cancel hk
  have hk1' := Field.mul_inv_cancel hk1
  have hT' := Field.mul_inv_cancel hT
  have hy' := Field.mul_inv_cancel hy
  generalize Re⁻¹ = Ri at *
  generalize Ma⁻¹ = Mi at *
  generalize Pr⁻¹ = Pi at *
  generalize (ka-1)⁻¹ = gi at *
  generalize ka⁻¹ = ki at *
  generalize T⁻¹ = Ti at *
  generalize y⁻¹ = yi at *
  generalize (3:K)⁻¹ = t3 at *
  generalize (2:K)⁻¹ = t2 at *
  clear hR hM hP hk hk1 hr hT hy
  grind (ringSteps := 10000000)))

/-! ### The derivative is linear: the parts of a perturbation add up. -/

/-- `s` has the base value of `a` and `b`, and its derivative is the sum of theirs. -/
def DSum (a b s : Dual K) : Prop := a.re = s.re ∧ b.re = s.re ∧ a.ep + b.ep = s.ep
def JSum (a b s : Jet K) : Prop := DSum a.v b.v s.v ∧ DSum a.x b.x s.x ∧ DSum a.y b.y s.y ∧ DSum a.z b.z s.z
structure FSum (a b s : Fld K) : Prop where
  v : DSum a.v b.v s.v
  x : DSum a.x b.x s.x
  y : DSum a.y b.y s.y
  z : DSum a.z b.z s.z
  xx : DSum a.xx b.xx s.xx
  xy : DSum a.xy b.xy s.xy
  xz : DSum a.xz b.xz s.xz
  yy : DSum a.yy b.yy s.yy
  yz : DSum a.yz b.yz s.yz
  zz : DSum a.zz b.zz s.zz
  t : DSum a.t b.t s.t
structure SSum (a b s : State K) : Prop where
  r : FSum a.r b.r s.r
  u : FSum a.u b.u s.u
  v : FSum a.v b.v s.v
  w : FSum a.w b.w s.w
  T : FSum a.T b.T s.T

section
variable {a b s a' b' s' : Dual K} {f g h f' g' h' : Jet K} {A B S : Fld K}
omit [IsCharP K 0]
theorem DSum.add (p : DSum a b s) (q : DSum a' b' s') : DSum (a + a') (b + b') (s + s') := by
  obtain ⟨p1, p2, p3⟩ := p; obtain ⟨q1, q2, q3⟩ := q
  refine ⟨?_, ?_, ?_⟩
  · show a.re + a'.re = s.re + s'.re; rw [p1, q1]
  · show b.re + b'.re = s.re + s'.re; rw [p2, q2]
  · show a.ep + a'.ep + (b.ep + b'.ep) = s.ep + s'.ep; grind
theorem DSum.sub (p : DSum a b s) (q : DSum a' b' s') : DSum (a - a') (b - b') (s - s') := by
  obtain ⟨p1, p2, p3⟩ := p; obtain ⟨q1, q2, q3⟩ := q
  refine ⟨?_, ?_, ?_⟩
  · show a.re - a'.re = s.re - s'.re; rw [p1, q1]
  · show b.re - b'.re = s.re - s'.re; rw [p2, q2]
  · show a.ep - a'.ep + (b.ep - b'.ep) = s.ep - s'.ep; grind
theorem DSum.neg (p : DSum a b s) : DSum (-a) (-b) (-s) := by
  obtain ⟨p1, p2, p3⟩ := p
  refine ⟨?_, ?_, ?_⟩
  · show -a.re = -s.re; rw [p1]
  · show -b.re = -s.re; rw [p2]
  · show -a.ep + -b.ep = -s.ep; grind
theorem DSum.mul (p : DSum a b s) (q : DSum a' b' s') : DSum (a * a') (b * b') (s * s') := by
  obtain ⟨p1, p2, p3⟩ := p; obtain ⟨q1, q2, q3⟩ := q
  refine ⟨?_, ?_, ?_⟩
  · show a.re * a'.re = s.re * s'.re; rw [p1, q1]
  · show b.re * b'.re = s.re * s'.re; rw [p2, q2]
  · show (a.re * a'.ep + a.ep * a'.re) + (b.re * b'.ep + b.ep * b'.re) = s.re * s'.ep + s.ep * s'.re; grind
theorem DSum.c (k : K) : DSum (.c k) (.c k) (.c k) := ⟨rfl, rfl, by show (0 : K) + 0 = 0; grind⟩
theorem JSum.add (p : JSum f g h) (q : JSum f' g' h') : JSum (f + f') (g + g') (h + h') :=
  ⟨p.1.add q.1, p.2.1.add q.2.1, p.2.2.1.add q.2.2.1, p.2.2.2.add q.2.2.2⟩
theorem JSum.sub (p : JSum f g h) (q : JSum f' g' h') : JSum (f - f') (g - g') (h - h') :=
  ⟨p.1.sub q.1, p.2.1.sub q.2.1, p.2.2.1.sub q.2.2.1, p.2.2.2.sub q.2.2.2⟩
theorem JSum.mul (p : JSum f g h) (q : JSum f' g' h') : JSum (f * f') (g * g') (h * h') :=
  ⟨p.1.mul q.1, (p.2.1.mul q.1).add (p.1.mul q.2.1), (p.2.2.1.mul q.1).add (p.1.mul q.2.2.1),
    (p.2.2.2.mul q.1).add (p.1.mul q.2.2.2)⟩
theorem JSum.c (k : K) : JSum (.c k) (.c k) (.c k) := ⟨.c k, .c 0, .c 0, .c 0⟩
theorem JSum.rad (y : K) : JSum (Cyl.rad y) (Cyl.rad y) (Cyl.rad y) := ⟨.c y, .c 0, .c 1, .c 0⟩
theorem JSum.inv (y : K) : JSum (Cyl.inv y) (Cyl.inv y) (Cyl.inv y) := ⟨.c _, .c 0, .c _, .c 0⟩
theorem JSum.pv (p : JSum f g h) : DSum f.v g.v h.v := p.1
theorem JSum.px (p : JSum f g h) : DSum f.x g.x h.x := p.2.1
theorem JSum.py (p : JSum f g h) : DSum f.y g.y h.y := p.2.2.1
theorem JSum.pz (p : JSum f g h) : DSum f.z g.z h.z := p.2.2.2
theorem FSum.j (p : FSum A B S) : JSum A.j B.j S.j := ⟨p.v, p.x, p.y, p.z⟩
theorem FSum.dx (p : FSum A B S) : JSum A.dx B.dx S.dx := ⟨p.x, p.xx, p.xy, p.xz⟩
theorem FSum.dy (p : FSum A B S) : JSum A.dy B.dy S.dy := ⟨p.y, p.xy, p.yy, p.yz⟩
theorem FSum.dz (p : FSum A B S) : JSum A.dz B.dz S.dz := ⟨p.z, p.xz, p.yz, p.zz⟩
theorem JSum.visc (m : Visc K) (p : FSum A B S) : JSum (visc m A) (visc m B) (visc m S) := by
  have q := p.v.2.2
  have k : DSum ⟨m.m0, m.m1 * A.v.ep⟩ ⟨m.m0, m.m1 * B.v.ep⟩ ⟨m.m0, m.m1 * S.v.ep⟩ := by
    refine ⟨rfl, rfl, ?_⟩; show m.m1 * A.v.ep + m.m1 * B.v.ep = _; grind
  have d : DSum ⟨m.m1, m.m2 * A.v.ep⟩ ⟨m.m1, m.m2 * B.v.ep⟩ ⟨m.m1, m.m2 * S.v.ep⟩ := by
    refine ⟨rfl, rfl, ?_⟩; show m.m2 * A.v.ep + m.m2 * B.v.ep = _; grind
  exact ⟨k, d.mul p.x, d.mul p.y, d.mul p.z⟩
end

omit [IsCharP K 0] in
/-- Join the proofs for two parts into the proof for their sum. -/
theorem DSum.join {A B S : Dual K} {a b : K} (h : DSum A B S) (p : A.ep = a) (q : B.ep = b) :
    S.ep = a + b := by rw [← h.2.2, p, q]
omit [IsCharP K 0] in
theorem DSum.join_t {A B S : Dual K} {i a b : K} (h : DSum A B S) (p : i * A.ep = a)
    (q : i * B.ep = b) : i * S.ep = a + b := by rw [← h.2.2, Semiring.left_distrib, p, q]

/-- Two perturbations of the same base flow, written out, add up field by field. -/
macro "ssum" : tactic => `(tactic| (constructor <;> constructor <;>
  first | exact ⟨rfl, rfl, zadd _⟩ | exact ⟨rfl, rfl, Semiring.add_zero _⟩))

/-- Walk through the definition of an equation; each step is a sum, a product or a constant. -/
macro "adds" h:ident : tactic => `(tactic| repeat' first
  | exact ($h).r.v | exact ($h).u.v | exact ($h).v.v | exact ($h).w.v | exact ($h).T.v
  | exact ($h).r.t | exact ($h).u.t | exact ($h).v.t | exact ($h).w.t | exact ($h).T.t
  | exact ($h).u.x | exact ($h).v.x | exact ($h).w.x | exact ($h).T.x
  | exact ($h).u.y | exact ($h).v.y | exact ($h).w.y | exact ($h).T.y
  | exact ($h).u.z | exact ($h).v.z | exact ($h).w.z | exact ($h).T.z
  | exact ($h).r.j | exact ($h).u.j | exact ($h).v.j | exact ($h).w.j | exact ($h).T.j
  | exact ($h).u.dx | exact ($h).v.dx | exact ($h).w.dx | exact ($h).T.dx
  | exact ($h).u.dy | exact ($h).v.dy | exact ($h).w.dy | exact ($h).T.dy
  | exact ($h).u.dz | exact ($h).v.dz | exact ($h).w.dz | exact ($h).T.dz
  | exact JSum.visc _ ($h).T
  | exact DSum.c _ | exact JSum.c _ | exact JSum.rad _ | exact JSum.inv _
  | with_reducible refine DSum.add ?_ ?_ | with_reducible refine DSum.sub ?_ ?_ | with_reducible refine DSum.neg ?_ | with_reducible refine DSum.mul ?_ ?_
  | with_reducible refine JSum.add ?_ ?_ | with_reducible refine JSum.sub ?_ ?_ | with_reducible refine JSum.mul ?_ ?_
  | with_reducible refine JSum.pv ?_ | with_reducible refine JSum.px ?_ | with_reducible refine JSum.py ?_ | with_reducible refine JSum.pz ?_)

omit [IsCharP K 0] in
theorem Cart.mass_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.mass p m a) (Cart.mass p m b) (Cart.mass p m s) := by
  simp only [Cart.mass, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.mass_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.mass_t p m a) (Cart.mass_t p m b) (Cart.mass_t p m s) := by
  simp only [Cart.mass_t, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momx_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momx p m a) (Cart.momx p m b) (Cart.momx p m s) := by
  simp only [Cart.momx, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momx_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momx_t p m a) (Cart.momx_t p m b) (Cart.momx_t p m s) := by
  simp only [Cart.momx_t, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momy_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momy p m a) (Cart.momy p m b) (Cart.momy p m s) := by
  simp only [Cart.momy, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momy_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momy_t p m a) (Cart.momy_t p m b) (Cart.momy_t p m s) := by
  simp only [Cart.momy_t, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momz_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momz p m a) (Cart.momz p m b) (Cart.momz p m s) := by
  simp only [Cart.momz, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.momz_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.momz_t p m a) (Cart.momz_t p m b) (Cart.momz_t p m s) := by
  simp only [Cart.momz_t, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.energy_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.energy p m a) (Cart.energy p m b) (Cart.energy p m s) := by
  simp only [Cart.energy, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cart.energy_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) :
    DSum (Cart.energy_t p m a) (Cart.energy_t p m b) (Cart.energy_t p m s) := by
  simp only [Cart.energy_t, pres, Cart.conv, Cart.dvg, Cart.normal, Cart.shear, Cart.heating]
  adds h
omit [IsCharP K 0] in
theorem Cyl.mass_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.mass p m y a) (Cyl.mass p m y b) (Cyl.mass p m y s) := by
  simp only [Cyl.mass, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.mass_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.mass_t p m y a) (Cyl.mass_t p m y b) (Cyl.mass_t p m y s) := by
  simp only [Cyl.mass_t, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momx_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momx p m y a) (Cyl.momx p m y b) (Cyl.momx p m y s) := by
  simp only [Cyl.momx, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momx_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momx_t p m y a) (Cyl.momx_t p m y b) (Cyl.momx_t p m y s) := by
  simp only [Cyl.momx_t, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momy_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momy p m y a) (Cyl.momy p m y b) (Cyl.momy p m y s) := by
  simp only [Cyl.momy, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momy_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momy_t p m y a) (Cyl.momy_t p m y b) (Cyl.momy_t p m y s) := by
  simp only [Cyl.momy_t, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momz_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momz p m y a) (Cyl.momz p m y b) (Cyl.momz p m y s) := by
  simp only [Cyl.momz, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.momz_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.momz_t p m y a) (Cyl.momz_t p m y b) (Cyl.momz_t p m y s) := by
  simp only [Cyl.momz_t, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.energy_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.energy p m y a) (Cyl.energy p m y b) (Cyl.energy p m y s) := by
  simp only [Cyl.energy, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h
omit [IsCharP K 0] in
theorem Cyl.energy_t_add {a b s : State K} (h : SSum a b s) (p : Par K) (m : Visc K) (y : K) :
    DSum (Cyl.energy_t p m y a) (Cyl.energy_t p m y b) (Cyl.energy_t p m y s) := by
  simp only [Cyl.energy_t, pres, Cyl.dvg, Cyl.txx, Cyl.tyy, Cyl.tzz, Cyl.txy, Cyl.txz, Cyl.tyz, Cyl.div, Cyl.etot, Cyl.work]
  adds h

end NS
