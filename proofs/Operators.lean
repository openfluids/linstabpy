/-
SPDX-License-Identifier: GPL-3.0-only
Two constructions of linstabpy, for matrices of any size.
`star` below is any map that keeps sums and products and undoes itself: the
complex conjugate, or the identity.
-/
open Lean.Grind
namespace Operators

section
variable {K : Type} [Field K]

/-- f 0 + ... + f (n-1) -/
def sum : Nat → (Nat → K) → K
  | 0, _ => 0
  | n+1, f => sum n f + f n

theorem sum_congr (n : Nat) (f g : Nat → K) (h : ∀ i < n, f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]
theorem sum_zero (n : Nat) : sum n (fun _ => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih]; grind
theorem sum_add (n : Nat) (f g : Nat → K) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind
theorem mul_sum (n : Nat) (a : K) (f : Nat → K) : a * sum n f = sum n (fun i => a * f i) := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [← ih]; grind
theorem sum_mul (n : Nat) (a : K) (f : Nat → K) : sum n f * a = sum n (fun i => f i * a) := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [← ih]; grind
theorem sum_swap (n m : Nat) (f : Nat → Nat → K) :
    sum n (fun i => sum m (fun j => f i j)) = sum m (fun j => sum n (fun i => f i j)) := by
  induction n with
  | zero => simp only [sum]; rw [sum_zero]
  | succ n ih => simp only [sum]; rw [ih, sum_add]

/-- The adjoint of `_build_adjoint_operator`, W⁻¹ Lᴴ W, moves L to the other side of the
W inner product: ⟨y, L x⟩ = ⟨W⁻¹ Lᴴ W y, x⟩. The weights W are real and not zero. -/
theorem adjoint_identity (star : K → K)
    (sa : ∀ a b, star (a + b) = star a + star b) (sm : ∀ a b, star (a * b) = star a * star b)
    (ss : ∀ a, star (star a) = a) (n : Nat) (L : Nat → Nat → K) (W x y : Nat → K)
    (hW : ∀ i, W i ≠ 0) (hr : ∀ i, star (W i) = W i) :
    sum n (fun i => star (y i) * W i * sum n (fun j => L i j * x j))
    = sum n (fun j => star ((W j)⁻¹ * sum n (fun i => star (L i j) * (W i * y i))) * W j * x j) := by
  have s0 : star 0 = 0 := by have := sa 0 0; grind
  have s1 : star 1 = 1 := by have a := sm 1 (star 1); have b := ss 1; grind
  have hi : ∀ i, star (W i)⁻¹ = (W i)⁻¹ := by
    intro i
    have a := sm (W i) (W i)⁻¹; have b := Field.mul_inv_cancel (hW i)
    rw [b, s1, hr] at a; grind
  have hs : ∀ m f, star (sum m f) = sum m (fun i => star (f i)) := by
    intro m f
    induction m with
    | zero => exact s0
    | succ m ih => simp only [sum]; rw [sa, ih]
  rw [sum_congr n _ _ (fun i _ => mul_sum n (star (y i) * W i) _), sum_swap]
  apply sum_congr
  intro j _
  rw [sm, hi, hs]
  have e : ∀ S : K, (W j)⁻¹ * S * W j * x j = S * x j := by
    intro S; have := Field.mul_inv_cancel (hW j); grind
  rw [e, sum_mul]
  apply sum_congr
  intro i _
  rw [sm, sm, ss, hr]; grind
end

variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem square_nonneg (a : K) : 0 ≤ a * a := by
  rcases Std.le_total (a := 0) (b := a) with h | h
  · exact OrderedRing.mul_nonneg h h
  · exact OrderedRing.mul_nonneg_of_nonpos_of_nonpos h h
theorem sum_nonneg (n : Nat) (f : Nat → K) (h : ∀ i < n, 0 ≤ f i) : 0 ≤ sum n f := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih =>
    have a := ih (fun i hi => h i (by omega)); have b := h n (by omega)
    simp only [sum]; grind

/-- The matrix c H⁻¹ Dᵀ B D of `build_sbp_dissipation_matrices` with m rows in D. -/
def dissipation (m : Nat) (c : K) (H B : Nat → K) (D : Nat → Nat → K) (i j : Nat) : K :=
  c * ((H i)⁻¹ * sum m (fun k => D k i * B k * D k j))

/-- The energy that the dissipation removes is a sum of squares of D x. -/
theorem dissipation_energy (n m : Nat) (c : K) (H B x : Nat → K) (D : Nat → Nat → K)
    (hH : ∀ i, H i ≠ 0) :
    sum n (fun i => x i * H i * sum n (fun j => dissipation m c H B D i j * x j))
    = c * sum m (fun k => B k * (sum n (fun j => D k j * x j) * sum n (fun j => D k j * x j))) := by
  have a : ∀ i, x i * H i * sum n (fun j => dissipation m c H B D i j * x j)
      = sum m (fun k => c * (B k * (D k i * x i * sum n (fun j => D k j * x j)))) := by
    intro i
    simp only [mul_sum]
    rw [sum_swap]
    apply sum_congr
    intro j _
    have := Field.mul_inv_cancel (hH i)
    have e : x i * H i * (dissipation m c H B D i j * x j)
        = (c * x i * x j) * sum m (fun k => D k i * B k * D k j) := by
      simp only [dissipation]; generalize sum m (fun k => D k i * B k * D k j) = S; grind
    rw [e, mul_sum]
    apply sum_congr
    intro k _; grind
  simp only [a]
  rw [sum_swap, mul_sum]
  apply sum_congr
  intro k _
  rw [← mul_sum, ← mul_sum, ← sum_mul]

/-- `epsilon * Q_diss` never adds energy: x' H Q x ≥ 0 for each vector x. -/
theorem dissipation_only_damps (n m : Nat) (c : K) (H B x : Nat → K) (D : Nat → Nat → K)
    (hc : 0 ≤ c) (hH : ∀ i, H i ≠ 0) (hB : ∀ k, 0 ≤ B k) :
    0 ≤ sum n (fun i => x i * H i * sum n (fun j => dissipation m c H B D i j * x j)) := by
  rw [dissipation_energy n m c H B x D hH]
  exact OrderedRing.mul_nonneg hc
    (sum_nonneg m _ (fun k _ => OrderedRing.mul_nonneg (hB k) (square_nonneg _)))

/-- The profile of `_build_bp_diag` is not negative: end value b, interior value v, ramp at t. -/
theorem profile_nonneg (b v t : K) (hb : 0 ≤ b) (hv : 0 ≤ v) (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    0 ≤ b + (v - b) * (3 * t^2 - 2 * t^3) := by
  have s : 0 ≤ 1 - t := by grind
  have p := OrderedRing.mul_nonneg hb (OrderedRing.mul_nonneg (square_nonneg (1 - t)) (show 0 ≤ 1 + 2 * t by grind))
  have q := OrderedRing.mul_nonneg hv (OrderedRing.mul_nonneg (square_nonneg t) (show 0 ≤ 3 - 2 * t by grind))
  have e : b + (v - b) * (3 * t^2 - 2 * t^3)
      = b * ((1 - t) * (1 - t) * (1 + 2 * t)) + v * (t * t * (3 - 2 * t)) := by grind
  rw [e]; grind
end Operators
