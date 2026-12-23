/-!
# AM–GM Max Entropy & Detailed Balance

4-state entropy peak, Kolmogorov cycle condition & nonnegative heat capacity

Proves 2-state and 4-state AM–GM inequalities underpinning uniform maximum-entropy equilibrium, derives zero net current and the Kolmogorov cycle condition from detailed balance, and proves energy variance (specific heat $C_V$) is strictly nonnegative.

Category: `physics` | Demo ID: `phys-statmech-boltzmann`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- StatMech 1 · 2-state AM–GM: Proves $4xy \le (x+y)^2$ over $\mathbb{Z}$. -/
theorem Stored.Phys_StatMech_AMGM2 (x y : Int) :
    4 * (x * y) ≤ (x + y) * (x + y) := by
  have hid : (x + y) * (x + y) - 4 * (x * y) = (x - y) * (x - y) := by
    simp [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_comm]
    omega
  have hsq : 0 ≤ (x - y) * (x - y) := by
    cases Int.le_total 0 (x - y) with
    | inl h => exact Int.mul_nonneg h h
    | inr h =>
      have hn : 0 ≤ -(x - y) := by omega
      have hp := Int.mul_nonneg hn hn
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hp
      exact hp
  omega

/-- StatMech 2 · 4-state max entropy: Composes AM–GM2 into $256abcd \le (a+b+c+d)^4$. -/
theorem Stored.Phys_StatMech_AMGM4 (a b c d : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    256 * ((a * b) * (c * d)) ≤ ((a + b) + (c + d)) * ((a + b) + (c + d)) *
      (((a + b) + (c + d)) * ((a + b) + (c + d))) := by
  have h1 : 4 * (a * b) ≤ (a + b) * (a + b) := Stored.Phys_StatMech_AMGM2 a b
  have h2 : 4 * (c * d) ≤ (c + d) * (c + d) := Stored.Phys_StatMech_AMGM2 c d
  have h3 : 4 * ((a + b) * (c + d)) ≤ ((a + b) + (c + d)) * ((a + b) + (c + d)) :=
    Stored.Phys_StatMech_AMGM2 (a + b) (c + d)
  have hp1 : 0 ≤ 4 * (a * b) := Int.mul_nonneg (by decide) (Int.mul_nonneg ha hb)
  have hp2 : 0 ≤ 4 * (c * d) := Int.mul_nonneg (by decide) (Int.mul_nonneg hc hd)
  have h12 : 16 * ((a * b) * (c * d)) ≤ ((a + b) * (a + b)) * ((c + d) * (c + d)) := by
    have hm := Int.mul_le_mul h1 h2 hp2 (Int.le_trans hp1 h1)
    have hl : (4 * (a * b)) * (4 * (c * d)) = 16 * ((a * b) * (c * d)) := by
      rw [show (16 : Int) = 4 * 4 from rfl]; ac_rfl
    rw [hl] at hm
    exact hm
  have hsq3 : (16 * (((a + b) * (c + d)) * ((a + b) * (c + d)))) ≤
      (((a + b) + (c + d)) * ((a + b) + (c + d))) * (((a + b) + (c + d)) * ((a + b) + (c + d))) := by
    have hp3 : 0 ≤ 4 * ((a + b) * (c + d)) :=
      Int.mul_nonneg (by decide) (Int.mul_nonneg (Int.add_nonneg ha hb) (Int.add_nonneg hc hd))
    have hm := Int.mul_le_mul h3 h3 hp3 (Int.le_trans hp3 h3)
    have hl : (4 * ((a + b) * (c + d))) * (4 * ((a + b) * (c + d))) =
        16 * (((a + b) * (c + d)) * ((a + b) * (c + d))) := by
      rw [show (16 : Int) = 4 * 4 from rfl]; ac_rfl
    rw [hl] at hm
    exact hm
  have hmid : ((a + b) * (a + b)) * ((c + d) * (c + d)) =
      ((a + b) * (c + d)) * ((a + b) * (c + d)) := by
    ac_rfl
  rw [hmid] at h12
  have h16 := Int.mul_le_mul_of_nonneg_left h12 (by decide : (0 : Int) ≤ 16)
  have h256 : 16 * (16 * ((a * b) * (c * d))) = 256 * ((a * b) * (c * d)) := by
    rw [← Int.mul_assoc, show (16 : Int) * 16 = 256 from rfl]
  rw [h256] at h16
  exact Int.le_trans h16 hsq3

/-- StatMech 3 · Zero net flux: Sums detailed-balance edges to zero net current. -/
theorem Stored.Phys_StatMech_DetailedBalance (p1 p2 p3 w12 w21 w23 w32 w31 w13 : Int)
    (h12 : p1 * w12 = p2 * w21)
    (h23 : p2 * w23 = p3 * w32)
    (h31 : p3 * w31 = p1 * w13) :
    (p1 * w12 - p2 * w21) + (p2 * w23 - p3 * w32) + (p3 * w31 - p1 * w13) = 0 := by
  omega

/-- StatMech 4 · Kolmogorov loop: Eliminates $p_i > 0$ proving cycle rate symmetry. -/
theorem Stored.Phys_StatMech_KolmogorovCycle (p1 p2 p3 w12 w21 w23 w32 w31 w13 : Int)
    (hp1 : 0 < p1) (hp2 : 0 < p2) (hp3 : 0 < p3)
    (h12 : p1 * w12 = p2 * w21)
    (h23 : p2 * w23 = p3 * w32)
    (h31 : p3 * w31 = p1 * w13) :
    (w12 * w23) * w31 = (w13 * w32) * w21 := by
  have hbal := Stored.Phys_StatMech_DetailedBalance p1 p2 p3 w12 w21 w23 w32 w31 w13 h12 h23 h31
  have _ := hbal
  have hP : 0 < (p1 * p2) * p3 := Int.mul_pos (Int.mul_pos hp1 hp2) hp3
  have hEq : ((p1 * p2) * p3) * ((w12 * w23) * w31) = ((p1 * p2) * p3) * ((w13 * w32) * w21) := by
    calc ((p1 * p2) * p3) * ((w12 * w23) * w31)
        = (p1 * w12) * ((p2 * w23) * (p3 * w31)) := by simp [Int.mul_comm, Int.mul_left_comm, Int.mul_assoc]
      _ = (p2 * w21) * ((p3 * w32) * (p1 * w13)) := by rw [h12, h23, h31]
      _ = ((p1 * p2) * p3) * ((w13 * w32) * w21) := by simp [Int.mul_comm, Int.mul_left_comm, Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_left (Int.ne_of_gt hP) hEq

/-- Independent · Heat capacity C_V ≥ 0: Sum of squared energy fluctuations is nonnegative. -/
theorem Stored.Phys_StatMech_HeatCapacityNonneg (e1 e2 e3 mu : Int) :
    0 ≤ (e1 - mu) * (e1 - mu) + (e2 - mu) * (e2 - mu) + (e3 - mu) * (e3 - mu) := by
  have hsq : ∀ z : Int, 0 ≤ z * z := fun z =>
    match Int.le_total 0 z with
    | Or.inl h => Int.mul_nonneg h h
    | Or.inr h => by
      have hn : 0 ≤ -z := by omega
      have hp := Int.mul_nonneg hn hn
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hp
      exact hp
  have h1 := hsq (e1 - mu)
  have h2 := hsq (e2 - mu)
  have h3 := hsq (e3 - mu)
  omega
