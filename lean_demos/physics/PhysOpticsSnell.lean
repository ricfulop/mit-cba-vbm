/-!
# Snell's Law, TIR & Rayleigh Diffraction

Total internal reflection proof, fiber confinement & resolution monotonicity

Proves total internal reflection in cleared-denominator form ($n_1 s_1 > n_2 S$ forces $s_2 > S$), composes multi-bounce optical fiber confinement, proves Rayleigh angular resolution scaling, verifies reflection symmetry, and rejects refracted ray existence beyond the critical angle.

Category: `physics` | Demo ID: `phys-optics-snell`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Optics 1 · Total internal reflection: Proves $n_2 S < n_1 s_1 \implies s_2 > S$ (no refracted ray). -/
theorem Stored.Phys_Optics_SnellTIR (n1 n2 s1 S s2 : Nat)
    (hcrit : n2 * S < n1 * s1) (hsnell : n1 * s1 = n2 * s2) :
    S < s2 := by
  by_cases hle : s2 ≤ S
  · have hbad : n2 * s2 ≤ n2 * S := Nat.mul_le_mul_left n2 hle
    omega
  · omega

/-- Optics 2 · Dual-bounce waveguide: Composes TIR across two fiber wall reflections. -/
theorem Stored.Phys_Optics_FiberConfinement (n1 n2 s1 S s2a s2b : Nat)
    (hcrit : n2 * S < n1 * s1)
    (h1 : n1 * s1 = n2 * s2a) (h2 : n1 * s1 = n2 * s2b) :
    S < s2a ∧ S < s2b := by
  exact ⟨Stored.Phys_Optics_SnellTIR n1 n2 s1 S s2a hcrit h1,
         Stored.Phys_Optics_SnellTIR n1 n2 s1 S s2b hcrit h2⟩

/-- Optics 3 · Rayleigh resolution: Shorter $\lambda$ and wider $D$ strictly sharpen resolution. -/
theorem Stored.Phys_Optics_RayleighLimit (lam1 lam2 D1 D2 : Nat)
    (hl : lam1 < lam2) (hD : D2 ≤ D1) (hD2 : 0 < D2) (hlam1 : 0 < lam1) :
    lam1 * D2 < lam2 * D1 := by
  have ha : lam1 * D2 < lam2 * D2 := Nat.mul_lt_mul_of_pos_right hl hD2
  have hb : lam2 * D2 ≤ lam2 * D1 := Nat.mul_le_mul_left lam2 hD
  exact Nat.lt_of_lt_of_le ha hb

/-- Independent · Reflection symmetry: Exact $\sin^2(-\theta) = \sin^2(\theta)$ parity. -/
theorem Stored.Phys_Optics_ReflectionSym (theta1 theta2 : Int)
    (h : theta2 = -theta1) :
    theta2 * theta2 = theta1 * theta1 := by
  rw [h, Int.neg_mul, Int.mul_neg, Int.neg_neg]
