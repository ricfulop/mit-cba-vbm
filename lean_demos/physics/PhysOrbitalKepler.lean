/-!
# Virial Theorem, Escape Speed & Hohmann Transfer

Bound orbit negativity, Kepler T² ∝ a³ monotonicity & transfer bracketing

Proves virial binding energy $E = -K < 0$, escape-to-circular velocity relation $v_{\text{esc}}^2 = 2 v_{\text{circ}}^2$, cubic Kepler period monotonicity, strict Hohmann transfer ellipse period bracketing, and rejects claiming a virialized bound orbit has nonnegative total energy.

Category: `physics` | Demo ID: `phys-orbital-kepler`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Astro 1 · Escape speed ratio: Verifies $v_{\text{esc}}^2 = 2 v_{\text{circ}}^2$. -/
theorem Stored.Phys_Orbital_EscapeSq (vCircSq vEscSq : Nat)
    (h : vEscSq = 2 * vCircSq) :
    vCircSq ≤ vEscSq ∧ vEscSq = vCircSq + vCircSq := by
  omega

/-- Astro 2 · Virial binding energy: Shows $2K + U = 0 \land K > 0 \implies E = -K < 0$. -/
theorem Stored.Phys_Orbital_VirialBinding (K U : Int)
    (hK : 0 < K) (hvir : 2 * K + U = 0) :
    K + U = -K ∧ K + U < 0 := by
  omega

/-- Astro 3 · Kepler T² ∝ a³: Proves strict cubic monotonicity in semi-major axis. -/
theorem Stored.Phys_Orbital_KeplerPeriodMono (k a1 a2 : Nat)
    (hk : 0 < k) (h12 : a1 < a2) :
    k * (a1 * a1 * a1) < k * (a2 * a2 * a2) := by
  have h2 : a1 * a1 < a2 * a2 := by
    have ha := Nat.mul_le_mul (Nat.le_of_lt h12) (Nat.le_of_lt h12)
    by_cases h0 : a1 = 0
    · subst h0
      exact Nat.mul_pos h12 h12
    · exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left h12 (Nat.pos_of_ne_zero h0))
        (Nat.mul_le_mul_right a2 (Nat.le_of_lt h12))
  have h3 : a1 * a1 * a1 < a2 * a2 * a2 := by
    by_cases h0 : a1 = 0
    · subst h0
      exact Nat.mul_pos (Nat.mul_pos h12 h12) h12
    · exact Nat.lt_of_lt_of_le
        (Nat.mul_lt_mul_of_pos_left h12 (Nat.mul_pos (Nat.pos_of_ne_zero h0) (Nat.pos_of_ne_zero h0)))
        (Nat.mul_le_mul_right a2 (Nat.le_of_lt h2))
  exact Nat.mul_lt_mul_of_pos_left h3 hk

/-- Astro 4 · Hohmann period bracket: Strict ordering $T_1^2 < T_{\text{trans}}^2 < T_2^2$. -/
theorem Stored.Phys_Orbital_HohmannBracket (k r1 r2 at_ : Nat)
    (hk : 0 < k) (hr : r1 < r2) (hmid : 2 * at_ = r1 + r2) :
    k * (r1 * r1 * r1) < k * (at_ * at_ * at_) ∧
    k * (at_ * at_ * at_) < k * (r2 * r2 * r2) := by
  exact ⟨Stored.Phys_Orbital_KeplerPeriodMono k r1 at_ hk (by omega),
         Stored.Phys_Orbital_KeplerPeriodMono k at_ r2 hk (by omega)⟩
