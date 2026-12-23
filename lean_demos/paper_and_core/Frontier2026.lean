/-!
# Lyapunov Contraction + Live Corpus

Proves discrete exponential decay & finite-time settling alongside live GigaLean hits

Pairs live GigaLean retrieval for Lyapunov formalizations with a 4-block discrete contraction certificate in Lean 4.36 Core: step halving, $2^n$ exponential decay, sublevel invariance, and finite-time settling to zero at $n = V(0) + 1$.

Category: `scale` | Demo ID: `frontier-2026`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Step 1 · Contraction keeps sublevel: Shows $2 V_1 \le V_0 \le B \implies V_1 \le V_0 \le B$. -/
theorem Stored.Lyap_StepHalves (v0 v1 B : Nat) (hdec : 2 * v1 ≤ v0) (hb : v0 ≤ B) :
    v1 ≤ v0 ∧ v1 ≤ B := by
  omega

/-- Step 2 · Exponential decay bound: Induction yields $2^n V(n) \le V(0)$ and $V(n) \le V(0)$. -/
theorem Stored.Lyap_IterDecay (v : Nat → Nat) (n : Nat)
    (hdec : ∀ k : Nat, 2 * v (k + 1) ≤ v k) :
    2 ^ n * v n ≤ v 0 ∧ v n ≤ v 0 := by
  induction n with
  | zero =>
    simp [Nat.pow_zero]
  | succ k ih =>
    have hstep := Stored.Lyap_StepHalves (v k) (v (k + 1)) (v 0) (hdec k) ih.2
    have hpow : 2 ^ (k + 1) * v (k + 1) = 2 ^ k * (2 * v (k + 1)) := by
      rw [Nat.pow_succ, Nat.mul_assoc]
    refine ⟨?_, hstep.2⟩
    rw [hpow]
    exact Nat.le_trans (Nat.mul_le_mul_left (2 ^ k) (hdec k)) ih.1

/-- Step 3 · Forward sublevel invariance: Proves $V(0) \le B \implies \forall n,\; V(n) \le B$. -/
theorem Stored.Lyap_InvariantSublevel (v : Nat → Nat) (B n : Nat)
    (hdec : ∀ k : Nat, 2 * v (k + 1) ≤ v k) (h0 : v 0 ≤ B) : v n ≤ B :=
  Nat.le_trans (Stored.Lyap_IterDecay v n hdec).2 h0

/-- Step 4 · Finite-time settling: Invokes `IterDecay` at $n = V(0) + 1$ to prove $V(n) = 0$. -/
theorem Stored.Lyap_FiniteTimeSettle (v : Nat → Nat)
    (hdec : ∀ k : Nat, 2 * v (k + 1) ≤ v k) : v (v 0 + 1) = 0 := by
  have hd := (Stored.Lyap_IterDecay v (v 0 + 1) hdec).1
  have hgrow : ∀ k : Nat, k < 2 ^ k := by
    intro k
    induction k with
    | zero => decide
    | succ j ih =>
      rw [Nat.pow_succ]
      omega
  have hlt : v 0 < 2 ^ (v 0 + 1) := Nat.lt_trans (Nat.lt_succ_self (v 0)) (hgrow (v 0 + 1))
  cases hv : v (v 0 + 1) with
  | zero => rfl
  | succ m =>
    rw [hv] at hd
    have hge : 2 ^ (v 0 + 1) ≤ 2 ^ (v 0 + 1) * (m + 1) := by
      simpa [Nat.mul_one] using Nat.mul_le_mul_left (2 ^ (v 0 + 1)) (Nat.succ_pos m)
    omega
