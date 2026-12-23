/-!
# The Plausible Lie (Missing Hypotheses)

Two textbook-looking Nat claims fail live in Lean; corrected versions admit cleanly

Submits two seductive algebraic shortcuts missing boundary conditions ($k > 0$ and $b \le a$) directly to the Lean 4.36 kernel. Both are blocked at elaboration instead of being waved through in prose, then their repaired forms are verified and chained across models.

Category: `blind-spots` | Demo ID: `plausible-lie`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Fix 1 · Cancellation with 0 < k: Explicitly requires $0 < k$ so left-cancellation admits at `T0_KERNEL`. -/
theorem Stored.Fixed_CancelPos (a b k : Nat) (hk : 0 < k) (h : k * a = k * b) : a = b :=
  Nat.eq_of_mul_eq_mul_left hk h

/-- Fix 2 · Guarded subtraction + cancel: Recipient combines $b \le a$ with `Fixed_CancelPos` to prove $a = c$ cleanly. -/
theorem Stored.Fixed_SubCancelAndScale (a b c k : Nat) (hk : 0 < k) (hle : b ≤ a)
    (h : k * (a - b) + k * b = k * c) : a = c := by
  have hsum : k * ((a - b) + b) = k * c := by
    rw [Nat.mul_add]
    exact h
  rw [Nat.sub_add_cancel hle] at hsum
  exact Stored.Fixed_CancelPos a c k hk hsum
