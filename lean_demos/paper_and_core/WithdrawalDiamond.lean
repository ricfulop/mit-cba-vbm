/-!
# Cascade Withdrawal Diamond

L → A, L → B, A & B → C, plus independent proof D — withdraw L live

Constructs the exact five-node dependency topology from Fig. 5A in the live session's IncrementalVbmStore with Lean 4.36 .olean artifacts and HMAC-SHA256 receipts. Withdraw Premise L afterward to watch A, B, and C cascade to WITHDRAWN while D survives — then probe the kernel to confirm L can no longer be cited.

Category: `paper` | Demo ID: `withdrawal-diamond`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Premise L · Base monotonicity step: Root premise used directly by Lemma A and Lemma B (and transitively by Theorem C). -/
theorem Stored.WithdrawDemo_PremiseL (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1 :=
  Nat.succ_le_succ h

/-- Lemma A · Shift by +2: Composes Premise L twice across model boundary (Fable → Neon). -/
theorem Stored.WithdrawDemo_LemmaA (a b : Nat) (h : a ≤ b) : a + 2 ≤ b + 2 :=
  Stored.WithdrawDemo_PremiseL (a + 1) (b + 1) (Stored.WithdrawDemo_PremiseL a b h)

/-- Lemma B · Shift by +3: Builds on Premise L across model boundary (Fable → Astra). -/
theorem Stored.WithdrawDemo_LemmaB (a b : Nat) (h : a ≤ b) : a + 3 ≤ b + 3 :=
  Nat.succ_le_succ (Nat.succ_le_succ (Stored.WithdrawDemo_PremiseL a b h))

/-- Theorem C · Combined bound (A + B): Joins Lemma A and Lemma B into a diamond dependency over Premise L. -/
theorem Stored.WithdrawDemo_TheoremC (a b : Nat) (h : a ≤ b) :
    (a + 2) + (a + 3) ≤ (b + 2) + (b + 3) :=
  Nat.add_le_add (Stored.WithdrawDemo_LemmaA a b h) (Stored.WithdrawDemo_LemmaB a b h)

/-- Proof D · Independent survivor: Zero dependencies on L, A, B, or C; remains active after withdrawing Premise L. -/
theorem Stored.WithdrawDemo_IndependentD (n : Nat) : n * 0 = 0 :=
  Nat.mul_zero n
