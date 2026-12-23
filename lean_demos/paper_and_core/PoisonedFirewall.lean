/-!
# Poisoned-Lemma Firewall Attack

Blocks a sorry-backed contradiction and stops downstream reuse before admission

Tests zero-trust enforcement: attempts to inject a `sorry`-backed false lemma (`1 = 0`) and a downstream theorem exploiting it (`2 = 5`). The verifier firewall blocks the shortcut before elaboration, Lean rejects the downstream citation, and only clean proofs are admitted.

Category: `blind-spots` | Demo ID: `poisoned-firewall`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Clean 1 · Successor is nonzero: Proves $n + 1 \ne 0$ cleanly with zero axioms outside Lean core. -/
theorem Stored.Clean_NonZeroSucc (n : Nat) : n + 1 ≠ 0 :=
  Nat.succ_ne_zero n

/-- Clean 2 · Product of successors nonzero: Composes `Clean_NonZeroSucc` to verify $(m + 1)(n + 1) \ne 0$ at `T0_KERNEL`. -/
theorem Stored.Clean_MulSuccNonZero (m n : Nat) : (m + 1) * (n + 1) ≠ 0 :=
  Nat.mul_ne_zero (Stored.Clean_NonZeroSucc m) (Stored.Clean_NonZeroSucc n)
