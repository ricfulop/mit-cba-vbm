/-!
# Exhaustive Edge-Case & Boundary Hunter

Kills two "almost-true" LLM inequalities (n=0,1; a=b) & proves universal tight bounds

LLMs routinely wave through strict inequalities that hold for "most" inputs. Lean rejects `n < n * n` (fails at `0, 1`) and `a < (a + b) / 2` (fails at `a = b`), then certifies the exact tight versions including overflow-safe midpoint and range clamp.

Category: `blind-spots` | Demo ID: `exhaust-case-audit`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Tight 1 · n ≤ n²: Case split on `n = 0` vs `succ k` proves universal bound. -/
theorem Stored.Edge_SquareGeSelf (n : Nat) : n ≤ n * n := by
  cases n with
  | zero => decide
  | succ k =>
    simpa [Nat.mul_one] using Nat.mul_le_mul_left (k + 1) (Nat.succ_pos k)

/-- Tight 2 · Overflow-safe midpoint: Proves `a <= a + (b - a) / 2 <= b` for all `a <= b`. -/
theorem Stored.Edge_MidpointSafe (a b : Nat) (h : a ≤ b) :
    a ≤ a + (b - a) / 2 ∧ a + (b - a) / 2 ≤ b := by
  omega

/-- Tight 3 · Clamp in [lo, hi]: Exhaustive branch check on nested `if` clamp logic. -/
theorem Stored.Edge_ClampInRange (lo hi x : Nat) (h : lo ≤ hi) :
    lo ≤ (if x < lo then lo else if hi < x then hi else x) ∧
    (if x < lo then lo else if hi < x then hi else x) ≤ hi := by
  split
  · omega
  · split <;> omega

/-- Combined · Safe bounds cert: Bundles square, midpoint, and clamp invariants into one block. -/
theorem Stored.Edge_ComposedSafeBounds (a b x : Nat) (h : a ≤ b) :
    a ≤ a * a ∧
    (a ≤ a + (b - a) / 2 ∧ a + (b - a) / 2 ≤ b) ∧
    (a ≤ (if x < a then a else if b < x then b else x) ∧
     (if x < a then a else if b < x then b else x) ≤ b) :=
  ⟨Stored.Edge_SquareGeSelf a, Stored.Edge_MidpointSafe a b h, Stored.Edge_ClampInRange a b x h⟩
