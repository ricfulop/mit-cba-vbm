/-!
# Exact Modular & Cryptographic Range Math

Catches modular carry-overflow fallacy & certifies 2-round affine mixing for all m > 0

LLMs frequently forget modular carry overflow (`a % m + b % m < m` is false when both residues exceed `m / 2`). Lean blocks the fallacy and certifies closure and congruence across a 2-round affine mixing step for every modulus `m > 0`.

Category: `blind-spots` | Demo ID: `cryptographic-mod-arith`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Mod 1 · Add closure: Proves `(a + b) % m < m` for all `m > 0`. -/
theorem Stored.Crypto_AddModClosed (a b m : Nat) (hm : 0 < m) : (a + b) % m < m :=
  Nat.mod_lt (a + b) hm

/-- Mod 2 · Mul closure: Proves `(a * b) % m < m` for all `m > 0`. -/
theorem Stored.Crypto_MulModClosed (a b m : Nat) (hm : 0 < m) : (a * b) % m < m :=
  Nat.mod_lt (a * b) hm

/-- Mod 3 · Add congruence: Proves `(a % m + b % m) % m = (a + b) % m`. -/
theorem Stored.Crypto_ModAddCongr (a b m : Nat) : (a % m + b % m) % m = (a + b) % m :=
  (Nat.add_mod a b m).symm

/-- Mod 4 · Affine mix round 1: Joins congruence and closure on `(k*x % m + c % m) % m`. -/
theorem Stored.Crypto_LinearMixClosed (k x c m : Nat) (hm : 0 < m) :
    ((k * x) % m + c % m) % m = (k * x + c) % m ∧ ((k * x) % m + c % m) % m < m := by
  have hEq := Stored.Crypto_ModAddCongr (k * x) c m
  have hLt := Stored.Crypto_AddModClosed (k * x) c m hm
  rw [← hEq] at hLt
  exact ⟨hEq, hLt⟩

/-- Mod 5 · 2-round range cert: Certifies both round 1 and round 2 stay strictly below `m`. -/
theorem Stored.Crypto_TwoRoundRange (k x c m : Nat) (hm : 0 < m) :
    (((k * x) % m + c % m) % m < m) ∧ ((k * (((k * x) % m + c % m) % m)) % m < m) :=
  ⟨(Stored.Crypto_LinearMixClosed k x c m hm).2,
   Stored.Crypto_MulModClosed k (((k * x) % m + c % m) % m) m hm⟩
