/-!
# Formal Withdrawal Contract

Check the paper's Withdrawal.lean safety & maximality theorems live

Kernel-verifies the core authorization contract from results/lifecycle/Withdrawal.lean (closed_path → withdrawal → keep_greatest) as three chained Lean 4.36 theorems across Fable 5.2, Neon, and Astra 6.3, showing that dependency-closed survival is both safe and maximal.

Category: `paper` | Demo ID: `withdrawal-contract`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

universe u

/-- Contract 1 · Local closure propagates: Proves local dependency closure implies reachability closure along any finite path. -/
theorem Stored.Vbm_ClosedPath {Version : Type u}
    (uses : Version → Version → Prop) (eligible : Version → Prop)
    (hc : ∀ {a b : Version}, eligible a → uses a b → eligible b)
    {x y : Version}
    (hpath : ∀ (Q : Version → Version → Prop),
      (∀ v, Q v v) → (∀ {a b c}, uses a b → Q b c → Q a c) → Q x y)
    (hx : eligible x) : eligible y := by
  exact hpath (fun a b => eligible a → eligible b)
    (fun _ ha => ha)
    (fun edge step ha => step (hc ha edge))
    hx

/-- Contract 2 · Withdrawal safety: Invokes ClosedPath to prove any closed eligible set disjoint from retired avoids retired transitively. -/
theorem Stored.Vbm_WithdrawalSafety {Version : Type u}
    (uses : Version → Version → Prop) (eligible retired : Version → Prop)
    (hc : ∀ {a b : Version}, eligible a → uses a b → eligible b)
    (disjoint : ∀ v, eligible v → ¬ retired v)
    {x : Version} (hx : eligible x) :
    ∀ y,
      (∀ (Q : Version → Version → Prop),
        (∀ v, Q v v) → (∀ {a b c}, uses a b → Q b c → Q a c) → Q x y) →
      ¬ retired y := by
  intro y hpath
  exact disjoint y (Stored.Vbm_ClosedPath uses eligible hc hpath hx)

/-- Contract 3 · Maximality of survivors: Invokes WithdrawalSafety to prove every valid closed subset lies inside Keep old retired. -/
theorem Stored.Vbm_KeepGreatest {Version : Type u}
    (uses : Version → Version → Prop) (old eligible retired : Version → Prop)
    (subset : ∀ v, eligible v → old v)
    (hc : ∀ {a b : Version}, eligible a → uses a b → eligible b)
    (disjoint : ∀ v, eligible v → ¬ retired v)
    {x : Version} (hx : eligible x) :
    old x ∧ ∀ y,
      (∀ (Q : Version → Version → Prop),
        (∀ v, Q v v) → (∀ {a b c}, uses a b → Q b c → Q a c) → Q x y) →
      ¬ retired y := by
  exact ⟨subset x hx, Stored.Vbm_WithdrawalSafety uses eligible retired hc disjoint hx⟩
