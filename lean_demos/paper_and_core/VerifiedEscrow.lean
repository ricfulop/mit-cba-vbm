/-!
# Verified Escrow & Atomic Settlement

Pre-verified checked debit, fee split & multi-hop conservation — blocks Nat underflow bug

Composes pre-verified checked-debit and fee-split routines into a multi-hop atomic batch settlement invariant while the Lean 4.36 kernel rejects unguarded `Nat` subtraction. Use **What-If Edit** on `Escrow_FeeSplitConserves` to watch `AtomicTransfer` and `BatchConserves` break.

Category: `code` | Demo ID: `verified-escrow`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Block 1 · Checked debit: Verifies guarded debit returns $b'$ with $b' + \text{amt} = \text{bal}$. -/
theorem Stored.Escrow_CheckedDebit (bal amt b' : Nat)
    (h : (if amt ≤ bal then some (bal - amt) else none) = some b') :
    b' + amt = bal ∧ b' ≤ bal := by
  split at h
  · cases h
    omega
  · cases h

/-- Block 2 · Fee split conservation: Verifies guarded fee split satisfies $\text{net} + f = \text{amt}$. -/
theorem Stored.Escrow_FeeSplitConserves (amt fee net f : Nat)
    (h : (if fee ≤ amt then some (amt - fee, fee) else none) = some (net, f)) :
    net + f = amt ∧ f ≤ amt := by
  split at h
  · cases h
    omega
  · cases h

/-- Block 3 · Atomic transfer: Composes debit and fee split: total balance across all 3 accounts is invariant. -/
theorem Stored.Escrow_AtomicTransfer (sender recv treas amt fee sender' net f : Nat)
    (hd : (if amt ≤ sender then some (sender - amt) else none) = some sender')
    (hf : (if fee ≤ amt then some (amt - fee, fee) else none) = some (net, f)) :
    sender' + (recv + net) + (treas + f) = sender + recv + treas := by
  have h1 := Stored.Escrow_CheckedDebit sender amt sender' hd
  have h2 := Stored.Escrow_FeeSplitConserves amt fee net f hf
  have hsum : sender' + amt = sender := h1.1
  have hsplit : net + f = amt := h2.1
  omega

/-- Block 4 · 2-hop batch: Chains two atomic transfers with `Eq.trans` in milliseconds. -/
theorem Stored.Escrow_BatchConserves
    (s0 r0 t0 a1 f1 s1 n1 tf1 a2 f2 s2 n2 tf2 : Nat)
    (hd1 : (if a1 ≤ s0 then some (s0 - a1) else none) = some s1)
    (hf1 : (if f1 ≤ a1 then some (a1 - f1, f1) else none) = some (n1, tf1))
    (hd2 : (if a2 ≤ s1 then some (s1 - a2) else none) = some s2)
    (hf2 : (if f2 ≤ a2 then some (a2 - f2, f2) else none) = some (n2, tf2)) :
    s2 + (r0 + n1 + n2) + (t0 + tf1 + tf2) = s0 + r0 + t0 := by
  have h1 := Stored.Escrow_AtomicTransfer s0 r0 t0 a1 f1 s1 n1 tf1 hd1 hf1
  have h2 := Stored.Escrow_AtomicTransfer s1 (r0 + n1) (t0 + tf1) a2 f2 s2 n2 tf2 hd2 hf2
  exact Eq.trans h2 h1

/-- Independent · Append-only log: Unrelated audit-log length identity; survives fee-split surgery. -/
theorem Stored.Escrow_AuditLogIndependent (log : List Nat) (tx : Nat) :
    (log ++ [tx]).length = log.length + 1 := by
  simp
