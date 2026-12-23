/-!
# Reinsurance Loss-Layer Waterfall & Conservation

Exact retention + treaty layer + excess split vs. coverage-gap trap

Proves excess-of-loss (XoL) reinsurance treaty waterfall conservation: every dollar of insured loss is accounted for across primary retention, Layer 1 treaty, and upper excess with zero double payout and zero coverage gap. Rejects the trap that assumes Layer 1 cap alone covers extreme losses.

Category: `zk-finance-rf` | Demo ID: `ins-reinsurance-layers`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Treaty 1 · Retention bounded by attachment: Proves primary retention $\min(L, A)$ never exceeds attachment point $A$ or total loss $L$. -/
theorem Stored.Ins_Xol_RetentionCap (loss attach : Nat) :
    min loss attach ≤ attach ∧ min loss attach ≤ loss := by
  omega

/-- Treaty 2 · Layer 1 bounded by treaty limit: Proves Layer 1 recovery $\min(L - \min(L, A), C_1)$ never exceeds treaty limit $C_1$. -/
theorem Stored.Ins_Xol_Layer1Cap (loss attach limit1 : Nat) :
    min (loss - min loss attach) limit1 ≤ limit1 ∧
    min (loss - min loss attach) limit1 ≤ loss - min loss attach := by
  omega

/-- Treaty 3 · Three-tier loss conservation: Composes `RetentionCap` and `Layer1Cap` to prove retention + Layer 1 + excess = exact total loss $L$. -/
theorem Stored.Ins_Xol_WaterfallExact (loss attach limit1 : Nat) :
    let ret := min loss attach
    let lay1 := min (loss - ret) limit1
    let exc := loss - ret - lay1
    ret + lay1 + exc = loss ∧ ret ≤ attach ∧ lay1 ≤ limit1 := by
  have hr := Stored.Ins_Xol_RetentionCap loss attach
  have hl := Stored.Ins_Xol_Layer1Cap loss attach limit1
  omega

/-- Treaty 4 · Zero-gap treaty settlement cert: Recipient certifies that for any loss within $A + C_1$, upper excess is zero and payouts sum to $L$. -/
theorem Stored.Ins_Xol_TreatyCert (loss attach limit1 : Nat)
    (hcov : loss ≤ attach + limit1) :
    let ret := min loss attach
    let lay1 := min (loss - ret) limit1
    ret + lay1 = loss ∧ loss - ret - lay1 = 0 := by
  have hw := Stored.Ins_Xol_WaterfallExact loss attach limit1
  omega

/-- Independent · Ceded premium net-out: Unrelated gross-minus-ceded premium conservation; survives treaty withdrawal. -/
theorem Stored.Ins_Xol_PremIndependent (gross ceded : Nat) (h : ceded ≤ gross) :
    (gross - ceded) + ceded = gross := by
  omega
