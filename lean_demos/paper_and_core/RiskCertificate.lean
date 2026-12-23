/-!
# Cryptographic Risk & Solvency Audit

150% margin, 20% crash haircut, partial liquidation — HMAC-signed .olean certificate

Certifies a clearinghouse solvency invariant under 150% initial margin ($3D \le 2C$), a 20% collateral stress haircut ($4C \le 5S$), and partial liquidation ($2\,\text{seize} \le 3\,\text{repay}$), backed by HMAC-signed `.olean` receipts. Use **What-If Edit** on `Risk_InitialMargin` to test weakening 150% → 100%.

Category: `killer-apps` | Demo ID: `risk-certificate`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Audit 1 · 150% initial margin: Proves $0 < D \land 3D \le 2C \implies D < C$. -/
theorem Stored.Risk_InitialMargin (debt coll : Nat)
    (hpos : 0 < debt) (hm : 3 * debt ≤ 2 * coll) : debt < coll := by
  omega

/-- Audit 2 · 20% stress haircut: Composes $3D \le 2C$ and $4C \le 5S$ into $6D \le 5S$. -/
theorem Stored.Risk_HaircutBound (debt coll stress : Nat)
    (hm : 3 * debt ≤ 2 * coll) (hc : 4 * coll ≤ 5 * stress) : 6 * debt ≤ 5 * stress := by
  omega

/-- Audit 3 · Stress solvency: Combines `InitialMargin` and `HaircutBound`: $D < S \land D < C$. -/
theorem Stored.Risk_StressSolvent (debt coll stress : Nat)
    (hpos : 0 < debt) (hm : 3 * debt ≤ 2 * coll) (hc : 4 * coll ≤ 5 * stress) :
    debt < stress ∧ debt < coll := by
  have hinit := Stored.Risk_InitialMargin debt coll hpos hm
  have h6 := Stored.Risk_HaircutBound debt coll stress hm hc
  clear hm hc
  exact ⟨by omega, hinit⟩

/-- Audit 4 · Liquidation ratio: Proves partial liquidation preserves $3(D-r) \le 2(C-s)$. -/
theorem Stored.Risk_PartialLiqSafe (debt coll repay seize : Nat)
    (hpos : 0 < debt) (hm : 3 * debt ≤ 2 * coll)
    (hrep : repay ≤ debt) (hsz : seize ≤ coll) (hliq : 2 * seize ≤ 3 * repay) :
    3 * (debt - repay) ≤ 2 * (coll - seize) ∧ debt < coll := by
  have hinit := Stored.Risk_InitialMargin debt coll hpos hm
  exact ⟨by omega, hinit⟩

/-- Audit 5 · Clearinghouse cert: Top-level receipt joining stress solvency and liquidation safety. -/
theorem Stored.Risk_ClearinghouseSolvency (debt coll stress repay seize : Nat)
    (hpos : 0 < debt) (hm : 3 * debt ≤ 2 * coll) (hc : 4 * coll ≤ 5 * stress)
    (hrep : repay ≤ debt) (hsz : seize ≤ coll) (hliq : 2 * seize ≤ 3 * repay) :
    debt < stress ∧ 3 * (debt - repay) ≤ 2 * (coll - seize) :=
  ⟨(Stored.Risk_StressSolvent debt coll stress hpos hm hc).1,
   (Stored.Risk_PartialLiqSafe debt coll repay seize hpos hm hrep hsz hliq).1⟩

/-- Independent · Fee reconciliation: Unrelated fee identity $(N-f)+f=N$; survives margin surgery. -/
theorem Stored.Risk_FeeCapIndependent (notional fee : Nat)
    (h : fee ≤ notional) : (notional - fee) + fee = notional := by
  omega
