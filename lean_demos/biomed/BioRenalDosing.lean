/-!
# Renal Clearance & Pediatric Weight-Band Dosing

Weight-based dose capped at adult max + CrCl scaling vs. uncapped weight trap

Proves weight-based pediatric dosing respects the hard adult maximum cap and scales monotonically down with impaired renal creatinine clearance (CrCl).

Category: `biomed` | Demo ID: `bio-renal-dosing`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Pharma 1 · Capped weight-based dose: Proves `min (w * mgPerKg) adultMax` never exceeds `adultMax` and never exceeds `w * mgPerKg`. -/
theorem Stored.Bio_Dose_PediatricCap (w mgPerKg adultMax : Nat) :
    min (w * mgPerKg) adultMax ≤ adultMax ∧ min (w * mgPerKg) adultMax ≤ w * mgPerKg := by
  exact ⟨Nat.min_le_right _ _, Nat.min_le_left _ _⟩

/-- Pharma 2 · Renal clearance derating: Proves when $\text{CrCl}_{\text{pat}} \le \text{CrCl}_{\text{ref}}$ and $D_{\text{adj}} \text{CrCl}_{\text{ref}} \le D_{\text{std}} \text{CrCl}_{\text{pat}}$, $D_{\text{adj}} \le D_{\text{std}}$. -/
theorem Stored.Bio_Dose_RenalScale (dAdj dStd crPat crRef : Nat)
    (href : 0 < crRef) (himp : crPat ≤ crRef) (hscale : dAdj * crRef ≤ dStd * crPat) :
    dAdj ≤ dStd := by
  have h1 : dStd * crPat ≤ dStd * crRef := Nat.mul_le_mul_left dStd himp
  exact Nat.le_of_mul_le_mul_right (Nat.le_trans hscale h1) href

/-- Pharma 3 · Renal + adult-cap bound: Composes `PediatricCap` and `RenalScale` so renal-adjusted dose also obeys the adult ceiling. -/
theorem Stored.Bio_Dose_CombinedSafe (w mgPerKg adultMax dAdj crPat crRef : Nat)
    (href : 0 < crRef) (himp : crPat ≤ crRef)
    (hscale : dAdj * crRef ≤ min (w * mgPerKg) adultMax * crPat) :
    dAdj ≤ adultMax := by
  have hcap := (Stored.Bio_Dose_PediatricCap w mgPerKg adultMax).1
  have hren := Stored.Bio_Dose_RenalScale dAdj (min (w * mgPerKg) adultMax) crPat crRef href himp hscale
  omega

/-- Pharma 4 · 24-hour regimen cert: Recipient certifies 4 daily doses stay under $4 \times D_{\text{adult}}$ after renal adjustment. -/
theorem Stored.Bio_Dose_DailyCert (w mgPerKg adultMax dAdj crPat crRef : Nat)
    (href : 0 < crRef) (himp : crPat ≤ crRef)
    (hscale : dAdj * crRef ≤ min (w * mgPerKg) adultMax * crPat) :
    4 * dAdj ≤ 4 * adultMax := by
  have h := Stored.Bio_Dose_CombinedSafe w mgPerKg adultMax dAdj crPat crRef href himp hscale
  omega

/-- Independent · Vial inventory ledger: Unrelated pharmacy stock subtraction identity; survives dosing withdrawal. -/
theorem Stored.Bio_Dose_LotCheckIndependent (stock used : Nat) (h : used ≤ stock) :
    (stock - used) + used = stock := by
  omega
