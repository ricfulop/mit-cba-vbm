/-!
# Beam Bending & Buckling Factor of Safety

Yield FoS + Euler buckling margin + combined load vs. unfactored yield trap

Proves structural safety margins for yield stress and Euler buckling under integer-scaled safety factors, rejecting designs that pass static load but fail combined dynamic + safety-factor checks.

Category: `hardware` | Demo ID: `hw-structural-fos`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- MechE 1 · Yield Factor of Safety: Proves $F \cdot \sigma \le \sigma_y$ with $F \ge 2$ implies $\sigma + \sigma \le \sigma_y$. -/
theorem Stored.Hw_Struct_YieldFos (fos sigma yield : Nat)
    (hf : 2 ≤ fos) (h : fos * sigma ≤ yield) :
    sigma + sigma ≤ yield := by
  have h2 : 2 * sigma ≤ fos * sigma := Nat.mul_le_mul_right sigma hf
  omega

/-- MechE 2 · Buckling load margin: Proves $F \cdot P \le P_{\text{crit}}$ with $F \ge 1$ guarantees $P \le P_{\text{crit}}$ with positive slack. -/
theorem Stored.Hw_Struct_BucklingFos (fos P Pcrit : Nat)
    (hf : 2 ≤ fos) (hP : 0 < P) (h : fos * P ≤ Pcrit) :
    P < Pcrit := by
  have h2 : 2 * P ≤ fos * P := Nat.mul_le_mul_right P hf
  omega

/-- MechE 3 · Static + shock margin: Shows static + shock stress $\sigma_s + \sigma_d \le \sigma$ still fits under yield via `YieldFos`. -/
theorem Stored.Hw_Struct_CombinedLoad (fos sStatic sShock yield : Nat)
    (hf : 2 ≤ fos) (h : fos * (sStatic + sShock) ≤ yield) :
    sStatic + sShock + sStatic + sShock ≤ yield := by
  have h1 := Stored.Hw_Struct_YieldFos fos (sStatic + sShock) yield hf h
  omega

/-- MechE 4 · Structural release cert: Recipient certifies both combined yield safety and strict buckling margin. -/
theorem Stored.Hw_Struct_Cert (fos sStatic sShock yield P Pcrit : Nat)
    (hf : 2 ≤ fos) (hP : 0 < P)
    (hy : fos * (sStatic + sShock) ≤ yield) (hb : fos * P ≤ Pcrit) :
    sStatic + sShock ≤ yield ∧ P < Pcrit := by
  have h1 := Stored.Hw_Struct_CombinedLoad fos sStatic sShock yield hf hy
  have h2 := Stored.Hw_Struct_BucklingFos fos P Pcrit hf hP hb
  omega

/-- Independent · Bolt shear split: Unrelated symmetric bolt-pair identity; survives yield-limit withdrawal. -/
theorem Stored.Hw_Struct_FastenerCount (n : Nat) :
    n + n = 2 * n := by
  omega
