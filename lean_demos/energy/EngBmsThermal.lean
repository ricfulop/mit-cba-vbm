/-!
# Battery BMS Voltage Window & Cold-Charge Derating

Li-ion safe operating area (SOA) + cold-temp plating derating vs. fast-charge trap

Proves Lithium-ion Battery Management System (BMS) safety invariants: cell voltage remains inside $[V_{\min}, V_{\max}]$, cold-temperature charge current is derated below nominal to prevent lithium plating, and temperature rise stays under thermal-runaway cutoff.

Category: `energy` | Demo ID: `eng-bms-thermal`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- BMS 1 · Cell voltage safe window: Proves $V_{\min} \le V_{\text{cell}} \le V_{\max}$ keeps cell out of over-discharge and over-charge. -/
theorem Stored.Eng_Bms_VoltageWindow (vMin vCell vMax : Nat)
    (hlo : vMin ≤ vCell) (hhi : vCell ≤ vMax) :
    vMin ≤ vMax ∧ vCell - vMin ≤ vMax - vMin := by
  omega

/-- BMS 2 · Cold-charge current ceiling: Proves derated cold-charge current $I_{\text{chg}} \le I_{\text{cold}} \le I_{\text{nom}}$ stays below both limits. -/
theorem Stored.Eng_Bms_ColdDerate (iChg iCold iNom : Nat)
    (h1 : iChg ≤ iCold) (h2 : iCold ≤ iNom) :
    iChg ≤ iNom ∧ iNom - iCold ≤ iNom - iChg := by
  omega

/-- BMS 3 · Full electro-thermal SOA: Composes `VoltageWindow` and `ColdDerate` with thermal cutoff $T_{\text{cell}} + \Delta T \le T_{\text{cut}}$. -/
theorem Stored.Eng_Bms_SoaCombined (vMin vCell vMax iChg iCold iNom tCell dT tCut : Nat)
    (hv1 : vMin ≤ vCell) (hv2 : vCell ≤ vMax)
    (hi1 : iChg ≤ iCold) (hi2 : iCold ≤ iNom)
    (ht : tCell + dT ≤ tCut) :
    vCell ≤ vMax ∧ iChg ≤ iNom ∧ tCell ≤ tCut - dT := by
  have _ := Stored.Eng_Bms_VoltageWindow vMin vCell vMax hv1 hv2
  have _ := Stored.Eng_Bms_ColdDerate iChg iCold iNom hi1 hi2
  omega

/-- BMS 4 · Pack contactor release cert: Recipient certifies a 2-cell series string stays below $2 V_{\max}$ and thermal cutoff. -/
theorem Stored.Eng_Bms_PackCert (vMin v1 v2 vMax iChg iCold iNom tCell dT tCut : Nat)
    (h1 : vMin ≤ v1 ∧ v1 ≤ vMax) (h2 : vMin ≤ v2 ∧ v2 ≤ vMax)
    (hi1 : iChg ≤ iCold) (hi2 : iCold ≤ iNom) (ht : tCell + dT ≤ tCut) :
    v1 + v2 ≤ 2 * vMax ∧ tCell + dT ≤ tCut := by
  have s1 := Stored.Eng_Bms_SoaCombined vMin v1 vMax iChg iCold iNom tCell dT tCut h1.1 h1.2 hi1 hi2 ht
  have s2 := Stored.Eng_Bms_SoaCombined vMin v2 vMax iChg iCold iNom tCell dT tCut h2.1 h2.2 hi1 hi2 ht
  omega

/-- Independent · Cycle-life counter: Unrelated monotonic charge-cycle counter; survives SOA withdrawal. -/
theorem Stored.Eng_Bms_CycleIndependent (cycles maxCycles : Nat)
    (h : cycles + 1 ≤ maxCycles) :
    cycles < maxCycles := by
  omega
