/-!
# Smart Infusion Pump Basal + Bolus Guardrail

Lockout-bounded PCA bolus count + total dose ceiling vs. missing-lockout overdose trap

Proves patient-controlled analgesia (PCA) infusion pumps cannot exceed the maximum hourly dose $D_{\max}$ when lockout intervals bound bolus count, blocking an unguarded bolus shortcut.

Category: `biomed` | Demo ID: `bio-infusion-pump`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Pump 1 · Lockout caps bolus count: Proves $n \cdot t_{\text{lock}} \le T$ and $T < (k + 1) t_{\text{lock}}$ imply $n \le k$. -/
theorem Stored.Bio_Pump_LockoutBound (n k tLock T : Nat)
    (ht : 0 < tLock) (h1 : n * tLock ≤ T) (h2 : T < (k + 1) * tLock) :
    n ≤ k := by
  have hlt : n * tLock < (k + 1) * tLock := Nat.lt_of_le_of_lt h1 h2
  have hn : n < k + 1 := Nat.lt_of_mul_lt_mul_right hlt
  omega

/-- Pump 2 · Basal + max bolus ceiling: Proves $r \cdot T + k \cdot d_b \le D_{\max}$ bounds every run with $n \le k$ boluses. -/
theorem Stored.Bio_Pump_DoseCeiling (r T n k db dMax : Nat)
    (hn : n ≤ k) (hcap : r * T + k * db ≤ dMax) :
    r * T + n * db ≤ dMax := by
  have hm := Nat.mul_le_mul_right db hn
  omega

/-- Pump 3 · End-to-end PCA safety: Composes `LockoutBound` and `DoseCeiling` to guarantee total delivered drug $\le D_{\max}$. -/
theorem Stored.Bio_Pump_PcaSafe (r T n k tLock db dMax : Nat)
    (ht : 0 < tLock) (h1 : n * tLock ≤ T) (h2 : T < (k + 1) * tLock)
    (hcap : r * T + k * db ≤ dMax) :
    r * T + n * db ≤ dMax := by
  have hn := Stored.Bio_Pump_LockoutBound n k tLock T ht h1 h2
  exact Stored.Bio_Pump_DoseCeiling r T n k db dMax hn hcap

/-- Pump 4 · Multi-hour shift certificate: Recipient lifts single-window PCA safety across two consecutive clinical windows. -/
theorem Stored.Bio_Pump_ShiftCert (r T n1 n2 k tLock db dMax : Nat)
    (ht : 0 < tLock) (h1 : n1 * tLock ≤ T) (h2 : n2 * tLock ≤ T)
    (hwin : T < (k + 1) * tLock) (hcap : r * T + k * db ≤ dMax) :
    (r * T + n1 * db) + (r * T + n2 * db) ≤ 2 * dMax := by
  have s1 := Stored.Bio_Pump_PcaSafe r T n1 k tLock db dMax ht h1 hwin hcap
  have s2 := Stored.Bio_Pump_PcaSafe r T n2 k tLock db dMax ht h2 hwin hcap
  omega

/-- Independent · Air-in-line alarm: Unrelated bubble-sensor halt flag; survives dosing-lockout withdrawal. -/
theorem Stored.Bio_Pump_AirSensorIndependent (bubble pumpRun : Bool)
    (hb : bubble = true) :
    ((!bubble) && pumpRun) = false := by
  subst hb; rfl
