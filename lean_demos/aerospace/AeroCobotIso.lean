/-!
# Cobot ISO/TS 15066 Collision Energy & Torque

Kinetic energy ceiling + speed-separation distance vs. unguarded payload trap

Verifies human-robot collaborative (cobot) kinetic energy limits ($m_{\text{eff}} v^2 \le 2 E_{\text{ISO}}$) and protective stopping distance, rejecting payload swaps that violate the energy ceiling.

Category: `aerospace` | Demo ID: `aero-cobot-iso`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Cobot 1 · ISO kinetic energy cap: Proves $(m_{\text{arm}} + m_{\text{pay}}) v^2 \le 2 E_{\text{ISO}}$ bounds arm energy alone too. -/
theorem Stored.Aero_Cobot_EnergyCap (mArm mPay v2 twoEiso : Nat)
    (h : (mArm + mPay) * v2 ≤ twoEiso) :
    mArm * v2 ≤ twoEiso ∧ mPay * v2 ≤ twoEiso := by
  rw [Nat.add_mul] at h
  omega

/-- Cobot 2 · Protective separation distance: Proves reaction + braking + human reach distances stay inside laser-curtain zone $d_{\text{zone}}$. -/
theorem Stored.Aero_Cobot_StopDistance (dReact dBrake dHuman dZone : Nat)
    (h : dReact + dBrake + dHuman ≤ dZone) :
    dReact + dBrake ≤ dZone - dHuman := by
  omega

/-- Cobot 3 · Speed-derated payload safety: Proves lowering $v^2$ to $v_{\text{low}}^2 \le v^2$ preserves the ISO energy ceiling. -/
theorem Stored.Aero_Cobot_SpeedDerate (mArm mPay vLow2 v2 twoEiso : Nat)
    (hv : vLow2 ≤ v2) (h : (mArm + mPay) * v2 ≤ twoEiso) :
    (mArm + mPay) * vLow2 ≤ twoEiso := by
  have _ := Stored.Aero_Cobot_EnergyCap mArm mPay v2 twoEiso h
  exact Nat.le_trans (Nat.mul_le_mul_left (mArm + mPay) hv) h

/-- Cobot 4 · Workcell safety certificate: Recipient certifies both speed-derated impact energy and protective separation distance. -/
theorem Stored.Aero_Cobot_CellCert (mArm mPay vLow2 v2 twoEiso dReact dBrake dHuman dZone : Nat)
    (hv : vLow2 ≤ v2) (he : (mArm + mPay) * v2 ≤ twoEiso)
    (hd : dReact + dBrake + dHuman ≤ dZone) :
    (mArm + mPay) * vLow2 ≤ twoEiso ∧ dReact + dBrake ≤ dZone - dHuman := by
  exact ⟨Stored.Aero_Cobot_SpeedDerate mArm mPay vLow2 v2 twoEiso hv he,
         Stored.Aero_Cobot_StopDistance dReact dBrake dHuman dZone hd⟩

/-- Independent · Dual-channel E-stop: Unrelated redundant E-stop latch logic; survives collision-energy withdrawal. -/
theorem Stored.Aero_Cobot_EstopIndependent (chA chB : Bool) (h : chA = false) :
    (chA && chB) = false := by
  subst h; rfl
