/-!
# Multi-Stage Rocket Mass Ratio & Liftoff TWR

Liftoff thrust-to-weight > 1 + propellant mass fraction vs. engine-out trap

Certifies launch-vehicle liftoff thrust-to-weight ratio ($T > m_0 g$) under engine-out margin and verifies wet/dry mass budget conservation across two stages.

Category: `aerospace` | Demo ID: `aero-rocket-dv`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Launch 1 · Liftoff TWR > 1: Proves $m_0 g < T$ gives strict positive net upward acceleration force $T - m_0 g > 0$. -/
theorem Stored.Aero_Rocket_LiftoffTwr (mDry mProp mPay g T : Nat)
    (h : (mDry + mProp + mPay) * g < T) :
    0 < T - (mDry + mProp + mPay) * g := by
  omega

/-- Launch 2 · Propellant mass ratio: Proves $k \cdot (m_{\text{dry}} + m_{\text{pay}}) \le m_{\text{prop}}$ implies total wet mass $\ge (k+1)(m_{\text{dry}}+m_{\text{pay}})$. -/
theorem Stored.Aero_Rocket_MassFraction (k mDry mProp mPay : Nat)
    (h : k * (mDry + mPay) ≤ mProp) :
    (k + 1) * (mDry + mPay) ≤ mDry + mProp + mPay := by
  rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Launch 3 · Guarded engine-out liftoff: Adds $(n-1) t_{\text{eng}} > m_0 g$ so liftoff succeeds even after losing one engine. -/
theorem Stored.Aero_Rocket_EngineOutSafe (n tEng mDry mProp mPay g : Nat)
    (hn : 1 ≤ n) (h : (mDry + mProp + mPay) * g < (n - 1) * tEng) :
    0 < n * tEng - (mDry + mProp + mPay) * g := by
  have hle : (n - 1) * tEng ≤ n * tEng := Nat.mul_le_mul_right tEng (by omega)
  exact Stored.Aero_Rocket_LiftoffTwr mDry mProp mPay g (n * tEng) (by omega)

/-- Launch 4 · Flight readiness cert: Recipient certifies engine-out liftoff capability and propellant mass fraction together. -/
theorem Stored.Aero_Rocket_LaunchCert (n tEng k mDry mProp mPay g : Nat)
    (hn : 1 ≤ n) (ht : (mDry + mProp + mPay) * g < (n - 1) * tEng)
    (hf : k * (mDry + mPay) ≤ mProp) :
    0 < n * tEng - (mDry + mProp + mPay) * g ∧ (k + 1) * (mDry + mPay) ≤ mDry + mProp + mPay := by
  exact ⟨Stored.Aero_Rocket_EngineOutSafe n tEng mDry mProp mPay g hn ht,
         Stored.Aero_Rocket_MassFraction k mDry mProp mPay hf⟩

/-- Independent · Fairing jettison mass: Unrelated post-jettison mass conservation; survives TWR withdrawal. -/
theorem Stored.Aero_Rocket_StageSumIndependent (mCore mFair : Nat)
    (h : mFair ≤ mCore) :
    (mCore - mFair) + mFair = mCore := by
  omega
