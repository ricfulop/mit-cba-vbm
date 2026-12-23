/-!
# Runway Stopping Distance & Wet-Braking Margin

Air + 1.5× wet rollout + margin ≤ L_runway vs. dry-runway dispatch trap

Proves aircraft landing distance with regulatory $1.5\times$ wet-runway braking factor and safety margin fits inside available runway length, blocking dry-only dispatch.

Category: `aerospace` | Demo ID: `aero-landing-runway`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Runway 1 · Wet braking expansion: Proves $2 d_{\text{wet}} = 3 d_{\text{dry}}$ implies $d_{\text{dry}} < d_{\text{wet}}$ whenever $d_{\text{dry}} > 0$. -/
theorem Stored.Aero_Runway_WetFactor (dDry dWet : Nat)
    (hpos : 0 < dDry) (hwet : 2 * dWet = 3 * dDry) :
    dDry < dWet := by
  omega

/-- Runway 2 · Full landing clearance: Proves $d_{\text{air}} + d_{\text{wet}} + m \le L$ leaves overrun margin $m$. -/
theorem Stored.Aero_Runway_TotalStop (dAir dWet margin L : Nat)
    (h : dAir + dWet + margin ≤ L) :
    margin ≤ L - (dAir + dWet) := by
  omega

/-- Runway 3 · Wet cert covers dry: Composes `WetFactor` and `TotalStop` to show wet-cleared runway automatically clears dry too. -/
theorem Stored.Aero_Runway_DryImplied (dAir dDry dWet margin L : Nat)
    (hpos : 0 < dDry) (hwet : 2 * dWet = 3 * dDry) (htot : dAir + dWet + margin ≤ L) :
    dAir + dDry + margin < L := by
  have h1 := Stored.Aero_Runway_WetFactor dDry dWet hpos hwet
  have _ := Stored.Aero_Runway_TotalStop dAir dWet margin L htot
  omega

/-- Runway 4 · All-weather dispatch cert: Recipient certifies both wet overrun margin and strict dry-weather surplus. -/
theorem Stored.Aero_Runway_DispatchCert (dAir dDry dWet margin L : Nat)
    (hpos : 0 < dDry) (hwet : 2 * dWet = 3 * dDry) (htot : dAir + dWet + margin ≤ L) :
    margin ≤ L - (dAir + dWet) ∧ dAir + dDry + margin < L := by
  exact ⟨Stored.Aero_Runway_TotalStop dAir dWet margin L htot,
         Stored.Aero_Runway_DryImplied dAir dDry dWet margin L hpos hwet htot⟩

/-- Independent · Baro QNH offset: Unrelated pressure-altitude offset cancellation; survives runway withdrawal. -/
theorem Stored.Aero_Runway_AltimeterIndependent (alt qnh : Int) :
    (alt + qnh) - qnh = alt := by
  omega
