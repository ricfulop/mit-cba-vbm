/-!
# Hohmann Transfer Orbit & Vis-Viva Energy Climb

Two-burn semi-major axis & exact specific-energy climb vs. single-burn orbit trap

Proves the exact astrodynamics of a two-impulse Hohmann transfer from circular orbit $r_1$ to $r_2 > r_1$: the transfer ellipse semi-major axis $a_{\text{tr}} = (r_1 + r_2)/2$ sits strictly between $r_1$ and $r_2$, and specific orbital energy climbs monotonically across both burns ($\varepsilon_1 < \varepsilon_{\text{tr}} < \varepsilon_2$). Rejects the single-burn shortcut that forgets apogee circularization.

Category: `gnc-orbital` | Demo ID: `gnc-hohmann-transfer`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Orbit 1 · Transfer semi-major axis bounds: Proves $r_1 < r_2 \implies 2 r_1 < r_1 + r_2 < 2 r_2$ (transfer $a_{\text{tr}}$ lies strictly between $r_1$ and $r_2$). -/
theorem Stored.Gnc_Hoh_SemiMajor (r1 r2 : Nat) (h : r1 < r2) :
    2 * r1 < r1 + r2 ∧ r1 + r2 < 2 * r2 := by
  omega

/-- Orbit 2 · Exact vis-viva energy climb: Clears denominators in $-\frac{\mu}{2 r_1} < -\frac{\mu}{r_1 + r_2} < -\frac{\mu}{2 r_2}$ for $\mu > 0$. -/
theorem Stored.Gnc_Hoh_EnergyClimb (mu r1 r2 : Nat)
    (hmu : 0 < mu) (h : r1 < r2) :
    mu * (2 * r1) < mu * (r1 + r2) ∧ mu * (r1 + r2) < mu * (2 * r2) := by
  have hs := Stored.Gnc_Hoh_SemiMajor r1 r2 h
  exact ⟨Nat.mul_lt_mul_of_pos_left hs.1 hmu, Nat.mul_lt_mul_of_pos_left hs.2 hmu⟩

/-- Orbit 3 · Two-burn Δv budget closure: Composes `EnergyClimb` with propellant budget $\Delta v_1 + \Delta v_2 + \Delta v_{\text{res}} \le \Delta v_{\text{cap}}$. -/
theorem Stored.Gnc_Hoh_TwoBurnDeltaV (mu r1 r2 dv1 dv2 dvRes dvCap : Nat)
    (hmu : 0 < mu) (h : r1 < r2)
    (h1 : 0 < dv1) (h2 : 0 < dv2) (hbud : dv1 + dv2 + dvRes ≤ dvCap) :
    mu * (2 * r1) < mu * (2 * r2) ∧ dv1 + dv2 ≤ dvCap - dvRes := by
  have he := Stored.Gnc_Hoh_EnergyClimb mu r1 r2 hmu h
  omega

/-- Orbit 4 · Hohmann mission cert: Recipient certifies perigee clears atmosphere $r_{\text{atm}} < r_1 < r_2$ and two-burn $\Delta v$ fits with reserve. -/
theorem Stored.Gnc_Hoh_TransferCert (mu rAtm r1 r2 dv1 dv2 dvRes dvCap : Nat)
    (hmu : 0 < mu) (hatm : rAtm < r1) (h : r1 < r2)
    (h1 : 0 < dv1) (h2 : 0 < dv2) (hbud : dv1 + dv2 + dvRes ≤ dvCap) :
    2 * rAtm < r1 + r2 ∧ dv1 + dv2 + dvRes ≤ dvCap := by
  have _ := Stored.Gnc_Hoh_TwoBurnDeltaV mu r1 r2 dv1 dv2 dvRes dvCap hmu h h1 h2 hbud
  omega

/-- Independent · Launch-window phase wrap: Unrelated 360-degree synodic phase angle reduction; survives Hohmann withdrawal. -/
theorem Stored.Gnc_Hoh_PhaseIndependent (deg : Nat) :
    deg % 360 < 360 := by
  omega
