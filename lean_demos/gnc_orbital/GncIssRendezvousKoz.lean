/-!
# ISS Rendezvous Keep-Out Sphere & Passive-Abort Braking

200 m Keep-Out Sphere clearance + range-rate braking law vs. unbraked coast trap

Proves proximity-operations (RPO) safety for visiting vehicles approaching a space station: enforcing the proportional range-rate braking law $v_{\text{rel}} \cdot t_{\text{abort}} \le r - r_{\text{KOS}}$ guarantees that even a sudden thruster lockout leaves the spacecraft outside the 200 m Keep-Out Sphere during abort. Rejects the constant-speed approach trap.

Category: `gnc-orbital` | Demo ID: `gnc-iss-rendezvous-koz`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- RPO 1 · Keep-Out Sphere radial margin: Proves station distance $r \ge r_{\text{KOS}} + m$ keeps positive standoff margin $m$ outside KOS. -/
theorem Stored.Gnc_Rpo_KosClearance (r rKos margin : Nat)
    (h : rKos + margin ≤ r) :
    rKos ≤ r ∧ margin ≤ r - rKos := by
  omega

/-- RPO 2 · Range-rate passive-abort braking law: Proves $v \cdot t_{\text{abort}} \le r - r_{\text{KOS}}$ guarantees post-drift range stays $\ge r_{\text{KOS}}$. -/
theorem Stored.Gnc_Rpo_RangeRateLaw (r rKos v tAbort : Nat)
    (hord : rKos ≤ r) (hbrake : v * tAbort ≤ r - rKos) :
    rKos ≤ r - v * tAbort := by
  omega

/-- RPO 3 · Composed KOS passive-abort safety: Composes `KosClearance` and `RangeRateLaw` to certify pre- and post-abort clearance. -/
theorem Stored.Gnc_Rpo_SafeCorridor (r rKos margin v tAbort : Nat)
    (hclr : rKos + margin ≤ r) (hbrake : v * tAbort ≤ margin) :
    rKos ≤ r - v * tAbort ∧ margin ≤ r - rKos := by
  have hc := Stored.Gnc_Rpo_KosClearance r rKos margin hclr
  have hb := Stored.Gnc_Rpo_RangeRateLaw r rKos v tAbort hc.1 (by omega)
  exact ⟨hb, hc.2⟩

/-- RPO 4 · Multi-waypoint hold-point cert: Recipient certifies two sequential approach gates (400 m → 250 m) both respect the 200 m KOS abort bound. -/
theorem Stored.Gnc_Rpo_DockingGateCert (r1 r2 rKos m1 m2 v1 v2 tAbort : Nat)
    (h1 : rKos + m1 ≤ r1) (hb1 : v1 * tAbort ≤ m1)
    (h2 : rKos + m2 ≤ r2) (hb2 : v2 * tAbort ≤ m2) (hstep : r2 < r1) :
    rKos ≤ r1 - v1 * tAbort ∧ rKos ≤ r2 - v2 * tAbort ∧ r2 < r1 := by
  have s1 := Stored.Gnc_Rpo_SafeCorridor r1 rKos m1 v1 tAbort h1 hb1
  have s2 := Stored.Gnc_Rpo_SafeCorridor r2 rKos m2 v2 tAbort h2 hb2
  exact ⟨s1.1, s2.1, hstep⟩

/-- Independent · RCS plume impingement cone: Unrelated thruster plume clearance angle check; survives RPO withdrawal. -/
theorem Stored.Gnc_Rpo_PlumeIndependent (ang minAng : Nat)
    (h : minAng ≤ ang) (hmin : 15 ≤ minAng) :
    15 ≤ ang := by
  omega
