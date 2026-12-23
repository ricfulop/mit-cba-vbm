/-!
# Grid N−1 Contingency & Spinning Reserve

Surviving loss of the largest generator vs. unbacked nameplate capacity trap

Proves NERC N−1 grid security: even if the single largest generating unit trips offline at peak load, remaining online capacity plus spinning reserve meets demand. Rejects the blackout trap that assumes total nameplate generation ≥ peak load guarantees N−1 survival.

Category: `energy` | Demo ID: `eng-grid-n1`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Grid 1 · Spinning reserve ≥ largest unit: Proves $R_{\text{spin}} \ge G_{\max}$ absorbs the sudden loss of the single largest generator. -/
theorem Stored.Eng_Grid_ReserveCoversLargest (gTot gMax rSpin : Nat)
    (hmax : gMax ≤ gTot) (hres : gMax ≤ rSpin) :
    gTot ≤ (gTot - gMax) + rSpin := by
  omega

/-- Grid 2 · Normal peak adequacy: Proves normal dispatch covers peak demand plus frequency regulation headroom $M_{\text{reg}}$. -/
theorem Stored.Eng_Grid_PeakAdequacy (gTot loadPeak mReg : Nat)
    (h : loadPeak + mReg ≤ gTot) :
    loadPeak ≤ gTot ∧ mReg ≤ gTot - loadPeak := by
  omega

/-- Grid 3 · Composed N−1 survival: Composes `ReserveCoversLargest` and `PeakAdequacy` into full N−1 contingency security. -/
theorem Stored.Eng_Grid_N1Secure (gTot gMax rSpin loadPeak mReg : Nat)
    (hmax : gMax ≤ gTot) (hres : gMax ≤ rSpin) (hpeak : loadPeak + mReg ≤ gTot) :
    loadPeak + mReg ≤ (gTot - gMax) + rSpin := by
  have h1 := Stored.Eng_Grid_ReserveCoversLargest gTot gMax rSpin hmax hres
  have _ := Stored.Eng_Grid_PeakAdequacy gTot loadPeak mReg hpeak
  omega

/-- Grid 4 · ISO dispatch certificate: Recipient certifies both N−1 demand coverage and positive post-trip headroom. -/
theorem Stored.Eng_Grid_DispatchCert (gTot gMax rSpin loadPeak mReg : Nat)
    (hmax : gMax ≤ gTot) (hres : gMax ≤ rSpin) (hpeak : loadPeak + mReg ≤ gTot) (hreg : 0 < mReg) :
    loadPeak < (gTot - gMax) + rSpin := by
  have h := Stored.Eng_Grid_N1Secure gTot gMax rSpin loadPeak mReg hmax hres hpeak
  omega

/-- Independent · 60 Hz deadband: Unrelated frequency deadband enclosure (59.95–60.05 Hz in mHz); survives reserve withdrawal. -/
theorem Stored.Eng_Grid_FreqBandIndependent (fMhz : Nat)
    (hlo : 59950 ≤ fMhz) (hhi : fMhz ≤ 60050) :
    fMhz - 59950 ≤ 100 := by
  omega
