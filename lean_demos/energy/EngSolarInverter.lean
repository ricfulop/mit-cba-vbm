/-!
# Solar Inverter Clipping & Ramp-Rate Ceiling

DC/AC oversizing clip bound + IEEE 1547 ramp ceiling vs. cloud-transient trap

Proves grid-tied solar inverter safety: AC output is strictly clamped to rated nameplate capacity even at 1.3× DC/AC oversizing, and consecutive-interval power changes obey IEEE 1547 ramp-rate ceilings. Blocks the trap that assumes clamped output automatically limits ramp rates.

Category: `energy` | Demo ID: `eng-solar-inverter`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Solar 1 · Nameplate AC clipping bound: Proves $\min(P_{\text{dc}}, P_{\text{rated}}) \le P_{\text{rated}}$ and $\le P_{\text{dc}}$ for any DC oversizing. -/
theorem Stored.Eng_Sol_ClipBound (pDc pRated : Nat) :
    min pDc pRated ≤ pRated ∧ min pDc pRated ≤ pDc := by
  omega

/-- Solar 2 · Symmetric ramp-rate envelope: Proves $p_1 \le p_0 + R$ and $p_0 \le p_1 + R$ confine both up-ramps and cloud-drop down-ramps. -/
theorem Stored.Eng_Sol_RampEnvelope (p0 p1 rMax : Nat)
    (hup : p1 ≤ p0 + rMax) (hdn : p0 ≤ p1 + rMax) :
    p1 - p0 ≤ rMax ∧ p0 - p1 ≤ rMax := by
  omega

/-- Solar 3 · Clipped + ramp-limited step: Composes `ClipBound` and `RampEnvelope` to certify both capacity and ramp compliance. -/
theorem Stored.Eng_Sol_GridCodeSafe (pDc0 pDc1 pRated rMax : Nat)
    (hup : min pDc1 pRated ≤ min pDc0 pRated + rMax)
    (hdn : min pDc0 pRated ≤ min pDc1 pRated + rMax) :
    min pDc1 pRated ≤ pRated ∧
    min pDc1 pRated - min pDc0 pRated ≤ rMax ∧
    min pDc0 pRated - min pDc1 pRated ≤ rMax := by
  have hc := Stored.Eng_Sol_ClipBound pDc1 pRated
  have hr := Stored.Eng_Sol_RampEnvelope (min pDc0 pRated) (min pDc1 pRated) rMax hup hdn
  omega

/-- Solar 4 · Two-interval ramp cert: Recipient certifies 2-step cumulative ramp stays bounded by $2 R_{\max}$ and under $P_{\text{rated}}$. -/
theorem Stored.Eng_Sol_MultiStepCert (p0 p1 p2 pRated rMax : Nat)
    (h01 : min p1 pRated ≤ min p0 pRated + rMax)
    (h10 : min p0 pRated ≤ min p1 pRated + rMax)
    (h12 : min p2 pRated ≤ min p1 pRated + rMax)
    (h21 : min p1 pRated ≤ min p2 pRated + rMax) :
    min p2 pRated ≤ pRated ∧ min p2 pRated ≤ min p0 pRated + 2 * rMax := by
  have s1 := Stored.Eng_Sol_GridCodeSafe p0 p1 pRated rMax h01 h10
  have s2 := Stored.Eng_Sol_GridCodeSafe p1 p2 pRated rMax h12 h21
  omega

/-- Independent · Power-factor kVA headroom: Unrelated inverter apparent-power cap check; survives ramp withdrawal. -/
theorem Stored.Eng_Sol_PfIndependent (pReal qReact sCap : Nat)
    (h : pReal + qReact ≤ sCap) :
    pReal ≤ sCap ∧ qReact ≤ sCap := by
  omega
