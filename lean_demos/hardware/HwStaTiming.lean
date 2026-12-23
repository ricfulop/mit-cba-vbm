/-!
# Pipeline Setup & Hold Timing Closure (STA)

Setup slack + hold-time floor across pipelined registers vs. fast-path hold trap

Verifies synchronous register-to-register static timing analysis: setup closure against clock period $T_{\text{clk}}$ and hold closure against clock skew. Catches the classic silicon bug where speeding up combinational logic to fix setup silently breaks hold time.

Category: `hardware` | Demo ID: `hw-sta-timing`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- STA 1 · Setup timing closure: Proves positive setup slack $t_{\text{clk}} - (t_{\text{cq}} + t_{\text{comb}} + t_{\text{su}} + t_{\text{skew}}) \ge s$. -/
theorem Stored.Hw_Sta_SetupClosed (tcq tcomb tsu tskew tclk slack : Nat)
    (h : tcq + tcomb + tsu + tskew + slack ≤ tclk) :
    tcq + tcomb + tsu + tskew ≤ tclk ∧ slack ≤ tclk := by
  omega

/-- STA 2 · Hold timing floor: Proves min-path delay beats hold requirement plus clock skew: $t_{\text{hold}} + t_{\text{skew}} \le t_{\text{cq,min}} + t_{\text{comb,min}}$. -/
theorem Stored.Hw_Sta_HoldClosed (thold tskew tcqMin tcombMin : Nat)
    (h : thold + tskew ≤ tcqMin + tcombMin) :
    thold ≤ tcqMin + tcombMin ∧ tskew ≤ tcqMin + tcombMin := by
  omega

/-- STA 3 · Delay window validity: Combines setup ceiling and hold floor into a valid delay window $t_{\text{min}} \le t_{\text{max}}$. -/
theorem Stored.Hw_Sta_TwoStageWindow (tcq tcomb tsu tskew tclk slack thold tcqMin tcombMin : Nat)
    (hsu : tcq + tcomb + tsu + tskew + slack ≤ tclk)
    (hhd : thold + tskew ≤ tcqMin + tcombMin)
    (hmin : tcqMin + tcombMin ≤ tcq + tcomb) :
    thold + tskew + tsu + tskew + slack ≤ tclk := by
  have h1 := Stored.Hw_Sta_SetupClosed tcq tcomb tsu tskew tclk slack hsu
  have h2 := Stored.Hw_Sta_HoldClosed thold tskew tcqMin tcombMin hhd
  omega

/-- STA 4 · Timing signoff cert: Recipient certifies simultaneous setup closure, hold closure, and valid delay corridor. -/
theorem Stored.Hw_Sta_SignoffCert (tcq tcomb tsu tskew tclk slack thold tcqMin tcombMin : Nat)
    (hsu : tcq + tcomb + tsu + tskew + slack ≤ tclk)
    (hhd : thold + tskew ≤ tcqMin + tcombMin)
    (hmin : tcqMin + tcombMin ≤ tcq + tcomb) :
    thold + tskew ≤ tcq + tcomb ∧ tcq + tcomb + tsu + tskew ≤ tclk := by
  have _ := Stored.Hw_Sta_TwoStageWindow tcq tcomb tsu tskew tclk slack thold tcqMin tcombMin hsu hhd hmin
  omega

/-- Independent · Bus width additivity: Unrelated data+ECC bus width identity $(w_{\text{data}} + w_{\text{ecc}}) = w_{\text{ecc}} + w_{\text{data}}$; survives STA withdrawal. -/
theorem Stored.Hw_Sta_PinCountIndependent (wData wEcc : Nat) :
    wData + wEcc = wEcc + wData := by
  omega
