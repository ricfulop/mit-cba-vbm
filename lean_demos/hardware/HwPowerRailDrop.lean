/-!
# PDN IR-Drop & Decoupling Noise Margin

Static IR drop + dynamic droop ≤ V_margin + decap charge vs. static-only trap

Certifies chip power-delivery network (PDN) voltage rails stay above $V_{\min}$ under simultaneous DC IR drop and transient switching droop, rejecting designs that check DC drop alone.

Category: `hardware` | Demo ID: `hw-power-rail-drop`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- PDN 1 · Combined DC + transient droop: Proves $V_{\min} + I R + V_{\text{ac}} \le V_{\text{nom}}$ keeps rail voltage above $V_{\min}$. -/
theorem Stored.Hw_Pdn_TotalDroop (vnom vmin irDrop acDroop : Nat)
    (h : vmin + irDrop + acDroop ≤ vnom) :
    vmin ≤ vnom - (irDrop + acDroop) := by
  omega

/-- PDN 2 · Decoupling capacitor sizing: Proves $Q_{\text{step}} \le C_{\text{dec}} \cdot \Delta V_{\max}$ bounds transient charge droop. -/
theorem Stored.Hw_Pdn_DecapCharge (qStep cDec dvMax dvCap : Nat)
    (hq : qStep ≤ cDec * dvMax) (hdv : dvMax ≤ dvCap) :
    qStep ≤ cDec * dvCap := by
  exact Nat.le_trans hq (Nat.mul_le_mul_left cDec hdv)

/-- PDN 3 · Rail noise margin: Shows adding extra guardband $g$ leaves positive margin above $V_{\min}$. -/
theorem Stored.Hw_Pdn_VoltageGuard (vnom vmin irDrop acDroop g : Nat)
    (h : vmin + irDrop + acDroop + g ≤ vnom) :
    vmin + g ≤ vnom - (irDrop + acDroop) := by
  have _ := Stored.Hw_Pdn_TotalDroop vnom vmin irDrop acDroop (by omega)
  omega

/-- PDN 4 · Power integrity signoff: Recipient certifies rail voltage guardband and decoupling charge capacity together. -/
theorem Stored.Hw_Pdn_SignoffCert (vnom vmin irDrop acDroop g qStep cDec dvMax dvCap : Nat)
    (hv : vmin + irDrop + acDroop + g ≤ vnom)
    (hq : qStep ≤ cDec * dvMax) (hdv : dvMax ≤ dvCap) :
    vmin + g ≤ vnom - (irDrop + acDroop) ∧ qStep ≤ cDec * dvCap := by
  exact ⟨Stored.Hw_Pdn_VoltageGuard vnom vmin irDrop acDroop g hv,
         Stored.Hw_Pdn_DecapCharge qStep cDec dvMax dvCap hq hdv⟩

/-- Independent · VRM phase balance: Unrelated $k$-phase current sum identity; survives PDN-droop withdrawal. -/
theorem Stored.Hw_Pdn_PhaseCountIndependent (iPh : Nat) :
    iPh + iPh + iPh + iPh = 4 * iPh := by
  omega
