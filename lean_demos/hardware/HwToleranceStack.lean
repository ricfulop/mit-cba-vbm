/-!
# Digital Fab Tolerance Stack-Up & Clearance

Worst-case shaft/bore fit + 3-part thermal stack vs. nominal-only interference trap

Certifies worst-case mechanical assembly clearance across CNC/3D-printed tolerances and thermal expansion. Blocks the classic manufacturing error of checking only nominal dimensions.

Category: `hardware` | Demo ID: `hw-tolerance-stack`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Fab 1 · Worst-case shaft/bore fit: Proves $d_s + \delta_s + c_{\min} \le d_b - \delta_b$ guarantees minimum clearance $c_{\min}$ at extremes. -/
theorem Stored.Hw_Tol_ShaftBoreFit (ds db ts tb cmin : Nat)
    (hb : tb ≤ db) (hfit : ds + ts + cmin ≤ db - tb) :
    ds + ts + cmin + tb ≤ db := by
  omega

/-- Fab 2 · 3-part stack envelope: Bounds worst-case length of three stacked parts inside enclosure $L_{\text{encl}}$. -/
theorem Stored.Hw_Tol_ThreePartStack (l1 l2 l3 t1 t2 t3 lencl : Nat)
    (h : (l1 + t1) + (l2 + t2) + (l3 + t3) ≤ lencl) :
    (l1 + l2 + l3) + (t1 + t2 + t3) ≤ lencl := by
  omega

/-- Fab 3 · Thermal growth margin: Adds thermal expansion $\Delta L_{\text{th}}$ to the 3-part worst-case stack. -/
theorem Stored.Hw_Tol_ThermalStack (l1 l2 l3 t1 t2 t3 dth lencl : Nat)
    (h : (l1 + t1) + (l2 + t2) + (l3 + t3) + dth ≤ lencl) :
    (l1 + l2 + l3) + (t1 + t2 + t3) + dth ≤ lencl := by
  have hbase := Stored.Hw_Tol_ThreePartStack l1 l2 l3 t1 t2 t3 lencl (by omega)
  omega

/-- Fab 4 · Assembly clearance cert: Recipient joins shaft/bore fit and thermal stack into a manufacturing signoff. -/
theorem Stored.Hw_Tol_AssemblyCert (ds db ts tb cmin l1 l2 l3 t1 t2 t3 dth lencl : Nat)
    (hb : tb ≤ db) (hfit : ds + ts + cmin ≤ db - tb)
    (hstk : (l1 + t1) + (l2 + t2) + (l3 + t3) + dth ≤ lencl) :
    ds + ts + tb ≤ db ∧ (l1 + l2 + l3) + dth ≤ lencl := by
  have h1 := Stored.Hw_Tol_ShaftBoreFit ds db ts tb cmin hb hfit
  have h2 := Stored.Hw_Tol_ThermalStack l1 l2 l3 t1 t2 t3 dth lencl hstk
  omega

/-- Independent · BOM weight sum: Unrelated sub-assembly mass associativity; survives fit-tolerance withdrawal. -/
theorem Stored.Hw_Tol_MassBalanceIndependent (m1 m2 m3 : Nat) :
    (m1 + m2) + m3 = m1 + (m2 + m3) := by
  omega
