/-!
# Carnot Efficiency Ceiling & Perpetual Motion Ban

First & Second Law bound for single and cascaded heat engines

Formalizes the cleared-denominator Carnot ceiling $W T_H \le Q_H (T_H - T_C)$, rejects a 100%-efficiency perpetual motion machine of the second kind, and composes two cascaded engines without losing the exact Carnot limit.

Category: `physics` | Demo ID: `phys-carnot-thermo`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Thermo 1 · First Law bounds: Energy conservation $W + Q_C = Q_H$ bounds work and exhaust. -/
theorem Stored.Phys_Carnot_FirstLaw (QH QC W : Nat)
    (h1 : W + QC = QH) :
    W ≤ QH ∧ QC ≤ QH := by
  omega

/-- Thermo 2 · Carnot ceiling: Proves $W T_H \le Q_H (T_H - T_C)$ from First & Second Laws. -/
theorem Stored.Phys_Carnot_EfficiencyCeiling (QH QC W TH TC : Nat)
    (h1 : W + QC = QH) (hcl : QH * TC ≤ QC * TH) :
    W * TH ≤ QH * (TH - TC) := by
  have hfl := Stored.Phys_Carnot_FirstLaw QH QC W h1
  by_cases hz : QH = 0
  · subst hz
    have hW : W = 0 := by omega
    subst hW
    simp
  · have htc : TC ≤ TH :=
      Nat.le_of_mul_le_mul_left (Nat.le_trans hcl (Nat.mul_le_mul_right TH hfl.2)) (Nat.pos_of_ne_zero hz)
    have hsum : W * TH + QC * TH = QH * TH := by
      rw [← Nat.add_mul, h1]
    have hdiff : QH * (TH - TC) + QH * TC = QH * TH := by
      rw [← Nat.mul_add, Nat.sub_add_cancel htc]
    omega

/-- Thermo 3 · Cascaded engine limit: Shows two stages via $T_M$ cannot exceed Carnot efficiency. -/
theorem Stored.Phys_Carnot_CascadeCeiling (QH QM QC W1 W2 TH TM TC : Nat)
    (h1 : W1 + QM = QH) (hc1 : QH * TM ≤ QM * TH)
    (h2 : W2 + QC = QM) (hc2 : QM * TC ≤ QC * TM)
    (hTM : 0 < TM) (hTH : 0 < TH) (hTC : TC ≤ TM) (hMT : TM ≤ TH) :
    (W1 + W2) * TH ≤ QH * (TH - TC) := by
  have hb1 : W1 * TH ≤ QH * (TH - TM) := Stored.Phys_Carnot_EfficiencyCeiling QH QM W1 TH TM h1 hc1
  have hb2 : W2 * TM ≤ QM * (TM - TC) := Stored.Phys_Carnot_EfficiencyCeiling QM QC W2 TM TC h2 hc2
  have hcl_tot : QH * TC ≤ QC * TH := by
    have ha : QH * TM * TC ≤ QM * TH * TC := Nat.mul_le_mul_right TC hc1
    have hb : QM * TC * TH ≤ QC * TM * TH := Nat.mul_le_mul_right TH hc2
    have hmul : (QH * TC) * TM ≤ (QC * TH) * TM := by
      calc (QH * TC) * TM = QH * TM * TC := by rw [Nat.mul_right_comm]
        _ ≤ QM * TH * TC := ha
        _ = QM * TC * TH := by rw [Nat.mul_right_comm]
        _ ≤ QC * TM * TH := hb
        _ = (QC * TH) * TM := by rw [Nat.mul_right_comm]
    exact Nat.le_of_mul_le_mul_right hmul hTM
  have hfl : (W1 + W2) + QC = QH := by omega
  exact Stored.Phys_Carnot_EfficiencyCeiling QH QC (W1 + W2) TH TC hfl hcl_tot

/-- Independent · Boyle's Law: Isothermal compression $P_1 V_1 = P_2 V_2 \implies P_2 > P_1$. -/
theorem Stored.Phys_Carnot_BoyleScaling (P1 V1 P2 V2 : Nat)
    (hboyle : P1 * V1 = P2 * V2) (hV : V2 < V1) (hP1 : 0 < P1) :
    P1 < P2 := by
  by_cases hle : P2 ≤ P1
  · have hbad : P2 * V2 < P1 * V1 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_right V2 hle) (Nat.mul_lt_mul_of_pos_left hV hP1)
    omega
  · omega
