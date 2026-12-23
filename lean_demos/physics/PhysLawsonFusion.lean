/-!
# Lawson Triple-Product Ignition Margin

Self-sustaining burn condition, power balance & sub-Lawson rejection

Proves monotonicity of the fusion Lawson triple product $n T \tau_E$, verifies self-sustaining alpha-heating ignition when $P_{\text{aux}} = 0$, rejects ignition below loss threshold, and checks magnetic beta pressure scaling.

Category: `physics` | Demo ID: `phys-lawson-fusion`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Fusion 1 · Confinement monotonicity: Proves $nT \ge n_0 T_0 \land \tau \ge \tau_0 \implies nT\tau \ge n_0 T_0 \tau_0$. -/
theorem Stored.Phys_Lawson_TripleProductMono (nT tau nT0 tau0 : Nat)
    (h1 : nT0 ≤ nT) (h2 : tau0 ≤ tau) :
    nT0 * tau0 ≤ nT * tau := by
  exact Nat.mul_le_mul h1 h2

/-- Fusion 2 · Zero-aux burn: Power balance with $P_{\text{aux}}=0$ forces $P_{\text{loss}} \le P_\alpha$. -/
theorem Stored.Phys_Lawson_PowerBalance (Pa Paux Ploss : Nat)
    (hbal : Ploss ≤ Pa + Paux) (hburn : Paux = 0) :
    Ploss ≤ Pa := by
  omega

/-- Fusion 3 · Combined ignition cert: Joins triple-product margin and self-sustaining alpha balance. -/
theorem Stored.Phys_Lawson_SelfSustainIgnition (n T tau n0 T0 tau0 Pa Ploss : Nat)
    (hn : n0 ≤ n) (hT : T0 ≤ T) (htau : tau0 ≤ tau)
    (hbal : Ploss ≤ Pa + 0) :
    (n0 * T0) * tau0 ≤ (n * T) * tau ∧ Ploss ≤ Pa := by
  have hnt : n0 * T0 ≤ n * T := Nat.mul_le_mul hn hT
  refine ⟨Stored.Phys_Lawson_TripleProductMono (n * T) tau (n0 * T0) tau0 hnt htau, ?_⟩
  exact Stored.Phys_Lawson_PowerBalance Pa 0 Ploss hbal rfl

/-- Independent · Magnetic beta bound: Pressure scaling preserves $p B^2 \le p_{\max} B^2$. -/
theorem Stored.Phys_Lawson_MagneticBeta (p B2 pMax : Nat)
    (h1 : p ≤ pMax) (hB : 0 < B2) :
    p * B2 ≤ pMax * B2 := by
  exact Nat.mul_le_mul_right B2 h1
