/-!
# Microfluidic Bubble Logic: Mass-Conserving Matter + Bit Gates

Dual AND/OR bubble conservation, hydrodynamic routing & toggle flip-flop parity (Prakash & Gershenfeld, Science 2007)

Manu Prakash & Neil Gershenfeld (*Science* 315, 2007; Prakash PhD 2008) showed that micro-bubbles in fluidic channels simultaneously carry **chemical payloads and logical bits**. This 5-step Lean 4 chain proves exact bubble conservation across the universal dual AND/OR junction, hydrodynamic resistance switching, multi-stage reagent volume conservation, and exact period-2 toggle flip-flop alternation.

Category: `cba-innovations` | Demo ID: `cba-microfluidic-bubble-logic`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Step 1 · Dual AND/OR junction exact bubble conservation: Proves the iconic Prakash–Gershenfeld AND/OR bubble gate preserves exact bubble count on all 4 Boolean input pairs: `bit(a) + bit(b) = bit(a && b) + bit(a || b)`. -/
theorem Stored.Cba_Bub_AndOrConserves (a b : Bool) :
    (if a then 1 else 0) + (if b then 1 else 0) =
    (if a && b then 1 else 0) + (if a || b then 1 else 0) := by
  cases a <;> cases b <;> rfl

/-- Step 2 · Hydrodynamic resistance switching inequality: Proves that when an occupying bubble raises branch resistance $R_{\text{occ}} > R_{\text{empty}} > 0$ under pressure drop $\Delta P > 0$, cleared-denominator flow $Q_{\text{empty}} > Q_{\text{occ}}$ routes the incoming bubble down the open path. -/
theorem Stored.Cba_Bub_HydroRouting (dP rEmpty rOcc : Nat)
    (hP : 0 < dP) (hR : rEmpty < rOcc) :
    dP * rEmpty < dP * rOcc := by
  exact Nat.mul_lt_mul_of_pos_left hR hP

/-- Step 3 · Femtoliter chemical payload conservation across gate: Proves total droplet reagent volume $(n_a + n_b) \cdot V_0$ entering the AND/OR junction equals total output volume across the two output channels. -/
theorem Stored.Cba_Bub_PayloadConserved (a b : Bool) (v0 : Nat) :
    ((if a then 1 else 0) + (if b then 1 else 0)) * v0 =
    ((if a && b then 1 else 0) + (if a || b then 1 else 0)) * v0 := by
  rw [Stored.Cba_Bub_AndOrConserves a b]

/-- Step 4 · Microfluidic toggle flip-flop exact period-2 oscillation: Proves a trapped-bubble toggle latch alternates state deterministically (`!!s = s`), realizing sequential memory and a fluidic ring oscillator. -/
theorem Stored.Cba_Bub_TogglePeriod2 (s : Bool) :
    (!(!s)) = s ∧ (!s) ≠ s := by
  cases s <;> decide

/-- Step 5 · End-to-end Bubble Logic matter-bit certificate: Composes exact AND/OR bubble conservation, hydrodynamic switching, reagent payload preservation, and flip-flop state memory. -/
theorem Stored.Cba_Bub_UniversalCert
    (a b s : Bool) (dP rEmpty rOcc v0 : Nat)
    (hP : 0 < dP) (hR : rEmpty < rOcc) :
    ((if a then 1 else 0) + (if b then 1 else 0)) * v0 =
      ((if a && b then 1 else 0) + (if a || b then 1 else 0)) * v0 ∧
    dP * rEmpty < dP * rOcc ∧
    (!(!s)) = s := by
  have hp := Stored.Cba_Bub_PayloadConserved a b v0
  have hr := Stored.Cba_Bub_HydroRouting dP rEmpty rOcc hP hR
  have ht := Stored.Cba_Bub_TogglePeriod2 s
  exact ⟨hp, hr, ht.1⟩
