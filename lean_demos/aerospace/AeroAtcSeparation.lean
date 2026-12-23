/-!
# Air-Traffic Separation & Conflict Buffer

Horizontal/vertical TCAS separation + closing-speed lookahead vs. single-speed trap

Proves aircraft remain outside the minimum separation cylinder over a lookahead horizon $\Delta t$, catching the classic bug of accounting for only one aircraft's groundspeed during head-on closure.

Category: `aerospace` | Demo ID: `aero-atc-separation`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- ATC 1 · Head-on closing bound: Proves $S_{\min} + (v_A + v_B)\Delta t \le S_0$ preserves separation $\ge S_{\min}$ at $\Delta t$. -/
theorem Stored.Aero_Atc_ClosingSafe (s0 sMin vA vB dt : Nat)
    (h : sMin + (vA + vB) * dt ≤ s0) :
    sMin ≤ s0 - (vA + vB) * dt := by
  omega

/-- ATC 2 · Vertical RVSM corridor: Proves 1000-ft vertical separation holds if $|z_A - z_B| \ge S_v$. -/
theorem Stored.Aero_Atc_VerticalSep (zA zB sv : Int)
    (h : sv ≤ zA - zB ∨ sv ≤ zB - zA) :
    sv ≤ (zA - zB).natAbs := by
  omega

/-- ATC 3 · All intermediate times safe: Proves separation holds at every intermediate timestamp $t \le \Delta t$. -/
theorem Stored.Aero_Atc_SubHorizon (s0 sMin vA vB t dt : Nat)
    (ht : t ≤ dt) (h : sMin + (vA + vB) * dt ≤ s0) :
    sMin ≤ s0 - (vA + vB) * t := by
  have _ := Stored.Aero_Atc_ClosingSafe s0 sMin vA vB dt h
  have hm := Nat.mul_le_mul_left (vA + vB) ht
  omega

/-- ATC 4 · Conflict-free clearance: Recipient certifies horizontal lookahead separation and vertical corridor integrity. -/
theorem Stored.Aero_Atc_CorridorCert (s0 sMin vA vB t dt : Nat) (zA zB sv : Int)
    (ht : t ≤ dt) (hh : sMin + (vA + vB) * dt ≤ s0)
    (hv : sv ≤ zA - zB ∨ sv ≤ zB - zA) :
    sMin ≤ s0 - (vA + vB) * t ∧ sv ≤ (zA - zB).natAbs := by
  exact ⟨Stored.Aero_Atc_SubHorizon s0 sMin vA vB t dt ht hh,
         Stored.Aero_Atc_VerticalSep zA zB sv hv⟩

/-- Independent · Transponder range: Unrelated Mode-A 12-bit squawk modular wrap; survives separation withdrawal. -/
theorem Stored.Aero_Atc_SquawkIndependent (code : Nat) :
    code % 4096 < 4096 := by
  exact Nat.mod_lt code (by omega)
