/-!
# Wing Load Factor & Structural Gust Envelope

Maneuver + gust load ≤ n_limit and 1.5× FAA ultimate factor vs. gust-omission trap

Proves aircraft wing load factor remains inside both FAA limit-load ($n_{\text{limit}}$) and $1.5\times$ ultimate-load ($2 n_{\text{ult}} \ge 3 n_{\text{limit}}$) envelopes under gusts.

Category: `aerospace` | Demo ID: `aero-wing-load`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Airframe 1 · Combined maneuver + gust: Proves $n_{\text{man}} + \Delta n_{\text{gust}} \le n_{\text{lim}}$ bounds maneuver and gust loads. -/
theorem Stored.Aero_Wing_LimitSum (nMan dGust nLim : Nat)
    (h : nMan + dGust ≤ nLim) :
    nMan ≤ nLim ∧ dGust ≤ nLim := by
  omega

/-- Airframe 2 · 1.5× FAA ultimate factor: Proves $3 n_{\text{lim}} \le 2 n_{\text{ult}}$ implies strict ultimate margin whenever $n_{\text{lim}} > 0$. -/
theorem Stored.Aero_Wing_FaaUltimate (nLim nUlt : Nat)
    (hpos : 0 < nLim) (hfaa : 3 * nLim ≤ 2 * nUlt) :
    nLim < nUlt := by
  omega

/-- Airframe 3 · Combined load vs. ultimate: Composes `LimitSum` and `FaaUltimate` to prove $3(n_{\text{man}} + \Delta n_{\text{gust}}) \le 2 n_{\text{ult}}$. -/
theorem Stored.Aero_Wing_UltimateClear (nMan dGust nLim nUlt : Nat)
    (hpos : 0 < nLim) (hl : nMan + dGust ≤ nLim) (hfaa : 3 * nLim ≤ 2 * nUlt) :
    3 * (nMan + dGust) ≤ 2 * nUlt ∧ nMan + dGust < nUlt := by
  have _ := Stored.Aero_Wing_LimitSum nMan dGust nLim hl
  have hu := Stored.Aero_Wing_FaaUltimate nLim nUlt hpos hfaa
  omega

/-- Airframe 4 · V-n envelope certificate: Recipient certifies combined gust load stays strictly below ultimate failure. -/
theorem Stored.Aero_Wing_Cert (nMan dGust nLim nUlt : Nat)
    (hpos : 0 < nLim) (hl : nMan + dGust ≤ nLim) (hfaa : 3 * nLim ≤ 2 * nUlt) :
    nMan + dGust ≤ nLim ∧ nMan + dGust < nUlt := by
  have hc := Stored.Aero_Wing_UltimateClear nMan dGust nLim nUlt hpos hl hfaa
  omega

/-- Independent · Wing-tank symmetry: Unrelated left/right fuel tank balance identity; survives load-limit withdrawal. -/
theorem Stored.Aero_Wing_FuelTankIndependent (fL fR : Nat) (h : fL = fR) :
    fL + fR = 2 * fL := by
  omega
