/-!
# Actuarial Statutory Reserve & Catastrophe Solvency

150% Solvency II capital floor + post-catastrophe survival vs. unbuffered ruin trap

Proves Solvency II / NAIC risk-based capital invariants: maintaining a 150% Solvency Capital Requirement (SCR) ratio ($2 E_{\text{own}} \ge 3 \cdot \text{SCR}$) creates a strict 50% catastrophe shock buffer that keeps the insurer solvent above 100% SCR after a major loss.

Category: `zk-finance-rf` | Demo ID: `ins-solvency-ratio`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Solv 1 · 150% SCR yields 50% shock buffer: Proves $2 E_{\text{own}} \ge 3 \cdot \text{SCR}$ guarantees $2 (E_{\text{own}} - \text{SCR}) \ge \text{SCR}$. -/
theorem Stored.Ins_Solv_Buffer150 (eOwn scr : Nat)
    (h : 3 * scr ≤ 2 * eOwn) :
    scr ≤ eOwn ∧ scr ≤ 2 * (eOwn - scr) := by
  omega

/-- Solv 2 · Bounded cat loss preserves 100% SCR: Proves any catastrophe loss $2 L_{\text{cat}} \le \text{SCR}$ leaves post-shock funds $\ge \text{SCR}$. -/
theorem Stored.Ins_Solv_CatShock (eOwn scr lCat : Nat)
    (hbuf : scr ≤ 2 * (eOwn - scr)) (hcat : 2 * lCat ≤ scr) (hord : scr ≤ eOwn) :
    scr ≤ eOwn - lCat := by
  omega

/-- Solv 3 · Composed post-catastrophe solvency: Composes `Buffer150` and `CatShock` to prove 150% pre-shock capital guarantees post-shock solvency. -/
theorem Stored.Ins_Solv_PostCatSolvent (eOwn scr lCat : Nat)
    (h150 : 3 * scr ≤ 2 * eOwn) (hcat : 2 * lCat ≤ scr) :
    scr ≤ eOwn - lCat ∧ lCat ≤ eOwn := by
  have hb := Stored.Ins_Solv_Buffer150 eOwn scr h150
  have hs := Stored.Ins_Solv_CatShock eOwn scr lCat hb.2 hcat hb.1
  omega

/-- Solv 4 · Actuarial capital adequacy cert: Recipient certifies post-catastrophe capital also exceeds Minimum Capital Requirement (MCR ≤ SCR). -/
theorem Stored.Ins_Solv_ActuaryCert (eOwn scr mcr lCat : Nat)
    (h150 : 3 * scr ≤ 2 * eOwn) (hcat : 2 * lCat ≤ scr) (hmcr : 4 * mcr ≤ scr) :
    4 * mcr ≤ eOwn - lCat ∧ scr ≤ eOwn - lCat := by
  have hp := Stored.Ins_Solv_PostCatSolvent eOwn scr lCat h150 hcat
  omega

/-- Independent · Claims reserve identity: Unrelated paid + IBNR reserve total check; survives solvency withdrawal. -/
theorem Stored.Ins_Solv_ClaimsIndependent (paid ibnr total : Nat)
    (h : paid + ibnr = total) :
    paid ≤ total ∧ ibnr ≤ total := by
  omega
