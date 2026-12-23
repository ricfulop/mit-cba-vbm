/-!
# 10-Block AMM Invariant Tower

6-layer constant-product ($xy \le k$) tower across 3 models + mid-tower premise surgery

Builds a 10-theorem DeFi AMM safety tower in Lean 4.36 Core across Fable 5.2, Neon, and Astra 6.3 proving constant-product preservation, fee-adjusted quoting, two-hop no-drain safety, and LP share conservation. Withdraw mid-tower `Amm_QuoteFloorSafe` to retire exactly 6 dependent blocks while 4 survive.

Category: `killer-apps` | Demo ID: `amm-tower`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Layer 1 · Positive reserve product: Proves $x > 0, y > 0 \implies xy > 0$. -/
theorem Stored.Amm_ReservesPos (x y : Nat) (hx : 0 < x) (hy : 0 < y) : 0 < x * y :=
  Nat.mul_pos hx hy

/-- Layer 1 · Fee-net input bounds: For $f < \Delta x$, proves $0 < \Delta x - f \le \Delta x$. -/
theorem Stored.Amm_FeeNetLe (dx fee : Nat) (hfee : fee < dx) :
    0 < dx - fee ∧ dx - fee ≤ dx := by
  omega

/-- Layer 2 · Reserve growth monotonicity: Shows $(x + \Delta x) y > xy > 0$ using `ReservesPos`. -/
theorem Stored.Amm_MulMono (x y dx : Nat) (hx : 0 < x) (hy : 0 < y) (hdx : 0 < dx) :
    x * y < (x + dx) * y ∧ 0 < (x + dx) * y := by
  have hpos := Stored.Amm_ReservesPos x y hx hy
  have hlt : x < x + dx := Nat.lt_add_of_pos_right hdx
  have hmul : x * y < (x + dx) * y := Nat.mul_lt_mul_of_pos_right hlt hy
  exact ⟨hmul, Nat.lt_trans hpos hmul⟩

/-- Layer 2 · Constant-product quote bound: Key mid-tower lemma: $xy \le (x + \Delta x)(y - \Delta y)$. -/
theorem Stored.Amm_QuoteFloorSafe (x y dx dy : Nat)
    (hx : 0 < x) (hy : 0 < y) (hdy : dy ≤ y)
    (hquote : dy * (x + dx) ≤ dx * y) :
    x * y ≤ (x + dx) * (y - dy) ∧ 0 < (x + dx) * (y - dy) := by
  have hpos := Stored.Amm_ReservesPos x y hx hy
  have hexp : (x + dx) * (y - dy) + (x + dx) * dy = (x + dx) * y := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hdy]
  have hsum : (x + dx) * y = x * y + dx * y := Nat.add_mul x dx y
  have hcomm : (x + dx) * dy = dy * (x + dx) := Nat.mul_comm (x + dx) dy
  have hinv : x * y ≤ (x + dx) * (y - dy) := by omega
  exact ⟨hinv, Nat.lt_of_lt_of_le hpos hinv⟩

/-- Layer 3 · Fee-adjusted swap safety: Combines `FeeNetLe` and `QuoteFloorSafe` across models. -/
theorem Stored.Amm_FeeAdjustedQuote (x y dx fee dy : Nat)
    (hx : 0 < x) (hy : 0 < y) (hfee : fee < dx) (hdy : dy ≤ y)
    (hquote : dy * (x + (dx - fee)) ≤ (dx - fee) * y) :
    x * y ≤ (x + dx) * (y - dy) ∧ 0 < (x + dx) * (y - dy) := by
  have hf := Stored.Amm_FeeNetLe dx fee hfee
  have hbase := Stored.Amm_QuoteFloorSafe x y (dx - fee) dy hx hy hdy hquote
  have hmono : (x + (dx - fee)) * (y - dy) ≤ (x + dx) * (y - dy) :=
    Nat.mul_le_mul_right (y - dy) (Nat.add_le_add_left hf.2 x)
  have hinv : x * y ≤ (x + dx) * (y - dy) := Nat.le_trans hbase.1 hmono
  exact ⟨hinv, Nat.lt_of_lt_of_le hbase.2 hmono⟩

/-- Layer 3 · Single-hop no-drain: Guarantees reserve $y - \Delta y > 0$ after any safe swap. -/
theorem Stored.Amm_NoDrainSingle (x y dx dy : Nat)
    (hx : 0 < x) (hy : 0 < y) (hdy : dy ≤ y)
    (hquote : dy * (x + dx) ≤ dx * y) :
    0 < y - dy := by
  have hpos := Stored.Amm_ReservesPos x y hx hy
  have hs := Stored.Amm_QuoteFloorSafe x y dx dy hx hy hdy hquote
  have hgt : 0 < (x + dx) * (y - dy) := Nat.lt_of_lt_of_le hpos hs.1
  cases h : y - dy with
  | zero =>
    rw [h, Nat.mul_zero] at hgt
    omega
  | succ k =>
    exact Nat.succ_pos k

/-- Layer 4 · Two-hop invariant: Composes two fee-adjusted swaps keeping $xy$ non-decreasing. -/
theorem Stored.Amm_TwoHopInvariant (x y dx1 fee1 dy1 dx2 fee2 dy2 : Nat)
    (hx : 0 < x) (hy : 0 < y)
    (hf1 : fee1 < dx1) (hdy1 : dy1 ≤ y)
    (hq1 : dy1 * (x + (dx1 - fee1)) ≤ (dx1 - fee1) * y)
    (hf2 : fee2 < dx2) (hdy2 : dy2 ≤ y - dy1)
    (hq2 : dy2 * ((x + dx1) + (dx2 - fee2)) ≤ (dx2 - fee2) * (y - dy1)) :
    x * y ≤ (x + dx1 + dx2) * (y - dy1 - dy2) := by
  have h1 := Stored.Amm_FeeAdjustedQuote x y dx1 fee1 dy1 hx hy hf1 hdy1 hq1
  have hx1 : 0 < x + dx1 := Nat.add_pos_left hx dx1
  have hy1 : 0 < y - dy1 := by
    cases h : y - dy1 with
    | zero =>
      have hp := h1.2
      rw [h, Nat.mul_zero] at hp
      omega
    | succ k => exact Nat.succ_pos k
  have h2 := Stored.Amm_FeeAdjustedQuote (x + dx1) (y - dy1) dx2 fee2 dy2 hx1 hy1 hf2 hdy2 hq2
  exact Nat.le_trans h1.1 h2.1

/-- Layer 5 · Two-hop no-drain: Combines `TwoHopInvariant` and `NoDrainSingle` to prevent pool drain. -/
theorem Stored.Amm_NoDrainTwoHop (x y dx1 fee1 dy1 dx2 fee2 dy2 : Nat)
    (hx : 0 < x) (hy : 0 < y)
    (hf1 : fee1 < dx1) (hdy1 : dy1 ≤ y)
    (hq1 : dy1 * (x + (dx1 - fee1)) ≤ (dx1 - fee1) * y)
    (hf2 : fee2 < dx2) (hdy2 : dy2 ≤ y - dy1)
    (hq2 : dy2 * ((x + dx1) + (dx2 - fee2)) ≤ (dx2 - fee2) * (y - dy1)) :
    0 < x + dx1 + dx2 ∧ 0 < y - dy1 - dy2 := by
  have hinv := Stored.Amm_TwoHopInvariant x y dx1 fee1 dy1 dx2 fee2 dy2 hx hy hf1 hdy1 hq1 hf2 hdy2 hq2
  have hy1 := Stored.Amm_NoDrainSingle x y (dx1 - fee1) dy1 hx hy hdy1 hq1
  have hy_pos : 0 < y := Nat.lt_of_lt_of_le hy1 (Nat.sub_le y dy1)
  have hxpos : 0 < x + dx1 + dx2 := Nat.add_pos_left (Nat.add_pos_left hx dx1) dx2
  have hxy : 0 < x * y := Nat.mul_pos hx hy_pos
  have hprod : 0 < (x + dx1 + dx2) * (y - dy1 - dy2) := Nat.lt_of_lt_of_le hxy hinv
  have hy2 : 0 < y - dy1 - dy2 := by
    cases h : y - dy1 - dy2 with
    | zero =>
      rw [h, Nat.mul_zero] at hprod
      omega
    | succ k => exact Nat.succ_pos k
  exact ⟨hxpos, hy2⟩

/-- Layer 6 · Full protocol safety theorem: Conjoins two-hop invariant, no-drain, and strict reserve monotonicity. -/
theorem Stored.Amm_ProtocolSafety (x y dx1 fee1 dy1 dx2 fee2 dy2 : Nat)
    (hx : 0 < x) (hy : 0 < y)
    (hf1 : fee1 < dx1) (hdy1 : dy1 ≤ y)
    (hq1 : dy1 * (x + (dx1 - fee1)) ≤ (dx1 - fee1) * y)
    (hf2 : fee2 < dx2) (hdy2 : dy2 ≤ y - dy1)
    (hq2 : dy2 * ((x + dx1) + (dx2 - fee2)) ≤ (dx2 - fee2) * (y - dy1)) :
    x * y ≤ (x + dx1 + dx2) * (y - dy1 - dy2) ∧
    (0 < x + dx1 + dx2 ∧ 0 < y - dy1 - dy2) ∧
    x * y < (x + dx1) * y := by
  have hinv := Stored.Amm_TwoHopInvariant x y dx1 fee1 dy1 dx2 fee2 dy2 hx hy hf1 hdy1 hq1 hf2 hdy2 hq2
  have hnd := Stored.Amm_NoDrainTwoHop x y dx1 fee1 dy1 dx2 fee2 dy2 hx hy hf1 hdy1 hq1 hf2 hdy2 hq2
  have hdx1 : 0 < dx1 := by omega
  have hmono := Stored.Amm_MulMono x y dx1 hx hy hdx1
  exact ⟨hinv, hnd, hmono.1⟩

/-- Side · LP share conservation: Independent lemma: $(s_1 - t) + (s_2 + t) = s_1 + s_2$; survives withdrawal. -/
theorem Stored.Amm_LpShareConservation (s1 s2 t : Nat) (ht : t ≤ s1) :
    (s1 - t) + (s2 + t) = s1 + s2 := by
  omega
