/-!
# Hénon Map Cross-Model Chain

Fable 5.2 proves 3 forward-escape lemmas → recipient invokes result 3 in one step

Runs the Lean 4.36 kernel on a 4-step proof chain modeled on Fig. 1C (paper arXiv:2609.24449). Fable 5.2 proves coordinate doubling, the 2ⁿ iteration bound, and forward escape; your selected recipient model (Neon or Astra 6.3) reuses the verified escape block directly to bound doubly bounded orbits.

Category: `paper` | Demo ID: `henon-chain`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Step 1 · Coordinate more than doubles: In the forward-escape region $|x| > R$ and $|x| \ge |y|$, one Hénon step satisfies $|x_1| > 2|x|$. -/
theorem Stored.Henon_StepDoubles (b c R x y : Int)
    (hb : b.natAbs + 3 ≤ R.natAbs) (hc : c.natAbs ≤ R.natAbs)
    (hx : R.natAbs < x.natAbs) (hxy : y.natAbs ≤ x.natAbs) :
    2 * x.natAbs < (x * x + c - b * y).natAbs ∧
    R.natAbs < (x * x + c - b * y).natAbs ∧
    x.natAbs ≤ (x * x + c - b * y).natAbs := by
  have hsq : (x * x).natAbs = x.natAbs * x.natAbs := Int.natAbs_mul x x
  have hby : (b * y).natAbs ≤ b.natAbs * x.natAbs := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul_left b.natAbs hxy
  have hrem : (c - b * y).natAbs ≤ c.natAbs + b.natAbs * x.natAbs := by
    have hsub := Int.natAbs_sub_le c (b * y)
    omega
  have htri : x.natAbs * x.natAbs ≤ (x * x + c - b * y).natAbs + (c - b * y).natAbs := by
    have h := Int.natAbs_sub_le (x * x + c - b * y) (c - b * y)
    have heq : (x * x + c - b * y) - (c - b * y) = x * x := by omega
    rw [heq, hsq] at h
    exact h
  have hx_ge : b.natAbs + 4 ≤ x.natAbs := by omega
  have hmul : (b.natAbs + 4) * x.natAbs ≤ x.natAbs * x.natAbs := Nat.mul_le_mul_right x.natAbs hx_ge
  have hexp : (b.natAbs + 4) * x.natAbs = b.natAbs * x.natAbs + 4 * x.natAbs := Nat.add_mul b.natAbs 4 x.natAbs
  have hdouble : 2 * x.natAbs < (x * x + c - b * y).natAbs := by omega
  exact ⟨hdouble, by omega, by omega⟩

/-- Step 2 · Exponential bound after n steps: By induction using Step 1, after $n$ steps $|x_n| \ge 2^n |x_0|$ and the orbit stays in the escape region. -/
theorem Stored.Henon_IterBound (b c R x y : Int) (n : Nat)
    (hb : b.natAbs + 3 ≤ R.natAbs) (hc : c.natAbs ≤ R.natAbs)
    (hx : R.natAbs < x.natAbs) (hxy : y.natAbs ≤ x.natAbs) :
    let p := Nat.rec (motive := fun _ => Int × Int) (x, y) (fun _ q => (q.1 * q.1 + c - b * q.2, q.1)) n
    R.natAbs < p.1.natAbs ∧ p.2.natAbs ≤ p.1.natAbs ∧ 2 ^ n * x.natAbs ≤ p.1.natAbs := by
  induction n with
  | zero =>
    refine ⟨hx, hxy, ?_⟩
    change 2 ^ 0 * x.natAbs ≤ x.natAbs
    rw [Nat.pow_zero, Nat.one_mul]
    exact Nat.le_refl x.natAbs
  | succ k ih =>
    dsimp at ih ⊢
    have hs := Stored.Henon_StepDoubles b c R
      (Nat.rec (motive := fun _ => Int × Int) (x, y) (fun _ q => (q.1 * q.1 + c - b * q.2, q.1)) k).1
      (Nat.rec (motive := fun _ => Int × Int) (x, y) (fun _ q => (q.1 * q.1 + c - b * q.2, q.1)) k).2
      hb hc ih.1 ih.2.1
    refine ⟨hs.2.1, hs.2.2, ?_⟩
    have hpow : 2 ^ (k + 1) * x.natAbs = 2 * (2 ^ k * x.natAbs) := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_assoc]
    rw [hpow]
    exact Nat.le_trans (Nat.mul_le_mul_left 2 ih.2.2) (Nat.le_of_lt hs.1)

/-- Step 3 · Forward orbit escapes: Using Step 2 at $n = M + 1$, the orbit eventually exceeds every bound $M$. -/
theorem Stored.Henon_ForwardEscape (b c R x y : Int) (M : Nat)
    (hb : b.natAbs + 3 ≤ R.natAbs) (hc : c.natAbs ≤ R.natAbs)
    (hx : R.natAbs < x.natAbs) (hxy : y.natAbs ≤ x.natAbs) :
    ∃ n : Nat,
      M < (Nat.rec (motive := fun _ => Int × Int) (x, y) (fun _ q => (q.1 * q.1 + c - b * q.2, q.1)) n).1.natAbs := by
  refine ⟨M + 1, ?_⟩
  have hiter := Stored.Henon_IterBound b c R x y (M + 1) hb hc hx hxy
  dsimp at hiter
  have hgrow : ∀ k : Nat, k < 2 ^ k := by
    intro k
    induction k with
    | zero => decide
    | succ j ih =>
      rw [Nat.pow_succ]
      omega
  have hlt : M < 2 ^ (M + 1) := Nat.lt_trans (Nat.lt_succ_self M) (hgrow (M + 1))
  have hxpos : 1 ≤ x.natAbs := by omega
  have hmul : 2 ^ (M + 1) ≤ 2 ^ (M + 1) * x.natAbs := by
    simpa [Nat.mul_one] using Nat.mul_le_mul_left (2 ^ (M + 1)) hxpos
  exact Nat.lt_of_lt_of_le hlt (Nat.le_trans hmul hiter.2.2)

/-- Step 4 · Doubly bounded orbit lies in square: Recipient model invokes Step 3 in one line: any orbit bounded by $M$ satisfies $|x| \le R$. -/
theorem Stored.Henon_BoundedInSquare (b c R x y : Int) (M : Nat)
    (hb : b.natAbs + 3 ≤ R.natAbs) (hc : c.natAbs ≤ R.natAbs)
    (hxy : y.natAbs ≤ x.natAbs)
    (hbound : ∀ n : Nat,
      (Nat.rec (motive := fun _ => Int × Int) (x, y) (fun _ q => (q.1 * q.1 + c - b * q.2, q.1)) n).1.natAbs ≤ M) :
    x.natAbs ≤ R.natAbs := by
  cases Nat.lt_or_ge R.natAbs x.natAbs with
  | inl hgt =>
    have hesc := Stored.Henon_ForwardEscape b c R x y M hb hc hgt hxy
    cases hesc with
    | intro n hn =>
      have hle := hbound n
      omega
  | inr hle =>
    exact hle
