/-!
# 20-Step Exponential Horizon (2²⁰)

19 cross-model handoffs proving $2^{20}(x_0+1) \le x_{20}+1$ — withdraw Step 10 mid-chain

Chains 20 verified Lean 4.36 blocks across Fable 5.2, Neon, and Astra 6.3 for an abstract doubling recurrence ($2x_i + 1 \le x_{i+1}$), reaching $2^{20} = 1{,}048{,}576$ at Step 20. Withdraw Step 10 (`Horizon20_S10`) afterward to retire Steps 10–20 while Steps 1–9 stay active.

Category: `scale` | Demo ID: `horizon-20`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Step 01 · Factor 2^1: Base step: $2(x_0 + 1) \le x_1 + 1$. -/
theorem Stored.Horizon20_S01 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    2 * (x 0 + 1) ≤ x 1 + 1 := by
  have h0 : 2 * x 0 + 1 ≤ x 1 := h 0
  omega

/-- Step 02 · Factor 2^2: Chains step 1: $2^{2}(x_0 + 1) \le x_{2} + 1$. -/
theorem Stored.Horizon20_S02 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    4 * (x 0 + 1) ≤ x 2 + 1 := by
  have hp := Stored.Horizon20_S01 x h
  have hs : 2 * x 1 + 1 ≤ x 2 := h 1
  omega

/-- Step 03 · Factor 2^3: Chains step 2: $2^{3}(x_0 + 1) \le x_{3} + 1$. -/
theorem Stored.Horizon20_S03 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    8 * (x 0 + 1) ≤ x 3 + 1 := by
  have hp := Stored.Horizon20_S02 x h
  have hs : 2 * x 2 + 1 ≤ x 3 := h 2
  omega

/-- Step 04 · Factor 2^4: Chains step 3: $2^{4}(x_0 + 1) \le x_{4} + 1$. -/
theorem Stored.Horizon20_S04 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    16 * (x 0 + 1) ≤ x 4 + 1 := by
  have hp := Stored.Horizon20_S03 x h
  have hs : 2 * x 3 + 1 ≤ x 4 := h 3
  omega

/-- Step 05 · Factor 2^5: Chains step 4: $2^{5}(x_0 + 1) \le x_{5} + 1$. -/
theorem Stored.Horizon20_S05 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    32 * (x 0 + 1) ≤ x 5 + 1 := by
  have hp := Stored.Horizon20_S04 x h
  have hs : 2 * x 4 + 1 ≤ x 5 := h 4
  omega

/-- Step 06 · Factor 2^6: Chains step 5: $2^{6}(x_0 + 1) \le x_{6} + 1$. -/
theorem Stored.Horizon20_S06 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    64 * (x 0 + 1) ≤ x 6 + 1 := by
  have hp := Stored.Horizon20_S05 x h
  have hs : 2 * x 5 + 1 ≤ x 6 := h 5
  omega

/-- Step 07 · Factor 2^7: Chains step 6: $2^{7}(x_0 + 1) \le x_{7} + 1$. -/
theorem Stored.Horizon20_S07 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    128 * (x 0 + 1) ≤ x 7 + 1 := by
  have hp := Stored.Horizon20_S06 x h
  have hs : 2 * x 6 + 1 ≤ x 7 := h 6
  omega

/-- Step 08 · Factor 2^8: Chains step 7: $2^{8}(x_0 + 1) \le x_{8} + 1$. -/
theorem Stored.Horizon20_S08 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    256 * (x 0 + 1) ≤ x 8 + 1 := by
  have hp := Stored.Horizon20_S07 x h
  have hs : 2 * x 7 + 1 ≤ x 8 := h 7
  omega

/-- Step 09 · Factor 2^9: Chains step 8: $2^{9}(x_0 + 1) \le x_{9} + 1$. -/
theorem Stored.Horizon20_S09 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    512 * (x 0 + 1) ≤ x 9 + 1 := by
  have hp := Stored.Horizon20_S08 x h
  have hs : 2 * x 8 + 1 ≤ x 9 := h 8
  omega

/-- Step 10 · Factor 2^10: Chains step 9: $2^{10}(x_0 + 1) \le x_{10} + 1$. -/
theorem Stored.Horizon20_S10 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    1024 * (x 0 + 1) ≤ x 10 + 1 := by
  have hp := Stored.Horizon20_S09 x h
  have hs : 2 * x 9 + 1 ≤ x 10 := h 9
  omega

/-- Step 11 · Factor 2^11: Chains step 10: $2^{11}(x_0 + 1) \le x_{11} + 1$. -/
theorem Stored.Horizon20_S11 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    2048 * (x 0 + 1) ≤ x 11 + 1 := by
  have hp := Stored.Horizon20_S10 x h
  have hs : 2 * x 10 + 1 ≤ x 11 := h 10
  omega

/-- Step 12 · Factor 2^12: Chains step 11: $2^{12}(x_0 + 1) \le x_{12} + 1$. -/
theorem Stored.Horizon20_S12 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    4096 * (x 0 + 1) ≤ x 12 + 1 := by
  have hp := Stored.Horizon20_S11 x h
  have hs : 2 * x 11 + 1 ≤ x 12 := h 11
  omega

/-- Step 13 · Factor 2^13: Chains step 12: $2^{13}(x_0 + 1) \le x_{13} + 1$. -/
theorem Stored.Horizon20_S13 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    8192 * (x 0 + 1) ≤ x 13 + 1 := by
  have hp := Stored.Horizon20_S12 x h
  have hs : 2 * x 12 + 1 ≤ x 13 := h 12
  omega

/-- Step 14 · Factor 2^14: Chains step 13: $2^{14}(x_0 + 1) \le x_{14} + 1$. -/
theorem Stored.Horizon20_S14 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    16384 * (x 0 + 1) ≤ x 14 + 1 := by
  have hp := Stored.Horizon20_S13 x h
  have hs : 2 * x 13 + 1 ≤ x 14 := h 13
  omega

/-- Step 15 · Factor 2^15: Chains step 14: $2^{15}(x_0 + 1) \le x_{15} + 1$. -/
theorem Stored.Horizon20_S15 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    32768 * (x 0 + 1) ≤ x 15 + 1 := by
  have hp := Stored.Horizon20_S14 x h
  have hs : 2 * x 14 + 1 ≤ x 15 := h 14
  omega

/-- Step 16 · Factor 2^16: Chains step 15: $2^{16}(x_0 + 1) \le x_{16} + 1$. -/
theorem Stored.Horizon20_S16 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    65536 * (x 0 + 1) ≤ x 16 + 1 := by
  have hp := Stored.Horizon20_S15 x h
  have hs : 2 * x 15 + 1 ≤ x 16 := h 15
  omega

/-- Step 17 · Factor 2^17: Chains step 16: $2^{17}(x_0 + 1) \le x_{17} + 1$. -/
theorem Stored.Horizon20_S17 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    131072 * (x 0 + 1) ≤ x 17 + 1 := by
  have hp := Stored.Horizon20_S16 x h
  have hs : 2 * x 16 + 1 ≤ x 17 := h 16
  omega

/-- Step 18 · Factor 2^18: Chains step 17: $2^{18}(x_0 + 1) \le x_{18} + 1$. -/
theorem Stored.Horizon20_S18 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    262144 * (x 0 + 1) ≤ x 18 + 1 := by
  have hp := Stored.Horizon20_S17 x h
  have hs : 2 * x 17 + 1 ≤ x 18 := h 17
  omega

/-- Step 19 · Factor 2^19: Chains step 18: $2^{19}(x_0 + 1) \le x_{19} + 1$. -/
theorem Stored.Horizon20_S19 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    524288 * (x 0 + 1) ≤ x 19 + 1 := by
  have hp := Stored.Horizon20_S18 x h
  have hs : 2 * x 18 + 1 ≤ x 19 := h 18
  omega

/-- Step 20 · Factor 2^20: Chains step 19: $2^{20}(x_0 + 1) \le x_{20} + 1$. -/
theorem Stored.Horizon20_S20 (x : Nat → Nat) (h : ∀ i : Nat, 2 * x i + 1 ≤ x (i + 1)) :
    1048576 * (x 0 + 1) ≤ x 20 + 1 := by
  have hp := Stored.Horizon20_S19 x h
  have hs : 2 * x 19 + 1 ≤ x 20 := h 19
  omega
