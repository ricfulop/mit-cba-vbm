import Cslib.Algorithms.Lean.MergeSort.MergeSort

/-!
# VBM CSLib Demo 4: Resource-Bounded Verified Sorting Pipeline

Composes `Cslib.Algorithms.Lean.TimeM`, `Cslib.Algorithms.Lean.TimeM.mergeSort`,
`mergeSort_sorted`, `mergeSort_perm`, `mergeSort_time`, `sorted_merge`,
`merge_perm`, and `merge_time` into reusable VBM-style algorithm certificates:

1. `SortCertificate` & `mergeSort_vbm_certificate`: unified functional +
   comparison-cost certificate (`IsSorted`, `Perm`, length, and `≤ n * ⌈log₂ n⌉`).
2. `mergeSort_head_is_min`: proves the leading output element is a global
   minimum of the input list (verified priority-queue / scheduler selection).
3. `mergeSort_within_budget`: proves deterministic comparison-budget compliance
   from an input-size ceiling `xs.length ≤ N` and budget `N * ⌈log₂ N⌉ ≤ B`.
4. `twoShardSort` + correctness & cost theorems: verifies a two-shard
   sort-and-merge pipeline with exact additive `TimeM` comparison accounting.
-/

namespace CslibDemos.Algorithms

open Cslib.Algorithms.Lean Cslib.Algorithms.Lean.TimeM

/-- Unified functional correctness + comparison-budget certificate for a sort block. -/
structure SortCertificate {α : Type} [LinearOrder α]
    (xs : List α) (out : List α) (comparisons : ℕ) : Prop where
  sorted : IsSorted out
  perm : out.Perm xs
  sameLength : out.length = xs.length
  costBound : comparisons ≤ xs.length * Nat.clog 2 xs.length

/-- CSLib's `TimeM.mergeSort` satisfies the full `SortCertificate`. -/
theorem mergeSort_vbm_certificate {α : Type} [LinearOrder α] (xs : List α) :
    SortCertificate xs (mergeSort xs).ret (mergeSort xs).time where
  sorted := mergeSort_sorted xs
  perm := mergeSort_perm xs
  sameLength := mergeSort_same_length xs
  costBound := mergeSort_time xs

/-- Scheduler selection guarantee: the head of the sorted output is ≤ every input element. -/
theorem mergeSort_head_is_min {α : Type} [LinearOrder α]
    (xs : List α) (h : α) (tl : List α)
    (heq : (mergeSort xs).ret = h :: tl) :
    ∀ x ∈ xs, h ≤ x := by
  have hcert := mergeSort_vbm_certificate xs
  intro x hx
  have hmem : x ∈ h :: tl := by
    rw [← heq]
    exact hcert.perm.mem_iff.mpr hx
  have hpair : List.Pairwise (· ≤ ·) (h :: tl) := by
    rw [← heq]
    exact hcert.sorted
  rcases List.mem_cons.mp hmem with rfl | hxtl
  · exact le_rfl
  · exact (List.pairwise_cons.mp hpair).1 x hxtl

/-- Monotonic budget compliance: if `xs.length ≤ N` and `N * ⌈log₂ N⌉ ≤ B`, then
`mergeSort xs` is guaranteed to finish within `B` comparisons. -/
theorem mergeSort_within_budget {α : Type} [LinearOrder α]
    (xs : List α) (N B : ℕ)
    (hlen : xs.length ≤ N) (hbud : N * Nat.clog 2 N ≤ B) :
    (mergeSort xs).time ≤ B := by
  have htime : (mergeSort xs).time ≤ xs.length * Nat.clog 2 xs.length :=
    (mergeSort_vbm_certificate xs).costBound
  have hclog : Nat.clog 2 xs.length ≤ Nat.clog 2 N := Nat.clog_monotone 2 hlen
  have hmul : xs.length * Nat.clog 2 xs.length ≤ N * Nat.clog 2 N :=
    Nat.mul_le_mul hlen hclog
  exact le_trans htime (le_trans hmul hbud)

/-- Two-shard verified sort-and-merge pipeline tracked in `TimeM ℕ`. -/
def twoShardSort {α : Type} [LinearOrder α] (xs ys : List α) : TimeM ℕ (List α) := do
  let sx ← mergeSort xs
  let sy ← mergeSort ys
  merge sx sy

/-- Functional correctness (sortedness) of the composed two-shard pipeline. -/
theorem twoShardSort_sorted {α : Type} [LinearOrder α] (xs ys : List α) :
    IsSorted (twoShardSort xs ys).ret := by
  simpa [twoShardSort, TimeM.ret_bind] using
    sorted_merge (mergeSort_vbm_certificate xs).sorted (mergeSort_vbm_certificate ys).sorted

/-- Functional correctness (element conservation) of the composed two-shard pipeline. -/
theorem twoShardSort_perm {α : Type} [LinearOrder α] (xs ys : List α) :
    (twoShardSort xs ys).ret.Perm (xs ++ ys) := by
  have hm : (merge (mergeSort xs).ret (mergeSort ys).ret).ret.Perm
      ((mergeSort xs).ret ++ (mergeSort ys).ret) :=
    merge_perm (mergeSort xs).ret (mergeSort ys).ret
  have happ : ((mergeSort xs).ret ++ (mergeSort ys).ret).Perm (xs ++ ys) :=
    (mergeSort_vbm_certificate xs).perm.append (mergeSort_vbm_certificate ys).perm
  simpa [twoShardSort, TimeM.ret_bind] using hm.trans happ

/-- Exact comparison-cost upper bound for the composed two-shard pipeline. -/
theorem twoShardSort_time_bound {α : Type} [LinearOrder α] (xs ys : List α) :
    (twoShardSort xs ys).time ≤
      xs.length * Nat.clog 2 xs.length +
      ys.length * Nat.clog 2 ys.length +
      (xs.length + ys.length) := by
  have hcx := mergeSort_vbm_certificate xs
  have hcy := mergeSort_vbm_certificate ys
  have htx : (mergeSort xs).time ≤ xs.length * Nat.clog 2 xs.length := hcx.costBound
  have hty : (mergeSort ys).time ≤ ys.length * Nat.clog 2 ys.length := hcy.costBound
  have htm : (merge (mergeSort xs).ret (mergeSort ys).ret).time ≤
      (mergeSort xs).ret.length + (mergeSort ys).ret.length :=
    merge_time (mergeSort xs).ret (mergeSort ys).ret
  rw [hcx.sameLength, hcy.sameLength] at htm
  change (mergeSort xs).time +
      ((mergeSort ys).time + (merge (mergeSort xs).ret (mergeSort ys).ret).time) ≤ _
  omega

end CslibDemos.Algorithms
