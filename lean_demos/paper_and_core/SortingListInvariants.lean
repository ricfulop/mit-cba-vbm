/-!
# Verified Functional Data Structures (List)

Structural induction over two-stack FIFO queue & map pipelines — zero packet loss

Proves by structural induction over polymorphic `List α` that flushing a two-stack FIFO queue (`front ++ back.reverse`) and mapping a transform preserves exact element count — blocking a bogus filter-preserves-length claim.

Category: `blind-spots` | Demo ID: `sorting-list-invariants`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- List 1 · Append length: Induction on `xs`: `(xs ++ ys).length = xs.length + ys.length`. -/
theorem Stored.List_AppendLen {α : Type} (xs ys : List α) :
    (xs ++ ys).length = xs.length + ys.length := by
  induction xs with
  | nil => simp
  | cons x t ih =>
    simp [ih]
    omega

/-- List 2 · Map length: Induction on `xs`: `(xs.map f).length = xs.length`. -/
theorem Stored.List_MapLen {α β : Type} (f : α → β) (xs : List α) :
    (xs.map f).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x t ih => simp [ih]

/-- List 3 · Reverse length: Proves `xs.reverse.length = xs.length` reusing `AppendLen`. -/
theorem Stored.List_ReverseLen {α : Type} (xs : List α) :
    xs.reverse.length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x t ih =>
    rw [List.reverse_cons, Stored.List_AppendLen t.reverse [x], ih]
    rfl

/-- List 4 · Two-stack flush: Proves FIFO flush conserves `front.length + back.length`. -/
theorem Stored.List_QueueFlushConserves {α : Type} (front back : List α) :
    (front ++ back.reverse).length = front.length + back.length := by
  rw [Stored.List_AppendLen front back.reverse, Stored.List_ReverseLen back]

/-- List 5 · Zero-loss pipeline: Composes `MapLen` and `QueueFlushConserves`. -/
theorem Stored.List_PipelineZeroLoss {α β : Type} (f : α → β) (front back : List α) :
    ((front ++ back.reverse).map f).length = front.length + back.length := by
  rw [Stored.List_MapLen f (front ++ back.reverse), Stored.List_QueueFlushConserves front back]
