import Cslib.Foundations.Semantics.LTS.Basic
import Cslib.Foundations.Semantics.LTS.Bisimulation

/-!
# VBM CSLib Demo 2: Mutual Exclusion & Lock Refinement LTS

Builds two concurrency verification artifacts directly atop `Cslib.LTS`,
`Cslib.LTS.MTr`, `Cslib.LTS.IsTerminal`, `Cslib.LTS.IsBisimulation`,
`Cslib.LTS.Bisimilarity`, and `Cslib.LTS.TraceEq`:

1. `mutexLts`: a two-process mutual exclusion controller proved safe
   (`mutex_safety_invariant`) and deadlock-free (`mutex_deadlock_free`) across
   arbitrary multistep traces (`LTS.MTr`).
2. `twoSlotLts` vs `abstractLockLts`: proves that a nondeterministic two-slot
   lock implementation is strongly bisimilar (`twoSlot_bisimilar_abstract`) and
   trace equivalent (`twoSlot_traceEq_abstract`) to an abstract 1-bit lock spec.
-/

namespace CslibDemos.Concurrency

open Cslib Cslib.LTS

/-- Local status of a single worker process. -/
inductive ProcStatus where
  | idle
  | crit
  deriving DecidableEq, Repr

/-- Observable actions of the two-process mutual exclusion controller. -/
inductive MutexAct where
  | enter0
  | exit0
  | enter1
  | exit1
  deriving DecidableEq, Repr

/-- One-step transition relation enforcing mutual exclusion. -/
inductive MutexTr : (ProcStatus × ProcStatus) → MutexAct → (ProcStatus × ProcStatus) → Prop where
  | enter0 : MutexTr (.idle, .idle) .enter0 (.crit, .idle)
  | exit0 (s1 : ProcStatus) : MutexTr (.crit, s1) .exit0 (.idle, s1)
  | enter1 : MutexTr (.idle, .idle) .enter1 (.idle, .crit)
  | exit1 (s0 : ProcStatus) : MutexTr (s0, .crit) .exit1 (s0, .idle)

/-- Mutual exclusion controller as a CSLib Labelled Transition System. -/
def mutexLts : LTS (ProcStatus × ProcStatus) MutexAct := ⟨MutexTr⟩

/-- Safety predicate: processes 0 and 1 are never simultaneously in the critical section. -/
def MutexSafe (s : ProcStatus × ProcStatus) : Prop :=
  ¬ (s.1 = .crit ∧ s.2 = .crit)

theorem mutex_step_preserves_safe {s s' : ProcStatus × ProcStatus} {μ : MutexAct}
    (hs : MutexSafe s) (htr : mutexLts.Tr s μ s') : MutexSafe s' := by
  cases htr with
  | enter0 => intro ⟨_, h2⟩; cases h2
  | exit0 _ => intro ⟨h1, _⟩; cases h1
  | enter1 => intro ⟨h1, _⟩; cases h1
  | exit1 _ => intro ⟨_, h2⟩; cases h2

/-- Inductive invariance of mutual exclusion over arbitrary `LTS.MTr` executions. -/
theorem mutex_mtr_preserves_safe {s s' : ProcStatus × ProcStatus} {μs : List MutexAct}
    (hs : MutexSafe s) (hmtr : mutexLts.MTr s μs s') : MutexSafe s' := by
  induction hmtr with
  | refl => exact hs
  | stepL htr _ ih => exact ih (mutex_step_preserves_safe hs htr)

/-- Every state reachable from `(.idle, .idle)` satisfies mutual exclusion. -/
theorem mutex_safety_invariant {μs : List MutexAct} {s : ProcStatus × ProcStatus}
    (hmtr : mutexLts.MTr (.idle, .idle) μs s) : MutexSafe s :=
  mutex_mtr_preserves_safe (fun ⟨h1, _⟩ => by cases h1) hmtr

/-- Every reachable state of `mutexLts` is deadlock-free (never `LTS.IsTerminal`). -/
theorem mutex_deadlock_free {μs : List MutexAct} {s : ProcStatus × ProcStatus}
    (hmtr : mutexLts.MTr (.idle, .idle) μs s) : ¬ mutexLts.IsTerminal s := by
  have hsafe : MutexSafe s := mutex_safety_invariant hmtr
  intro hterm
  rcases s with ⟨s0, s1⟩
  cases s0 <;> cases s1
  · exact hterm .enter0 (.crit, .idle) MutexTr.enter0
  · exact hterm .exit1 (.idle, .idle) (MutexTr.exit1 .idle)
  · exact hterm .exit0 (.idle, .idle) (MutexTr.exit0 .idle)
  · exact hsafe ⟨rfl, rfl⟩

/-! ## Lock Refinement: Two-Slot Concrete LTS ~ Abstract 1-Bit Spec -/

/-- Concrete state tracking which of two hardware lock slots holds ownership. -/
inductive SlotState where
  | idle
  | heldA
  | heldB
  deriving DecidableEq, Repr

/-- External lock interface visible to callers. -/
inductive LockAction where
  | acquire
  | release
  deriving DecidableEq, Repr

/-- Concrete two-slot lock transitions (nondeterministically grants slot A or B). -/
inductive TwoSlotTr : SlotState → LockAction → SlotState → Prop where
  | acqA : TwoSlotTr .idle .acquire .heldA
  | acqB : TwoSlotTr .idle .acquire .heldB
  | relA : TwoSlotTr .heldA .release .idle
  | relB : TwoSlotTr .heldB .release .idle

/-- Abstract 1-bit specification (`false` = unlocked, `true` = locked). -/
inductive AbstractLockTr : Bool → LockAction → Bool → Prop where
  | acq : AbstractLockTr false .acquire true
  | rel : AbstractLockTr true .release false

def twoSlotLts : LTS SlotState LockAction := ⟨TwoSlotTr⟩
def abstractLockLts : LTS Bool LockAction := ⟨AbstractLockTr⟩

/-- Candidate bisimulation relation collapsing both held slots to `true`. -/
def slotRefines : SlotState → Bool → Prop
  | .idle, false => True
  | .heldA, true => True
  | .heldB, true => True
  | _, _ => False

/-- `slotRefines` is a CSLib strong bisimulation between `twoSlotLts` and `abstractLockLts`. -/
theorem slotRefines_isBisimulation :
    IsBisimulation twoSlotLts abstractLockLts slotRefines := by
  intro s b hrel μ
  cases s <;> cases b <;> simp only [slotRefines] at hrel
  · -- (.idle, false)
    constructor
    · intro s' htr
      cases htr with
      | acqA => exact ⟨true, AbstractLockTr.acq, trivial⟩
      | acqB => exact ⟨true, AbstractLockTr.acq, trivial⟩
    · intro b' htr
      cases htr with
      | acq => exact ⟨.heldA, TwoSlotTr.acqA, trivial⟩
  · -- (.heldA, true)
    constructor
    · intro s' htr
      cases htr with
      | relA => exact ⟨false, AbstractLockTr.rel, trivial⟩
    · intro b' htr
      cases htr with
      | rel => exact ⟨.idle, TwoSlotTr.relA, trivial⟩
  · -- (.heldB, true)
    constructor
    · intro s' htr
      cases htr with
      | relB => exact ⟨false, AbstractLockTr.rel, trivial⟩
    · intro b' htr
      cases htr with
      | rel => exact ⟨.idle, TwoSlotTr.relB, trivial⟩

/-- The concrete two-slot lock is bisimilar to the abstract 1-bit specification. -/
theorem twoSlot_bisimilar_abstract :
    Bisimilarity twoSlotLts abstractLockLts .idle false :=
  slotRefines_isBisimulation.le_bisimilarity .idle false trivial

/-- By CSLib's bisimulation-to-trace-equivalence theorem, both locks share exact trace sets. -/
theorem twoSlot_traceEq_abstract :
    TraceEq twoSlotLts abstractLockLts .idle false := by
  have hrel : slotRefines .idle false := trivial
  exact (slotRefines_isBisimulation.simulationEquiv hrel).traceEq

end CslibDemos.Concurrency
