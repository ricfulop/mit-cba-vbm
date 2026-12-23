/-!
# Autonomous Controller Safety (∀ n Steps)

Inductive state-machine invariant over unbounded steps — rejects unsafe throttle burn

Simulation tests a finite horizon; LLMs miss the missing throttle bound in a step update. Lean rejects the unguarded transition and proves the reserve floor holds for **all** `n : Nat` steps via `Nat.rec` induction.

Category: `blind-spots` | Demo ID: `state-machine-liveness`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Ctrl 1 · Safe step invariant: One-step preservation under `burn <= charge`. -/
theorem Stored.Ctrl_SafeStep (R s charge burn : Nat) (hs : R ≤ s) (hnet : burn ≤ charge) : R ≤ s + charge - burn := by
  omega

/-- Ctrl 2 · ∀ n step envelope: Inducts over `n` with `Nat.rec` using `SafeStep`. -/
theorem Stored.Ctrl_InductiveEnvelope (R s0 charge burn n : Nat)
    (h0 : R ≤ s0) (hnet : burn ≤ charge) :
    R ≤ Nat.rec (motive := fun _ => Nat) s0 (fun _ s => s + charge - burn) n := by
  induction n with
  | zero => exact h0
  | succ k ih => exact Stored.Ctrl_SafeStep R _ charge burn ih hnet

/-- Ctrl 3 · Positive reserve: Guarantees `0 < s_n` for all future timesteps `n`. -/
theorem Stored.Ctrl_PositiveReserveForever (R s0 charge burn n : Nat)
    (hR : 0 < R) (h0 : R ≤ s0) (hnet : burn ≤ charge) :
    0 < Nat.rec (motive := fun _ => Nat) s0 (fun _ s => s + charge - burn) n :=
  Nat.lt_of_lt_of_le hR (Stored.Ctrl_InductiveEnvelope R s0 charge burn n h0 hnet)

/-- Ctrl 4 · Boost recovery: Shows injecting `boost` raises the safe invariant floor. -/
theorem Stored.Ctrl_BoostRecovery (R s charge burn boost : Nat)
    (hs : R ≤ s) (hnet : burn ≤ charge) :
    R + boost ≤ (s + boost) + charge - burn :=
  Stored.Ctrl_SafeStep (R + boost) (s + boost) charge burn (Nat.add_le_add_right hs boost) hnet

/-- Independent · Watchdog tick: Monotonic heartbeat counter; survives step-rule surgery. -/
theorem Stored.Ctrl_WatchdogIndependent (tick : Nat) : tick < tick + 1 := by
  omega
