import Cslib.Languages.CCS.Semantics

/-!
# VBM CSLib Demo 3: Verified Request/Ack Handshake Protocol in CCS

Models a two-party client–server request/ack handshake directly atop
`Cslib.CCS.Process`, `Cslib.CCS.Act`, `Cslib.CCS.Tr`, `Cslib.CCS.lts`, and
`Cslib.CCS.Terminated`:

- `clientProc` sends `"req"`, awaits `"ack"`, then emits visible `"done"`.
- `serverProc` receives `"req"` and sends `"ack"`.
- `handshakeSystem = ν "req" (ν "ack" (clientProc | serverProc))` seals the
  internal handshake channels via CCS restriction.

Proves:
- Full synchronized execution `handshakeSystem ==[τ, τ, done]==> doneSystem`
  in `CCS.lts` (`handshake_complete_execution`).
- Terminal completion (`doneSystem_terminated`, `doneSystem_isTerminal`).
- Encapsulation & deterministic first synchronization: the only legal first step
  of `handshakeSystem` is an internal `τ`-handshake on `"req"`, and raw `"req"`
  actions cannot leak externally (`handshake_first_action_must_be_tau`,
  `handshake_seals_internal_req`).
-/

namespace CslibDemos.Protocols

open Cslib Cslib.CCS Cslib.CCS.Process Cslib.CCS.Act

/-- No recursive process constants are required for this finite-session handshake. -/
def emptyDefs : Empty → Option (Process String Empty) :=
  fun e => nomatch e

/-- The CCS Labelled Transition System for the handshake protocol. -/
abbrev handshakeLts := CCS.lts (defs := emptyDefs)

abbrev reqSend : Act String := name "req"
abbrev reqRecv : Act String := coname "req"
abbrev ackSend : Act String := name "ack"
abbrev ackRecv : Act String := coname "ack"
abbrev doneAct : Act String := name "done"

/-- Client process: send `req`, receive `ack`, emit external `done`. -/
def clientProc : Process String Empty :=
  pre reqSend (pre ackRecv (pre doneAct nil))

/-- Server process: receive `req`, send `ack`, terminate. -/
def serverProc : Process String Empty :=
  pre reqRecv (pre ackSend nil)

/-- Composed client–server system with `req` and `ack` channels encapsulated. -/
def handshakeSystem : Process String Empty :=
  res "req" (res "ack" (par clientProc serverProc))

/-- Intermediate state after the synchronized `req` exchange. -/
def afterReqSystem : Process String Empty :=
  res "req" (res "ack" (par (pre ackRecv (pre doneAct nil)) (pre ackSend nil)))

/-- Intermediate state after the synchronized `ack` exchange. -/
def afterAckSystem : Process String Empty :=
  res "req" (res "ack" (par (pre doneAct nil) nil))

/-- Final quiescent state after emitting `done`. -/
def doneSystem : Process String Empty :=
  res "req" (res "ack" (par nil nil))

/-- Step 1: Client and server synchronize on private channel `"req"` producing `τ`. -/
theorem handshake_step_req :
    handshakeLts.Tr handshakeSystem Act.τ afterReqSystem :=
  Tr.res (by decide) (by decide)
    (Tr.res (by decide) (by decide)
      (Tr.com Act.Co.nc Tr.pre Tr.pre))

/-- Step 2: Client and server synchronize on private channel `"ack"` producing `τ`. -/
theorem handshake_step_ack :
    handshakeLts.Tr afterReqSystem Act.τ afterAckSystem :=
  Tr.res (by decide) (by decide)
    (Tr.res (by decide) (by decide)
      (Tr.com Act.Co.cn Tr.pre Tr.pre))

/-- Step 3: Client emits the externally visible `"done"` completion action. -/
theorem handshake_step_done :
    handshakeLts.Tr afterAckSystem doneAct doneSystem :=
  Tr.res (by decide) (by decide)
    (Tr.res (by decide) (by decide)
      (Tr.parL Tr.pre))

/-- Full multistep handshake execution inside `Cslib.LTS.MTr`. -/
theorem handshake_complete_execution :
    handshakeLts.MTr handshakeSystem [Act.τ, Act.τ, doneAct] doneSystem :=
  LTS.MTr.stepL handshake_step_req
    (LTS.MTr.stepL handshake_step_ack
      (LTS.MTr.stepL handshake_step_done LTS.MTr.refl))

/-- The post-handshake state is structurally `CCS.Terminated`. -/
theorem doneSystem_terminated : CCS.Terminated doneSystem :=
  Terminated.res (Terminated.res (Terminated.par Terminated.nil Terminated.nil))

/-- By `CCS.not_tr_of_terminated`, `doneSystem` has no outgoing transitions. -/
theorem doneSystem_isTerminal : handshakeLts.IsTerminal doneSystem :=
  fun _ _ => CCS.not_tr_of_terminated doneSystem_terminated

/-- Channel encapsulation forces the unique first transition of `handshakeSystem`
to be the internal `τ` synchronization on `"req"`. -/
theorem handshake_first_action_must_be_tau (μ : Act String) (p' : Process String Empty)
    (htr : handshakeLts.Tr handshakeSystem μ p') :
    μ = Act.τ ∧ p' = afterReqSystem := by
  cases htr with
  | res hreq1 hreq2 htr1 =>
    cases htr1 with
    | res hack1 hack2 htr2 =>
      cases htr2 with
      | parL hp =>
        cases hp
        exact False.elim (hreq1 rfl)
      | parR hq =>
        cases hq
        exact False.elim (hreq2 rfl)
      | com _ hp hq =>
        cases hp
        cases hq
        exact ⟨rfl, rfl⟩

/-- Encapsulation safety: neither raw `req` send nor receive can escape the restriction. -/
theorem handshake_seals_internal_req (p' : Process String Empty) :
    ¬ handshakeLts.Tr handshakeSystem reqSend p' ∧
    ¬ handshakeLts.Tr handshakeSystem reqRecv p' := by
  constructor
  · intro h
    have ⟨hμ, _⟩ := handshake_first_action_must_be_tau _ _ h
    cases hμ
  · intro h
    have ⟨hμ, _⟩ := handshake_first_action_must_be_tau _ _ h
    cases hμ

end CslibDemos.Protocols
