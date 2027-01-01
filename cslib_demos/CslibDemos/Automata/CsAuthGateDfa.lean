import Cslib.Computability.Automata.DA.Basic

/-!
# VBM CSLib Demo 1: Verified Access-Control Gate DFA

Builds a deterministic finite-state access-control session gate directly atop
`Cslib.Automata.DA.FinAcc` and `Cslib.Automata.Acceptor.Accepts`, proving:
- Revocation is permanently absorbing (`authGate_revoked_absorbing`,
  `authGate_rejects_after_revoke`).
- No event trace without MFA verification can ever be accepted
  (`authGate_requires_mfa`).
- Non-revoked sessions cleanly reset on logout and re-authenticate through the
  challenge-MFA sequence (`authGate_logout_reauth_accepted`).
-/

namespace CslibDemos.Automata

open Cslib Cslib.Automata

/-- Finite state space of the VBM access-control session gate. -/
inductive AuthState where
  | loggedOut
  | challenged
  | authenticated
  | revoked
  deriving DecidableEq, Repr

/-- Input alphabet of session lifecycle events. -/
inductive AuthEvent where
  | beginLogin
  | verifyMfa
  | access
  | logout
  | revoke
  deriving DecidableEq, Repr

/-- Deterministic transition function of the access-control gate. -/
def authStep : AuthState → AuthEvent → AuthState
  | .revoked, _ => .revoked
  | _, .revoke => .revoked
  | _, .logout => .loggedOut
  | .loggedOut, .beginLogin => .challenged
  | .challenged, .verifyMfa => .authenticated
  | .authenticated, .access => .authenticated
  | s, _ => s

/-- The access-control gate instantiated as a CSLib finite-acceptance DFA. -/
def authGate : DA.FinAcc AuthState AuthEvent where
  tr := authStep
  start := .loggedOut
  accept := { .authenticated }

/-- Once revoked, no subsequent event trace can leave the revoked state. -/
theorem authGate_revoked_absorbing (xs : List AuthEvent) :
    authGate.mtr .revoked xs = .revoked := by
  induction xs with
  | nil => rfl
  | cons e es ih =>
    simpa [FLTS.mtr, authGate, authStep] using ih

/-- A single `revoke` event transitions every state directly into `.revoked`. -/
theorem authGate_step_revoke (s : AuthState) :
    authGate.tr s .revoke = .revoked := by
  cases s <;> rfl

/-- Revocation safety: no trace containing `revoke` anywhere can ever be accepted. -/
theorem authGate_rejects_after_revoke (p s : List AuthEvent) :
    ¬ Acceptor.Accepts authGate (p ++ [.revoke] ++ s) := by
  intro hacc
  have hstate : authGate.mtr authGate.start (p ++ [.revoke] ++ s) = .revoked := by
    rw [List.append_assoc, FLTS.mtr_append_eq]
    change authGate.mtr (authGate.tr (authGate.mtr authGate.start p) .revoke) s = .revoked
    rw [authGate_step_revoke, authGate_revoked_absorbing]
  have hmem : authGate.mtr authGate.start (p ++ [.revoke] ++ s) ∈ authGate.accept := hacc
  rw [hstate] at hmem
  simp [authGate] at hmem

private theorem authGate_requires_mfa_aux (s : AuthState) (hs : s ≠ .authenticated)
    (xs : List AuthEvent) (hno : .verifyMfa ∉ xs) :
    authGate.mtr s xs ≠ .authenticated := by
  induction xs generalizing s with
  | nil => exact hs
  | cons e es ih =>
    have he : e ≠ .verifyMfa := fun h => hno (h ▸ List.mem_cons_self)
    have hes : .verifyMfa ∉ es := fun h => hno (List.mem_cons_of_mem e h)
    apply ih (authGate.tr s e) _ hes
    cases s <;> cases e <;> simp_all [authGate, authStep]

/-- MFA enforcement: any trace without `verifyMfa` is rejected by `authGate`. -/
theorem authGate_requires_mfa (xs : List AuthEvent) (hno : .verifyMfa ∉ xs) :
    ¬ Acceptor.Accepts authGate xs := by
  intro hacc
  exact authGate_requires_mfa_aux .loggedOut (by decide) xs hno hacc

/-- Canonical happy path: login -> MFA -> resource access is accepted. -/
theorem authGate_accepts_valid_session :
    Acceptor.Accepts authGate [.beginLogin, .verifyMfa, .access] := by
  show authGate.mtr authGate.start [.beginLogin, .verifyMfa, .access] = .authenticated
  rfl

private theorem authGate_nonrevoked_preserved (s : AuthState) (hs : s ≠ .revoked)
    (xs : List AuthEvent) (hno : .revoke ∉ xs) :
    authGate.mtr s xs ≠ .revoked := by
  induction xs generalizing s with
  | nil => exact hs
  | cons e es ih =>
    have he : e ≠ .revoke := fun h => hno (h ▸ List.mem_cons_self)
    have hes : .revoke ∉ es := fun h => hno (List.mem_cons_of_mem e h)
    apply ih (authGate.tr s e) _ hes
    cases s <;> cases e <;> simp_all [authGate, authStep]

/-- Any non-revoked prefix resets cleanly on `logout` and accepts fresh login + MFA. -/
theorem authGate_logout_reauth_accepted (p : List AuthEvent) (hno : .revoke ∉ p) :
    Acceptor.Accepts authGate (p ++ [.logout, .beginLogin, .verifyMfa]) := by
  show authGate.mtr authGate.start (p ++ [.logout, .beginLogin, .verifyMfa]) = .authenticated
  rw [FLTS.mtr_append_eq]
  have hnr : authGate.mtr authGate.start p ≠ .revoked :=
    authGate_nonrevoked_preserved .loggedOut (by decide) p hno
  cases h : authGate.mtr authGate.start p with
  | loggedOut => rfl
  | challenged => rfl
  | authenticated => rfl
  | revoked => exact False.elim (hnr h)

end CslibDemos.Automata
