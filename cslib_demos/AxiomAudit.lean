import CslibDemos

-- Kernel axiom audit for every exported theorem in CslibDemos.
-- Verified with `lake env lean AxiomAudit.lean`: every theorem must depend
-- only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`)
-- and never on `sorryAx`.

#print axioms CslibDemos.Automata.authGate_revoked_absorbing
#print axioms CslibDemos.Automata.authGate_step_revoke
#print axioms CslibDemos.Automata.authGate_rejects_after_revoke
#print axioms CslibDemos.Automata.authGate_requires_mfa
#print axioms CslibDemos.Automata.authGate_accepts_valid_session
#print axioms CslibDemos.Automata.authGate_logout_reauth_accepted

#print axioms CslibDemos.Concurrency.mutex_step_preserves_safe
#print axioms CslibDemos.Concurrency.mutex_mtr_preserves_safe
#print axioms CslibDemos.Concurrency.mutex_safety_invariant
#print axioms CslibDemos.Concurrency.mutex_deadlock_free
#print axioms CslibDemos.Concurrency.slotRefines_isBisimulation
#print axioms CslibDemos.Concurrency.twoSlot_bisimilar_abstract
#print axioms CslibDemos.Concurrency.twoSlot_traceEq_abstract

#print axioms CslibDemos.Protocols.handshake_step_req
#print axioms CslibDemos.Protocols.handshake_step_ack
#print axioms CslibDemos.Protocols.handshake_step_done
#print axioms CslibDemos.Protocols.handshake_complete_execution
#print axioms CslibDemos.Protocols.doneSystem_terminated
#print axioms CslibDemos.Protocols.doneSystem_isTerminal
#print axioms CslibDemos.Protocols.handshake_first_action_must_be_tau
#print axioms CslibDemos.Protocols.handshake_seals_internal_req

#print axioms CslibDemos.Algorithms.mergeSort_vbm_certificate
#print axioms CslibDemos.Algorithms.mergeSort_head_is_min
#print axioms CslibDemos.Algorithms.mergeSort_within_budget
#print axioms CslibDemos.Algorithms.twoShardSort_sorted
#print axioms CslibDemos.Algorithms.twoShardSort_perm
#print axioms CslibDemos.Algorithms.twoShardSort_time_bound
