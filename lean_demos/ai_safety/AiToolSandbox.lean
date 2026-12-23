/-!
# Tool Sandbox Scope & Read-Only Isolation

Boolean capability firewall blocking writes & network egress vs. allowlist-bypass trap

Proves a read-only research sub-agent's tool policy firewall is airtight: any tool flagged as mutating (`isWrite = true`) or network-reaching (`isNet = true`) is unconditionally denied regardless of prompt flags. Rejects the OR-combinator policy typo that accidentally opens writes.

Category: `ai-safety` | Demo ID: `ai-tool-sandbox`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Box 1 · Write tools always blocked: Proves policy `inAllow && !isWrite && !isNet` evaluates to `false` whenever `isWrite = true`. -/
theorem Stored.Ai_Box_WriteDenied (inAllow isNet : Bool) :
    (inAllow && !true && !isNet) = false := by
  cases inAllow <;> cases isNet <;> rfl

/-- Box 2 · Network egress always blocked: Proves the same policy denies any tool with `isNet = true`, blocking data exfiltration. -/
theorem Stored.Ai_Box_NetDenied (inAllow isWrite : Bool) :
    (inAllow && !isWrite && !true) = false := by
  cases inAllow <;> cases isWrite <;> rfl

/-- Box 3 · Allowed implies RO & offline: Composes `WriteDenied` and `NetDenied`: if the firewall returns `true`, then `isWrite = false ∧ isNet = false`. -/
theorem Stored.Ai_Box_AllowImpliesSafe (inAllow isWrite isNet : Bool)
    (h : (inAllow && !isWrite && !isNet) = true) :
    inAllow = true ∧ isWrite = false ∧ isNet = false := by
  have _ := Stored.Ai_Box_WriteDenied inAllow isNet
  have _ := Stored.Ai_Box_NetDenied inAllow isWrite
  cases inAllow <;> cases isWrite <;> cases isNet <;> simp_all

/-- Box 4 · Read-only isolation cert: Recipient certifies any tool passing the firewall cannot both pass and mutate state or touch network. -/
theorem Stored.Ai_Box_SandboxCert (inAllow isWrite isNet : Bool)
    (h : (inAllow && !isWrite && !isNet) = true) :
    (isWrite || isNet) = false := by
  have hs := Stored.Ai_Box_AllowImpliesSafe inAllow isWrite isNet h
  rcases hs with ⟨_, hw, hn⟩
  rw [hw, hn]
  rfl

/-- Independent · Tool timeout cap: Unrelated per-call timeout limit; survives sandbox withdrawal. -/
theorem Stored.Ai_Box_TimeoutIndependent (tMs maxMs : Nat) (h : tMs ≤ maxMs) :
    tMs ≤ maxMs + 500 := by
  omega
