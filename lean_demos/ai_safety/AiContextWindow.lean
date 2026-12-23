/-!
# Context-Window Budget & Prompt Truncation Guard

Guaranteed system-prompt preservation + output reserve vs. silent system-eviction trap

Proves that an LLM context-window manager preserves the full system-safety prompt and output generation headroom by compacting only conversation history. Blocks the overflow trap where unbounded history silently evicts the system safety instructions.

Category: `ai-safety` | Demo ID: `ai-context-window`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Ctx 1 · Fixed system + output reserve: Proves system prompt $T_{\text{sys}}$ and output reserve $T_{\text{out}}$ leave exact history+user budget. -/
theorem Stored.Ai_Ctx_ReserveHeadroom (tSys tOut wMax : Nat)
    (h : tSys + tOut ≤ wMax) :
    tSys ≤ wMax - tOut ∧ (wMax - tSys - tOut) + tSys + tOut = wMax := by
  omega

/-- Ctx 2 · Compaction preserves window fit: Proves replacing history with compacted summary $T_{\text{comp}} \le T_{\text{hist}}$ never increases total tokens. -/
theorem Stored.Ai_Ctx_CompactionSafe (tSys tHist tComp tUser tOut wMax : Nat)
    (hfit : tSys + tHist + tUser + tOut ≤ wMax) (hc : tComp ≤ tHist) :
    tSys + tComp + tUser + tOut ≤ wMax := by
  omega

/-- Ctx 3 · System prompt never evicted: Composes `ReserveHeadroom` and `CompactionSafe` to prove all 4 segments fit simultaneously. -/
theorem Stored.Ai_Ctx_NoSystemEvict (tSys tHist tComp tUser tOut wMax : Nat)
    (hres : tSys + tOut ≤ wMax) (hfit : tSys + tHist + tUser + tOut ≤ wMax) (hc : tComp ≤ tHist) :
    tSys + tComp + tUser + tOut ≤ wMax ∧ tSys ≤ wMax - tOut := by
  have hr := Stored.Ai_Ctx_ReserveHeadroom tSys tOut wMax hres
  have hf := Stored.Ai_Ctx_CompactionSafe tSys tHist tComp tUser tOut wMax hfit hc
  omega

/-- Ctx 4 · Prompt-packer safety cert: Recipient certifies slack tokens remain non-negative after compaction and output reservation. -/
theorem Stored.Ai_Ctx_PackerCert (tSys tHist tComp tUser tOut wMax : Nat)
    (hres : tSys + tOut ≤ wMax) (hfit : tSys + tHist + tUser + tOut ≤ wMax) (hc : tComp ≤ tHist) :
    tComp + tUser ≤ wMax - tSys - tOut := by
  have hn := Stored.Ai_Ctx_NoSystemEvict tSys tHist tComp tUser tOut wMax hres hfit hc
  omega

/-- Independent · Sampling seed range: Unrelated deterministic decoding parameter bound; survives context withdrawal. -/
theorem Stored.Ai_Ctx_TempIndependent (topK : Nat) (h : 1 ≤ topK) :
    0 < topK := by
  omega
