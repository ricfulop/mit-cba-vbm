/-!
# Sub-Agent Fan-Out Spend & Token Budget Ceiling

Hierarchical budget partitioning across parallel sub-agents vs. runaway fan-out trap

Proves that an orchestrator spawning parallel sub-agents cannot exceed its root dollar/token budget when each child's allocation is carved strictly from remaining parent budget. Blocks the runaway-bill trap where every child inherits the full root cap independently.

Category: `ai-safety` | Demo ID: `ai-spend-tree`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Spend 1 · Root budget partition: Proves parent spend plus allocated child budgets $b_1 + b_2 + b_3$ fits inside $B_{\text{root}}$. -/
theorem Stored.Ai_Spend_Partition (cPar b1 b2 b3 bRoot : Nat)
    (h : cPar + b1 + b2 + b3 ≤ bRoot) :
    b1 + b2 + b3 ≤ bRoot - cPar ∧ cPar ≤ bRoot := by
  omega

/-- Spend 2 · Per-worker actuals ≤ allocations: Proves summing individually bounded worker spends $s_i \le b_i$ stays within total allocation. -/
theorem Stored.Ai_Spend_WorkerCaps (s1 s2 s3 b1 b2 b3 : Nat)
    (h1 : s1 ≤ b1) (h2 : s2 ≤ b2) (h3 : s3 ≤ b3) :
    s1 + s2 + s3 ≤ b1 + b2 + b3 := by
  omega

/-- Spend 3 · Composed tree spend ceiling: Composes `Partition` and `WorkerCaps` to prove total orchestrator + worker spend $\le B_{\text{root}}$. -/
theorem Stored.Ai_Spend_TreeSafe (cPar s1 s2 s3 b1 b2 b3 bRoot : Nat)
    (hp : cPar + b1 + b2 + b3 ≤ bRoot)
    (h1 : s1 ≤ b1) (h2 : s2 ≤ b2) (h3 : s3 ≤ b3) :
    cPar + s1 + s2 + s3 ≤ bRoot := by
  have _ := Stored.Ai_Spend_Partition cPar b1 b2 b3 bRoot hp
  have hw := Stored.Ai_Spend_WorkerCaps s1 s2 s3 b1 b2 b3 h1 h2 h3
  omega

/-- Spend 4 · Zero-overrun billing cert: Recipient certifies unspent refund plus actual spend stays strictly bounded by $B_{\text{root}}$. -/
theorem Stored.Ai_Spend_BillingCert (cPar s1 s2 s3 b1 b2 b3 bRoot : Nat)
    (hp : cPar + b1 + b2 + b3 ≤ bRoot)
    (h1 : s1 ≤ b1) (h2 : s2 ≤ b2) (h3 : s3 ≤ b3) :
    cPar + s1 + s2 + s3 ≤ bRoot ∧ (b1 - s1) + (b2 - s2) + (b3 - s3) + (cPar + s1 + s2 + s3) ≤ bRoot := by
  have ht := Stored.Ai_Spend_TreeSafe cPar s1 s2 s3 b1 b2 b3 bRoot hp h1 h2 h3
  omega

/-- Independent · Max-retry counter: Unrelated exponential-backoff retry bound; survives budget withdrawal. -/
theorem Stored.Ai_Spend_RetryIndependent (retries maxRetries : Nat)
    (h : retries ≤ maxRetries) :
    retries ≤ maxRetries + 1 := by
  omega
