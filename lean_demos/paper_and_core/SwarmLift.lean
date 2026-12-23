/-!
# Multi-Model Swarm Harvest

3 models prove parallel algebraic branches; fast model harvests all 3 in ~1 ms

Demonstrates the Fig. 4B multi-model lift workflow: Fable 5.2, Neon, and Astra 6.3 build three parallel algebraic branches (square identity, sum of odd numbers, cube expansion, telescoping difference), and the recipient model harvests all three in one kernel-checked step.

Category: `killer-apps` | Demo ID: `swarm-lift`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Branch A · Square binomial: Proves $(n+1)^2 = n^2 + 2n + 1$. -/
theorem Stored.Swarm_SquareStep (n : Nat) :
    (n + 1) * (n + 1) = n * n + 2 * n + 1 := by
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
  omega

/-- Branch A · Sum of odd numbers: Inducts using `SquareStep`: $\sum_{k<n}(2k+1) = n^2$. -/
theorem Stored.Swarm_SumOddsEqSq (n : Nat) :
    Nat.rec (motive := fun _ => Nat) 0 (fun k acc => acc + (2 * k + 1)) n = n * n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    change Nat.rec (motive := fun _ => Nat) 0 (fun j acc => acc + (2 * j + 1)) k + (2 * k + 1) = (k + 1) * (k + 1)
    rw [ih, Stored.Swarm_SquareStep k]
    omega

/-- Branch B · Cube expansion: Parallel branch proving $(n+1)^3 = n^3 + 3n^2 + 3n + 1$. -/
theorem Stored.Swarm_CubeStep (n : Nat) :
    (n + 1) * (n + 1) * (n + 1) = n * n * n + 3 * (n * n) + 3 * n + 1 := by
  have hsq : (n + 1) * (n + 1) = n * n + 2 * n + 1 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
  rw [hsq, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add]
  have h2 : 2 * n * n = 2 * (n * n) := Nat.mul_assoc 2 n n
  omega

/-- Branch C · Consecutive squares: Proves $(n+1)^2 - n^2 = 2n + 1$ using `SquareStep`. -/
theorem Stored.Swarm_DiffSquares (n : Nat) :
    (n + 1) * (n + 1) - n * n = 2 * n + 1 := by
  rw [Stored.Swarm_SquareStep n]
  omega

/-- Branch C · Odd telescope: Joins `SumOddsEqSq` and `DiffSquares`. -/
theorem Stored.Swarm_OddTelescope (n : Nat) :
    Nat.rec (motive := fun _ => Nat) 0 (fun k acc => acc + (2 * k + 1)) (n + 1) - n * n = 2 * n + 1 := by
  rw [Stored.Swarm_SumOddsEqSq (n + 1), Stored.Swarm_DiffSquares n]

/-- Harvest · Combined swarm theorem: Recipient harvests all 3 verified branches in ~1 ms. -/
theorem Stored.Swarm_FastModelHarvest (n : Nat) :
    Nat.rec (motive := fun _ => Nat) 0 (fun k acc => acc + (2 * k + 1)) n = n * n ∧
    (n + 1) * (n + 1) * (n + 1) = n * n * n + 3 * (n * n) + 3 * n + 1 ∧
    Nat.rec (motive := fun _ => Nat) 0 (fun k acc => acc + (2 * k + 1)) (n + 1) - n * n = 2 * n + 1 :=
  ⟨Stored.Swarm_SumOddsEqSq n, Stored.Swarm_CubeStep n, Stored.Swarm_OddTelescope n⟩
