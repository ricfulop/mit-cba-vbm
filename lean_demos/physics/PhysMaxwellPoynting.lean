/-!
# Poynting Flux Orthogonality & Max Power Transfer

Exact 3D E⊥S, B⊥S electromagnetic wave theorem & impedance matching

Proves identically in 3D integer coordinates that the Poynting flux $\mathbf{S} = \mathbf{E} \times \mathbf{B}$ is orthogonal to both $\mathbf{E}$ and $\mathbf{B}$, proves the exact maximum power transfer theorem $4 R_s R_L \le (R_s + R_L)^2$, and verifies Kirchhoff current conservation.

Category: `physics` | Demo ID: `phys-maxwell-poynting`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- EM 1 · E ⊥ Poynting S: Exact 3D scalar triple product cancellation. -/
theorem Stored.Phys_Maxwell_EOrthoPoynting (ex ey ez bx by_ bz : Int) :
    ex * (ey * bz - ez * by_) + ey * (ez * bx - ex * bz) + ez * (ex * by_ - ey * bx) = 0 := by
  simp [Int.mul_sub, Int.mul_comm, Int.mul_left_comm, Int.mul_assoc]
  omega

/-- EM 2 · B ⊥ Poynting S: Exact 3D orthogonality for the magnetic field. -/
theorem Stored.Phys_Maxwell_BOrthoPoynting (ex ey ez bx by_ bz : Int) :
    bx * (ey * bz - ez * by_) + by_ * (ez * bx - ex * bz) + bz * (ex * by_ - ey * bx) = 0 := by
  simp [Int.mul_sub, Int.mul_comm, Int.mul_left_comm, Int.mul_assoc]
  omega

/-- EM 3 · Transverse wave flux: Combines both orthogonality certificates. -/
theorem Stored.Phys_Maxwell_TransverseEM (ex ey ez bx by_ bz : Int) :
    ex * (ey * bz - ez * by_) + ey * (ez * bx - ex * bz) + ez * (ex * by_ - ey * bx) = 0 ∧
    bx * (ey * bz - ez * by_) + by_ * (ez * bx - ex * bz) + bz * (ex * by_ - ey * bx) = 0 := by
  exact ⟨Stored.Phys_Maxwell_EOrthoPoynting ex ey ez bx by_ bz,
         Stored.Phys_Maxwell_BOrthoPoynting ex ey ez bx by_ bz⟩

/-- EM 4 · Impedance match bound: Exact $4 R_s R_L \le (R_s + R_L)^2$ via $(R_s - R_L)^2 \ge 0$. -/
theorem Stored.Phys_Maxwell_MaxPowerTransfer (Rs RL : Int) :
    4 * (Rs * RL) ≤ (Rs + RL) * (Rs + RL) := by
  have hid : (Rs + RL) * (Rs + RL) - 4 * (Rs * RL) = (Rs - RL) * (Rs - RL) := by
    simp [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_comm]
    omega
  have hsq : 0 ≤ (Rs - RL) * (Rs - RL) := by
    cases Int.le_total 0 (Rs - RL) with
    | inl h => exact Int.mul_nonneg h h
    | inr h =>
      have hn : 0 ≤ -(Rs - RL) := by omega
      have hp := Int.mul_nonneg hn hn
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hp
      exact hp
  omega

/-- Independent · Kirchhoff KCL: Node current conservation; survives Poynting withdrawal. -/
theorem Stored.Phys_Maxwell_KirchhoffCurrent (i1 i2 i3 i4 : Int)
    (h1 : i1 = i2 + i3) (h2 : i3 = i4) :
    i1 = i2 + i4 := by
  omega
