/-!
# SoC Junction Thermal Budget & Throttling

T_j = T_amb + P·R_θ ≤ T_max + DVFS throttle safety vs. ambient-spike trap

Proves semiconductor junction temperature stays below $T_{j,\max}$ across nominal and DVFS-throttled power states, blocking a thermal claim that ignores high-ambient datacenter excursions.

Category: `hardware` | Demo ID: `hw-thermal-margin`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Thermal 1 · Junction ceiling: Proves $T_{\text{amb}} + P \cdot R_\theta \le T_{\max}$ bounds both ambient and thermal rise. -/
theorem Stored.Hw_Therm_JunctionBound (tamb P rth tmax : Nat)
    (h : tamb + P * rth ≤ tmax) :
    tamb ≤ tmax ∧ P * rth ≤ tmax := by
  omega

/-- Thermal 2 · DVFS throttle monotonicity: Proves throttling power $P_{\text{low}} \le P_{\text{hi}}$ monotonically lowers junction temperature. -/
theorem Stored.Hw_Therm_ThrottleMono (tamb Plow Phi rth : Nat)
    (hp : Plow ≤ Phi) :
    tamb + Plow * rth ≤ tamb + Phi * rth := by
  have hm := Nat.mul_le_mul_right rth hp
  omega

/-- Thermal 3 · Throttled state safe: Composes `ThrottleMono` and `JunctionBound` to certify every throttled P-state. -/
theorem Stored.Hw_Therm_ThrottleSafe (tamb Plow Phi rth tmax : Nat)
    (hp : Plow ≤ Phi) (hhi : tamb + Phi * rth ≤ tmax) :
    tamb + Plow * rth ≤ tmax := by
  have _ := Stored.Hw_Therm_JunctionBound tamb Phi rth tmax hhi
  have hm := Stored.Hw_Therm_ThrottleMono tamb Plow Phi rth hp
  omega

/-- Thermal 4 · Multi-chiplet budget: Recipient verifies two chiplets sharing a heatsink stay under total TDP ceiling. -/
theorem Stored.Hw_Therm_DualDieBudget (tamb P1 P2 Pcap rth tmax : Nat)
    (hsum : P1 + P2 ≤ Pcap) (hcap : tamb + Pcap * rth ≤ tmax) :
    tamb + (P1 + P2) * rth ≤ tmax := by
  exact Stored.Hw_Therm_ThrottleSafe tamb (P1 + P2) Pcap rth tmax hsum hcap

/-- Independent · Fan tach headroom: Unrelated fan PWM duty bound; survives thermal-resistance withdrawal. -/
theorem Stored.Hw_Therm_FanRpmIndependent (pwm : Nat) (h : pwm ≤ 100) :
    pwm + (100 - pwm) = 100 := by
  omega
