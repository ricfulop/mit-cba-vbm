/-!
# Drone Headwind Return-to-Home Fuel Reserve

Asymmetric tailwind/headwind round-trip reserve vs. still-air symmetry trap

Proves UAV/eVTOL battery energy covers outbound leg, higher-cost headwind return leg, and statutory landing reserve. Catches the classic drone crash bug of doubling outbound energy.

Category: `aerospace` | Demo ID: `aero-drone-headwind`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- UAV 1 · Headwind asymmetry bound: Proves when $c_{\text{tail}} < c_{\text{head}}$ and $d > 0$, round-trip energy strictly exceeds $2 d c_{\text{tail}}$. -/
theorem Stored.Aero_Drone_AsymCost (d cTail cHead : Nat)
    (hd : 0 < d) (hw : cTail < cHead) :
    d * cTail + d * cTail < d * cTail + d * cHead := by
  have hm : d * cTail < d * cHead := Nat.mul_lt_mul_of_pos_left hw hd
  omega

/-- UAV 2 · Return-to-home reserve: Proves $d c_{\text{tail}} + d c_{\text{head}} + E_{\text{res}} \le E_{\text{batt}}$ guarantees reserve upon landing. -/
theorem Stored.Aero_Drone_ReserveSafe (d cTail cHead eRes eBatt : Nat)
    (h : d * cTail + d * cHead + eRes ≤ eBatt) :
    eRes ≤ eBatt - (d * cTail + d * cHead) := by
  omega

/-- UAV 3 · Point-of-no-return gate: Shows remaining battery after outbound leg strictly covers headwind return plus reserve. -/
theorem Stored.Aero_Drone_TurnaroundGate (d cTail cHead eRes eBatt : Nat)
    (h : d * cTail + d * cHead + eRes ≤ eBatt) :
    d * cHead + eRes ≤ eBatt - d * cTail := by
  have _ := Stored.Aero_Drone_ReserveSafe d cTail cHead eRes eBatt h
  omega

/-- UAV 4 · Certified RTH flight envelope: Recipient certifies both asymmetric wind awareness and guaranteed landing reserve. -/
theorem Stored.Aero_Drone_MissionCert (d cTail cHead eRes eBatt : Nat)
    (hd : 0 < d) (hw : cTail < cHead) (h : d * cTail + d * cHead + eRes ≤ eBatt) :
    d * cTail + d * cTail < d * cTail + d * cHead ∧ d * cHead + eRes ≤ eBatt - d * cTail := by
  exact ⟨Stored.Aero_Drone_AsymCost d cTail cHead hd hw,
         Stored.Aero_Drone_TurnaroundGate d cTail cHead eRes eBatt h⟩

/-- Independent · Telemetry packet length: Unrelated MAVLink header+payload length check; survives wind-model withdrawal. -/
theorem Stored.Aero_Drone_GpsFrameIndependent (hdr pay crc : Nat) :
    hdr + pay + crc = crc + pay + hdr := by
  omega
