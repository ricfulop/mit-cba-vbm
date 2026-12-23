/-!
# Living Spec & Change-Impact Engine

7-block robotics safety spec — click What-If Edit in DAG to test assumption changes in ms

Models a living control-barrier safety specification across Fable 5.2, Neon, and Astra 6.3: braking margin, speed envelope, one-step stop, multi-step barrier, collision-freedom, mission certification, plus independent telemetry checksum. Open the Library DAG and click What-If Edit on `Spec_BrakeMargin` to watch Lean re-check only the affected safety guarantees.

Category: `killer-apps` | Demo ID: `spec-change-impact`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- Spec 1 · Braking margin: Requires $d_{\text{brake}} + b \le d_{\text{obs}} \implies d_{\text{brake}} \le d_{\text{obs}}$. -/
theorem Stored.Spec_BrakeMargin (d_brake buf d_obs : Nat)
    (h : d_brake + buf ≤ d_obs) : d_brake ≤ d_obs := by
  omega

/-- Spec 2 · Speed envelope: Bounds $v \le v_{\max} \implies 2v \le 2v_{\max}$. -/
theorem Stored.Spec_SpeedEnvelope (v vmax : Nat)
    (h : v ≤ vmax) : 2 * v ≤ 2 * vmax := by
  omega

/-- Spec 3 · One-step safe stop: Joins `BrakeMargin` and `SpeedEnvelope` into $2v < d_{\text{obs}}$. -/
theorem Stored.Spec_SafeStopOneStep (d_brake buf d_obs v vmax : Nat)
    (hb : d_brake + buf ≤ d_obs) (hv : v ≤ vmax) (hlim : 2 * vmax < d_brake) :
    d_brake ≤ d_obs ∧ 2 * v < d_obs := by
  have hdm := Stored.Spec_BrakeMargin d_brake buf d_obs hb
  have hve := Stored.Spec_SpeedEnvelope v vmax hv
  exact ⟨hdm, Nat.lt_of_le_of_lt hve (Nat.lt_of_lt_of_le hlim hdm)⟩

/-- Spec 4 · Multi-step barrier: Lifts one-step stop to all discrete ticks $t \in \N$. -/
theorem Stored.Spec_MultiStepBarrier (d_brake buf d_obs v vmax : Nat → Nat)
    (hb : ∀ t, d_brake t + buf t ≤ d_obs t)
    (hv : ∀ t, v t ≤ vmax t)
    (hlim : ∀ t, 2 * vmax t < d_brake t) (t : Nat) :
    d_brake t ≤ d_obs t ∧ 2 * v t < d_obs t :=
  Stored.Spec_SafeStopOneStep (d_brake t) (buf t) (d_obs t) (v t) (vmax t) (hb t) (hv t) (hlim t)

/-- Spec 5 · Collision freedom: Proves $0 < d_{\text{obs}}(t)$ for every tick $t$. -/
theorem Stored.Spec_CollisionFree (d_brake buf d_obs v vmax : Nat → Nat)
    (hb : ∀ t, d_brake t + buf t ≤ d_obs t)
    (hv : ∀ t, v t ≤ vmax t)
    (hlim : ∀ t, 2 * vmax t < d_brake t) (t : Nat) :
    0 < d_obs t := by
  have hstep := Stored.Spec_MultiStepBarrier d_brake buf d_obs v vmax hb hv hlim t
  exact Nat.lt_of_le_of_lt (Nat.zero_le (2 * v t)) hstep.2

/-- Spec 6 · Mission certificate: Top-level certificate combining collision freedom and speed envelope. -/
theorem Stored.Spec_MissionCertified (d_brake buf d_obs v vmax : Nat → Nat)
    (hb : ∀ t, d_brake t + buf t ≤ d_obs t)
    (hv : ∀ t, v t ≤ vmax t)
    (hlim : ∀ t, 2 * vmax t < d_brake t) (t : Nat) :
    0 < d_obs t ∧ 2 * v t ≤ 2 * vmax t :=
  ⟨Stored.Spec_CollisionFree d_brake buf d_obs v vmax hb hv hlim t,
   Stored.Spec_SpeedEnvelope (v t) (vmax t) (hv t)⟩

/-- Independent · Telemetry framing: Unrelated checksum associativity; survives braking surgery. -/
theorem Stored.Spec_TelemetryChecksum (hdr body crc : Nat) :
    (hdr + body) + crc = hdr + (body + crc) :=
  Nat.add_assoc hdr body crc
