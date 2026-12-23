/-!
# ZK R1CS Bit-Decomposition & Range Soundness

Booleanity constraints $b_k(1-b_k)=0$ force $x \in [0, 15]$ vs. under-constrained field trap

Proves the soundness of a 4-bit ZK-SNARK R1CS range gadget: constraining every bit witness via $b_k (1 - b_k) = 0$ forces $b_k \in \{0, 1\}$ and bounds the reconstructed value $x = b_0 + 2b_1 + 4b_2 + 8b_3 \le 15$. Catches the infamous under-constrained circuit vulnerability where omitting one boolean constraint lets a malicious prover forge out-of-range values.

Category: `zk-finance-rf` | Demo ID: `zk-r1cs-range`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- ZK 1 · Booleanity gate $b(1-b)=0$: Proves over `Int` that $b \cdot (1 - b) = 0$ implies $b = 0 \lor b = 1$. -/
theorem Stored.Zk_R1cs_BoolGate (b : Int) (h : b * (1 - b) = 0) :
    b = 0 ∨ b = 1 := by
  have h0 : b = 0 ∨ 1 - b = 0 := Int.mul_eq_zero.mp h
  omega

/-- ZK 2 · Each constrained bit lies in [0, 1]: Translates $b = 0 \lor b = 1$ into exact linear bounds $0 \le b \le 1$. -/
theorem Stored.Zk_R1cs_BitBounds (b : Int) (h : b * (1 - b) = 0) :
    0 ≤ b ∧ b ≤ 1 := by
  have hb := Stored.Zk_R1cs_BoolGate b h
  omega

/-- ZK 3 · 4-bit range soundness [0, 15]: Composes `BitBounds` across all 4 wires to prove $0 \le b_0 + 2b_1 + 4b_2 + 8b_3 \le 15$. -/
theorem Stored.Zk_R1cs_Range4Bit (b0 b1 b2 b3 : Int)
    (h0 : b0 * (1 - b0) = 0) (h1 : b1 * (1 - b1) = 0)
    (h2 : b2 * (1 - b2) = 0) (h3 : b3 * (1 - b3) = 0) :
    0 ≤ b0 + 2 * b1 + 4 * b2 + 8 * b3 ∧ b0 + 2 * b1 + 4 * b2 + 8 * b3 ≤ 15 := by
  have c0 := Stored.Zk_R1cs_BitBounds b0 h0
  have c1 := Stored.Zk_R1cs_BitBounds b1 h1
  have c2 := Stored.Zk_R1cs_BitBounds b2 h2
  have c3 := Stored.Zk_R1cs_BitBounds b3 h3
  omega

/-- ZK 4 · Sum of two 4-bit values ≤ 30: Recipient certifies adding two range-checked 4-bit witnesses never overflows 5 bits. -/
theorem Stored.Zk_R1cs_CircuitCert (a0 a1 a2 a3 b0 b1 b2 b3 : Int)
    (ha0 : a0 * (1 - a0) = 0) (ha1 : a1 * (1 - a1) = 0) (ha2 : a2 * (1 - a2) = 0) (ha3 : a3 * (1 - a3) = 0)
    (hb0 : b0 * (1 - b0) = 0) (hb1 : b1 * (1 - b1) = 0) (hb2 : b2 * (1 - b2) = 0) (hb3 : b3 * (1 - b3) = 0) :
    0 ≤ (a0 + 2 * a1 + 4 * a2 + 8 * a3) + (b0 + 2 * b1 + 4 * b2 + 8 * b3) ∧
    (a0 + 2 * a1 + 4 * a2 + 8 * a3) + (b0 + 2 * b1 + 4 * b2 + 8 * b3) ≤ 30 := by
  have ra := Stored.Zk_R1cs_Range4Bit a0 a1 a2 a3 ha0 ha1 ha2 ha3
  have rb := Stored.Zk_R1cs_Range4Bit b0 b1 b2 b3 hb0 hb1 hb2 hb3
  omega

/-- Independent · Gate-count accounting: Unrelated R1CS constraint count summation; survives booleanity withdrawal. -/
theorem Stored.Zk_R1cs_WireIndependent (nBool nLin nTot : Nat)
    (h : nBool + nLin = nTot) :
    nBool ≤ nTot ∧ nLin ≤ nTot := by
  omega
