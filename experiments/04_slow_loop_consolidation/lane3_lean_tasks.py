"""NatAbs-sourced Lean lesson, stage-probe and held transfer fixtures."""

from dataclasses import dataclass

MAGNITUDE_DEFINITION = "def studyMagnitude (a : Int) : Nat := a.natAbs\n"


@dataclass(frozen=True)
class ProofTask:
    name: str
    role: str
    skills: tuple[str, ...]
    statement: str
    proof: str


TRAIN = (
    ProofTask("multiply", "train", ("multiply",),
              "(a b : Int) : studyMagnitude (a * b) = studyMagnitude a * studyMagnitude b",
              "Int.natAbs_mul a b"),
    ProofTask("negate", "train", ("negate",),
              "(a : Int) : studyMagnitude (-a) = studyMagnitude a",
              "Int.natAbs_neg a"),
    ProofTask("zero", "train", ("zero",),
              "(a : Int) : studyMagnitude a = 0 ↔ a = 0",
              "Int.natAbs_eq_zero"),
    ProofTask("positive", "train", ("positive",),
              "(a : Int) : 0 < studyMagnitude a ↔ a ≠ 0",
              "Int.natAbs_pos"),
    ProofTask("cast", "train", ("cast",),
              "(n : Nat) : studyMagnitude (n : Int) = n",
              "Int.natAbs_natCast n"),
    ProofTask("equal_magnitudes", "train", ("equal_magnitudes",),
              "(a b : Int) : studyMagnitude a = studyMagnitude b ↔ a = b ∨ a = -b",
              "Int.natAbs_eq_natAbs_iff"),
)

# Later prompts may use the proven primitives under local names. The lessons themselves
# receive only the definition above, so the local aliases cannot give away their targets.
VERIFIED_PREMISES = MAGNITUDE_DEFINITION + "".join(
    f"theorem study_{task.name} {task.statement} := {task.proof}\n" for task in TRAIN
)

PROBES = (
    ProofTask("triple_product", "probe", ("multiply",),
              "(a b c : Int) : studyMagnitude ((a * b) * c) = studyMagnitude a * studyMagnitude b * studyMagnitude c",
              "by simp only [study_multiply]"),
    ProofTask("double_negation", "probe", ("negate",),
              "(a : Int) : studyMagnitude (-(-a)) = studyMagnitude a",
              "by simp only [study_negate]"),
    ProofTask("nonzero_equivalence", "probe", ("zero",),
              "(a : Int) : studyMagnitude a ≠ 0 ↔ a ≠ 0",
              "not_congr (study_zero a)"),
    ProofTask("positive_from_nonzero", "probe", ("positive",),
              "(a : Int) (ha : a ≠ 0) : 0 < studyMagnitude a",
              "(study_positive a).2 ha"),
    ProofTask("cast_of_sum", "probe", ("cast",),
              "(n m : Nat) : studyMagnitude (↑(n + m) : Int) = n + m",
              "study_cast (n + m)"),
    ProofTask("sign_cases_from_match", "probe", ("equal_magnitudes",),
              "(a b : Int) (h : studyMagnitude a = studyMagnitude b) : a = b ∨ a = -b",
              "(study_equal_magnitudes a b).1 h"),
)

HELD = (
    ProofTask("negative_factor", "held", ("multiply", "negate"),
              "(a b : Int) : studyMagnitude ((-a) * b) = studyMagnitude a * studyMagnitude b",
              "by rw [study_multiply, study_negate]"),
    ProofTask("zero_product", "held", ("multiply", "zero"),
              "(a b : Int) : studyMagnitude (a * b) = 0 ↔ a = 0 ∨ b = 0",
              "by simp only [study_multiply, Nat.mul_eq_zero, study_zero]"),
    ProofTask("cast_times_negative", "held", ("multiply", "cast", "negate"),
              "(n : Nat) (a : Int) : studyMagnitude ((n : Int) * (-a)) = n * studyMagnitude a",
              "by rw [study_multiply, study_cast, study_negate]"),
    ProofTask("negative_magnitude_match", "held", ("negate", "equal_magnitudes"),
              "(a b : Int) : studyMagnitude (-a) = studyMagnitude b ↔ a = b ∨ a = -b",
              "by rw [study_negate, study_equal_magnitudes]"),
    ProofTask("zero_precludes_positive", "held", ("zero", "positive"),
              "(a : Int) (h : studyMagnitude a = 0) : ¬ 0 < studyMagnitude a",
              "fun hp => (study_positive a).1 hp ((study_zero a).1 h)"),
    ProofTask("natural_target_sign_cases", "held", ("cast", "equal_magnitudes"),
              "(a : Int) (n : Nat) : studyMagnitude a = n ↔ a = (n : Int) ∨ a = -(n : Int)",
              "by\n  calc\n    (studyMagnitude a = n) ↔ (studyMagnitude a = studyMagnitude (n : Int)) := by rw [study_cast]\n"
              "    _ ↔ _ := study_equal_magnitudes a (n : Int)"),
)

TASKS = TRAIN + PROBES + HELD
