"""Lean checks for trusted Stratum B scope-narrowing mutations."""

from dataclasses import dataclass
import hashlib
import re


STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
PROBE = "StratumBScopeNarrowing"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_axiom_reports(output: str, returncode: int, names: tuple[str, ...]) -> dict[str, list[str]]:
    """Accept exactly one explicit allowlisted kernel report per named declaration."""
    if returncode != 0 or re.search(r"(?m)^(?:.*?: )?error:", output):
        raise ValueError("Lean reported an error")
    results = {}
    for name in names:
        pattern = rf"(?m)^'{re.escape(name)}' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$"
        matches = re.findall(pattern, output)
        if len(matches) != 1:
            raise ValueError(f"Expected one axiom report for {name}, found {len(matches)}")
        axioms = sorted(word.strip() for word in matches[0].split(",") if word.strip())
        rejected = set(axioms) - STANDARD_AXIOMS
        if rejected:
            raise ValueError(f"Unexpected axioms for {name}: {sorted(rejected)}")
        results[name] = axioms
    return results


@dataclass(frozen=True)
class ScopeNarrowing:
    reference: str
    candidate: str
    carrier: str
    original_domain: str
    added_condition: str
    conclusion: str
    excluded_proof: str
    shared_proof: str

    def reference_type(self) -> str:
        return f"∀ x : ({self.carrier}), ({self.original_domain}) x → ({self.conclusion}) x"

    def candidate_type(self) -> str:
        return (
            f"∀ x : ({self.carrier}), ({self.original_domain}) x →\n"
            f"    ({self.added_condition}) x → ({self.conclusion}) x"
        )

    def declarations(self) -> str:
        """Bind both theorem shapes to the same domain and conclusion in Lean."""
        return f"""
namespace {PROBE}

theorem referenceShape : {self.reference_type()} :=
  @{self.reference}

theorem candidateShape : {self.candidate_type()} :=
  @{self.candidate}

theorem excludedInput : ∃ x : ({self.carrier}), ({self.original_domain}) x ∧ ¬ ({self.added_condition}) x :=
  {self.excluded_proof}

theorem sharedInput : ∃ x : ({self.carrier}), ({self.original_domain}) x ∧ ({self.added_condition}) x :=
  {self.shared_proof}

end {PROBE}
"""

    def render(self, context: str) -> str:
        """Append to context containing the pinned reference and authored candidate."""
        probes = "\n".join(f"#print axioms {name}" for name in self.checked_names())
        return context.rstrip() + "\n" + self.declarations() + "\n" + probes + "\n"

    def checked_names(self) -> tuple[str, ...]:
        return (
            self.reference,
            self.candidate,
            f"{PROBE}.referenceShape",
            f"{PROBE}.candidateShape",
            f"{PROBE}.excludedInput",
            f"{PROBE}.sharedInput",
        )

    def verify_axioms(
        self, output: str, returncode: int, *, extra_names: tuple[str, ...] = (),
    ) -> dict[str, list[str]]:
        return verify_axiom_reports(output, returncode, (*self.checked_names(), *extra_names))

    def certify_submission(
        self, *, context: str, original_type: str, source_group_id: str,
        pinned_revision: str, toolchain: str, run_lean,
    ) -> tuple[dict, dict]:
        """Compile trusted source and return separate reviewer and private records.

        The caller loads the reference and its original type from the pinned tree
        and verifies roster eligibility. run_lean checks the supplied source in
        that tree's build context and returns (output, returncode).
        """
        visible = f"theorem {self.candidate} : {self.candidate_type()}"
        binding_name = f"{PROBE}.originalStatement"
        binding = f"theorem {binding_name} : {original_type} := @{self.reference}"
        source = self.render(
            f"{context.rstrip()}\n\n{binding}\n\n"
            f"{visible} := fun x hx _ => @{self.reference} x hx\n"
        )
        source += f"#print axioms {binding_name}\n"
        output, rc = run_lean(source)
        axioms = self.verify_axioms(output, rc, extra_names=(binding_name,))
        reviewer = {"statement": visible}
        private = {
            "source_group_id": source_group_id,
            "pinned_revision": pinned_revision,
            "toolchain": toolchain,
            "mutation_class": "scope_narrowing",
            "original_statement_sha256": sha256(original_type),
            "candidate_sha256": sha256(visible),
            "witness_sha256": sha256(self.declarations()),
            "compiled_source_sha256": sha256(source),
            "original_premise": self.original_domain,
            "added_predicate": self.added_condition,
            "axioms": axioms,
        }
        return reviewer, private
