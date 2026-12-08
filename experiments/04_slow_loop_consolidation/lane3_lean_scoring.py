"""Check generated Lane 3 proof terms against fixed Lean theorem statements."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from scripts.lane3_lean_tasks import MAGNITUDE_DEFINITION, TRAIN, VERIFIED_PREMISES, ProofTask

TOOLCHAIN = "leanprover/lean4:v4.36.0"
TARGET = "Mathlib.Data.Int.NatAbs"
THEOREM = "clmLane3Goal"
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_CORE_NAMES = frozenset({
    "a", "b", "c", "n", "m", "h", "ha", "hp", "Int", "Nat", "fun", "_",
    "Int.natAbs_mul", "Int.natAbs_neg", "Int.natAbs_eq_zero", "Int.natAbs_pos",
    "Int.natAbs_natCast", "Int.natAbs_eq_natAbs_iff", "Nat.mul_eq_zero",
    "not_congr", "studyMagnitude",
})
_PREMISE_NAMES = frozenset(f"study_{task.name}" for task in TRAIN)
_NAME = r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*"
_TERM_TOKEN = re.compile(rf"{_NAME}|=>|\.[12]|[012():=+*<>¬↔∨↑≠-]")
_TACTIC = re.compile(r"(rw|simp only|simpa only) \[([^\[\]]+)\](?: using (.+))?")
_AXIOM_REPORT = re.compile(
    rf"^'{THEOREM}' (?:(does not depend on any axioms)|depends on axioms: \[([^\[\]]*)\])$",
    re.MULTILINE,
)
_ERROR_LINE = re.compile(r"^Candidate\.lean:\d+:\d+: error(?:\([^\n]*?\))?:[^\n]*", re.MULTILINE)


def _check_term(term: str, names: frozenset[str]) -> str:
    if "--" in term:
        raise ValueError("Comments are outside the proof grammar")
    cursor = 0
    for match in _TERM_TOKEN.finditer(term):
        if term[cursor:match.start()].strip(" "):
            raise ValueError("Unsupported term syntax")
        token = match[0]
        if token[0].isascii() and (token[0].isalpha() or token[0] == "_") and token not in names:
            raise ValueError("Unsupported identifier")
        cursor = match.end()
    if not cursor or term[cursor:].strip(" "):
        raise ValueError("Incomplete term")
    return term


def _check_tactic(tactic: str, names: frozenset[str]) -> str:
    if tactic.startswith("exact "):
        return "exact " + _check_term(tactic.removeprefix("exact "), names)
    match = _TACTIC.fullmatch(tactic)
    if match is None:
        raise ValueError("Unsupported tactic")
    keyword, rules, term = match.groups()
    if (keyword == "simpa only") != (term is not None):
        raise ValueError("Expected 'using' only with 'simpa only'")
    clean_rules = []
    for rule in rules.split(","):
        rule = rule.strip()
        reverse = rule.startswith("←")
        checked = _check_term(rule.removeprefix("←").strip(), names)
        clean_rules.append(f"← {checked}" if reverse else checked)
    result = f"{keyword} [{', '.join(clean_rules)}]"
    if term is not None:
        result += f" using {_check_term(term, names)}"
    return result


def restricted_proof(text: str, *, allow_premises: bool) -> str:
    """Validate a bounded proof body before it is inserted into the fixed wrapper."""
    if len(text) > 1024:
        raise ValueError("Proof length limit")
    text = text.replace("\r\n", "\n").strip(" \t\r\n")
    fenced = re.fullmatch(r"```(?:lean4?)?\r?\n(.+?)\r?\n```", text, re.DOTALL)
    if fenced is not None:
        text = fenced[1]
    text = text.lstrip(" \t\n").removeprefix(":=")
    lines = [line.strip(" \t") for line in text.split("\n") if line.strip(" \t")]
    if not lines:
        raise ValueError("Empty proof")
    names = _CORE_NAMES | _PREMISE_NAMES if allow_premises else _CORE_NAMES
    if len(lines) == 1:
        proof = lines[0]
        if proof.startswith("by "):
            return "by " + _check_tactic(proof.removeprefix("by "), names)
        return _check_term(proof, names)
    if lines[0] != "by" or not 2 <= len(lines) <= 6:
        raise ValueError("Expected a term or tactic block")
    if len(lines) == 2:
        return "by " + _check_tactic(lines[1], names)
    if lines[1] != "calc":
        raise ValueError("Only calc may have multiple lines")
    steps = []
    for line in lines[2:]:
        goal, sep, proof = line.partition(" := ")
        if not sep:
            raise ValueError("Expected a calc step")
        _check_term(goal, names)
        if proof.startswith("by "):
            proof = "by " + _check_tactic(proof.removeprefix("by "), names)
        else:
            proof = _check_term(proof, names)
        steps.append(f"    {goal} := {proof}")
    return "by\n  calc\n" + "\n".join(steps)


def check_generated_proof(
    task: ProofTask, text: str, *, lean: Path, env: dict[str, str],
) -> dict:
    """Return a binary verdict with the matching axiom line from a fresh Lean build."""
    has_premises = task.role != "train"
    try:
        proof = restricted_proof(text, allow_premises=has_premises)
    except ValueError:
        return {"accepted": False, "status": "unsupported_proof", "axiom_report": None}
    premises = VERIFIED_PREMISES if has_premises else MAGNITUDE_DEFINITION
    with TemporaryDirectory(prefix="clm-lane3-proof-") as temporary:
        directory = Path(temporary)
        source = directory / "Candidate.lean"
        artifact = source.with_suffix(".olean")
        source.write_text(
            f"import {TARGET}\nset_option maxHeartbeats 100000\n{premises}"
            f"theorem {THEOREM} {task.statement} := {proof}\n#print axioms {THEOREM}\n",
            encoding="utf-8",
        )
        try:
            result = subprocess.run(
                [str(lean), f"+{TOOLCHAIN}", "-DwarningAsError=true", "-o", artifact.name, source.name],
                cwd=directory, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=10, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"accepted": False, "status": "timeout", "axiom_report": None}
        records = list(_AXIOM_REPORT.finditer(result.stdout))
        axiom_report = records[0][0] if len(records) == 1 else None
        if result.returncode != 0 or not artifact.is_file():
            first_error = _ERROR_LINE.search(result.stdout) or _ERROR_LINE.search(result.stderr)
            return {
                "accepted": False, "status": "kernel_rejected", "axiom_report": axiom_report,
                "first_error": first_error[0][:240] if first_error else None,
            }
        if axiom_report is None:
            return {"accepted": False, "status": "missing_axiom_report", "axiom_report": None}
        axioms = {name.strip() for name in (records[0][2] or "").split(",") if name.strip()}
        accepted = axioms <= STANDARD_AXIOMS
        return {
            "accepted": accepted, "status": "ok" if accepted else "untrusted_axiom",
            "axiom_report": axiom_report,
        }
