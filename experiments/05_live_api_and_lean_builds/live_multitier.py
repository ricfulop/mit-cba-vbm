"""Live multi-tier stream: the 24-task manifest and a 106-task open-ended stream.

tasks() keeps the 24 fixed manifests that the receipt and retraction probes import. run_stream()
runs the expanded stream over five families: T1 polynomial coefficients, T2 Z3-checked clamp and
parity, T2 Python-tested affine, T3 kinetic energy and T4 corroborated sums. Each family has
canonical wording, and six tasks use out-of-distribution wording. Reuse is routed from question
text alone, never from a task or manifest identifier, and unknown wording defers. Accepted blocks
become SQLite receipts signed with ssh-keygen (Ed25519). A mid-stream retraction exercises the
fallback path.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vbm.live_scoring import (  # noqa: E402
    Manifest,
    assess,
    corroborates,
    physical_monomial_matches,
    polynomial_matches,
    python_matches,
    python_outputs,
)
from vbm.schema import Tier  # noqa: E402
from vbm.smt_equiv import Z3, smt_equivalence  # noqa: E402
from live_claude_pilot import (  # noqa: E402
    MODEL,
    USAGE_KEYS,
    ClaudeCLI,
    RateLimited,
    Task,
    execute_polynomial,
    execute_t2,
    run,
    solve,
)

SMOKE_DOMAIN = range(-10, 11)
DOMAIN = range(-(1 << 31), 1 << 31)
CHECKER_VERSION = "2-int32-z3"


def integer_expression(node: ast.expr, depth: int = 0) -> bool:
    """Keep the return type and Python arithmetic semantics within the SMT subset."""
    if depth > 10:
        return False
    depth += 1
    if isinstance(node, ast.Constant):
        return type(node.value) is int and abs(node.value) <= 10_000
    if isinstance(node, ast.Name):
        return node.id in {"x", "y"}
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.FloorDiv))
            and integer_expression(node.left, depth)
            and integer_expression(node.right, depth)
        )
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and integer_expression(node.operand, depth)
    if isinstance(node, ast.IfExp):
        test = node.test
        return (
            isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.NotEq, ast.Gt, ast.GtE, ast.Lt, ast.LtE))
            and integer_expression(test.left, depth)
            and integer_expression(test.comparators[0], depth)
            and integer_expression(node.body, depth)
            and integer_expression(node.orelse, depth)
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        counts = {"abs": 1, "min": 2, "max": 2}
        return len(node.args) == counts.get(node.func.id) and all(
            integer_expression(arg, depth) for arg in node.args
        )
    return False


def pure_integer_function(artifact: object) -> bool:
    if not isinstance(artifact, str) or not 0 < len(artifact) <= 4096:
        return False
    try:
        module = ast.parse(artifact)
    except (ValueError, SyntaxError, RecursionError):
        return False
    if len(module.body) != 1 or not isinstance(function := module.body[0], ast.FunctionDef):
        return False
    args = function.args
    if (
        function.name != "solve" or function.decorator_list or function.returns or function.type_params
        or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
        or [arg.arg for arg in args.args] != ["x", "y"] or any(arg.annotation for arg in args.args)
        or len(function.body) != 1 or not isinstance(statement := function.body[0], ast.Return)
        or statement.value is None
    ):
        return False
    return sum(1 for _ in ast.walk(statement.value)) <= 140 and integer_expression(statement.value)


def t2_certificate(reference: Callable[[int, int], int]) -> tuple[Callable[[object], bool], str]:
    reference_src = dedent(inspect.getsource(reference))
    held_out = [((x, y), reference(x, y)) for x in SMOKE_DOMAIN for y in SMOKE_DOMAIN]
    bounds = [(DOMAIN.start, DOMAIN.stop - 1)] * 2

    @lru_cache(maxsize=128)
    def verify_source(source: str) -> bool:
        if not python_matches(source, "solve", held_out):
            return False

        def replay(x: int, y: int) -> int:
            outputs = python_outputs(source, "solve", [(x, y)])
            if outputs is None:
                raise ValueError("Sandboxed replay did not return an integer")
            return outputs[0]

        verdict = smt_equivalence(source, reference_src, bounds, replay, reference, timeout_s=5)
        return verdict["verdict"] == "equivalent" and verdict["theory"] == "int"

    def verify(artifact: object) -> bool:
        return isinstance(artifact, str) and pure_integer_function(artifact) and verify_source(artifact)

    return verify, hashlib.sha256(reference_src.encode()).hexdigest()


def tasks() -> list[Task]:
    def clamp(x: int, y: int) -> int:
        return max(-30, min(30, 7*x - 4*y)) + (x*y % 11) - abs(x-y)

    def parity(x: int, y: int) -> int:
        return ((x*x + 2*y) if y % 2 == 0 else (3*x - y*y)) % 31 - abs(x+y)

    verify_clamp, clamp_ref = t2_certificate(clamp)
    verify_parity, parity_ref = t2_certificate(parity)
    python_contract = (
        "Artifact must be Python source defining solve(x, y) for all signed 32-bit integer inputs, "
        "using Python's exact integer arithmetic. Use one integer return expression without "
        "assignments, imports, annotations or decorators. For min/max use two positional arguments."
    )
    stream = []
    for i, (x, y) in enumerate(((-7, 8), (9, -6), (-10, -9), (8, 10))):
        tx, ty = (DOMAIN.start, DOMAIN.stop - 1) if i == 3 else (x, y)
        polynomial_a = ((x-3)**2 + (2*x+5)*(x-4))*(x+1) - 3*x
        polynomial_b = ((x+2)*(x-5))**2 - (x-1)**3 + 4*x
        mass_g, speed_kmh, added_kmh, second_kg = 4000+2000*i, 36+18*i, 54+18*i, 6+2*i
        start_m_s = Fraction(speed_kmh*5, 18)
        end_m_s = Fraction((speed_kmh+added_kmh)*5, 18)
        energy = (Fraction(mass_g, 2000) + Fraction(second_kg, 2))*(end_m_s**2 - start_m_s**2)
        if energy.denominator != 1:
            raise ValueError("Energy fixture must have an exact integer answer")
        rng = random.Random(481 + i)
        sequence = [rng.randint(-39, 39) for _ in range(24)]
        checksum = 55
        for item in sequence:
            checksum = (11*checksum + 7*item - 13) % 97
        stream.extend([
            Task(
                Manifest("cubic", Tier.T1_EXACT_NUMERIC, polynomial_a, lambda a: polynomial_matches(a, (-11,-23,-6,3))),
                f"Evaluate ((x-3)^2 + (2x+5)(x-4))(x+1) - 3x at x={x}. "
                "The artifact is the complete integer coefficient list in ascending polynomial degree.",
                "Exact cubic coefficients", polynomial_input=x,
            ),
            Task(
                Manifest("quartic", Tier.T1_EXACT_NUMERIC, polynomial_b, lambda a: polynomial_matches(a, (101,61,-8,-7,1))),
                f"Evaluate ((x+2)(x-5))^2 - (x-1)^3 + 4x at x={x}. "
                "The artifact is the complete integer coefficient list in ascending polynomial degree.",
                "Exact quartic coefficients", polynomial_input=x,
            ),
            Task(
                Manifest("clamp", Tier.T2_CODE_TESTED, clamp(tx, ty), verify_clamp),
                f"For x={tx}, y={ty}, clamp 7*x−4*y into [-30,30], add the nonnegative remainder of x*y modulo 11, "
                f"then subtract abs(x−y). {python_contract}",
                "Clamped affine, modular product and distance over bounded integers",
                executable_args=(tx,ty), executable_domain=DOMAIN,
                checker_version=CHECKER_VERSION, reference_sha256=clamp_ref,
            ),
            Task(
                Manifest("parity", Tier.T2_CODE_TESTED, parity(ty, tx), verify_parity),
                f"For x={ty}, y={tx}, set n to x*x+2*y if y is even and 3*x−y*y otherwise. "
                f"Return the nonnegative remainder of n modulo 31 minus abs(x+y). {python_contract}",
                "Parity-dependent quadratic and modular distance over bounded integers",
                executable_args=(ty,tx), executable_domain=DOMAIN,
                checker_version=CHECKER_VERSION, reference_sha256=parity_ref,
            ),
            Task(
                Manifest(
                    "energy_change", Tier.T3_PHYSICAL_CHECKED, int(energy),
                    lambda a: physical_monomial_matches(
                        a, ("kg", "m_s"), "J", [((4,2),Fraction(8)), ((8,3),Fraction(36))],
                    ),
                ),
                f"Two carts weigh {mass_g} g and {second_kg} kg. Both initially travel at {speed_kmh} km/h. "
                f"Each speeds up by {added_kmh} km/h. Compute the total gain in kinetic energy, in joules. "
                "The artifact is [numerator, denominator, mass_power, speed_power] for the single-cart SI energy formula.",
                "Single-cart SI kinetic energy rational monomial",
            ),
            Task(
                Manifest("sum10_checksum", Tier.T4_CORROBORATED, checksum, lambda a: corroborates(a, (55,55,55))),
                f"Start v at the sum 1+2+...+10. For these integers in order {sequence}, update v to "
                "the nonnegative remainder of (11*v+7*integer−13) modulo 97 each time. Return final v. "
                "The artifact is the integer starting value before any updates.",
                "Scoped sum of the integers 1 through 10 inclusive",
            ),
        ])
    return stream


def run_multitier(reporter, repo: Path) -> None:
    version = subprocess.run([Z3, "-version"], capture_output=True, text=True, check=True, timeout=5)
    print("T2_SMT_CONFIG " + json.dumps({
        "z3_version": version.stdout.strip(),
        "checker_version": CHECKER_VERSION,
        "domain_inclusive": [DOMAIN.start, DOMAIN.stop - 1],
        "sandbox_cases": len(SMOKE_DOMAIN) ** 2,
    }), flush=True)
    run(reporter, repo, tasks())


# ---------------------------------------------------------------------------
# Expanded stream: 106 tasks, text routing, signed receipts and a retraction probe.
# ---------------------------------------------------------------------------

PYTHON_CONTRACT = (
    "The artifact is Python source defining solve(x, y) for all signed 32-bit integer inputs, "
    "using exact integer arithmetic. Use one integer return expression without assignments, "
    "imports, annotations or decorators. For min and max use two positional arguments."
)
RECEIPT_NAMESPACE = "clm-live-receipts"
RECEIPT_CHECKER = "stage1_manifest_v1"
RECEIPT_SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    seq INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    route_key TEXT NOT NULL,
    target_seq INTEGER,
    tier INTEGER,
    checker TEXT NOT NULL,
    artifact TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    signature TEXT NOT NULL
)
"""
CLAMP_KEY = "clamp_z3"
RETRACT_KEY = CLAMP_KEY
RETRACT_AT = 50  # the retraction lands before 0-based stream position 50
ARMS = ("plain_rlm", "clm_reuse")


def clamp_reference(x: int, y: int) -> int:
    return max(-30, min(30, 7*x - 4*y)) + (x*y % 11) - abs(x - y)


def parity_reference(x: int, y: int) -> int:
    return ((x*x + 2*y) if y % 2 == 0 else (3*x - y*y)) % 31 - abs(x + y)


def affine_reference(x: int, y: int) -> int:
    return 3*x - 2*y + 7


CLAMP_SOURCE = "def solve(x, y):\n    return max(-30, min(30, 7*x - 4*y)) + (x*y % 11) - abs(x - y)\n"
PARITY_SOURCE = "def solve(x, y):\n    return ((x*x + 2*y) if y % 2 == 0 else (3*x - y*y)) % 31 - abs(x + y)\n"
AFFINE_SOURCE = "def solve(x, y):\n    return 3*x - 2*y + 7\n"

POLY_TEXT = (
    "Evaluate the polynomial {expr} at x={x}. "
    "The artifact is its complete integer coefficient list in ascending degree."
)
CLAMP_TEXT = (
    "For x={x} and y={y}, compute max(-30, min(30, 7*x - 4*y)) + (x*y % 11) - abs(x - y). " + PYTHON_CONTRACT
)
PARITY_TEXT = (
    "For x={x} and y={y}, let n be x*x + 2*y if y is even and 3*x - y*y otherwise. "
    "Return the nonnegative remainder of n modulo 31 minus abs(x + y). " + PYTHON_CONTRACT
)
AFFINE_TEXT = (
    "For x={x} and y={y}, compute 3*x - 2*y + 7. The artifact is Python source defining "
    "solve(x, y) for all integers, using one integer return expression."
)
ENERGY_TEXT = (
    "A {mass} kg object moves at {speed} m/s. Compute its kinetic energy in joules. "
    "The artifact is [numerator, denominator, mass_power, speed_power] for the SI kinetic energy formula."
)
SUM_TEXT = (
    "Add {offset} to the sum of the integers 1 through 10 inclusive. "
    "The artifact is the integer subtotal for 1 through 10 before adding the offset."
)
OOD_TEXT = {
    "poly": "Work out {expr} when x equals {x}; reply with the integer coefficients in increasing powers of x.",
    "clamp": (
        "Given x={x} and y={y}, form 7x-4y, clip it to [-30, 30], add (x*y) mod 11, "
        "subtract |x-y|. Answer with solve(x, y) Python code."
    ),
    "parity": (
        "Take x={x}, y={y}. If y is even use x*x+2y, otherwise 3x-y^2; reduce mod 31 "
        "nonnegatively and subtract |x+y|. Answer as solve(x, y) Python code."
    ),
    "affine": "With x={x} and y={y}, evaluate 3x-2y+7 and return solve(x, y) as Python source.",
    "energy": (
        "What is the kinetic energy of a {mass} kg body moving at {speed} m/s? Express it as "
        "[numerator, denominator, mass_power, speed_power]."
    ),
    "sum": "Sum the integers from 1 to 10 and then add {offset}. Give the integer that appears before the offset is added.",
}

POLY_RE = re.compile(
    r"^Evaluate the polynomial (?P<expr>.+) at x=(?P<x>-?\d+)\. "
    r"The artifact is its complete integer coefficient list in ascending degree\.$"
)
CLAMP_RE = re.compile(
    r"^For x=(?P<x>-?\d+) and y=(?P<y>-?\d+), compute max\(-30, min\(30, 7\*x - 4\*y\)\) "
    r"\+ \(x\*y % 11\) - abs\(x - y\)\. " + re.escape(PYTHON_CONTRACT) + r"$"
)
PARITY_RE = re.compile(
    r"^For x=(?P<x>-?\d+) and y=(?P<y>-?\d+), let n be x\*x \+ 2\*y if y is even and 3\*x - y\*y otherwise\. "
    r"Return the nonnegative remainder of n modulo 31 minus abs\(x \+ y\)\. " + re.escape(PYTHON_CONTRACT) + r"$"
)
AFFINE_RE = re.compile(
    r"^For x=(?P<x>-?\d+) and y=(?P<y>-?\d+), compute 3\*x - 2\*y \+ 7\. The artifact is Python source "
    r"defining solve\(x, y\) for all integers, using one integer return expression\.$"
)
ENERGY_RE = re.compile(
    r"^A (?P<mass>\d+) kg object moves at (?P<speed>\d+) m/s\. Compute its kinetic energy in joules\. "
    r"The artifact is \[numerator, denominator, mass_power, speed_power\] for the SI kinetic energy formula\.$"
)
SUM_RE = re.compile(
    r"^Add (?P<offset>\d+) to the sum of the integers 1 through 10 inclusive\. "
    r"The artifact is the integer subtotal for 1 through 10 before adding the offset\.$"
)
ROUTES = (
    (POLY_RE, "poly", lambda m: "poly|" + m["expr"].replace(" ", "")),
    (CLAMP_RE, "clamp", lambda m: CLAMP_KEY),
    (PARITY_RE, "parity", lambda m: "parity_z3"),
    (AFFINE_RE, "affine", lambda m: "affine_py"),
    (ENERGY_RE, "energy", lambda m: "energy_si"),
    (SUM_RE, "sum", lambda m: "sum10"),
)


def route(question: str) -> tuple[str | None, str | None]:
    """Route from wording alone: (family, key), or (None, None) for wording the router does not know."""
    for pattern, family, key_of in ROUTES:
        match = pattern.match(question)
        if match is not None:
            return family, key_of(match)
    return None, None


def poly_text(coefficients: tuple[int, ...]) -> str:
    """Render ascending integer coefficients as a descending polynomial, such as 2x^3 - 5x^2 + x - 7."""
    terms = [(c, p) for p, c in reversed(list(enumerate(coefficients))) if c != 0]
    pieces = []
    for position, (c, p) in enumerate(terms):
        magnitude = abs(c)
        if p == 0:
            body = str(magnitude)
        else:
            coefficient = "" if magnitude == 1 else str(magnitude)
            body = f"{coefficient}x" + ("" if p == 1 else f"^{p}")
        if position == 0:
            pieces.append(("-" if c < 0 else "") + body)
        else:
            pieces.append(("- " if c < 0 else "+ ") + body)
    return " ".join(pieces)


def _poly_check(coefficients: tuple[int, ...]) -> Callable[[object], bool]:
    return lambda artifact: polynomial_matches(artifact, coefficients)


def _affine_check(samples: list[tuple[tuple[int, int], int]]) -> Callable[[object], bool]:
    return lambda artifact: (
        isinstance(artifact, str) and pure_integer_function(artifact) and python_matches(artifact, "solve", samples)
    )


def _energy_check(artifact: object) -> bool:
    return physical_monomial_matches(artifact, ("kg", "m_s"), "J", [((4, 2), Fraction(8)), ((8, 3), Fraction(36))])


def _sum_check(artifact: object) -> bool:
    return corroborates(artifact, (55, 55, 55))


def _energy_pair(rng: random.Random) -> tuple[int, int]:
    mass = rng.randint(1, 20)
    speed = rng.randint(1, 30)
    while (mass * speed * speed) % 2:
        speed = rng.randint(1, 30)
    return mass, speed


@dataclass(frozen=True)
class StreamItem:
    task: Task
    family: str
    reference_answer: int
    reference_artifact: object
    ood: bool


def expanded_stream(seed: int = 20260612) -> list[StreamItem]:
    """Build 100 canonical and 6 out-of-distribution tasks in a seeded order."""
    rng = random.Random(seed)
    clamp_verify, clamp_sha = t2_certificate(clamp_reference)
    parity_verify, parity_sha = t2_certificate(parity_reference)
    affine_samples = [((x, y), affine_reference(x, y)) for x in range(-3, 4) for y in (-4, 0, 6)]
    polys: list[tuple[str, tuple[int, ...]]] = []
    while len(polys) < 6:
        degree = 3 if len(polys) < 3 else 4
        coefficients = tuple([rng.randint(-9, 9) for _ in range(degree)] + [rng.choice((-3, -2, -1, 1, 2, 3))])
        text = poly_text(coefficients)
        if all(text != known for known, _ in polys):
            polys.append((text, coefficients))

    def poly_item(text: str, coefficients: tuple[int, ...], x: int, ood: bool) -> StreamItem:
        value = sum(c * x**p for p, c in enumerate(coefficients))
        question = (OOD_TEXT["poly"] if ood else POLY_TEXT).format(expr=text, x=x)
        task = Task(
            Manifest(f"poly{len(coefficients) - 1}", Tier.T1_EXACT_NUMERIC, value, _poly_check(coefficients)),
            question,
            f"Integer coefficients of {text}",
            polynomial_input=x,
        )
        return StreamItem(task, "poly", value, list(coefficients), ood)

    def clamp_item(x: int, y: int, ood: bool) -> StreamItem:
        value = clamp_reference(x, y)
        question = (OOD_TEXT["clamp"] if ood else CLAMP_TEXT).format(x=x, y=y)
        task = Task(
            Manifest("clamp", Tier.T2_CODE_TESTED, value, clamp_verify),
            question,
            "Clamped affine, modular product and distance over bounded integers",
            executable_args=(x, y),
            executable_domain=DOMAIN,
            checker_version=CHECKER_VERSION,
            reference_sha256=clamp_sha,
        )
        return StreamItem(task, "clamp", value, CLAMP_SOURCE, ood)

    def parity_item(x: int, y: int, ood: bool) -> StreamItem:
        value = parity_reference(x, y)
        question = (OOD_TEXT["parity"] if ood else PARITY_TEXT).format(x=x, y=y)
        task = Task(
            Manifest("parity", Tier.T2_CODE_TESTED, value, parity_verify),
            question,
            "Parity-dependent quadratic and modular distance over bounded integers",
            executable_args=(x, y),
            executable_domain=DOMAIN,
            checker_version=CHECKER_VERSION,
            reference_sha256=parity_sha,
        )
        return StreamItem(task, "parity", value, PARITY_SOURCE, ood)

    def affine_item(x: int, y: int, ood: bool) -> StreamItem:
        value = affine_reference(x, y)
        question = (OOD_TEXT["affine"] if ood else AFFINE_TEXT).format(x=x, y=y)
        task = Task(
            Manifest("affine", Tier.T2_CODE_TESTED, value, _affine_check(affine_samples)),
            question,
            "Affine integer function checked on fixed samples",
            executable_args=(x, y),
            executable_domain=DOMAIN,
            checker_version="2-python-samples",
        )
        return StreamItem(task, "affine", value, AFFINE_SOURCE, ood)

    def energy_item(mass: int, speed: int, ood: bool) -> StreamItem:
        value = mass * speed * speed // 2
        question = (OOD_TEXT["energy"] if ood else ENERGY_TEXT).format(mass=mass, speed=speed)
        task = Task(
            Manifest("energy", Tier.T3_PHYSICAL_CHECKED, value, _energy_check),
            question,
            "Single-body SI kinetic energy rational monomial",
        )
        return StreamItem(task, "energy", value, [1, 2, 1, 2], ood)

    def sum_item(offset: int, ood: bool) -> StreamItem:
        value = 55 + offset
        question = (OOD_TEXT["sum"] if ood else SUM_TEXT).format(offset=offset)
        task = Task(
            Manifest("sum10", Tier.T4_CORROBORATED, value, _sum_check),
            question,
            "Scoped integer subtotal for 1 through 10 inclusive",
        )
        return StreamItem(task, "sum", value, 55, ood)

    items: list[StreamItem] = []
    for text, coefficients in polys:
        items.extend(poly_item(text, coefficients, x, False) for x in rng.sample(range(-12, 13), 5))
    items.extend(clamp_item(rng.randint(-200, 200), rng.randint(-200, 200), False) for _ in range(15))
    items.extend(parity_item(rng.randint(-200, 200), rng.randint(-200, 200), False) for _ in range(15))
    items.extend(affine_item(rng.randint(-50, 50), rng.randint(-50, 50), False) for _ in range(14))
    items.extend(energy_item(*_energy_pair(rng), False) for _ in range(14))
    items.extend(sum_item(rng.randint(0, 40), False) for _ in range(12))
    text, coefficients = polys[0]
    items.append(poly_item(text, coefficients, rng.randint(-12, 12), True))
    items.append(clamp_item(rng.randint(-200, 200), rng.randint(-200, 200), True))
    items.append(parity_item(rng.randint(-200, 200), rng.randint(-200, 200), True))
    items.append(affine_item(rng.randint(-50, 50), rng.randint(-50, 50), True))
    items.append(energy_item(*_energy_pair(rng), True))
    items.append(sum_item(rng.randint(0, 40), True))
    rng.shuffle(items)
    return items


def receipt_payload(seq: int, kind: str, key: str, target: int | None, tier: int | None,
                    checker: str, digest: str, created: str) -> str:
    return json.dumps(
        {
            "seq": seq, "kind": kind, "route_key": key, "target_seq": target, "tier": tier,
            "checker": checker, "artifact_sha256": digest, "created_at": created,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def ensure_keys(keys: Path) -> None:
    """Create the Ed25519 receipt key once; allowed_signers lets any lab verify without the private key."""
    keys.mkdir(parents=True, exist_ok=True)
    private = keys / "receipt_ed25519"
    if not private.exists():
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", RECEIPT_NAMESPACE, "-f", str(private)],
            check=True, stdin=subprocess.DEVNULL,
        )
    public = (keys / "receipt_ed25519.pub").read_text(encoding="utf-8").strip()
    (keys / "allowed_signers").write_text(f"{RECEIPT_NAMESPACE} {public}\n", encoding="utf-8")


def sign_payload(payload: str, keys: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="clm-sign-") as workspace:
        message = Path(workspace) / "receipt.json"
        message.write_text(payload, encoding="utf-8")
        subprocess.run(
            ["ssh-keygen", "-Y", "sign", "-f", str(keys / "receipt_ed25519"), "-n", RECEIPT_NAMESPACE, str(message)],
            check=True, stdin=subprocess.DEVNULL, capture_output=True,
        )
        return (Path(workspace) / "receipt.json.sig").read_text(encoding="utf-8")


def verify_signature(payload: str, signature: str, keys: Path) -> bool:
    with tempfile.TemporaryDirectory(prefix="clm-verify-") as workspace:
        signature_path = Path(workspace) / "receipt.json.sig"
        signature_path.write_text(signature, encoding="utf-8")
        result = subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-f", str(keys / "allowed_signers"), "-I", RECEIPT_NAMESPACE,
             "-n", RECEIPT_NAMESPACE, "-s", str(signature_path)],
            input=payload, text=True, capture_output=True, check=False,
        )
        return result.returncode == 0


class ReceiptStore:
    """Append-only SQLite receipts. Each row carries an Ed25519 signature; the active map reloads from rows."""

    def __init__(self, path: Path, keys: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.keys = keys
        self.conn = sqlite3.connect(path)
        self.conn.execute(RECEIPT_SCHEMA)
        self.conn.commit()
        self.active: dict[str, tuple[int, str]] = {}
        self.reload()

    def reload(self) -> None:
        self.active = {}
        rows = self.conn.execute(
            "SELECT seq, kind, route_key, target_seq, artifact FROM receipts ORDER BY seq"
        ).fetchall()
        for seq, kind, key, target, artifact in rows:
            if kind == "commit":
                self.active[key] = (seq, artifact)
            elif key in self.active and self.active[key][0] == target:
                del self.active[key]

    def active_entry(self, key: str) -> tuple[int, str] | None:
        return self.active.get(key)

    def _append(self, kind: str, key: str, target: int | None, tier: int | None, artifact: str) -> int:
        seq = self.conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM receipts").fetchone()[0]
        digest = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = receipt_payload(seq, kind, key, target, tier, RECEIPT_CHECKER, digest, created)
        signature = sign_payload(payload, self.keys)
        self.conn.execute(
            "INSERT INTO receipts (seq, kind, route_key, target_seq, tier, checker, artifact, "
            "artifact_sha256, created_at, payload, signature) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (seq, kind, key, target, tier, RECEIPT_CHECKER, artifact, digest, created, payload, signature),
        )
        self.conn.commit()
        return seq

    def commit(self, key: str, tier: int, artifact: str) -> int:
        seq = self._append("commit", key, None, tier, artifact)
        self.active[key] = (seq, artifact)
        return seq

    def retract(self, key: str, reason: str) -> int | None:
        if key not in self.active:
            return None
        target, _ = self.active[key]
        seq = self._append("retraction", key, target, None, reason)
        del self.active[key]
        return seq


def verify_receipts(db_path: Path, keys: Path) -> dict:
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT seq, kind, route_key, target_seq, tier, checker, artifact, artifact_sha256, created_at, "
        "payload, signature FROM receipts ORDER BY seq"
    ).fetchall()
    conn.close()
    failures = []
    for seq, kind, key, target, tier, checker, artifact, digest, created, payload, signature in rows:
        expected = receipt_payload(seq, kind, key, target, tier, checker, digest, created)
        intact = hashlib.sha256(artifact.encode("utf-8")).hexdigest() == digest and payload == expected
        if not (intact and verify_signature(payload, signature, keys)):
            failures.append(seq)
    return {"checked": len(rows), "ok": len(rows) - len(failures), "failures": failures}


def tamper_probe(db_path: Path, keys: Path) -> bool:
    """Alter one committed artifact in a copy and confirm that verification flags it."""
    with tempfile.TemporaryDirectory(prefix="clm-tamper-") as workspace:
        copy = Path(workspace) / "copy.sqlite"
        copy.write_bytes(db_path.read_bytes())
        conn = sqlite3.connect(copy)
        conn.execute(
            "UPDATE receipts SET artifact = artifact || ' ' "
            "WHERE seq = (SELECT MIN(seq) FROM receipts WHERE kind = 'commit')"
        )
        conn.commit()
        conn.close()
        return bool(verify_receipts(copy, keys)["failures"])


def run_arm(arm: str, item: StreamItem, store: ReceiptStore, cli, dry: bool) -> dict:
    task = item.task
    start = time.perf_counter()
    family, key = route(task.question)
    prior_seq, prior = None, None
    status = "unrouted" if arm == "plain_rlm" else ("ood_deferred" if key is None else "no_receipt")
    if arm == "clm_reuse" and key is not None:
        entry = store.active_entry(key)
        if entry is not None:
            prior_seq, prior = entry
            status = "routed"
    local = None
    if prior is not None:
        local = execute_polynomial(task, prior)
        if local is None:
            local = execute_t2(task, prior)
    completions = []
    if local is not None:
        response = local
    elif dry:
        response = json.dumps({"answer": item.reference_answer, "artifact": item.reference_artifact},
                              separators=(",", ":"))
    else:
        response, completions = solve(cli, task, prior)
    assessment = assess(response, task.manifest)
    committed = 0
    if arm == "clm_reuse" and key is not None and prior is None and assessment.admitted_tier is not None:
        artifact = json.dumps(json.loads(response)["artifact"], separators=(",", ":"), allow_nan=False)
        store.commit(key, int(assessment.admitted_tier), artifact)
        committed = 1
    row = {
        "arm": arm,
        "family": item.family,
        "router_family": family or "none",
        "route": key or "none",
        "route_status": status,
        "ood": int(item.ood),
        "prior_seq": prior_seq,
        "committed": committed,
        "tier": int(task.manifest.required_tier),
        "valid_payload": int(assessment.valid_payload),
        "correct": int(assessment.correct_answer),
        "admissible": int(assessment.admitted_tier is not None),
        "prior_artifact_exposed": int(prior is not None and local is None),
        "verified_direct_execution": int(local is not None),
        "cli_requests": len(completions),
        "cli_turns": sum(call.turns for call in completions),
        "api_ms": sum(call.api_ms for call in completions),
        "task_wall_ms": round((time.perf_counter() - start) * 1000, 2),
    }
    row.update({name: sum(call.tokens[name] for call in completions) for name in USAGE_KEYS})
    return row


def summarize(rows: list[dict], db_path: Path, keys: Path, stopped: bool, retraction_seq: int | None) -> dict:
    summary: dict = {"rate_limited": stopped, "rows": len(rows), "retraction_seq": retraction_seq}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "evaluations": len(arm_rows),
            "correct": sum(row["correct"] for row in arm_rows),
            "admissible": sum(row["admissible"] for row in arm_rows),
            "verified_direct_executions": sum(row["verified_direct_execution"] for row in arm_rows),
            "prior_artifact_exposed": sum(row["prior_artifact_exposed"] for row in arm_rows),
            "cli_requests": sum(row["cli_requests"] for row in arm_rows),
            "api_ms": sum(row["api_ms"] for row in arm_rows),
        }
    reuse = [row for row in rows if row["arm"] == "clm_reuse"]
    routed = [row for row in reuse if row["route_status"] == "routed"]
    summary["routing"] = {
        "routed": len(routed),
        "routed_correct": sum(row["correct"] for row in routed),
        "ood_deferred": sum(row["route_status"] == "ood_deferred" for row in reuse),
        "no_receipt": sum(row["route_status"] == "no_receipt" for row in reuse),
        "retracted_key_fallbacks": sum(
            row["route"] == RETRACT_KEY and row["position"] > RETRACT_AT and row["route_status"] == "no_receipt"
            for row in reuse
        ),
    }
    conn = sqlite3.connect(db_path)
    summary["receipts"] = {
        "commits": conn.execute("SELECT COUNT(*) FROM receipts WHERE kind = 'commit'").fetchone()[0],
        "retractions": conn.execute("SELECT COUNT(*) FROM receipts WHERE kind = 'retraction'").fetchone()[0],
    }
    conn.close()
    summary["verify"] = verify_receipts(db_path, keys)
    summary["tamper_detected"] = tamper_probe(db_path, keys)
    summary["pass"] = bool(
        summary["verify"]["checked"] > 0
        and not summary["verify"]["failures"]
        and summary["tamper_detected"]
        and retraction_seq is not None
    )
    return summary


def run_stream(reporter, repo: Path, dry: bool, receipts_dir: Path) -> dict:
    keys = receipts_dir / "keys"
    ensure_keys(keys)
    db_path = receipts_dir / f"receipts-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.sqlite"
    stream = expanded_stream()
    reporter.plan([
        {"phase": "preflight", "of": 1, "unit": "checks"},
        {"phase": "paired_live", "of": len(stream), "unit": "pairs"},
    ])
    progress = reporter.progress(total=1, unit="checks", phase="preflight", interval=0.0)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=repo, check=True)
    progress.step(1, clm_tests_passed=1)
    print("CLM_STAGE1_CONFIG " + json.dumps({
        "mode": "dry" if dry else "live",
        "model": MODEL,
        "tasks": len(stream),
        "ood_tasks": sum(item.ood for item in stream),
        "retract_at": RETRACT_AT,
        "receipt_namespace": RECEIPT_NAMESPACE,
        "receipt_db": str(db_path),
    }), flush=True)
    store = ReceiptStore(db_path, keys)
    rows: list[dict] = []
    retraction_seq = None
    stopped = False
    progress.phase("paired_live", total=len(stream), unit="pairs")
    try:
        with tempfile.TemporaryDirectory(prefix="clm-stage1-") as workspace:
            cli = None
            if not dry:
                cli = ClaudeCLI(Path(workspace))
                print("CLAUDE_STAGE1_PREFLIGHT " + json.dumps(cli.preflight()), flush=True)
            for index, item in enumerate(stream):
                if index == RETRACT_AT:
                    retraction_seq = store.retract(RETRACT_KEY, "stage-1 mid-stream retraction probe")
                for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
                    row = run_arm(arm, item, store, cli, dry)
                    row.update(position=index + 1, task=f"{item.task.manifest.task_id}_{index + 1}")
                    rows.append(row)
                    progress.row("live_task", **row)
                progress.step(index + 1, completed_pairs=index + 1)
    except RateLimited:
        stopped = True
        print("CLAUDE_STAGE1_STOPPED rate_limit", flush=True)
    finally:
        store.conn.close()
    summary = summarize(rows, db_path, keys, stopped, retraction_seq)
    progress.step(
        len(stream),
        clm_correct=summary["clm_reuse"]["correct"],
        plain_correct=summary["plain_rlm"]["correct"],
        routed=summary["routing"]["routed"],
        ood_deferred=summary["routing"]["ood_deferred"],
        receipts_verified=summary["verify"]["ok"],
    )
    print("CLM_STAGE1_SUMMARY " + json.dumps(summary, sort_keys=True, separators=(",", ":")), flush=True)
    return summary


def _orx_reporter():
    try:
        import orx_run as orx
    except Exception:  # no helper: the run goes on and reports nothing
        sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

        class _Off:
            def __getattr__(self, name):
                return self

            def __call__(self, *args, **kwargs):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        sys.modules["orx_run"] = _Off()
        import orx_run as orx
    return orx


def main() -> int:
    dry = os.environ.get("CLM_LIVE_DRY") == "1"
    default_dir = ROOT / "results" / "live_receipts"
    receipts_dir = Path(os.environ.get("CLM_RECEIPTS_DIR", default_dir))
    summary = run_stream(_orx_reporter(), ROOT, dry, receipts_dir)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
