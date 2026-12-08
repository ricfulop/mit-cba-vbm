"""Benchmark-owned grading for typed live model output."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vbm.schema import Tier
from vbm.verifiers import SI_BASE

MAX_RESPONSE_BYTES = 16_384
SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")

PYTHON_WORKER = """
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
source, function_name, inputs = json.load(sys.stdin)
builtins = {
    "abs": abs, "enumerate": enumerate, "len": len, "max": max, "min": min,
    "range": range, "reversed": reversed, "sorted": sorted, "sum": sum, "zip": zip,
}
program = compile(source, "<candidate>", "exec")
outputs = []
for args in inputs:
    namespace = {"__builtins__": builtins.copy()}
    exec(program, namespace, namespace)
    outputs.append(namespace[function_name](*args))
if any(type(value) is not int or value.bit_length() > 256 for value in outputs):
    raise ValueError("Expected bounded integer outputs")
print(json.dumps(outputs))
"""


@dataclass(frozen=True)
class Manifest:
    task_id: str
    required_tier: Tier
    expected_answer: int
    verify_artifact: Callable[[object], bool]


@dataclass(frozen=True)
class Assessment:
    valid_payload: bool
    correct_answer: bool
    admitted_tier: Tier | None


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate candidate field")
    return result


def assess(response: str, manifest: Manifest) -> Assessment:
    """Read the candidate envelope and grade the result and reusable artifact."""
    invalid = Assessment(False, False, None)
    try:
        if len(response.encode("utf-8")) > MAX_RESPONSE_BYTES:
            return invalid
        payload = json.loads(response, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return invalid
    if not isinstance(payload, dict) or set(payload) != {"answer", "artifact"}:
        return invalid

    answer = payload["answer"]
    correct = type(answer) is int and answer == manifest.expected_answer
    tier = manifest.required_tier if manifest.verify_artifact(payload["artifact"]) else None
    return Assessment(True, correct, tier)


def polynomial_matches(artifact: object, expected: tuple[int, ...]) -> bool:
    """Compare canonical integer coefficients in ascending degree order."""
    return (
        isinstance(artifact, list)
        and all(type(value) is int for value in artifact)
        and tuple(artifact) == expected
    )


def python_outputs(
    artifact: object,
    function_name: str,
    inputs: Sequence[tuple[int, ...]],
) -> list[int] | None:
    """Execute isolated integer cases with an independent namespace per input."""
    if not isinstance(artifact, str) or not 0 < len(artifact) <= 4096:
        return None
    if not inputs:
        raise ValueError("T2 requires declared inputs")

    executable = Path(sys.executable).resolve()
    python_root = executable.parent.parent
    # The Framework's CLI shim spawns the real interpreter. Launch the latter
    # directly so the sandbox can block any further process creation.
    framework_bin = python_root / "Resources/Python.app/Contents/MacOS/Python"
    if not SANDBOX_EXEC.is_file() or not framework_bin.is_file():
        raise RuntimeError("The validated macOS Python subprocess sandbox is unavailable")

    read_roots = " ".join(
        f"(subpath {json.dumps(str(path))})" for path in (Path("/System"), Path("/usr/lib"), python_root)
    )
    profile = "\n".join(
        [
            "(version 1)",
            "(deny default)",
            "(allow file-read-metadata)",
            f"(allow process-exec (literal {json.dumps(str(framework_bin))}))",
            f'(allow file-read* (literal "/") {read_roots})',
        ]
    )
    request = json.dumps([artifact, function_name, inputs])
    with tempfile.TemporaryDirectory(prefix="clm-private-code-check-") as directory:
        try:
            process = subprocess.run(
                [str(SANDBOX_EXEC), "-p", profile, str(framework_bin), "-I", "-S", "-c", PYTHON_WORKER],
                input=request,
                cwd=directory,
                env={},
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None
    if process.returncode != 0 or len(process.stdout) > MAX_RESPONSE_BYTES:
        return None
    try:
        outputs = json.loads(process.stdout)
    except (ValueError, RecursionError):
        return None
    if isinstance(outputs, list) and len(outputs) == len(inputs) and all(type(value) is int for value in outputs):
        return outputs
    return None


def python_matches(
    artifact: object,
    function_name: str,
    held_out: Sequence[tuple[tuple[int, ...], int]],
) -> bool:
    """Verify an integer program while keeping expected results in the host."""
    return python_outputs(artifact, function_name, [args for args, _ in held_out]) == [
        expected for _, expected in held_out
    ]


def physical_monomial_matches(
    artifact: object,
    input_units: tuple[str, str],
    output_unit: str,
    held_out: Sequence[tuple[tuple[int, int], Fraction]],
) -> bool:
    """Check a restricted rational monomial against trusted units and values."""
    if not isinstance(artifact, list) or len(artifact) != 4 or any(type(x) is not int for x in artifact):
        return False
    numerator, denominator, first_power, second_power = artifact
    if not 1 <= denominator <= 10_000 or not all(0 <= p <= 6 for p in (first_power, second_power)):
        return False
    dimensions = tuple(
        first_power * a + second_power * b
        for a, b in zip(*(SI_BASE[unit] for unit in input_units), strict=True)
    )
    factor = Fraction(numerator, denominator)
    return (
        bool(held_out)
        and dimensions == SI_BASE[output_unit]
        and all(factor * a**first_power * b**second_power == y for (a, b), y in held_out)
    )


def corroborates(artifact: object, trusted_samples: Sequence[int]) -> bool:
    """Require three benchmark-owned corroboration samples for a scoped value."""
    return type(artifact) is int and sum(sample == artifact for sample in trusted_samples) >= 3
