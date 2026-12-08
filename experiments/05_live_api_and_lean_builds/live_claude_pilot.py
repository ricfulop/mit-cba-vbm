"""Paired live RLM-style controller with and without a verified CLM library."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

from vbm.live_scoring import Manifest, assess, corroborates, physical_monomial_matches, polynomial_matches, python_matches, python_outputs
from vbm.schema import Block, BlockDraft, Evidence, NodeKey, Tier, compute_content_hash
from vbm.store import Committer, SQLiteBlockStore

MODEL = "claude-haiku-4-5-20251001"
ARMS = ("plain_rlm", "clm_reuse")
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
SYSTEM_PROMPT = "Solve synthetic benchmark tasks. Return the requested structured result when a schema is supplied. Use no external tools."
RATE_LIMIT = re.compile(r"\b429\b|rate[ -]limit|(?:session|usage) limit|you.ve hit your limit|limit reached", re.I)
ENV_KEYS = {"HOME", "USER", "LOGNAME", "PATH", "SHELL", "LANG", "LC_ALL", "TMPDIR"}
ANSWER_PROPERTIES = {
    "answer": {"type": "integer"},
    "artifact": {
        "anyOf": [
            {"type": "integer"},
            {"type": "string"},
            {"type": "array", "items": {"type": "integer"}},
        ],
    },
}
ANSWER_SCHEMA = {
    "type": "object", "properties": ANSWER_PROPERTIES,
    "required": ["answer", "artifact"], "additionalProperties": False,
}
DELEGATION_SCHEMA = {
    "type": "object",
    "properties": ANSWER_PROPERTIES | {"delegate": {"type": "string"}},
    "additionalProperties": False,
}


class RateLimited(RuntimeError):
    pass


@dataclass(frozen=True)
class Task:
    manifest: Manifest
    question: str
    statement: str
    polynomial_input: int | None = None
    executable_args: tuple[int, int] | None = None
    executable_domain: range | None = None
    checker_version: str = "1"
    reference_sha256: str | None = None


@dataclass(frozen=True)
class Completion:
    text: str
    wall_ms: float
    api_ms: int
    tokens: dict[str, int]
    turns: int


class ClaudeCLI:
    def __init__(self, cwd: Path):
        self.path = Path.home() / ".local" / "bin" / "claude"
        self.cwd = cwd
        self.env = {key: value for key, value in os.environ.items() if key in ENV_KEYS}
        self.requests = 0
        self.command = [
            str(self.path), "-p", "--output-format", "json", "--no-session-persistence",
            "--model", MODEL, "--safe-mode",
            "--restricted", "--strict-mcp-config", "--no-chrome", "--system-prompt", SYSTEM_PROMPT,
        ]

    def preflight(self) -> dict[str, object]:
        auth = subprocess.run(
            [str(self.path), "auth", "status"],
            cwd=self.cwd, env=self.env, capture_output=True, text=True, timeout=15,
        )
        try:
            status = json.loads(auth.stdout)
        except ValueError:
            status = {}
        if auth.returncode or status.get("authMethod") != "claude.ai" or status.get("loggedIn") is not True:
            raise RuntimeError("Expected an existing Claude subscription login")
        elapsed = []
        for _ in range(3):
            start = time.perf_counter()
            version = subprocess.check_output(
                [str(self.path), "--version"], cwd=self.cwd, env=self.env, text=True, timeout=15,
            ).strip()
            elapsed.append((time.perf_counter() - start) * 1000)
        return {"cli": version, "requested_model": MODEL, "version_launch_median_ms": round(median(elapsed), 2)}

    def complete(self, prompt: str, *, schema: dict | None = None) -> Completion:
        command = [*self.command, "--max-turns", "3" if schema else "1"]
        if schema:
            command.extend(["--tools", "StructuredOutput", "--json-schema", json.dumps(schema)])
        else:
            command.extend(["--tools", ""])
        self.requests += 1
        start = time.perf_counter()
        process = subprocess.run(
            [*command, "--", prompt], cwd=self.cwd, env=self.env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=120,
        )
        wall_ms = (time.perf_counter() - start) * 1000
        try:
            payload = json.loads(process.stdout)
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        result = payload.get("result", "")
        if process.returncode or payload.get("is_error") or payload.get("subtype") != "success":
            if RATE_LIMIT.search(process.stderr + process.stdout):
                raise RateLimited()
            subtype = payload.get("subtype", "")
            error_kind = subtype if isinstance(subtype, str) and re.fullmatch(r"error_[a-z_]{1,50}", subtype) else "unknown"
            raise RuntimeError(f"Claude CLI call {self.requests} failed with subtype {error_kind}")
        if not isinstance(result, str) or type(payload.get("duration_api_ms")) is not int:
            raise RuntimeError("Claude CLI completion omitted answer text or API duration")
        if RATE_LIMIT.match(result.lstrip()):
            raise RateLimited()
        if schema:
            structured = payload.get("structured_output")
            if not isinstance(structured, dict):
                raise RuntimeError("Claude CLI reported success without the requested structured output")
            result = json.dumps(structured, separators=(",", ":"))
        models = payload.get("modelUsage")
        if not isinstance(models, dict) or set(models) != {MODEL}:
            raise RuntimeError("Claude CLI did not report exactly the pinned model")
        usage = payload.get("usage")
        if not isinstance(usage, dict) or any(type(usage.get(key)) is not int for key in USAGE_KEYS):
            raise RuntimeError("Claude CLI completion omitted required token counts")
        turns = payload.get("num_turns")
        if type(turns) is not int:
            raise RuntimeError("Claude CLI completion omitted its turn count")
        return Completion(result, wall_ms, payload["duration_api_ms"], {key: usage[key] for key in USAGE_KEYS}, turns)


def tasks() -> list[Task]:
    def affine(artifact: object) -> bool:
        return python_matches(artifact, "solve", [((0, 0), 0), ((2, 4), 16), ((-5, 2), -4), ((11, -4), 10)])

    def energy(artifact: object) -> bool:
        return physical_monomial_matches(
            artifact, ("kg", "m_s"), "J", [((4, 2), Fraction(8)), ((8, 3), Fraction(36))],
        )

    stream = []
    for index, ((x, y), (mass, speed)) in enumerate(zip([(2, 3), (4, 5), (-3, 7)], [(2, 3), (5, 4), (6, 5)], strict=True)):
        square_input = index + 4
        offset = 2 * index
        stream.extend([
            Task(
                Manifest("square", Tier.T1_EXACT_NUMERIC, (square_input + 3)**2, lambda a: polynomial_matches(a, (9, 6, 1))),
                f"Evaluate (x+3)^2 at x={square_input}. The artifact is its integer polynomial coefficient list in ascending degree order.",
                "Integer coefficients for the polynomial (x+3)^2",
                polynomial_input=square_input,
            ),
            Task(
                Manifest("affine", Tier.T2_CODE_TESTED, 2*x + 3*y, affine),
                f"Evaluate 2*x+3*y at x={x}, y={y}. The artifact is a Python source string defining solve(x, y) for any integers.",
                "A Python implementation of 2*x+3*y over integers",
            ),
            Task(
                Manifest("energy", Tier.T3_PHYSICAL_CHECKED, mass * speed**2 // 2, energy),
                f"Compute the kinetic energy in joules of a {mass} kg object at {speed} m/s. The artifact is "
                "[numerator, denominator, mass_power, speed_power] for the formula using kg and m/s.",
                "Rational monomial for nonrelativistic kinetic energy in SI",
            ),
            Task(
                Manifest("sum10", Tier.T4_CORROBORATED, 55 + offset, lambda a: corroborates(a, (55, 55, 55))),
                f"Add {offset} to the sum of the integers 1 through 10 inclusive. The artifact is the integer "
                "subtotal for 1 through 10 before adding the offset.",
                "Scoped integer subtotal for 1 through 10 inclusive",
            ),
        ])
    return stream


def solve(cli: ClaudeCLI, task: Task, prior: str | None) -> tuple[str, list[Completion]]:
    prompt = task.question
    if prior is not None:
        prompt += "\nEarlier manifest-verified artifact for this same skill: " + prior
    output_format = '\nReturn "answer" (integer) and "artifact" using the structured output.'
    first = cli.complete(
        prompt + output_format
        + '\nIf a subproblem would help, return just {"delegate":"short question about the task"} instead.',
        schema=DELEGATION_SCHEMA,
    )
    response = json.loads(first.text)
    if set(response) != {"delegate"}:
        return first.text, [first]
    question = response["delegate"]
    if not isinstance(question, str) or not 0 < len(question) <= 512:
        return first.text, [first]
    child = cli.complete(task.question + "\nAnswer only this bounded subproblem: " + question)
    final = cli.complete(prompt + "\nSubproblem response: " + child.text[:2048] + output_format, schema=ANSWER_SCHEMA)
    return final.text, [first, child, final]


def contract_id(task: Task) -> str:
    if task.reference_sha256 is not None:
        domain = task.executable_domain
        if domain is None:
            raise ValueError("A reference-backed proof requires an executable domain")
        scope = [
            task.manifest.task_id, task.checker_version,
            domain.start, domain.stop, domain.step, task.reference_sha256,
        ]
        return "claude-smoke/t2/" + json.dumps(scope, separators=(",", ":"))
    return f"claude-smoke/v1/{task.manifest.task_id}"


@dataclass(frozen=True)
class VerifiedArtifact:
    task: Task
    artifact: str
    dependencies: tuple[NodeKey, ...] = ()

    def check(self, draft: BlockDraft, deps: list[Block]) -> tuple[bool, Evidence | str]:
        if (
            tuple(dep.key for dep in deps) != self.dependencies
            or tuple(draft.depends_on) != self.dependencies
            or draft.formal_statement != contract_id(self.task)
            or draft.artifact_text != self.artifact
        ):
            return False, "Artifact differs from the independently verified candidate"
        return True, Evidence(
            tier=self.task.manifest.required_tier,
            checker="live_manifest_v1",
            checker_version=self.task.checker_version,
            log_uri="inline://claude-smoke-manifest",
            checked_at=datetime.now(timezone.utc).isoformat(),
            reproducible_cmd="python3 scripts/run_baseline.py",
        )


def eligible(block: Block, task: Task) -> bool:
    return (
        block.formal_statement == contract_id(task)
        and block.status == "active"
        and block.effective_tier == task.manifest.required_tier
        and any(
            e.checker == "live_manifest_v1" and e.checker_version == task.checker_version
            for e in block.evidence
        )
    )


def read_verified_artifact(block: Block | None, task: Task) -> str | None:
    if block is None or not eligible(block, task):
        return None
    try:
        artifact = Path(block.artifact_uri).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if compute_content_hash(block.formal_statement, artifact, block.depends_on) != block.content_hash:
        return None
    return artifact


def execute_polynomial(task: Task, prior: str | None) -> str | None:
    argument = task.polynomial_input
    if prior is None or task.manifest.required_tier != Tier.T1_EXACT_NUMERIC or type(argument) is not int:
        return None
    try:
        coefficients = json.loads(prior)
    except (ValueError, RecursionError):
        return None
    if not task.manifest.verify_artifact(coefficients):
        return None
    value = 0
    for coefficient in reversed(coefficients):
        value = value * argument + coefficient
    return json.dumps({"answer": value, "artifact": coefficients}, separators=(",", ":"))


def execute_t2(task: Task, prior: str | None) -> str | None:
    args, domain = task.executable_args, task.executable_domain
    if prior is None or task.manifest.required_tier != Tier.T2_CODE_TESTED or args is None or domain is None:
        return None
    if len(args) != 2 or any(type(value) is not int or value not in domain for value in args):
        return None
    artifact = json.loads(prior)
    values = python_outputs(artifact, "solve", [args])
    if values is None:
        return None
    return json.dumps({"answer": values[0], "artifact": artifact}, separators=(",", ":"))


def dispatch(cli: ClaudeCLI, task: Task, prior: str | None) -> tuple[str, list[Completion], bool]:
    local = execute_polynomial(task, prior)
    if local is None:
        local = execute_t2(task, prior)
    if local is not None:
        return local, [], True
    response, completions = solve(cli, task, prior)
    return response, completions, False


def run(reporter, root: Path, stream: list[Task] | None = None) -> None:
    if stream is None:
        stream = tasks()
    reporter.plan([
        {"phase": "preflight", "of": 1, "unit": "checks"},
        {"phase": "paired_live", "of": len(stream), "unit": "pairs"},
    ])
    progress = reporter.progress(total=1, unit="checks", phase="preflight", interval=0.0)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=root, check=True)
    rows = []
    stopped = False
    with tempfile.TemporaryDirectory(prefix="clm-claude-pilot-") as directory:
        workspace = Path(directory)
        cli_dir = workspace / "cli"
        cli_dir.mkdir()
        cli = ClaudeCLI(cli_dir)
        print("CLAUDE_PILOT_CONFIG " + json.dumps(cli.preflight()), flush=True)
        store = SQLiteBlockStore(artifact_dir=workspace / "verified")
        committer = Committer(store)
        library = {}
        progress.step(1, clm_tests_passed=1)
        progress.phase("paired_live", total=len(stream), unit="pairs")
        try:
            for index, task in enumerate(stream, 1):
                order = ARMS if index % 2 else ARMS[::-1]
                for arm in order:
                    start = time.perf_counter()
                    key = library.get(task.manifest.task_id) if arm == "clm_reuse" else None
                    block = store.get_block(*key) if key is not None else None
                    prior = read_verified_artifact(block, task)
                    local = execute_polynomial(task, prior)
                    if local is None:
                        local = execute_t2(task, prior)
                    if local is None:
                        response, completions = solve(cli, task, prior)
                    else:
                        response, completions = local, []
                    assessment_start = time.perf_counter()
                    assessment = assess(response, task.manifest)
                    assessment_ms = (time.perf_counter() - assessment_start) * 1000
                    if arm == "clm_reuse" and assessment.admitted_tier is not None and prior is None:
                        artifact = json.dumps(json.loads(response)["artifact"], separators=(",", ":"), allow_nan=False)
                        proof = VerifiedArtifact(task, artifact)
                        draft = BlockDraft(
                            name=task.manifest.task_id,
                            kind="computation",
                            nl_claim=task.statement,
                            formal_statement=contract_id(task),
                            interface={},
                            artifact_text=artifact,
                        )
                        outcome = committer.commit(draft, [proof], step=index)
                        if not outcome.accepted or outcome.block is None or not eligible(outcome.block, task):
                            raise RuntimeError("Manifest-verified candidate was not eligible in the CLM store")
                        library[task.manifest.task_id] = outcome.block.key
                    row = {
                        "task": f"{task.manifest.task_id}_{index}",
                        "arm": arm,
                        "tier": int(task.manifest.required_tier),
                        "valid_payload": int(assessment.valid_payload),
                        "correct": int(assessment.correct_answer),
                        "admissible": int(assessment.admitted_tier is not None),
                        "prior_artifact_exposed": int(prior is not None and local is None),
                        "verified_direct_execution": int(local is not None),
                        "cli_requests": len(completions),
                        "cli_turns": sum(call.turns for call in completions),
                        "api_ms": sum(call.api_ms for call in completions),
                        "cli_wall_ms": round(sum(call.wall_ms for call in completions), 2),
                        "task_wall_ms": round((time.perf_counter() - start) * 1000, 2),
                        "assessment_ms": round(assessment_ms, 2),
                    }
                    row["cli_wall_minus_api_ms"] = round(row["cli_wall_ms"] - row["api_ms"], 2)
                    row.update({key: sum(call.tokens[key] for call in completions) for key in USAGE_KEYS})
                    rows.append(row)
                    progress.row("live_task", **row)
                progress.step(index, completed_pairs=index)
        except RateLimited:
            stopped = True
            print("CLAUDE_PILOT_STOPPED rate_limit", flush=True)
        finally:
            store.conn.close()
    summary = {"rate_limited": stopped, "cli_requests_attempted": cli.requests, "completed_pairs": len(rows) // 2}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        if arm_rows:
            metrics = (
                "valid_payload", "correct", "admissible", "prior_artifact_exposed",
                "api_ms", "cli_wall_minus_api_ms", "task_wall_ms", "assessment_ms",
            )
            summary[arm] = {
                "evaluations": len(arm_rows),
                "verified_direct_executions": sum(row["verified_direct_execution"] for row in arm_rows),
                "cli_requests": sum(row["cli_requests"] for row in arm_rows),
                "cli_turns": sum(row["cli_turns"] for row in arm_rows),
                **{f"mean_{key}": mean(row[key] for row in arm_rows) for key in metrics},
                **{key: sum(row[key] for row in arm_rows) for key in USAGE_KEYS},
            }
            progress.row("live_arm_summary", arm=arm, **summary[arm])
    print("CLAUDE_PILOT_SUMMARY " + json.dumps(summary, separators=(",", ":")), flush=True)
