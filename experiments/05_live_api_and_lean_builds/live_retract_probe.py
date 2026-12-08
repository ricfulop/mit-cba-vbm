"""Exercise the live dispatch contract against dependency retraction, offline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from vbm.live_scoring import Manifest, assess, polynomial_matches
from vbm.schema import Block, BlockDraft, NodeKey, Tier
from vbm.store import Committer, SQLiteBlockStore
from live_claude_pilot import Completion, Task, VerifiedArtifact, contract_id, dispatch, read_verified_artifact
from live_multitier import tasks


class FixtureFallback:
    def __init__(self, task: Task, artifact: str):
        self.reply = json.dumps({"answer": task.manifest.expected_answer, "artifact": json.loads(artifact)})
        self.calls = 0

    def complete(self, prompt: str, *, schema: dict | None = None) -> Completion:
        self.calls += 1
        return Completion(self.reply, 0.0, 0, {}, 0)


def admit(
    store: SQLiteBlockStore, task: Task, artifact: str, deps: tuple[NodeKey, ...] = (),
    alternatives: list[list[NodeKey]] | None = None, version: int = 1,
) -> Block:
    if not task.manifest.verify_artifact(json.loads(artifact)):
        raise RuntimeError(f"Fixture admission failed for {task.manifest.task_id}")
    draft = BlockDraft(
        name=task.manifest.task_id, kind="computation", nl_claim=task.statement,
        formal_statement=contract_id(task), interface={}, artifact_text=artifact,
        depends_on=list(deps), alt_proof_deps=alternatives or [], version=version,
    )
    outcome = Committer(store).commit(draft, [VerifiedArtifact(task, artifact, deps)])
    if not outcome.accepted or outcome.block is None or outcome.block.effective_tier != task.manifest.required_tier:
        raise RuntimeError(f"Fixture commit failed for {task.manifest.task_id}")
    return outcome.block


def run(reporter, repo: Path) -> None:
    reporter.plan([
        {"phase": "guardrails", "of": 1, "unit": "suites"},
        {"phase": "dispatch_retraction", "of": 10, "unit": "checks"},
    ])
    progress = reporter.progress(total=1, unit="suites", phase="guardrails", interval=0.0)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=repo, check=True)
    progress.step(1, clm_tests_passed=1)
    progress.phase("dispatch_retraction", total=10, unit="checks")
    stream = tasks()
    cases = (
        (stream[0], json.dumps([-11,-23,-6,3])),
        (stream[2], json.dumps("def solve(x, y):\n    return max(-30, min(30, 7*x-4*y)) + x*y%11 - abs(x-y)\n")),
    )
    checks = 0
    for task, artifact in cases:
        for alternative in (False, True):
            with tempfile.TemporaryDirectory(prefix="clm-retract-probe-") as directory:
                store = SQLiteBlockStore(artifact_dir=Path(directory))
                primary = admit(
                    store,
                    Task(Manifest("root-a", Tier.T1_EXACT_NUMERIC, 1, lambda a: polynomial_matches(a, (1,))), "", "Primary fixture"),
                    "[1]",
                )
                backup = admit(
                    store,
                    Task(Manifest("root-b", Tier.T1_EXACT_NUMERIC, 1, lambda a: polynomial_matches(a, (1,))), "", "Independent fixture"),
                    "[1]",
                ) if alternative else None
                candidate = admit(
                    store, task, artifact, (primary.key,), [[backup.key]] if backup else None,
                )
                endpoint = FixtureFallback(task, artifact)
                for stage, expected_direct in (("before", True), ("after", False), ("readmitted", True)):
                    if stage == "after":
                        report = store.dag.retract(primary.id, "fixture dependency withdrawn", store=store)
                        rewired = candidate.key in report.survived_via_alt
                        if rewired != alternative:
                            raise RuntimeError("Unexpected alternate proof rewire")
                    elif stage == "readmitted":
                        if backup is None:
                            break
                        candidate = admit(store, task, artifact, (backup.key,), version=2)
                    current = store.get_block(*candidate.key)
                    prior = read_verified_artifact(current, task)
                    before_calls = endpoint.calls
                    response, _, direct = dispatch(endpoint, task, prior)
                    fallback_calls = endpoint.calls - before_calls
                    expected_status = "suspect" if stage == "after" and not alternative else "active"
                    if current.status != expected_status:
                        raise RuntimeError(f"Unexpected stored state in {stage}: {current.status}")
                    if (
                        direct != expected_direct
                        or fallback_calls != int(not expected_direct)
                        or not assess(response, task.manifest).correct_answer
                    ):
                        raise RuntimeError(f"Unexpected live dispatch outcome in {stage}")
                    checks += 1
                    progress.row(
                        "dispatch_retraction", tier=int(task.manifest.required_tier), alternate=int(alternative),
                        stage=stage, status=current.status, direct=int(direct), fallback_calls=fallback_calls,
                    )
                    progress.step(checks, checks_passed=checks)
                store.conn.close()
    print("RETRACTED_DISPATCH_SUMMARY " + json.dumps({"checks_passed": checks, "api_calls": 0}), flush=True)
