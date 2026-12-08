"""Test offline live dispatch with verifier-bound alternative dependencies."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from clm.live_scoring import Manifest, assess, polynomial_matches
from clm.schema import Block, NodeKey, Tier
from clm.store import SQLiteBlockStore
from live_claude_pilot import Task, contract_id, dispatch, eligible, read_verified_artifact
from live_multitier import tasks
from live_retract_probe import FixtureFallback, admit


@dataclass(frozen=True)
class ProofBinding:
    contract: str
    tier: Tier
    artifact_sha256: str


@dataclass
class ProofFrame:
    key: NodeKey
    artifact: str
    deps: Iterator[NodeKey]


class ProofRegistry:
    """Host-owned in-memory attestations for this single-process fixture."""

    def __init__(self, store: SQLiteBlockStore):
        self.store = store
        self._bindings: dict[tuple[NodeKey, tuple[NodeKey, ...]], ProofBinding] = {}

    def certify(
        self, block: Block, task: Task, deps: tuple[NodeKey, ...],
        verify_derivation: Callable[[str, tuple[str, ...]], bool],
    ) -> bool:
        artifact = read_verified_artifact(block, task)
        if artifact is None or (
            deps != block.depends_on and list(deps) not in self.store.get_alt_proofs(block.key)
        ):
            return False
        materials = []
        verified: dict[NodeKey, str | None] = {}
        for dep in deps:
            material = self._read_proof(dep, verified)
            if material is None:
                return False
            materials.append(material)
        if not task.manifest.verify_artifact(json.loads(artifact)) or not verify_derivation(artifact, tuple(materials)):
            return False
        self._bindings[(block.key, deps)] = ProofBinding(
            contract_id(task), block.effective_tier, hashlib.sha256(artifact.encode()).hexdigest()
        )
        return True

    def _read_proof(
        self, key: NodeKey, verified: dict[NodeKey, str | None], *, block: Block | None = None,
    ) -> str | None:
        if key in verified:
            return verified[key]
        verified[key] = None
        root = self._open_proof(key, block)
        if root is None:
            return None
        stack = [root]
        while stack:
            current = stack[-1]
            dep = next(current.deps, None)
            if dep is None:
                verified[current.key] = current.artifact
                stack.pop()
            elif dep in verified:
                # A back edge encounters a pending proof, which fails just like an invalid proof.
                if verified[dep] is None:
                    return None
            else:
                verified[dep] = None
                child = self._open_proof(dep)
                if child is None:
                    return None
                stack.append(child)
        return verified[key]

    def _open_proof(self, key: NodeKey, block: Block | None = None) -> ProofFrame | None:
        if block is None:
            block = self.store.get_block(*key)
        if block is None or block.status != "active":
            return None
        binding = self._bindings.get((key, block.depends_on))
        if binding is None or binding.contract != block.formal_statement or binding.tier != block.effective_tier:
            return None
        try:
            artifact = Path(block.artifact_uri).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None
        if hashlib.sha256(artifact.encode()).hexdigest() != binding.artifact_sha256:
            return None
        return ProofFrame(key, artifact, iter(block.depends_on))

    def read(self, block: Block, task: Task) -> str | None:
        current = self.store.get_block(*block.key)
        if current is None or not eligible(current, task):
            return None
        return self._read_proof(current.key, {}, block=current)


def constant_fixture(
    store: SQLiteBlockStore, registry: ProofRegistry, name: str, coefficient: int,
    deps: tuple[NodeKey, ...] = (),
) -> tuple[Block, Task]:
    manifest = Manifest(
        name, Tier.T1_EXACT_NUMERIC, coefficient,
        lambda artifact: polynomial_matches(artifact, (coefficient,)),
    )
    task = Task(manifest, "", f"Exact constant prerequisite {coefficient}", polynomial_input=0)
    block = admit(store, task, json.dumps([coefficient]), deps)
    if not registry.certify(block, task, deps, lambda own, materials: materials == (own,) * len(deps)):
        raise RuntimeError("Constant fixture verification failed")
    return block, task


def diamond_regression(store: SQLiteBlockStore, progress) -> None:
    registry = ProofRegistry(store)
    root, _ = constant_fixture(store, registry, "diamond-root", 1)
    deps = (root.key,)
    layers = 20
    for layer in range(layers):
        left, _ = constant_fixture(store, registry, f"diamond-{layer}-left", 1, deps)
        right, _ = constant_fixture(store, registry, f"diamond-{layer}-right", 1, deps)
        deps = (left.key, right.key)
    leaf, task = constant_fixture(store, registry, "diamond-sink", 1, deps)
    vertices = 2 * layers + 2
    edges = 4 * layers
    unmemoized_visits = 3 * (2 ** layers) - 1
    artifact = json.dumps([1])
    endpoint = FixtureFallback(task, artifact)
    read_block = store.get_block

    for step, stage in enumerate(("healthy", "tampered", "restored"), 1):
        expected_direct = stage != "tampered"
        Path(root.artifact_uri).write_text(artifact if expected_direct else "[2]", encoding="utf-8")
        reads: set[NodeKey] = set()

        def read_once(block_id: str, version: int) -> Block | None:
            key = (block_id, version)
            if key in reads:
                raise RuntimeError(f"Repeated store read during one dispatch: {key}")
            reads.add(key)
            return read_block(*key)

        with patch.object(store, "get_block", read_once):
            prior = registry.read(leaf, task)
        previous_calls = endpoint.calls
        response, _, direct = dispatch(endpoint, task, prior)
        calls = endpoint.calls - previous_calls
        expected_reads = vertices if expected_direct else layers + 2
        if (
            direct != expected_direct or calls != int(not expected_direct)
            or len(reads) != expected_reads or not assess(response, task.manifest).correct_answer
        ):
            raise RuntimeError(f"Unexpected diamond dispatch result for {stage}")
        progress.row(
            "proof_diamond", stage=stage, vertices=vertices, edges=edges,
            unmemoized_visits=unmemoized_visits, store_reads=len(reads),
            direct=int(direct), fallback_calls=calls,
        )
        progress.step(step, diamond_checks_passed=step)


def deep_chain_regression(store: SQLiteBlockStore, progress) -> None:
    vertices = 520
    registry = ProofRegistry(store)
    root, task = constant_fixture(store, registry, "chain-root", 1)
    leaf = root
    for index in range(1, vertices):
        leaf, task = constant_fixture(store, registry, f"chain-{index}", 1, (leaf.key,))
    artifact = "[1]"
    endpoint = FixtureFallback(task, artifact)
    for step, stage in enumerate(("healthy", "tampered"), 1):
        if stage == "tampered":
            Path(root.artifact_uri).write_text("[2]", encoding="utf-8")
        with patch.object(store, "get_block", wraps=store.get_block) as read_block:
            started = perf_counter()
            prior = registry.read(leaf, task)
            verification_ms = (perf_counter() - started) * 1000
        previous_calls = endpoint.calls
        response, _, direct = dispatch(endpoint, task, prior)
        calls = endpoint.calls - previous_calls
        expected_direct = stage == "healthy"
        if (
            read_block.call_count != vertices or direct != expected_direct
            or calls != int(not expected_direct) or not assess(response, task.manifest).correct_answer
        ):
            raise RuntimeError(f"Unexpected deep proof dispatch result for {stage}")
        progress.row(
            "proof_chain", stage=stage, vertices=vertices, store_reads=read_block.call_count,
            verification_ms=round(verification_ms, 3), direct=int(direct), fallback_calls=calls,
        )
        progress.step(step, chain_checks_passed=step)


def run(reporter, repo: Path) -> None:
    from primary_retention import check_cycle, check_stored_tier

    reporter.plan([
        {"phase": "guardrails", "of": 1, "unit": "suites"},
        {"phase": "proof_dispatch", "of": 36, "unit": "checks"},
        {"phase": "proof_diamond", "of": 3, "unit": "checks"},
        {"phase": "primary_retention", "of": 3, "unit": "checks"},
        {"phase": "proof_chain", "of": 2, "unit": "checks"},
    ])
    progress = reporter.progress(total=1, unit="suites", phase="guardrails", interval=0.0)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=repo, check=True)
    progress.step(1, clm_tests_passed=1)
    progress.phase("proof_dispatch", total=36, unit="checks")
    stream = tasks()
    fixtures = (
        (stream[0], json.dumps([-11,-23,-6,3])),
        (stream[2], json.dumps("def solve(x, y):\n    return max(-30, min(30, 7*x-4*y)) + x*y%11 - abs(x-y)\n")),
    )
    checks = 0
    for task, artifact in fixtures:
        for case in ("no_alternate", "listed_only", "incompatible", "certified"):
            with tempfile.TemporaryDirectory(prefix="clm-proof-dispatch-") as directory:
                store = SQLiteBlockStore(artifact_dir=Path(directory))
                registry = ProofRegistry(store)
                primary, _ = constant_fixture(store, registry, "primary", 1)
                backup = (
                    constant_fixture(store, registry, "backup", 2 if case == "incompatible" else 1)[0]
                    if case != "no_alternate" else None
                )
                mid = admit(store, task, artifact, (primary.key,), [[backup.key]] if backup else None)

                def prerequisite_matches(_: str, materials: tuple[str, ...]) -> bool:
                    return len(materials) == 1 and json.loads(materials[0]) == [1]

                if not registry.certify(mid, task, (primary.key,), prerequisite_matches):
                    raise RuntimeError("Primary binding failed its verifier")
                if backup is not None and case in ("incompatible", "certified"):
                    accepted = registry.certify(mid, task, (backup.key,), prerequisite_matches)
                    if accepted != (case == "certified"):
                        raise RuntimeError("Alternate binding did not match its declared prerequisite")

                leaf_task = replace(task, manifest=replace(task.manifest, task_id=f"{task.manifest.task_id}-consumer"))
                leaf = admit(store, leaf_task, artifact, (mid.key,))
                if not registry.certify(leaf, leaf_task, (mid.key,), lambda own, materials: materials == (own,)):
                    raise RuntimeError("Downstream binding failed its verifier")

                endpoint = FixtureFallback(task, artifact)
                for stage in ("before", "after", "tampered"):
                    if stage == "after":
                        store.dag.retract(primary.id, "fixture dependency withdrawn", store=store)
                        current_mid = store.get_block(*mid.key)
                        current_leaf = store.get_block(*leaf.key)
                        expected_status = "suspect" if backup is None else "active"
                        if current_mid.status != expected_status or current_leaf.status != expected_status:
                            raise RuntimeError("Unexpected SQLite retraction state")
                        if current_leaf.depends_on != (mid.key,):
                            raise RuntimeError("Leaf unexpectedly changed its immediate dependency")
                    elif stage == "tampered":
                        if case != "certified":
                            break
                        Path(backup.artifact_uri).write_text("[2]", encoding="utf-8")

                    expected_local = stage == "before" or (case == "certified" and stage == "after")
                    for role, block, bound_task in (("intermediate", mid, task), ("downstream", leaf, leaf_task)):
                        prior = registry.read(block, bound_task)
                        previous_calls = endpoint.calls
                        response, _, direct = dispatch(endpoint, bound_task, prior)
                        calls = endpoint.calls - previous_calls
                        if direct != expected_local or calls != int(not expected_local) or not assess(response, bound_task.manifest).correct_answer:
                            raise RuntimeError(f"Unexpected dispatch in {case}/{stage}/{role}")
                        checks += 1
                        progress.row(
                            "proof_dispatch", tier=int(task.manifest.required_tier), case=case,
                            stage=stage, role=role, direct=int(direct), fallback_calls=calls,
                        )
                        progress.step(checks, checks_passed=checks)
                store.conn.close()
    progress.phase("proof_diamond", total=3, unit="checks")
    with tempfile.TemporaryDirectory(prefix="clm-proof-diamond-") as directory:
        store = SQLiteBlockStore(artifact_dir=Path(directory))
        try:
            diamond_regression(store, progress)
        finally:
            store.conn.close()
    progress.phase("primary_retention", total=3, unit="checks")
    check_cycle()
    progress.step(1, primary_retention_checks_passed=1)
    alternate_tiers = (Tier.T1_EXACT_NUMERIC, Tier.T4_CORROBORATED)
    for step, tier in enumerate(alternate_tiers, 2):
        with tempfile.TemporaryDirectory(prefix="clm-primary-retention-") as directory:
            outcome = check_stored_tier(Path(directory), tier)
        progress.row("primary_retention", **outcome)
        progress.step(step, primary_retention_checks_passed=step)
    progress.phase("proof_chain", total=2, unit="checks")
    with tempfile.TemporaryDirectory(prefix="clm-proof-chain-") as directory:
        store = SQLiteBlockStore(artifact_dir=Path(directory))
        try:
            deep_chain_regression(store, progress)
        finally:
            store.conn.close()
    print("PROOF_DISPATCH_SUMMARY " + json.dumps({
        "checks_passed": checks, "diamond_checks_passed": 3,
        "primary_retention_checks_passed": 3, "chain_checks_passed": 2, "api_calls": 0,
    }), flush=True)
