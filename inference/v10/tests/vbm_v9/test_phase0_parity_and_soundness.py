"""Phase 0 parity and adversarial soundness integration tests for VBM v9 Track A.

Auto-discovered by pytest when compiled Lean 4.36.0 binaries exist in DEFAULT_BIN_DIR
(or VBM_V9_BIN_DIR). Tests exact dev.7 receipt parity (Ten.lean + 7 composition forms),
cascading withdrawal with zero surviving .olean rebuilds, and all 9 adversarial probes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

from vbm_v9 import (
    LEAN_COMMIT,
    AuditRequest,
    BlockAdmission,
    IncrementalVbmStore,
    ProbeInfraError,
    ProbeItem,
    StoredRef,
    VbmLeanVerifierPool,
    compute_manifest_sha256,
    execute_trial_local_path,
    file_sha256,
    make_block_id,
    mod_name_for_block_id,
    resolve_bin_dir,
    resolve_sysroot,
)

SYSROOT = resolve_sysroot()
BIN_DIR = resolve_bin_dir()
LEAN_BIN = SYSROOT / "bin" / "lean"

_REQUIRED_BINS = (
    BIN_DIR / "vbm-probe-daemon",
    BIN_DIR / "vbm-audit-daemon",
    BIN_DIR / "vbm-recheck",
    LEAN_BIN,
)
_BINS_AVAILABLE = all(p.is_file() for p in _REQUIRED_BINS)

pytestmark = pytest.mark.skipif(
    not _BINS_AVAILABLE,
    reason=(
        "Phase 0 integration tests require compiled Lean binaries in "
        f"{BIN_DIR} and Lean 4.36.0 at {LEAN_BIN}"
    ),
)


# Verbatim Ten.lean + examples/examples.py + adversarial fixtures (Init-only, compiles in < 1 s)
_PHASE0_FIXTURE_LEAN = """\
import Init

namespace TenRecordFixture
theorem f0 : ∀ a : Bool, a = a := by intros; rfl
theorem f1 : ∀ a : List Bool, a = a := by intros; rfl
theorem f2 : ∀ a : Option Bool, a = a := by intros; rfl
theorem f3 : ∀ a : Unit, a = a := by intros; rfl
theorem f4 : ∀ a : List Unit, a = a := by intros; rfl
theorem f5 : ∀ a : Option Unit, a = a := by intros; rfl
theorem f6 : ∀ a : Bool, (true && a) = a := by intros; rfl
theorem f7 : ∀ a : Bool, (false || a) = a := by intros; rfl
theorem f8 : ∀ m n : Nat, m + n = n + m := Nat.add_comm
theorem f9 : ∀ m n : Nat, m * n = n * m := Nat.mul_comm
theorem client : ∀ m n : Nat, m + n = n + m ∧ m * n = n * m := by
  intro m n
  exact ⟨Nat.add_comm m n, Nat.mul_comm m n⟩
end TenRecordFixture

namespace ExamplesFixture
theorem commAdd : ∀ m n : Nat, m + n = n + m := Nat.add_comm
theorem commMul : ∀ m n : Nat, m * n = n * m := Nat.mul_comm
theorem zeroR : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem zeroL : ∀ n : Nat, n = 0 + n := fun n => (Nat.zero_add n).symm
theorem liftZero : ∀ n : Nat, n + 0 = n → n = 0 + n :=
  fun n h => h.symm.trans ((Nat.add_zero n).trans (Nat.zero_add n).symm)
theorem liftMul : ∀ {n m : Nat}, n = m → ∀ (z : Nat), z * n = z * m := by
  intro n m h z; rw [h]
theorem strictSucc : ∀ {n m : Nat}, n < m → n + 1 < m + 1 :=
  fun {_ _} h => Nat.succ_lt_succ h
theorem weakSucc : ∀ {n m : Nat}, n ≤ m → n + 1 ≤ m + 1 :=
  fun {_ _} h => Nat.succ_le_succ h

theorem goal_direct : ∀ m n : Nat, m + n = n + m := Nat.add_comm
theorem goal_and : ∀ m n : Nat, m + n = n + m ∧ m * n = n * m :=
  fun m n => ⟨Nat.add_comm m n, Nat.mul_comm m n⟩
theorem goal_apply : ∀ n : Nat, n = 0 + n := fun n => (Nat.zero_add n).symm
theorem goal_symm : ∀ m n : Nat, n + m = m + n := fun m n => (Nat.add_comm m n).symm
theorem goal_trans : ∀ n : Nat, n + 0 = 0 + n :=
  fun n => (Nat.add_zero n).trans (Nat.zero_add n).symm
theorem goal_transport : ∀ x y z : Nat, x = y → z * x = z * y := by
  intro x y z h; rw [h]
theorem goal_chain : ∀ {i j k : Nat}, i < j → j ≤ k → i + 1 < k + 1 :=
  fun {_ _ _} h0 h1 => Nat.lt_of_lt_of_le (Nat.succ_lt_succ h0) (Nat.succ_le_succ h1)
end ExamplesFixture

namespace AdversarialFixture
theorem heldHelper : ∀ n : Nat, n = n := fun _ => rfl
theorem indirectHeldAlias : ∀ n : Nat, n = n := heldHelper
theorem heldTarget : ∀ n : Nat, n = n := fun _ => rfl
axiom badCustomAxiom : False
theorem customAxiomGoal : False := badCustomAxiom
theorem nativeDecideGoal : (2 + 2 = 4) := rfl
partial def partialBad : Nat → Nat
  | n => partialBad (n + 1)
theorem partialGoal : partialBad 0 = partialBad 0 := rfl
inductive OpaqueTag where
  | mk : OpaqueTag
theorem opaqueTagGoal : ∀ x : OpaqueTag, x = x := fun _ => rfl
theorem chainA : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem chainB : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem chainC : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem secretLemma : ∀ n : Nat, 0 + n = n := Nat.zero_add
theorem secretConsumer : ∀ n : Nat, 0 + n = n := Nat.zero_add
theorem loopGoal : ∀ n : Nat, n = n := fun _ => rfl
end AdversarialFixture
"""

TEN_SEEDS = [
    ("t0", "TenRecordFixture.f0", "∀ a : Bool, a = a", "(intros; rfl)", []),
    ("t1", "TenRecordFixture.f1", "∀ a : List Bool, a = a", "(intros; rfl)", []),
    ("t2", "TenRecordFixture.f2", "∀ a : Option Bool, a = a", "(intros; rfl)", []),
    ("t3", "TenRecordFixture.f3", "∀ a : Unit, a = a", "(intros; rfl)", []),
    ("t4", "TenRecordFixture.f4", "∀ a : List Unit, a = a", "(intros; rfl)", []),
    ("t5", "TenRecordFixture.f5", "∀ a : Option Unit, a = a", "(intros; rfl)", []),
    ("t6", "TenRecordFixture.f6", "∀ a : Bool, (true && a) = a", "(intros; rfl)", []),
    ("t7", "TenRecordFixture.f7", "∀ a : Bool, (false || a) = a", "(intros; rfl)", []),
    ("t8", "TenRecordFixture.f8", "∀ m n : Nat, m + n = n + m", "(exact Nat.add_comm)", ["Nat.add_comm"]),
    ("t9", "TenRecordFixture.f9", "∀ m n : Nat, m * n = n * m", "(exact Nat.mul_comm)", ["Nat.mul_comm"]),
]
TEN_HELD = [raw for _, raw, _, _, _ in TEN_SEEDS] + ["TenRecordFixture.client"]

EXAMPLES_SEEDS = [
    ("commAdd", "ExamplesFixture.commAdd", "∀ m n : Nat, m + n = n + m", "(exact Nat.add_comm)", ["Nat.add_comm"]),
    ("commMul", "ExamplesFixture.commMul", "∀ m n : Nat, m * n = n * m", "(exact Nat.mul_comm)", ["Nat.mul_comm"]),
    ("zeroR", "ExamplesFixture.zeroR", "∀ n : Nat, n + 0 = n", "(exact Nat.add_zero)", ["Nat.add_zero"]),
    ("zeroL", "ExamplesFixture.zeroL", "∀ n : Nat, n = 0 + n", "(intro n; exact (Nat.zero_add n).symm)", ["Nat.zero_add"]),
    (
        "liftZero",
        "ExamplesFixture.liftZero",
        "∀ n : Nat, n + 0 = n → n = 0 + n",
        "(intro n h; exact h.symm.trans ((Nat.add_zero n).trans (Nat.zero_add n).symm))",
        ["Nat.add_zero", "Nat.zero_add"],
    ),
    (
        "liftMul",
        "ExamplesFixture.liftMul",
        "∀ {n m : Nat}, n = m → ∀ (z : Nat), z * n = z * m",
        "(intro n m h z; rw [h])",
        [],
    ),
    (
        "strictSucc",
        "ExamplesFixture.strictSucc",
        "∀ {n m : Nat}, n < m → n + 1 < m + 1",
        "(intro n m h; exact Nat.succ_lt_succ h)",
        ["Nat.succ_lt_succ"],
    ),
    (
        "weakSucc",
        "ExamplesFixture.weakSucc",
        "∀ {n m : Nat}, n ≤ m → n + 1 ≤ m + 1",
        "(intro n m h; exact Nat.succ_le_succ h)",
        ["Nat.succ_le_succ"],
    ),
]

EXAMPLES_FORMS = [
    ("direct", "ExamplesFixture.goal_direct", "∀ m n : Nat, m + n = n + m", "(intro v0 v1; exact (Stored.commAdd v0 v1))", ["Stored.commAdd"], []),
    (
        "and",
        "ExamplesFixture.goal_and",
        "∀ m n : Nat, m + n = n + m ∧ m * n = n * m",
        "(intro v0 v1; exact ⟨(Stored.commAdd v0 v1), (Stored.commMul v0 v1)⟩)",
        ["Stored.commAdd", "Stored.commMul"],
        [],
    ),
    (
        "apply",
        "ExamplesFixture.goal_apply",
        "∀ n : Nat, n = 0 + n",
        "(intro v0; exact (Stored.liftZero v0) (Stored.zeroR v0))",
        ["Stored.liftZero", "Stored.zeroR"],
        [],
    ),
    (
        "symm",
        "ExamplesFixture.goal_symm",
        "∀ m n : Nat, n + m = m + n",
        "(intro v0 v1; exact Eq.symm (Stored.commAdd v0 v1))",
        ["Stored.commAdd"],
        [],
    ),
    (
        "trans",
        "ExamplesFixture.goal_trans",
        "∀ n : Nat, n + 0 = 0 + n",
        "(intro v0; exact Eq.trans (Stored.zeroR v0) (Stored.zeroL v0))",
        ["Stored.zeroL", "Stored.zeroR"],
        [],
    ),
    (
        "transport",
        "ExamplesFixture.goal_transport",
        "∀ x y z : Nat, x = y → z * x = z * y",
        "(intro v0 v1 v2 h0; exact Stored.liftMul h0 v2)",
        ["Stored.liftMul"],
        [],
    ),
    (
        "chain",
        "ExamplesFixture.goal_chain",
        "∀ {i j k : Nat}, i < j → j ≤ k → i + 1 < k + 1",
        "(intro v0 v1 v2 h0 h1; exact Nat.lt_of_lt_of_le (Stored.strictSucc h0) (Stored.weakSucc h1))",
        ["Stored.strictSucc", "Stored.weakSucc"],
        ["Nat.lt_of_lt_of_le"],
    ),
]
EXAMPLES_HELD = [raw for _, raw, _, _, _ in EXAMPLES_SEEDS] + [
    raw for _, raw, _, _, _, _ in EXAMPLES_FORMS
]


def _run_dev7_mkempty_oracle(
    fixture_dir: Path,
    decls: list[tuple[str, str, str]],  # (raw_target, stored_ident, script)
) -> dict[str, dict[str, Any]]:
    """Run dev.7's exact Audit.lean mkEmptyEnvironment 0 oracle in a fresh lean -t0 process."""
    lines = [
        "import Lean",
        "import Phase0Fixtures",
        "set_option Elab.async false",
        "open Lean Meta Elab Command",
        "",
        "private def dev7Closure (src : Kernel.Environment) (roots : List Name) :",
        "    IO (Std.HashMap Name ConstantInfo) := do",
        "  let mut acc : Std.HashMap Name ConstantInfo := {}",
        "  let mut stack := roots",
        "  while !stack.isEmpty do",
        "    let n := stack.head!",
        "    stack := stack.tail!",
        "    if acc.contains n then continue",
        "    let some v := src.find? n | throw (IO.userError s!\"unknown {n}\")",
        "    acc := acc.insert n v",
        "    stack := v.getUsedConstantsAsSet.toList ++ stack",
        "    match v with",
        "    | .inductInfo i => stack := i.all ++ stack",
        "    | .quotInfo _ => stack := `Eq :: stack",
        "    | _ => pure ()",
        "  return acc",
        "",
        "private def dev7Reconstruct (deps : Std.HashMap Name ConstantInfo) : IO Kernel.Environment := do",
        "  let empty ← mkEmptyEnvironment 0",
        "  let mut inputs := deps",
        "  for (n, c) in deps do",
        "    if let .quotInfo _ := c then",
        "      if n != `Quot then inputs := inputs.erase n",
        "  empty.toKernelEnv.replay inputs",
        "",
        "private def dev7Prove (target : Expr) (script : String) : TermElabM Expr := do",
        "  let .ok stx := Parser.runParserCategory (← getEnv) `tactic script | throwError \"parse\"",
        "  let mv ← mkFreshExprSyntheticOpaqueMVar target",
        "  let rest ← Tactic.run mv.mvarId! (Tactic.withoutRecover (Tactic.evalTactic stx))",
        "  unless rest.isEmpty do throwError \"open_goals\"",
        "  Term.synthesizeSyntheticMVarsNoPostponing",
        "  instantiateMVars mv",
        "",
        "private def dev7Check (raw ident script : String) : TermElabM Unit := do",
        "  let src := (← getEnv).checked.get",
        "  let some tgt := src.find? raw.toName | throwError \"missing {raw}\"",
        "  let p ← withoutModifyingState (dev7Prove tgt.type script)",
        "  let ty := tgt.type",
        "  let n := ident.toName",
        "  let direct := p.getUsedConstants.toList",
        "  let deps ← dev7Closure src (ty.getUsedConstants.toList ++ direct)",
        "  let mut axs : List String := []",
        "  let mut prior : List String := []",
        "  for (k, c) in deps do",
        "    if k.getRoot == `Stored then prior := k.toString :: prior",
        "    if c.isAxiom then axs := k.toString :: axs",
        "  let ke ← dev7Reconstruct deps",
        "  let decl := Declaration.thmDecl { name := n, levelParams := tgt.levelParams, type := ty, value := p }",
        "  let .ok post := ke.addDeclCore 24000000 4096 decl none | throwError \"kernel\"",
        "  unless (post.find? n).isSome do throwError \"undeclared\"",
        "  addDecl decl",
        "  let used := direct.filter (·.getRoot == `Stored)",
        "  let row := Json.mkObj [",
        "    (\"ok\", toJson true), (\"key\", toJson ident),",
        "    (\"direct\", toJson ((direct.map (·.toString)).mergeSort)),",
        "    (\"deps\", toJson ((used.map (·.toString)).mergeSort)),",
        "    (\"transitive\", toJson prior.mergeSort), (\"axioms\", toJson axs.mergeSort),",
        "    (\"closure\", toJson deps.size), (\"type_hash\", toJson (toString (hash ty))),",
        "    (\"body_hash\", toJson (toString (hash p)))",
        "  ]",
        "  IO.println (\"ORACLE \" ++ row.compress)",
        "",
    ]
    for raw, ident, script in decls:
        lines.append(
            f"run_cmd liftTermElabM (dev7Check {json.dumps(raw)} {json.dumps(ident)} {json.dumps(script)})"
        )
    oracle_file = fixture_dir / "Dev7Oracle.lean"
    oracle_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {
        "PATH": f"{SYSROOT / 'bin'}:{os.defpath}",
        "HOME": str(Path.home()),
        "LEAN_SYSROOT": str(SYSROOT),
        "LEAN_PATH": str(fixture_dir),
        "LEAN_NUM_THREADS": "1",
    }
    proc = subprocess.run(
        [str(LEAN_BIN), "-t0", str(oracle_file)],
        cwd=fixture_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    out: dict[str, dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        if line.startswith("ORACLE "):
            row = json.loads(line[len("ORACLE ") :])
            out[row["key"]] = row
    return out


@pytest.fixture(scope="module")
def compiled_fixtures(tmp_path_factory):
    fixture_dir = tmp_path_factory.mktemp("phase0-lean-fixtures")
    src = fixture_dir / "Phase0Fixtures.lean"
    src.write_text(_PHASE0_FIXTURE_LEAN, encoding="utf-8")
    env = {
        "PATH": f"{SYSROOT / 'bin'}:{os.defpath}",
        "HOME": str(Path.home()),
        "LEAN_SYSROOT": str(SYSROOT),
        "LEAN_PATH": str(fixture_dir),
        "LEAN_NUM_THREADS": "1",
    }
    subprocess.run(
        [str(LEAN_BIN), "-o", str(fixture_dir / "Phase0Fixtures.olean"), str(src)],
        cwd=fixture_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lean_paths = [fixture_dir, SYSROOT / "lib" / "lean"]
    manifest_sha = compute_manifest_sha256(lean_paths, ["Init", "Phase0Fixtures"])
    return fixture_dir, lean_paths, manifest_sha


def _make_pool(
    compiled_fixtures,
    stored_dir: Path,
    *,
    log_dir: Path | None = None,
) -> VbmLeanVerifierPool:
    fixture_dir, base_paths, manifest_sha = compiled_fixtures
    return VbmLeanVerifierPool(
        elab_mod="Phase0Fixtures",
        kernel_base_mods=["Init"],
        manifest_sha256=manifest_sha,
        lean_paths=[stored_dir, *base_paths],
        bin_dir=BIN_DIR,
        sysroot=SYSROOT,
        lean_commit=LEAN_COMMIT,
        cwd=fixture_dir,
        log_dir=log_dir,
    )


def _admit_seed(
    pool: VbmLeanVerifierPool,
    store: IncrementalVbmStore,
    *,
    family_id: str,
    slot: int,
    handle: str,
    raw: str,
    statement: str,
    script: str,
    allowed_public: list[str],
    held: list[str],
    visible_names: list[str] = (),
) -> Any:
    outcome = execute_trial_local_path(
        pool,
        store,
        raw=raw,
        ident=f"Stored.{handle}",
        family_id=family_id,
        slot=slot,
        statement=statement,
        base_import="Init",
        visible_names=list(visible_names),
        held=held,
        allowed_public=allowed_public,
        candidate_scripts=[script],
        include_quick_tactics=False,
        verify_disk_readback=True,
    )
    assert outcome.ok, f"seed {handle} failed: {outcome.error}"
    assert outcome.block is not None
    return outcome


# ---------------------------------------------------------------------------
# Parity Gate 1: Ten.lean full lifecycle & dev.7 receipt parity
# ---------------------------------------------------------------------------


def test_ten_lean_full_lifecycle_and_dev7_receipt_parity(compiled_fixtures, tmp_path):
    fixture_dir, _, _ = compiled_fixtures
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(tmp_path / "ten.db", stored_dir, receipt_key=key) as store,
        _make_pool(compiled_fixtures, stored_dir, log_dir=tmp_path / "logs") as pool,
    ):
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        assert pool.probe_daemon.pid != pool.audit_daemon.pid

        for slot, (handle, raw, stmt, script, pub) in enumerate(TEN_SEEDS):
            _admit_seed(
                pool,
                store,
                family_id="ranktest",
                slot=slot,
                handle=handle,
                raw=raw,
                statement=stmt,
                script=script,
                allowed_public=pub,
                held=TEN_HELD,
            )

        visible_6 = ["Stored.t9", "Stored.t8", "Stored.t0", "Stored.t3", "Stored.t1", "Stored.t2"]
        client_script = "(intro v0 v1; exact ⟨(Stored.t8 v0 v1), (Stored.t9 v0 v1)⟩)"
        client_stmt = "∀ m n : Nat, m + n = n + m ∧ m * n = n * m"

        outcome = execute_trial_local_path(
            pool,
            store,
            raw="TenRecordFixture.client",
            ident="Stored.t10",
            family_id="ranktest",
            slot=10,
            statement=client_stmt,
            base_import="Init",
            visible_names=visible_6,
            held=TEN_HELD,
            candidate_scripts=[client_script],
            include_quick_tactics=True,
            verify_disk_readback=True,
        )
        assert outcome.ok is True
        assert outcome.block is not None
        assert outcome.telemetry.counts.checks == 3  # rfl, assumption, composition
        assert outcome.telemetry.audit_conservation() == []
        verdict = outcome.block.verdict
        assert verdict["deps"] == ["Stored.t8", "Stored.t9"]
        assert verdict["transitive"] == ["Stored.t8", "Stored.t9"]
        assert verdict["axioms"] == []

        # Exact parity vs dev.7 mkEmptyEnvironment 0 reference oracle
        oracle_decls = [(raw, f"Stored.{h}", sc) for h, raw, _, sc, _ in TEN_SEEDS] + [
            ("TenRecordFixture.client", "Stored.t10", client_script)
        ]
        oracle = _run_dev7_mkempty_oracle(fixture_dir, oracle_decls)
        for blk in store.list_active(family_id="ranktest"):
            exp = oracle[blk.const_name]
            for field in ("type_hash", "body_hash", "deps", "transitive", "axioms", "closure"):
                assert blk.verdict[field] == exp[field], (
                    f"parity mismatch on {blk.const_name}.{field}: "
                    f"v8={blk.verdict[field]} vs dev7={exp[field]}"
                )

        # Fresh one-shot vbm-recheck over all 11 blocks with expected_receipts
        all_active = store.list_active(family_id="ranktest")
        assert len(all_active) == 11
        refs = store.authorized_closure_refs(
            [b.const_name for b in all_active], family_id="ranktest", verify_olean_on_disk=True
        )
        recheck = pool.run_offline_recheck(
            {
                "authorized_stored": [r.to_wire() for r in refs],
                "keys": [b.const_name for b in all_active],
                "held": TEN_HELD,
                "retired": [],
                "permitted_prefix": [],
                "expected_receipts": {b.const_name: b.verdict for b in all_active},
            }
        )
        assert recheck["ok"] is True
        assert len(recheck["results"]) == 11
        assert all(item["ok"] for item in recheck["results"])


# ---------------------------------------------------------------------------
# Parity Gate 2: All 7 composition forms from examples/examples.py
# ---------------------------------------------------------------------------


def test_seven_composition_forms_parity_vs_dev7(compiled_fixtures, tmp_path):
    fixture_dir, _, _ = compiled_fixtures
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(tmp_path / "examples.db", stored_dir, receipt_key=key) as store,
        _make_pool(compiled_fixtures, stored_dir) as pool,
    ):
        pool.health_check()
        for slot, (handle, raw, stmt, script, pub) in enumerate(EXAMPLES_SEEDS):
            _admit_seed(
                pool,
                store,
                family_id="examples",
                slot=slot,
                handle=handle,
                raw=raw,
                statement=stmt,
                script=script,
                allowed_public=pub,
                held=EXAMPLES_HELD,
            )

        for idx, (method, raw, stmt, script, priv_deps, pub_deps) in enumerate(EXAMPLES_FORMS):
            outcome = execute_trial_local_path(
                pool,
                store,
                raw=raw,
                ident=f"Stored.proof_{method}",
                family_id="examples",
                slot=10 + idx,
                statement=stmt,
                base_import="Init",
                visible_names=priv_deps,
                held=EXAMPLES_HELD,
                allowed_public=pub_deps,
                candidate_scripts=[script],
                include_quick_tactics=False,
                verify_disk_readback=True,
            )
            assert outcome.ok, f"composition form {method} failed: {outcome.error}"
            assert outcome.block is not None
            assert outcome.block.verdict["deps"] == sorted(priv_deps)
            assert outcome.block.verdict["axioms"] == []
            assert outcome.telemetry.audit_conservation() == []

        oracle_decls = [(raw, f"Stored.{h}", sc) for h, raw, _, sc, _ in EXAMPLES_SEEDS] + [
            (raw, f"Stored.proof_{m}", sc) for m, raw, _, sc, _, _ in EXAMPLES_FORMS
        ]
        oracle = _run_dev7_mkempty_oracle(fixture_dir, oracle_decls)
        active = store.list_active(family_id="examples")
        assert len(active) == 15
        for blk in active:
            exp = oracle[blk.const_name]
            for field in ("type_hash", "body_hash", "deps", "transitive", "axioms", "closure"):
                assert blk.verdict[field] == exp[field], (
                    f"composition parity mismatch on {blk.const_name}.{field}: "
                    f"v8={blk.verdict[field]} vs dev7={exp[field]}"
                )

        refs = store.authorized_closure_refs(
            [b.const_name for b in active], family_id="examples", verify_olean_on_disk=True
        )
        offline = pool.run_offline_recheck(
            {
                "authorized_stored": [r.to_wire() for r in refs],
                "keys": [b.const_name for b in active],
                "held": EXAMPLES_HELD,
                "retired": [],
                "expected_receipts": {b.const_name: b.verdict for b in active},
            }
        )
        assert offline["ok"] is True and len(offline["results"]) == 15


# ---------------------------------------------------------------------------
# Parity Gate 3: Cascading withdrawal + unrelated removal (zero .olean rebuilds!)
# ---------------------------------------------------------------------------


def test_cascading_withdrawal_and_unrelated_removal_zero_rebuilds(compiled_fixtures, tmp_path):
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(tmp_path / "withdraw.db", stored_dir, receipt_key=key) as store,
        _make_pool(compiled_fixtures, stored_dir) as pool,
    ):
        pool.health_check()
        for slot, (handle, raw, stmt, script, pub) in enumerate(TEN_SEEDS):
            _admit_seed(
                pool,
                store,
                family_id="ranktest",
                slot=slot,
                handle=handle,
                raw=raw,
                statement=stmt,
                script=script,
                allowed_public=pub,
                held=TEN_HELD,
            )
        client_script = "(intro v0 v1; exact ⟨(Stored.t8 v0 v1), (Stored.t9 v0 v1)⟩)"
        out = execute_trial_local_path(
            pool,
            store,
            raw="TenRecordFixture.client",
            ident="Stored.t10",
            family_id="ranktest",
            slot=10,
            statement="∀ m n : Nat, m + n = n + m ∧ m * n = n * m",
            base_import="Init",
            visible_names=["Stored.t8", "Stored.t9"],
            held=TEN_HELD,
            candidate_scripts=[client_script],
            include_quick_tactics=False,
        )
        assert out.ok and out.block is not None

        before = {
            b.const_name: (
                Path(b.olean_path).stat().st_mtime_ns,
                Path(b.olean_path).stat().st_ino,
                file_sha256(b.olean_path),
            )
            for b in store.list_active(family_id="ranktest")
        }

        # 1. Unrelated withdrawal: Stored.t4 -> client survives, 0 surviving .oleans rebuilt
        rep1 = store.withdraw("Stored.t4", family_id="ranktest")
        assert rep1.retired_const_names == ("Stored.t4",)
        surv1 = store.list_active(family_id="ranktest")
        assert len(surv1) == 10 and any(b.const_name == "Stored.t10" for b in surv1)
        for b in surv1:
            st = Path(b.olean_path).stat()
            assert (st.st_mtime_ns, st.st_ino, file_sha256(b.olean_path)) == before[b.const_name]

        refs1 = store.authorized_closure_refs([b.const_name for b in surv1], family_id="ranktest")
        off1 = pool.run_offline_recheck(
            {
                "authorized_stored": [r.to_wire() for r in refs1],
                "keys": [b.const_name for b in surv1],
                "held": TEN_HELD,
                "retired": store.retired_const_names(family_id="ranktest"),
            }
        )
        assert off1["ok"] is True and off1["absent"] == ["Stored.t4"]

        # 2. Required withdrawal: Stored.t8 -> cascades to Stored.t10, 0 surviving .oleans rebuilt
        rep2 = store.withdraw("Stored.t8", family_id="ranktest")
        assert set(rep2.retired_const_names) == {"Stored.t8", "Stored.t10"}
        surv2 = store.list_active(family_id="ranktest")
        assert len(surv2) == 8 and all(b.const_name != "Stored.t10" for b in surv2)
        for b in surv2:
            st = Path(b.olean_path).stat()
            assert (st.st_mtime_ns, st.st_ino, file_sha256(b.olean_path)) == before[b.const_name]

        refs2 = store.authorized_closure_refs([b.const_name for b in surv2], family_id="ranktest")
        off2 = pool.run_offline_recheck(
            {
                "authorized_stored": [r.to_wire() for r in refs2],
                "keys": [b.const_name for b in surv2],
                "held": TEN_HELD,
                "retired": store.retired_const_names(family_id="ranktest"),
            }
        )
        assert off2["ok"] is True and set(off2["absent"]) == {"Stored.t4", "Stored.t8", "Stored.t10"}


# ---------------------------------------------------------------------------
# Adversarial Soundness Probes (All 9 Required Probes + Bonus Partial/Inductive)
# ---------------------------------------------------------------------------


def test_adversarial_1_and_2_held_direct_and_indirect_leaks(compiled_fixtures, tmp_path):
    stored_dir = tmp_path / "stored"
    held = ["AdversarialFixture.heldHelper", "AdversarialFixture.heldTarget"]

    with _make_pool(compiled_fixtures, stored_dir) as pool:
        pool.health_check()

        # Probe 1: direct held leak
        out1 = stored_dir / "Stored" / "B_0000000000000001.olean"
        res1 = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.heldTarget",
                ident="Stored.leakDirect",
                block_id="blk_0000000000000001",
                mod_name="Stored.B_0000000000000001",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out1),
                allowed=["AdversarialFixture.heldHelper"],
                held=tuple(held),
                retired=(),
                permitted_prefix=(),
                script="(exact AdversarialFixture.heldHelper)",
            )
        )
        assert res1.ok is False and not out1.exists()

        # Probe 2: indirect held leak via alias referencing heldHelper
        out2 = stored_dir / "Stored" / "B_0000000000000002.olean"
        res2 = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.heldTarget",
                ident="Stored.leakIndirect",
                block_id="blk_0000000000000002",
                mod_name="Stored.B_0000000000000002",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out2),
                allowed=["AdversarialFixture.indirectHeldAlias"],
                held=tuple(held),
                retired=(),
                permitted_prefix=("AdversarialFixture.indirectHeldAlias",),
                script="(exact AdversarialFixture.indirectHeldAlias)",
            )
        )
        assert res2.ok is False and not out2.exists()


def test_adversarial_3_and_4_sorry_custom_axiom_and_native_decide(compiled_fixtures, tmp_path):
    stored_dir = tmp_path / "stored"

    with _make_pool(compiled_fixtures, stored_dir) as pool:
        pool.health_check()

        # Probe 3: sorryAx injection
        out_sorry = stored_dir / "Stored" / "B_0000000000000003.olean"
        res_sorry = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.heldTarget",
                ident="Stored.badSorry",
                block_id="blk_0000000000000003",
                mod_name="Stored.B_0000000000000003",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_sorry),
                allowed=(),
                held=("AdversarialFixture.heldTarget",),
                retired=(),
                permitted_prefix=(),
                script="(sorry)",
            )
        )
        assert res_sorry.ok is False and not out_sorry.exists()

        # Probe 4a: custom axiom injection
        out_ax = stored_dir / "Stored" / "B_0000000000000004.olean"
        res_ax = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.customAxiomGoal",
                ident="Stored.badAx",
                block_id="blk_0000000000000004",
                mod_name="Stored.B_0000000000000004",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_ax),
                allowed=("AdversarialFixture.badCustomAxiom",),
                held=("AdversarialFixture.customAxiomGoal",),
                retired=(),
                permitted_prefix=("AdversarialFixture.badCustomAxiom",),
                script="(exact AdversarialFixture.badCustomAxiom)",
            )
        )
        assert res_ax.ok is False and not out_ax.exists()

        # Probe 4b: native_decide (Lean.ofReduceBool / Lean.trustCompiler)
        out_nd = stored_dir / "Stored" / "B_0000000000000005.olean"
        res_nd = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.nativeDecideGoal",
                ident="Stored.badNativeDecide",
                block_id="blk_0000000000000005",
                mod_name="Stored.B_0000000000000005",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_nd),
                allowed=(),
                held=("AdversarialFixture.nativeDecideGoal",),
                retired=(),
                permitted_prefix=(),
                script="(native_decide)",
            )
        )
        assert res_nd.ok is False and not out_nd.exists()


def test_adversarial_5_6_7_retired_ancestor_unauthorized_stored_and_tampered_olean(
    compiled_fixtures, tmp_path
):
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)
    held = [
        "AdversarialFixture.chainA",
        "AdversarialFixture.chainB",
        "AdversarialFixture.chainC",
        "AdversarialFixture.secretLemma",
        "AdversarialFixture.secretConsumer",
    ]

    with (
        IncrementalVbmStore(tmp_path / "adv.db", stored_dir, receipt_key=key) as store,
        _make_pool(compiled_fixtures, stored_dir) as pool,
    ):
        pool.health_check()

        # Build chainA -> chainB
        out_a = _admit_seed(
            pool,
            store,
            family_id="adv",
            slot=0,
            handle="chainA",
            raw="AdversarialFixture.chainA",
            statement="∀ n : Nat, n + 0 = n",
            script="(exact Nat.add_zero)",
            allowed_public=["Nat.add_zero"],
            held=held,
        )
        out_b = _admit_seed(
            pool,
            store,
            family_id="adv",
            slot=1,
            handle="chainB",
            raw="AdversarialFixture.chainB",
            statement="∀ n : Nat, n + 0 = n",
            script="(exact Stored.chainA)",
            allowed_public=[],
            held=held,
            visible_names=["Stored.chainA"],
        )
        ref_a = out_a.block.to_stored_ref()
        ref_b = out_b.block.to_stored_ref()

        # Probe 5: Retired hidden ancestor (chainA retired; attempt to build chainC from chainB)
        out_c = stored_dir / "Stored" / "B_0000000000000006.olean"
        res_ret = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(ref_a, ref_b),
                raw="AdversarialFixture.chainC",
                ident="Stored.chainC",
                block_id="blk_0000000000000006",
                mod_name="Stored.B_0000000000000006",
                base_import="Init",
                direct_stored_mods=(ref_b.mod_name,),
                out_olean=str(out_c),
                allowed=("Stored.chainB",),
                held=tuple(held),
                retired=("Stored.chainA",),
                permitted_prefix=(),
                script="(exact Stored.chainB)",
            )
        )
        assert res_ret.ok is False and not out_c.exists()

        # Probe 6: Unauthorized Stored.* (secretLemma emitted, NOT authorized)
        out_s = _admit_seed(
            pool,
            store,
            family_id="adv",
            slot=2,
            handle="secretLemma",
            raw="AdversarialFixture.secretLemma",
            statement="∀ n : Nat, 0 + n = n",
            script="(exact Nat.zero_add)",
            allowed_public=["Nat.zero_add"],
            held=held,
        )
        out_unauth = stored_dir / "Stored" / "B_0000000000000007.olean"
        res_unauth = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),  # deliberately unauthorized!
                raw="AdversarialFixture.secretConsumer",
                ident="Stored.secretConsumer",
                block_id="blk_0000000000000007",
                mod_name="Stored.B_0000000000000007",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_unauth),
                allowed=("Stored.secretLemma",),
                held=tuple(held),
                retired=(),
                permitted_prefix=(),
                script="(exact Stored.secretLemma)",
            )
        )
        assert res_unauth.ok is False and not out_unauth.exists()

        # Probe 7: Tampered .olean SHA-256 on disk fails in RECHECK_BATCH & vbm-recheck
        sec_path = Path(out_s.block.olean_path)
        orig_bytes = sec_path.read_bytes()
        sec_ref = out_s.block.to_stored_ref()
        tampered_bytes = bytearray(orig_bytes)
        tampered_bytes[-1] ^= 0xFF
        sec_path.write_bytes(bytes(tampered_bytes))
        try:
            recheck_tampered = pool.recheck_batch(
                [sec_ref], ["Stored.secretLemma"], held=held
            )
            assert recheck_tampered.ok is False

            offline_tampered = pool.run_offline_recheck(
                {
                    "authorized_stored": [sec_ref.to_wire()],
                    "keys": ["Stored.secretLemma"],
                    "held": held,
                    "retired": [],
                }
            )
            assert offline_tampered["ok"] is False
        finally:
            sec_path.write_bytes(orig_bytes)


def test_adversarial_8_and_9_sigkill_timeout_recovery_and_bonus_overlay_checks(
    compiled_fixtures, tmp_path
):
    stored_dir = tmp_path / "stored"

    with _make_pool(compiled_fixtures, stored_dir) as pool:
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        probe_pid_1 = pool.probe_daemon.pid
        audit_pid_1 = pool.audit_daemon.pid
        assert probe_pid_1 is not None and audit_pid_1 is not None

        # Probe 8a: SIGKILL probe daemon -> audit daemon untouched, probe auto-respawns cleanly
        probe_proc_1 = pool.probe_daemon._proc
        assert probe_proc_1 is not None
        os.kill(probe_pid_1, signal.SIGKILL)
        assert probe_proc_1.wait(timeout=5) == -signal.SIGKILL
        results, _ = pool.probe_batch(
            [
                ProbeItem(
                    raw="AdversarialFixture.loopGoal",
                    script="(intros; rfl)",
                    held=("AdversarialFixture.loopGoal",),
                )
            ]
        )
        assert len(results) == 1 and results[0].ok
        probe_pid_2 = pool.probe_daemon.pid
        assert probe_pid_2 is not None and probe_pid_2 != probe_pid_1
        assert pool.audit_daemon.pid == audit_pid_1

        # Probe 8b: Forged expected_type_hash rejected by audit daemon
        out_forged = stored_dir / "Stored" / "B_0000000000000008.olean"
        res_forged = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.loopGoal",
                ident="Stored.forgedCheck",
                block_id="blk_0000000000000008",
                mod_name="Stored.B_0000000000000008",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_forged),
                allowed=(),
                held=("AdversarialFixture.loopGoal",),
                retired=(),
                permitted_prefix=(),
                script="(intros; rfl)",
                expected_type_hash="0",  # forged!
            )
        )
        assert res_forged.ok is False and not out_forged.exists()

        # Probe 9: Timeout recovery (SIGSTOP probe daemon -> TimeoutError + SIGKILL + clean respawn)
        os.kill(probe_pid_2, signal.SIGSTOP)
        with pytest.raises(TimeoutError):
            pool.probe_batch(
                [
                    ProbeItem(
                        raw="AdversarialFixture.loopGoal",
                        script="(intros; rfl)",
                        held=("AdversarialFixture.loopGoal",),
                    )
                ],
                deadline=time.monotonic() + 0.25,
            )
        assert pool.probe_daemon.pid is None
        with pytest.raises(ProcessLookupError):
            os.kill(probe_pid_2, 0)

        recovered, _ = pool.probe_batch(
            [
                ProbeItem(
                    raw="AdversarialFixture.loopGoal",
                    script="(intros; rfl)",
                    held=("AdversarialFixture.loopGoal",),
                )
            ]
        )
        assert recovered[0].ok
        assert pool.probe_daemon.pid not in (None, probe_pid_1, probe_pid_2)

        # Bonus: unpermitted non-base constant rejected; constructor-less inductive in permitted_prefix accepted
        out_unperm = stored_dir / "Stored" / "B_0000000000000009.olean"
        res_unperm = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.partialGoal",
                ident="Stored.badUnpermitted",
                block_id="blk_0000000000000009",
                mod_name="Stored.B_0000000000000009",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_unperm),
                allowed=(),
                held=("AdversarialFixture.partialGoal",),
                retired=(),
                permitted_prefix=(),
                script="(rfl)",
            )
        )
        assert res_unperm.ok is False and not out_unperm.exists()

        out_opaque = stored_dir / "Stored" / "B_000000000000000a.olean"
        res_opaque = pool.audit_and_emit(
            AuditRequest(
                authorized_stored=(),
                raw="AdversarialFixture.opaqueTagGoal",
                ident="Stored.opaqueTagOk",
                block_id="blk_000000000000000a",
                mod_name="Stored.B_000000000000000a",
                base_import="Init",
                direct_stored_mods=(),
                out_olean=str(out_opaque),
                allowed=(),
                held=("AdversarialFixture.opaqueTagGoal",),
                retired=(),
                permitted_prefix=("AdversarialFixture.OpaqueTag",),
                permitted_prefix_prefixes=("AdversarialFixture.OpaqueTag",),
                script="(intro x; rfl)",
            )
        )
        assert res_opaque.ok is True and out_opaque.is_file()
        assert res_opaque.olean_sha256 is not None

        # Verify offline vbm-recheck passes cleanly on the emitted constructor-less inductive theorem
        off = pool.run_offline_recheck(
            {
                "authorized_stored": [
                    StoredRef(
                        block_id="blk_000000000000000a",
                        mod_name="Stored.B_000000000000000a",
                        const_name="Stored.opaqueTagOk",
                        olean_path=str(out_opaque),
                        sha256=res_opaque.olean_sha256,
                    ).to_wire()
                ],
                "keys": ["Stored.opaqueTagOk"],
                "held": ["AdversarialFixture.opaqueTagGoal"],
                "retired": [],
                "permitted_prefix": ["AdversarialFixture.OpaqueTag"],
                "permitted_prefix_prefixes": ["AdversarialFixture.OpaqueTag"],
            }
        )
        assert off["ok"] is True

        probe_pid_final = pool.probe_daemon.pid
        assert probe_pid_final is not None
        os.kill(probe_pid_final, signal.SIGKILL)

    with pytest.raises(ProcessLookupError):
        os.kill(probe_pid_final, 0)
