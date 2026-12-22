"""Self-contained live Lean 4.36.0 + vbm_v9.preview integration test.

Compiles an inline synthetic PreviewProbe.lean tactic and a real three-hop
compiled .olean DAG in a disposable tmp_path (zero external artifact
dependencies), then exercises:
- warm-memo + pre-probe ancestor disk rejection on real compiled .olean files
- real Lean preview_local closed and no_match events served through
  adapter.serve(..., details=False/True) preserving full stored statements
- cross-process SQLite WAL withdrawal while a live Lean 4.36.0 worker still
  holds all three imported modules open in memory
- cross-worker cache eviction, WorkerScopeGuard lease invalidation without
  signaling the worker PID, and surviving block preservation after unlinking
  the withdrawn root .olean
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

from conftest import DEFAULT_LEAN36, file_sha256, subprocess_python_env
from vbm_v9 import (
    LEAN_COMMIT,
    BlockAdmission,
    IncrementalVbmStore,
    LeanDaemonProcess,
    OleanIntegrityError,
    ProbeItem,
    ProbeResult,
    StoredRef,
    UnauthorizedBlockError,
    VbmLeanVerifierPool,
    execute_trial_local_path,
    store as vbm_store,
)
from vbm_v9.preview import (
    BuildIdentity,
    ReadOnlyPreviewAdapter,
    ReadOnlySqliteView,
    RejectionCode,
    ScopePolicy,
    SessionContext,
    SharedPreviewCache,
    WorkerScopeGuard,
)

FAMILY = "pilot"
GRANDPARENT = "Demo.factorRoot"
PARENT = "Demo.factorMid"
CHILD = "Demo.factorConsequence"
UNRELATED = "Demo.unrelatedBound"
HYP = "{m n : Nat} (hn : 0 < n) (hd : m ∣ n) : m ≤ n"
ALLOWED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}

_INLINE_PREVIEW_PROBE_LEAN = """\
import Lean
open Lean Meta Elab Tactic

namespace PreviewProbe

private def checkStep (goal : MVarId) (candidate expected : Name) : MetaM Json := do
  let env ← getEnv
  let status := fun (s : String) => Json.mkObj [("status", toJson s)]
  if isPrivateName candidate || !env.contains candidate then
    return status "unavailable"
  if !Lean.wasOriginallyTheorem env candidate then
    return status "not_theorem"
  let some idx := env.getModuleIdxFor? candidate | return status "not_imported"
  if env.header.moduleNames[idx]! != expected then return status "wrong_module"
  let axioms ← Lean.collectAxioms candidate
  if axioms.any fun n => ![`propext, `Classical.choice, `Quot.sound].contains n then
    return status "unauthorized_axiom"
  let pending ← try goal.applyConst candidate catch e =>
    if let .internal .. := e then throw e
    return status "no_match"
  let mut used : Array String := #[]
  for sub in pending do
    if ← sub.isAssigned then continue
    let t ← instantiateMVars (← sub.getType)
    if t.hasMVar || !(← isProp t) then continue
    if ← sub.assumptionCore then
      let arg ← instantiateMVars (mkMVar sub)
      used := used.push (← ppExpr arg).pretty
  let proof ← instantiateMVars (mkMVar goal)
  if proof.hasSorry || proof.hasLevelMVar then return status "unresolved"
  let mut remaining : Array String := #[]
  let mut openGoals := #[]
  for sub in pending do
    if ← sub.isAssigned then continue
    let t ← instantiateMVars (← sub.getType)
    if t.hasMVar || !(← isProp t) then return status "unresolved"
    openGoals := openGoals.push sub
    remaining := remaining.push (← ppExpr t).pretty
  let allFree ← getMVars proof
  if allFree.any (fun g => !openGoals.contains g) || (remaining.isEmpty && proof.hasMVar) then
    return status "unresolved"
  if proof.getAppFn.constName? != some candidate then return status "ambiguous"
  if remaining.isEmpty then
    Meta.check proof
    unless ← isDefEq (← inferType proof) (← goal.getType) do return status "invalid"
  return Json.mkObj [
    ("status", toJson (if remaining.isEmpty then "closed" else "partial")),
    ("used", toJson used), ("remaining", toJson remaining),
    ("step", toJson s!"apply _root_.{candidate} <;> try assumption")]

def inspectLocal (candidate source : Name) : TacticM Json := do
  let goal ← getMainGoal
  let allGoals ← getGoals
  let original ← instantiateMVars (← goal.getType)
  let saved ← Tactic.saveState
  let answer ← try checkStep goal candidate source finally saved.restore (restoreInfo := true)
  unless (← getGoals) == allGoals && !(← goal.isAssigned) &&
      (← instantiateMVars (← goal.getType)) == original do throwError "probe changed state"
  return Json.mkObj [("candidate", toJson candidate.toString),
    ("module", toJson source.toString), ("target", toJson (← ppExpr original).pretty),
    ("result", answer)]

elab "preview_local " n:ident " from " origin:ident : tactic => withMainContext do
  let obj ← inspectLocal n.getId origin.getId
  logInfo m!"PREVIEW {obj.compress}"

end PreviewProbe
"""


class _StubDaemon(LeanDaemonProcess):
    def __init__(self, *, is_running: bool = True) -> None:
        self._running = is_running

    @property
    def is_running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._running = False


class _SpyPool(VbmLeanVerifierPool):
    def __init__(self) -> None:
        self.lean_commit = LEAN_COMMIT
        self.probe_daemon = _StubDaemon(is_running=True)
        self.audit_daemon = _StubDaemon(is_running=True)
        self.calls: list[str] = []

    def discard_stale_workers(
        self,
        *,
        eligible_blocks: Iterable[tuple[str, str]] | None = None,
        retired_block_ids: Iterable[str] | None = None,
    ) -> tuple[bool, bool]:
        return (False, False)

    def probe_batch(
        self,
        items: Sequence[ProbeItem],
        authorized_stored: Sequence[StoredRef] = (),
        *,
        stop_on_first_ok: bool = True,
        deadline: float | None = None,
    ) -> tuple[list[ProbeResult], int]:
        self.calls.append("probe_batch")
        return ([], 0)


def _run_lean(args: list[str | Path], cwd: Path) -> str:
    env = {**os.environ, "LEAN_PATH": str(cwd)}
    env["PATH"] = os.pathsep.join((str(DEFAULT_LEAN36.parent), env["PATH"]))
    proc = subprocess.run(
        [str(a) for a in args],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout
    return proc.stdout


def _parse_axioms(log: str, expected_count: int) -> dict[str, list[str]]:
    reports = re.findall(
        r"^'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$",
        log,
        re.M,
    )
    assert len(reports) == expected_count, log
    rows = {k: sorted(set(raw.split(", ")) - {""}) for k, raw in reports}
    assert all(set(ax) <= ALLOWED_AXIOMS for ax in rows.values()), rows
    return rows


def _parse_preview_events(log: str) -> list[dict]:
    return [
        json.loads(line[len("PREVIEW ") :])
        for line in log.splitlines()
        if line.startswith("PREVIEW ")
    ]


@pytest.mark.skipif(
    not DEFAULT_LEAN36.is_file(),
    reason="local Lean 4.36.0 toolchain unavailable",
)
def test_real_lean436_three_hop_dag_serve_withdrawal_and_worker_invalidation(
    tmp_path: Path,
):
    lean_commit = _run_lean([DEFAULT_LEAN36, "-g"], tmp_path).strip()
    assert lean_commit == vbm_store.LEAN_COMMIT

    (tmp_path / "PreviewProbe.lean").write_text(_INLINE_PREVIEW_PROBE_LEAN, encoding="utf-8")
    _run_lean(
        [DEFAULT_LEAN36, "-t0", "-j2", "-o", "PreviewProbe.olean", "PreviewProbe.lean"],
        tmp_path,
    )

    child_env = subprocess_python_env()
    db_path = tmp_path / "v9_pilot_vbm.sqlite"
    with IncrementalVbmStore(db_path=db_path, stored_dir=tmp_path) as store:

        def compile_and_admit(name: str, slot: int, proof: str, prior=None):
            statement = f"theorem {name} {HYP}"
            imports = "" if prior is None else f"import {prior.mod_name}\n"
            deps = () if prior is None else (prior.block_id,)
            text = f"{imports}{statement} := {proof}\n#print axioms {name}\n"
            bid = vbm_store.make_block_id(
                vbm_store.compute_content_hash(statement, text, deps)
            )
            binary = store.olean_path_for(bid)
            src = binary.with_suffix(".lean")
            src.write_text(text, encoding="utf-8")
            log = _run_lean(
                [DEFAULT_LEAN36, "-t0", "-j2", "-R", tmp_path, "-o", binary, src], tmp_path
            )
            ax = _parse_axioms(log, 1)[name]
            return store.admit(
                BlockAdmission(
                    const_name=name,
                    slot=slot,
                    family_id=FAMILY,
                    statement=statement,
                    block_id=bid,
                    direct_dep_ids=deps,
                    verdict={"ok": True, "axioms": ax},
                    recipe={"proof": proof},
                    olean_path=binary,
                    olean_sha256=file_sha256(binary),
                ),
                verify_olean_on_disk=True,
            )

        root_blk = compile_and_admit(GRANDPARENT, 1, "Nat.le_of_dvd hn hd")
        mid_blk = compile_and_admit(PARENT, 2, f"{GRANDPARENT} hn hd", root_blk)
        leaf_blk = compile_and_admit(CHILD, 3, f"{PARENT} hn hd", mid_blk)
        unrelated_blk = compile_and_admit(UNRELATED, 1, "Nat.le_of_dvd hn hd")

        root_orig = Path(root_blk.olean_path).read_bytes()
        assert store.get_active_by_name(CHILD, family_id=FAMILY) is not None
        Path(root_blk.olean_path).write_bytes(b"CORRUPT-REAL-LEAN-OLEAN")
        spy = _SpyPool()
        with pytest.raises(OleanIntegrityError):
            execute_trial_local_path(
                spy,
                store,
                raw="Demo.corruptLean",
                ident="Stored.corruptLean",
                family_id=FAMILY,
                slot=4,
                statement=f"theorem Stored.corruptLean {HYP}",
                base_import="Init",
                visible_names=[CHILD],
                held=["Demo.corruptLean"],
                candidate_scripts=["(exact True.intro)"],
                include_quick_tactics=False,
                verify_disk_readback=False,
            )
        assert spy.calls == []
        with pytest.raises(OleanIntegrityError):
            store.is_authorized([leaf_blk.block_id], verify_olean_on_disk=True)
        Path(root_blk.olean_path).write_bytes(root_orig)
        assert store.is_authorized([leaf_blk.block_id], verify_olean_on_disk=True) is True

        probe_src = f"""import {leaf_blk.mod_name}
import PreviewProbe

theorem pilotClosed {HYP} := by
  preview_local {CHILD} from {leaf_blk.mod_name}
  apply _root_.{CHILD} <;> try assumption

theorem pilotNoMatch : True := by
  preview_local {CHILD} from {leaf_blk.mod_name}
  trivial
"""
        (tmp_path / "ProbeEvents.lean").write_text(probe_src, encoding="utf-8")
        probe_log = _run_lean(
            [DEFAULT_LEAN36, "-t0", "-j2", "-R", tmp_path, "ProbeEvents.lean"], tmp_path
        )
        probe_events = _parse_preview_events(probe_log)
        assert len(probe_events) == 2, probe_log
        ev_closed, ev_no_match = probe_events
        assert ev_closed["result"]["status"] == "closed"
        assert ev_no_match["result"]["status"] == "no_match"

        probe_olean_sha = file_sha256(tmp_path / "PreviewProbe.olean")
        build = BuildIdentity(
            lean_commit=lean_commit,
            toolchain="leanprover/lean4:v4.36.0",
            base_manifest_sha256=probe_olean_sha,
            imported_builds=(("PreviewProbe", probe_olean_sha),),
        )
        policy = ScopePolicy(family_id=FAMILY, max_slot=4)
        context = SessionContext(
            session_id="sess-v9-lean-01",
            recipient_id="paper-synthetic-01",
            goal_type="m ≤ n",
            local_decls=(("hn", "0 < n"), ("hd", "m ∣ n")),
            checkpoint_id="intro-0",
        )
        cache = SharedPreviewCache(tmp_path / "preview_cache")

        with ReadOnlySqliteView(db_path, stored_dir=tmp_path) as ro_view:
            adapter = ReadOnlyPreviewAdapter(ro_view, worker_id="v9-lean-worker")
            freeze = adapter.authorize_freeze(CHILD, policy=policy, build=build, context=context)
            assert freeze.authorized is True
            assert freeze.store_sql_changes == 0
            assert freeze.statement == leaf_blk.statement
            assert [s.block_id for s in freeze.closure] == [
                root_blk.block_id,
                mid_blk.block_id,
                leaf_blk.block_id,
            ]

            nm_preview = adapter.build_hypothetical_preview(
                freeze,
                status=ev_no_match["result"]["status"],
                target_goal=ev_no_match["target"],
            )
            v_nm_def, p_nm_def = adapter.serve(
                nm_preview, policy=policy, build=build, context=context
            )
            assert v_nm_def.authorized and p_nm_def is not None
            assert p_nm_def["statement"] == leaf_blk.statement
            assert "status" not in p_nm_def and "step" not in p_nm_def
            v_nm_det, p_nm_det = adapter.serve(
                nm_preview, policy=policy, build=build, context=context, details=True
            )
            assert v_nm_det.authorized and p_nm_det is not None
            assert p_nm_det["statement"] == leaf_blk.statement
            assert p_nm_det["status"] == "no_match"
            assert p_nm_det["step"] is None

            snippet = f"""import {leaf_blk.mod_name}
import PreviewProbe

theorem pilotGoal {HYP} := by
  preview_local {CHILD} from {leaf_blk.mod_name}
  apply _root_.{CHILD} <;> try assumption

#print axioms pilotGoal

def main : IO Unit := do
  let env ← Lean.importModules #[{{ module := `{leaf_blk.mod_name} }}] {{}} (trustLevel := 0)
  unless env.contains `{CHILD} do throw (IO.userError "fixture unavailable")
  IO.FS.writeFile "live" "loaded"
  let signal ← (← IO.getStdin).getLine
  unless signal.trimAscii == "withdrawn".toSlice do throw (IO.userError "bad signal")
  IO.println s!"LOADED {{env.contains `{CHILD}}} {{env.contains `{PARENT}}} {{env.contains `{GRANDPARENT}}}"
"""
            (tmp_path / "Live.lean").write_text(snippet, encoding="utf-8")
            worker = subprocess.Popen(
                [str(DEFAULT_LEAN36), "-t0", "-j2", "--run", "Live.lean"],
                cwd=tmp_path,
                env={
                    **os.environ,
                    "LEAN_PATH": str(tmp_path),
                    "PATH": os.pathsep.join((str(DEFAULT_LEAN36.parent), os.environ["PATH"])),
                },
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                deadline = time.monotonic() + 90
                while (
                    not (tmp_path / "live").exists()
                    and worker.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                if worker.poll() is not None:
                    output = (
                        worker.stdout.read()
                        if worker.stdout is not None
                        else f"worker exited with code {worker.returncode}"
                    )
                    raise RuntimeError(output)
                assert (tmp_path / "live").exists()

                lease = WorkerScopeGuard.create_lease(
                    freeze,
                    worker_id="v9-lean-worker",
                    policy=policy,
                    build=build,
                    worker_pid=worker.pid,
                )
                assert WorkerScopeGuard.check_lease(
                    adapter, lease, policy=policy, build=build, context=context, cache=cache
                ).authorized

                preview = adapter.build_hypothetical_preview(
                    freeze,
                    status=ev_closed["result"]["status"],
                    target_goal=ev_closed["target"],
                    step=ev_closed["result"]["step"],
                    used_hyps=tuple(ev_closed["result"]["used"]),
                    remaining_goals=tuple(ev_closed["result"]["remaining"]),
                )
                cache.put(preview)
                v_cached, p_cached = cache.serve(
                    adapter,
                    preview.key.key_sha256,
                    policy=policy,
                    build=build,
                    context=context,
                    details=True,
                )
                assert v_cached.authorized and p_cached is not None
                assert p_cached["statement"] == leaf_blk.statement
                assert p_cached["step"] == ev_closed["result"]["step"]

                unrelated_path = Path(unrelated_blk.olean_path)
                unrelated_before = (
                    unrelated_path.stat().st_mtime_ns,
                    unrelated_path.stat().st_ino,
                    file_sha256(unrelated_path),
                )

                withdraw_cmd = f"""
from vbm_v9.store import IncrementalVbmStore
with IncrementalVbmStore(db_path={str(db_path)!r}, stored_dir={str(tmp_path)!r}) as st:
    rep = st.withdraw({GRANDPARENT!r}, family_id={FAMILY!r}, include_script_mentions=False)
    assert set(rep.retired_const_names) == {{{GRANDPARENT!r}, {PARENT!r}, {CHILD!r}}}
    assert rep.surviving_active_count == 1
"""
                subprocess.check_call([sys.executable, "-B", "-c", withdraw_cmd], env=child_env)

                v_serve, cached_payload = cache.serve(
                    adapter,
                    preview.key.key_sha256,
                    policy=policy,
                    build=build,
                    context=context,
                )
                assert not v_serve.authorized and cached_payload is None
                assert cache.has_entry(preview.key.key_sha256) is False
                assert RejectionCode.SCOPE_MISMATCH in v_serve.reasons
                assert RejectionCode.BLOCK_INACTIVE in v_serve.reasons
                assert RejectionCode.DEPENDENCY_INACTIVE in v_serve.reasons

                v_reuse, handoff = adapter.authorize_reuse(
                    preview, policy=policy, build=build, context=context
                )
                assert not v_reuse.authorized and handoff is None
                v_fresh, fresh_handoff = adapter.authorize_fresh_reuse(
                    CHILD, policy=policy, build=build, context=context
                )
                assert not v_fresh.authorized and fresh_handoff is None

                v_lease = WorkerScopeGuard.check_lease(
                    adapter, lease, policy=policy, build=build, context=context, cache=cache
                )
                assert not v_lease.authorized
                assert RejectionCode.WORKER_STALE in v_lease.reasons
                assert worker.poll() is None

                Path(root_blk.olean_path).unlink()
                assert store.is_authorized([leaf_blk.block_id], verify_olean_on_disk=True) is False
                assert store.is_authorized([unrelated_blk.block_id], verify_olean_on_disk=True) is True
                with pytest.raises(UnauthorizedBlockError):
                    store.authorized_closure_refs([CHILD], family_id=FAMILY, verify_olean_on_disk=True)
                assert store.verify_all_receipts(verify_olean_on_disk=True) == 4
                assert (
                    unrelated_path.stat().st_mtime_ns,
                    unrelated_path.stat().st_ino,
                    file_sha256(unrelated_path),
                ) == unrelated_before

                log, _ = worker.communicate("withdrawn\n", timeout=45)
                assert worker.returncode == 0, log
                assert "LOADED true true true" in log, log
                events = _parse_preview_events(log)
                assert len(events) == 1 and events[0]["result"]["status"] == "closed", log
                assert "pilotGoal" in _parse_axioms(log, 1)
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.communicate()
