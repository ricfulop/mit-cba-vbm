"""Focused offline and native tests for VBM v9 trial boundaries and stale worker invalidation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap
from typing import Any

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

import vbm_v9.store as store_mod
from vbm_v9 import (
    LEAN_COMMIT,
    AuditRequest,
    AuditResult,
    BlockAdmission,
    IncrementalVbmStore,
    LeanDaemonProcess,
    OleanIntegrityError,
    ProbeItem,
    ProbeResult,
    RecheckItemResult,
    RecheckResult,
    StoredBlock,
    StoredRef,
    TamperedReceiptError,
    TelemetryWriter,
    TieredPublicCatalog,
    TrialOutcome,
    UnauthorizedBlockError,
    VbmLeanVerifierPool,
    VbmV9Controller,
    compute_manifest_sha256,
    execute_trial_local_path,
    make_block_id,
    resolve_bin_dir,
    resolve_sysroot,
    validate_telemetry,
)

SYSROOT = resolve_sysroot()
BIN_DIR = resolve_bin_dir()
LEAN_BIN = SYSROOT / "bin" / "lean"
_NATIVE_BINS_AVAILABLE = all(
    p.is_file()
    for p in (
        BIN_DIR / "vbm-probe-daemon",
        BIN_DIR / "vbm-audit-daemon",
        BIN_DIR / "vbm-recheck",
        LEAN_BIN,
    )
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _admit_synthetic(
    store: IncrementalVbmStore,
    *,
    const_name: str,
    family_id: str,
    slot: int,
    dep_ids: tuple[str, ...] = (),
    olean_path: Path | None = None,
    payload: bytes | None = None,
    verify_olean_on_disk: bool = True,
) -> StoredBlock:
    bid = make_block_id(_sha_bytes(f"{family_id}:{slot}:{const_name}:{dep_ids}".encode()))
    path = olean_path if olean_path is not None else store.olean_path_for(bid)
    data = payload if payload is not None else f"synthetic-olean:{bid}:{const_name}".encode("utf-8")
    if payload is None and not path.exists() and not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return store.admit(
        BlockAdmission(
            const_name=const_name,
            family_id=family_id,
            slot=slot,
            statement=f"theorem {const_name} : True",
            verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
            recipe={"script": "(exact True.intro)"},
            olean_path=path,
            olean_sha256=_sha_bytes(data),
            direct_dep_ids=dep_ids,
            block_id=bid,
        ),
        verify_olean_on_disk=verify_olean_on_disk,
    )


def _spy_file_sha256(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    counts: Counter[Path] = Counter()
    real_file_sha256 = store_mod.file_sha256

    def counting_file_sha256(path: str | Path) -> str:
        counts[Path(path).resolve()] += 1
        return real_file_sha256(path)

    monkeypatch.setattr(store_mod, "file_sha256", counting_file_sha256)
    return counts


def _run_trial(
    pool: VbmLeanVerifierPool,
    store: IncrementalVbmStore,
    *,
    family_id: str,
    slot: int,
    ident: str,
    visible_names: Sequence[str] = (),
    held: Sequence[str] = (),
    raw: str | None = None,
    script: str = "(exact True.intro)",
    verify_disk_readback: bool = False,
) -> TrialOutcome:
    return execute_trial_local_path(
        pool,
        store,
        raw=raw or f"Demo.{ident}",
        ident=ident,
        family_id=family_id,
        slot=slot,
        statement="True",
        base_import="Init",
        visible_names=visible_names,
        held=held,
        candidate_scripts=[script],
        include_quick_tactics=False,
        verify_disk_readback=verify_disk_readback,
    )


class _StubDaemonState(LeanDaemonProcess):
    def __init__(self, *, is_running: bool = True) -> None:
        self._running = is_running

    @property
    def is_running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._running = False


class _SpyVerifierPool(VbmLeanVerifierPool):
    """In-memory typed spy double for VbmLeanVerifierPool."""

    def __init__(self, *, probe_ok: bool = True, probe_deps: tuple[str, ...] = ()) -> None:
        self.lean_commit = LEAN_COMMIT
        self.probe_daemon = _StubDaemonState(is_running=True)
        self.audit_daemon = _StubDaemonState(is_running=True)
        self.probe_ok = probe_ok
        self.probe_deps = probe_deps
        self.calls: list[str] = []
        self.probe_refs: list[tuple[StoredRef, ...]] = []
        self.offline_specs: list[dict[str, Any]] = []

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
        self.probe_refs.append(tuple(authorized_stored))
        if not self.probe_ok:
            return [ProbeResult(ok=False, feedback="rejected", elapsed_ns=100) for _ in items], 100
        return (
            [
                ProbeResult(
                    ok=True,
                    deps=self.probe_deps,
                    direct=self.probe_deps,
                    transitive=self.probe_deps,
                    axioms=(),
                    closure=len(self.probe_deps) + 1,
                    type_hash="111",
                    body_hash="222",
                    elapsed_ns=100,
                )
            ],
            100,
        )

    def audit_and_emit(self, request: AuditRequest, *, deadline: float | None = None) -> AuditResult:
        self.calls.append("audit_and_emit")
        out_path = Path(request.out_olean)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"emitted:{request.ident}".encode("utf-8")
        out_path.write_bytes(payload)
        deps_sorted = sorted(request.expected_deps or ())
        verdict = {
            "ok": True,
            "key": request.ident,
            "direct": deps_sorted,
            "deps": deps_sorted,
            "transitive": deps_sorted,
            "axioms": [],
            "closure": len(deps_sorted) + 1,
            "type_hash": request.expected_type_hash or "111",
            "body_hash": request.expected_body_hash or "222",
        }
        return AuditResult(
            ok=True,
            verdict=verdict,
            olean_sha256=_sha_bytes(payload),
            overlay_size=len(request.authorized_stored),
            elab_ns=100,
            kernel_ns=100,
            emit_ns=100,
            elapsed_ns=300,
            lean_commit=self.lean_commit,
        )

    def recheck_batch(
        self,
        authorized_stored: Sequence[StoredRef],
        keys: Sequence[str],
        *,
        held: Sequence[str] = (),
        retired: Sequence[str] = (),
        permitted_prefix: Sequence[str] = (),
        permitted_prefix_prefixes: Sequence[str] | None = None,
        enable_case_support: bool | None = None,
        deadline: float | None = None,
    ) -> RecheckResult:
        self.calls.append("recheck_batch")
        items = tuple(
            RecheckItemResult(
                ok=True,
                key=k,
                verdict={
                    "ok": True,
                    "key": k,
                    "direct": sorted(self.probe_deps),
                    "deps": sorted(self.probe_deps),
                    "transitive": sorted(self.probe_deps),
                    "axioms": [],
                    "closure": len(self.probe_deps) + 1,
                    "type_hash": "111",
                    "body_hash": "222",
                },
                overlay_size=len(authorized_stored),
                kernel_ns=100,
            )
            for k in keys
        )
        return RecheckResult(
            ok=True,
            results=items,
            absent=tuple(sorted(retired)),
            elapsed_ns=100,
            lean_commit=self.lean_commit,
        )

    def run_offline_recheck(
        self, spec: Mapping[str, Any], *, deadline: float | None = None
    ) -> dict[str, Any]:
        self.calls.append("run_offline_recheck")
        self.offline_specs.append(dict(spec))
        return {
            "ok": True,
            "results": [{"ok": True, "key": k} for k in spec.get("keys", [])],
            "absent": list(spec.get("retired", [])),
        }


_STUB_FRAMING = """\
import hashlib, json, pathlib, struct, sys

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def write_frame(obj):
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(struct.pack(">I", len(data)) + data)
    sys.stdout.buffer.flush()
"""

_STUB_PROBE_BODY = """\
elab_mod, commit, manifest_sha, bin_sha = sys.argv[1:5]
cached = {}
while (hdr := read_exact(4)) is not None:
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(read_exact(n).decode("utf-8"))
    base = {
        "nonce": req["nonce"],
        "lean_commit": commit,
        "binary_sha256": bin_sha,
        "base_manifest_sha256": manifest_sha,
        "ok": True,
        "elapsed_ns": 1000,
    }
    if req["op"] == "HEALTH_CHECK":
        write_frame(base | {"cached_oleans": len(cached), "base_const_count": 10, "elab_const_count": 10})
    elif req["op"] == "PROBE_BATCH":
        for ref in req.get("authorized_stored", []):
            cached[ref["mod_name"]] = ref["sha256"]
        auth_names = [ref["const_name"] for ref in req.get("authorized_stored", [])]
        results = []
        for it in req["items"]:
            deps = [d for d in it.get("allowed", []) if d in auth_names]
            results.append({
                "ok": True, "elapsed_ns": 1000, "deps": deps, "direct": deps,
                "transitive": deps, "axioms": [], "closure": len(deps) + 1,
                "type_hash": "111", "body_hash": "222",
            })
            if req.get("stop_on_first_ok"):
                break
        write_frame(base | {"results": results})
"""

_STUB_AUDIT_BODY = """\
elab_mod, base_csv, commit, manifest_sha, bin_sha = sys.argv[1:6]
cached = {}
while (hdr := read_exact(4)) is not None:
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(read_exact(n).decode("utf-8"))
    base = {
        "nonce": req["nonce"],
        "lean_commit": commit,
        "binary_sha256": bin_sha,
        "base_manifest_sha256": manifest_sha,
        "ok": True,
        "elapsed_ns": 1500,
    }
    if req["op"] == "HEALTH_CHECK":
        write_frame(base | {"cached_oleans": len(cached), "base_const_count": 10, "elab_const_count": 10})
    elif req["op"] == "AUDIT_AND_EMIT":
        for ref in req.get("authorized_stored", []):
            cached[ref["mod_name"]] = ref["sha256"]
        out_path = pathlib.Path(req["out_olean"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"stub-audit:{req['ident']}:{req['block_id']}".encode("utf-8")
        out_path.write_bytes(payload)
        deps = sorted(req.get("expected_deps") or [])
        verdict = {
            "ok": True, "key": req["ident"], "direct": deps, "deps": deps,
            "transitive": deps, "axioms": [], "closure": len(deps) + 1,
            "type_hash": req.get("expected_type_hash") or "111",
            "body_hash": req.get("expected_body_hash") or "222",
        }
        write_frame(base | {
            "verdict": verdict,
            "olean_sha256": hashlib.sha256(payload).hexdigest(),
            "overlay_size": len(req.get("authorized_stored", [])),
            "elab_ns": 500, "kernel_ns": 500, "emit_ns": 500,
        })
    elif req["op"] == "RECHECK_BATCH":
        for ref in req.get("authorized_stored", []):
            cached[ref["mod_name"]] = ref["sha256"]
        deps = sorted(
            r["const_name"]
            for r in req.get("authorized_stored", [])
            if r["const_name"] not in set(req["keys"])
        )
        results = [
            {
                "ok": True, "key": k, "overlay_size": len(req.get("authorized_stored", [])),
                "kernel_ns": 500,
                "verdict": {
                    "ok": True, "key": k, "direct": deps, "deps": deps,
                    "transitive": deps, "axioms": [], "closure": len(deps) + 1,
                    "type_hash": "111", "body_hash": "222",
                },
            }
            for k in req["keys"]
        ]
        write_frame(base | {"results": results, "absent": sorted(req.get("retired", []))})
"""


def _write_stub_script(path: Path, body: str) -> Path:
    path.write_text(
        f"#!{sys.executable}\n" + _STUB_FRAMING + textwrap.dedent(body).lstrip(),
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_trial_blocks_root_and_unseen_ancestor_scope_violations_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "scope.db"
    stored_dir = tmp_path / "stored"
    telem_path = tmp_path / "telem.jsonl"

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        for fam, root_slot in (("f_future", 5), ("f_same", 2), ("f_neg", -1), ("f_held", 0)):
            r = _admit_synthetic(store, const_name="Stored.root", family_id=fam, slot=root_slot)
            _admit_synthetic(
                store, const_name="Stored.child", family_id=fam, slot=1, dep_ids=(r.block_id,)
            )

        r_other = _admit_synthetic(store, const_name="Stored.root", family_id="other_fam", slot=0)
        _admit_synthetic(
            store, const_name="Stored.child", family_id="f_fam", slot=1, dep_ids=(r_other.block_id,)
        )

        r_ok = _admit_synthetic(store, const_name="Stored.root", family_id="f_ok", slot=0)
        c_ok = _admit_synthetic(
            store, const_name="Stored.child", family_id="f_ok", slot=1, dep_ids=(r_ok.block_id,)
        )

        counts = _spy_file_sha256(monkeypatch)
        cases = [
            ("future_ancestor", "f_future", 2, ["Stored.child"], []),
            ("same_slot_ancestor", "f_same", 2, ["Stored.child"], []),
            ("same_slot_root", "f_ok", 1, ["Stored.child"], []),
            ("future_root", "f_ok", 0, ["Stored.root"], []),
            ("neg_slot_ancestor", "f_neg", 2, ["Stored.child"], []),
            ("neg_slot_root", "f_neg", 2, ["Stored.root"], []),
            ("neg_trial_slot", "f_ok", -1, [], []),
            ("cross_family_ancestor", "f_fam", 2, ["Stored.child"], []),
            ("held_ancestor", "f_held", 2, ["Stored.child"], ["Demo.g", "Stored.root"]),
            ("held_root", "f_held", 2, ["Stored.child"], ["Demo.g", "Stored.child"]),
        ]

        for label, fam, slot, visible, held in cases:
            counts.clear()
            pool = _SpyVerifierPool(probe_ok=True, probe_deps=tuple(visible))
            ctrl = VbmV9Controller(
                pool=pool,
                store=store,
                catalog=catalog,
                telemetry_writer=TelemetryWriter(telem_path),
            )
            with pytest.raises(UnauthorizedBlockError):
                ctrl.prove_and_admit(
                    raw="Demo.g",
                    ident=f"Stored.blocked_{label}",
                    family_id=fam,
                    slot=slot,
                    statement="True",
                    base_import="Init",
                    visible_names=visible,
                    held=held,
                    candidate_scripts=["(exact True.intro)"],
                    include_quick_tactics=False,
                    verify_disk_readback=False,
                )
            assert pool.calls == [], f"{label} reached pool: {pool.calls}"
            assert counts == {}, f"{label} hashed files despite scope rejection: {dict(counts)}"
            assert not telem_path.exists(), f"{label} wrote telemetry"

        counts.clear()
        ok_pool = _SpyVerifierPool(probe_ok=False)
        out = _run_trial(
            ok_pool,
            store,
            family_id="f_ok",
            slot=2,
            ident="Stored.next",
            visible_names=["Stored.child"],
            held=["Demo.ok"],
            script="(exact False.elim)",
        )
        assert out.ok is False
        assert ok_pool.calls == ["probe_batch"]
        assert [r.const_name for r in ok_pool.probe_refs[0]] == ["Stored.root", "Stored.child"]
        expected_paths = {Path(r_ok.olean_path).resolve(), Path(c_ok.olean_path).resolve()}
        assert set(counts) == expected_paths
        assert all(counts[p] == 1 for p in expected_paths)


def test_trial_blocks_path_escape_symlinks_and_classifies_unreadable_oleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "paths.db"
    stored_dir = tmp_path / "stored"
    sibling_dir = tmp_path / "stored_evil"
    outside_dir = tmp_path / "outside"
    sibling_dir.mkdir()
    outside_dir.mkdir()

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store:
        sib_file = sibling_dir / "sib.olean"
        sib_file.write_bytes(b"sibling-escape")
        ext_file = outside_dir / "trav.olean"
        ext_file.write_bytes(b"traversal-escape")
        sym_target = outside_dir / "secret.olean"
        sym_target.write_bytes(b"symlink-escape")

        sym_link = stored_dir / "Stored" / "escape_link.olean"
        sym_link.symlink_to(sym_target)
        sub_link = stored_dir / "Stored" / "escape_sub"
        sub_link.symlink_to(outside_dir)
        loop_a = stored_dir / "Stored" / "loop_a.olean"
        loop_b = stored_dir / "Stored" / "loop_b.olean"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        dir_as_olean = stored_dir / "Stored" / "dir_fake.olean"
        dir_as_olean.mkdir(parents=True, exist_ok=True)

        bad_roots = [
            ("f_sib", sib_file, b"sibling-escape", False),
            ("f_trav", stored_dir / "Stored" / ".." / ".." / "outside" / "trav.olean", b"traversal-escape", False),
            ("f_sym", sym_link, b"symlink-escape", False),
            ("f_sub", sub_link / "secret.olean", b"symlink-escape", False),
            ("f_loop", loop_a, b"loop-data", False),
            ("f_rel", Path("Stored/relative.olean"), b"rel-data", False),
            ("f_dir", dir_as_olean, b"dir-data", False),
        ]
        for fam, path, data, verify in bad_roots:
            r = _admit_synthetic(
                store,
                const_name="Stored.root",
                family_id=fam,
                slot=0,
                olean_path=path,
                payload=data,
                verify_olean_on_disk=verify,
            )
            _admit_synthetic(
                store,
                const_name="Stored.child",
                family_id=fam,
                slot=1,
                dep_ids=(r.block_id,),
                verify_olean_on_disk=verify,
            )

        r_unr = _admit_synthetic(store, const_name="Stored.root", family_id="f_unr", slot=0)
        _admit_synthetic(
            store, const_name="Stored.child", family_id="f_unr", slot=1, dep_ids=(r_unr.block_id,)
        )

        counts = _spy_file_sha256(monkeypatch)
        for fam, _, _, _ in bad_roots:
            counts.clear()
            pool = _SpyVerifierPool(probe_ok=True)
            with pytest.raises(OleanIntegrityError):
                _run_trial(
                    pool, store, family_id=fam, slot=2, ident=f"Stored.out_{fam}",
                    visible_names=["Stored.child"], held=["Demo.esc"],
                )
            assert pool.calls == []
            assert counts == {}, f"{fam} should not hash escaped/invalid path: {dict(counts)}"

        if hasattr(os, "geteuid") and os.geteuid() != 0:
            unr_path = Path(r_unr.olean_path)
            unr_path.chmod(0o000)
            try:
                pool = _SpyVerifierPool(probe_ok=True)
                with pytest.raises(OleanIntegrityError):
                    _run_trial(
                        pool, store, family_id="f_unr", slot=2, ident="Stored.out_unr",
                        visible_names=["Stored.child"], held=["Demo.unr"],
                    )
                assert pool.calls == []
            finally:
                unr_path.chmod(0o644)


def test_key_safety_precedes_scope_and_legacy_cross_family_closure_remains_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "key_first.db"
    stored_dir = tmp_path / "stored"

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store:
        root_a = _admit_synthetic(store, const_name="Stored.root", family_id="famA", slot=0)
        child_b = _admit_synthetic(
            store, const_name="Stored.child", family_id="famB", slot=1, dep_ids=(root_a.block_id,)
        )

        cross_refs = store.authorized_closure_refs(
            ["Stored.child"], family_id=None, verify_olean_on_disk=True
        )
        assert [r.const_name for r in cross_refs] == ["Stored.root", "Stored.child"]

        ext = sqlite3.connect(str(db_path))
        try:
            ext.execute(
                "UPDATE blocks SET slot = 999, olean_path = ? WHERE block_id = ?",
                (str(tmp_path / "outside.olean"), root_a.block_id),
            )
            ext.commit()
        finally:
            ext.close()

        counts = _spy_file_sha256(monkeypatch)
        pool = _SpyVerifierPool(probe_ok=True)
        with pytest.raises(TamperedReceiptError):
            _run_trial(
                pool, store, family_id="famB", slot=2, ident="Stored.out",
                visible_names=[child_b.const_name], held=["Stored.root"],
            )
        assert pool.calls == []
        assert counts == {}


def test_controller_offline_recheck_enforces_boundaries_and_preserves_full_bank_recheck(
    tmp_path: Path,
):
    db_path = tmp_path / "recheck.db"
    stored_dir = tmp_path / "stored"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        b0 = _admit_synthetic(store, const_name="Stored.b0", family_id="ok_fam", slot=0)
        b1 = _admit_synthetic(
            store, const_name="Stored.b1", family_id="ok_fam", slot=1, dep_ids=(b0.block_id,)
        )
        _admit_synthetic(
            store, const_name="Stored.b2", family_id="ok_fam", slot=2, dep_ids=(b1.block_id,)
        )

        pool = _SpyVerifierPool()
        ctrl = VbmV9Controller(pool=pool, store=store, catalog=catalog)
        res = ctrl.offline_recheck(family_id="ok_fam", held=["Demo.goal"])
        assert res["ok"] is True
        assert pool.calls == ["run_offline_recheck"]
        assert pool.offline_specs[0]["keys"] == ["Stored.b0", "Stored.b1", "Stored.b2"]

        pool.calls.clear()
        with pytest.raises(UnauthorizedBlockError):
            ctrl.offline_recheck(family_id="ok_fam", held=["Stored.b0"])
        assert pool.calls == []

        _admit_synthetic(
            store, const_name="Stored.badChild", family_id="bad_fam", slot=1, dep_ids=(b0.block_id,)
        )
        with pytest.raises(UnauthorizedBlockError):
            ctrl.offline_recheck(family_id="bad_fam", held=[])
        assert pool.calls == []

        ext_file = outside_dir / "ext.olean"
        ext_file.write_bytes(b"ext-recheck")
        esc_link = stored_dir / "Stored" / "esc_recheck.olean"
        esc_link.symlink_to(ext_file)
        _admit_synthetic(
            store,
            const_name="Stored.esc",
            family_id="esc_fam",
            slot=0,
            olean_path=esc_link,
            payload=b"ext-recheck",
            verify_olean_on_disk=False,
        )
        with pytest.raises(OleanIntegrityError):
            ctrl.offline_recheck(family_id="esc_fam", held=[])
        assert pool.calls == []


def test_real_pool_discards_stale_workers_on_withdraw_and_scope_narrowing_keeps_warm_same_scope(
    tmp_path: Path,
):
    probe_bin = _write_stub_script(tmp_path / "vbm-probe-daemon", _STUB_PROBE_BODY)
    audit_bin = _write_stub_script(tmp_path / "vbm-audit-daemon", _STUB_AUDIT_BODY)
    db_path = tmp_path / "pool_scope.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store_b,
        VbmLeanVerifierPool(
            elab_mod="StubMod",
            kernel_base_mods=["Init"],
            manifest_sha256="a" * 64,
            lean_paths=[stored_dir],
            probe_binary=probe_bin,
            audit_binary=audit_bin,
        ) as pool,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        ctrl = VbmV9Controller(pool=pool, store=store_a, catalog=catalog)
        pool.health_check()
        p0, a0 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert p0 is not None and a0 is not None

        _admit_synthetic(store_a, const_name="Stored.neverLoaded", family_id="fam", slot=0)
        ctrl.withdraw("Stored.neverLoaded", family_id="fam")
        assert (pool.probe_daemon.pid, pool.audit_daemon.pid) == (p0, a0)

        t0 = _run_trial(pool, store_a, family_id="fam", slot=0, ident="Stored.s0", verify_disk_readback=True)
        t1 = _run_trial(
            pool, store_a, family_id="fam", slot=1, ident="Stored.s1",
            visible_names=["Stored.s0"], verify_disk_readback=True,
        )
        t2 = _run_trial(pool, store_a, family_id="fam", slot=2, ident="Stored.surv", verify_disk_readback=True)
        assert t0.ok and t1.ok and t2.ok
        assert (pool.probe_daemon.pid, pool.audit_daemon.pid) == (p0, a0)
        assert t1.telemetry.cache_and_serving.probe_daemon_warm is True
        assert t1.telemetry.cache_and_serving.audit_baseke_warm is True

        wd1 = ctrl.withdraw("Stored.s0", family_id="fam")
        assert set(wd1.retired_const_names) == {"Stored.s0", "Stored.s1"}
        assert pool.probe_daemon.pid is None and pool.audit_daemon.pid is None

        t3 = _run_trial(
            pool, store_a, family_id="fam", slot=3, ident="Stored.afterCtrl",
            visible_names=["Stored.surv"], verify_disk_readback=True,
        )
        assert t3.ok and validate_telemetry(t3.telemetry) == []
        p1, a1 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert p1 not in (None, p0) and a1 not in (None, a0)
        assert t3.telemetry.cache_and_serving.probe_daemon_warm is False
        assert t3.telemetry.cache_and_serving.audit_baseke_warm is False

        wd2 = store_b.withdraw("Stored.surv", family_id="fam")
        assert set(wd2.retired_const_names) == {"Stored.surv", "Stored.afterCtrl"}
        assert (pool.probe_daemon.pid, pool.audit_daemon.pid) == (p1, a1)

        t4 = _run_trial(pool, store_a, family_id="fam", slot=4, ident="Stored.afterCross", verify_disk_readback=True)
        assert t4.ok and validate_telemetry(t4.telemetry) == []
        p2, a2 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert p2 not in (None, p0, p1) and a2 not in (None, a0, a1)
        assert t4.telemetry.cache_and_serving.probe_daemon_warm is False

        t5 = _run_trial(pool, store_a, family_id="other_fam", slot=0, ident="Stored.otherFam", verify_disk_readback=True)
        a3 = pool.audit_daemon.pid
        assert t5.ok and a3 not in (None, a0, a1, a2)

        t6 = _run_trial(
            pool, store_a, family_id="other_fam", slot=1, ident="Stored.otherUse",
            visible_names=["Stored.otherFam"], verify_disk_readback=True,
        )
        p3 = pool.probe_daemon.pid
        assert t6.ok and (p3, pool.audit_daemon.pid) == (p2, a3)

        t7 = _run_trial(
            pool, store_a, family_id="other_fam", slot=2, ident="Stored.otherHeld",
            held=["Demo.Stored.otherHeld", "Stored.otherFam"], verify_disk_readback=True,
        )
        p4, a4 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert t7.ok and p4 not in (None, p3) and a4 not in (None, a3)

        t8 = _run_trial(pool, store_a, family_id="other_fam", slot=1, ident="Stored.otherRewind", verify_disk_readback=True)
        assert t8.ok and pool.audit_daemon.pid not in (None, a4)

        raw_res, _ = pool.probe_batch([ProbeItem(raw="Demo.raw", script="(exact True.intro)")])
        assert len(raw_res) == 1 and raw_res[0].ok is True


_NATIVE_FIXTURE_LEAN = """\
import Init

namespace ScopeFixture
theorem g0 : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem g1 : ∀ n : Nat, n + 0 = n := Nat.add_zero
theorem surv : ∀ n : Nat, 0 + n = n := Nat.zero_add
theorem after1 : ∀ n : Nat, 0 + n = n := Nat.zero_add
theorem after2 : ∀ n : Nat, n = n := fun _ => rfl
end ScopeFixture
"""


@pytest.mark.skipif(
    not _NATIVE_BINS_AVAILABLE,
    reason=f"Native pool test requires Lean binaries in {BIN_DIR} and Lean 4.36.0 at {LEAN_BIN}",
)
def test_native_pool_pid_changes_after_controller_and_cross_connection_withdrawal(
    tmp_path: Path,
):
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    src = fixture_dir / "ScopeFixture.lean"
    src.write_text(_NATIVE_FIXTURE_LEAN, encoding="utf-8")
    env = {
        "PATH": f"{SYSROOT / 'bin'}:{os.defpath}",
        "HOME": str(Path.home()),
        "LEAN_SYSROOT": str(SYSROOT),
        "LEAN_PATH": str(fixture_dir),
        "LEAN_NUM_THREADS": "1",
    }
    subprocess.run(
        [str(LEAN_BIN), "-o", str(fixture_dir / "ScopeFixture.olean"), str(src)],
        cwd=fixture_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    stored_dir = tmp_path / "stored"
    lean_paths = [stored_dir, fixture_dir, SYSROOT / "lib" / "lean"]
    manifest_sha = compute_manifest_sha256(lean_paths, ["Init", "ScopeFixture"])
    db_path = tmp_path / "native_scope.db"
    key = os.urandom(32)
    held = [
        "ScopeFixture.g0",
        "ScopeFixture.g1",
        "ScopeFixture.surv",
        "ScopeFixture.after1",
        "ScopeFixture.after2",
    ]

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store_b,
        VbmLeanVerifierPool(
            elab_mod="ScopeFixture",
            kernel_base_mods=["Init"],
            manifest_sha256=manifest_sha,
            lean_paths=lean_paths,
            bin_dir=BIN_DIR,
            sysroot=SYSROOT,
            lean_commit=LEAN_COMMIT,
            cwd=fixture_dir,
        ) as pool,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        ctrl = VbmV9Controller(pool=pool, store=store_a, catalog=catalog)
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        probe_pid_0, audit_pid_0 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert probe_pid_0 is not None and audit_pid_0 is not None

        def prove(raw: str, ident: str, slot: int, script: str, visible: Sequence[str] = (), pub: Sequence[str] = ()):
            return ctrl.prove_and_admit(
                raw=raw,
                ident=ident,
                family_id="nat",
                slot=slot,
                statement=f"theorem {ident}",
                base_import="Init",
                visible_names=visible,
                held=held,
                allowed_public=pub,
                candidate_scripts=[script],
                include_quick_tactics=False,
            )

        assert prove("ScopeFixture.g0", "Stored.s0", 0, "(exact Nat.add_zero)", pub=["Nat.add_zero"]).ok
        assert prove("ScopeFixture.g1", "Stored.s1", 1, "(exact Stored.s0)", visible=["Stored.s0"]).ok
        assert prove("ScopeFixture.surv", "Stored.surv", 2, "(exact Nat.zero_add)", pub=["Nat.zero_add"]).ok
        assert (pool.probe_daemon.pid, pool.audit_daemon.pid) == (probe_pid_0, audit_pid_0)

        wd1 = ctrl.withdraw("Stored.s0", family_id="nat")
        assert set(wd1.retired_const_names) == {"Stored.s0", "Stored.s1"}
        assert pool.probe_daemon.pid is None and pool.audit_daemon.pid is None

        after1 = prove("ScopeFixture.after1", "Stored.after1", 3, "(exact Stored.surv)", visible=["Stored.surv"])
        assert after1.ok and validate_telemetry(after1.telemetry) == []
        probe_pid_1, audit_pid_1 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert probe_pid_1 not in (None, probe_pid_0) and audit_pid_1 not in (None, audit_pid_0)

        off1 = ctrl.offline_recheck(family_id="nat", held=held)
        assert off1["ok"] is True
        assert {r["key"] for r in off1["results"]} == {"Stored.surv", "Stored.after1"}

        wd2 = store_b.withdraw("Stored.surv", family_id="nat")
        assert set(wd2.retired_const_names) == {"Stored.surv", "Stored.after1"}
        assert (pool.probe_daemon.pid, pool.audit_daemon.pid) == (probe_pid_1, audit_pid_1)

        after2 = prove("ScopeFixture.after2", "Stored.after2", 4, "(intros; rfl)")
        assert after2.ok and validate_telemetry(after2.telemetry) == []
        probe_pid_2, audit_pid_2 = pool.probe_daemon.pid, pool.audit_daemon.pid
        assert probe_pid_2 not in (None, probe_pid_0, probe_pid_1)
        assert audit_pid_2 not in (None, audit_pid_0, audit_pid_1)

        off2 = ctrl.offline_recheck(family_id="nat", held=held)
        assert off2["ok"] is True
        assert [r["key"] for r in off2["results"]] == ["Stored.after2"]
