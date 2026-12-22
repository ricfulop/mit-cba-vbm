"""Unit tests for VBM v8 protocol framing, incremental SQLite store, daemon pool, and telemetry.

Runs immediately with zero Lean binaries required.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import Mock

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

import vbm_v9
from vbm_v9 import (
    CONTROLLER_POLICY_V8,
    DEFAULT_BIN_DIR,
    DEFAULT_SYSROOT,
    LEAN_COMMIT,
    MAX_FRAME_BYTES,
    RELEASE_VERSION,
    SCHEMA_VERSION,
    AuditInfraError,
    AuditRequest,
    BlockAdmission,
    CacheAndServing,
    DaemonAttestationError,
    DaemonProcessError,
    FrameTooLargeError,
    IncrementalVbmStore,
    LeanDaemonProcess,
    ManifestPin,
    OleanIntegrityError,
    ProbeInfraError,
    ProbeItem,
    ProtocolError,
    SpanRecorder,
    SpansNs,
    StoreIntegrityError,
    StoredRef,
    TamperedReceiptError,
    TelemetryValidationError,
    TelemetryWriter,
    TrialCounts,
    TrialTelemetryV8,
    UnauthorizedBlockError,
    VbmLeanVerifierPool,
    VbmV9Controller,
    VbmV9Status,
    compute_manifest_sha256,
    decode_frame,
    encode_frame,
    exchange_frame,
    execute_trial_local_path,
    file_sha256,
    make_block_id,
    mod_name_for_block_id,
    resolve_bin_dir,
    resolve_sysroot,
    validate_telemetry,
)
from vbm_v9.cli import main as cli_main
from vbm_v9.gigalean_client import DEFAULT_GIGALEAN_UA
from vbm_v9.store import STORE_POLICY_V8, compute_statement_sha256


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_stub_olean(store: IncrementalVbmStore, bid: str, tag: str) -> tuple[Path, str]:
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"stub-olean:{bid}:{tag}".encode("utf-8")
    path.write_bytes(payload)
    return path, _sha_bytes(payload)


def _write_fake_daemon_script(path: Path, body: str) -> Path:
    script = f"#!{sys.executable}\n" + textwrap.dedent(body).lstrip()
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------
# 1. Wire Framing, Non-blocking Exchange & Manifest Pinning
# ---------------------------------------------------------------------------


def test_frame_roundtrip_unicode_and_size_boundaries():
    msg = {
        "nonce": "0123456789abcdef0123456789abcdef",
        "op": "PROBE_BATCH",
        "text": "∀ m n : ℕ, m + n = n + m ∧ ⟨a, b⟩",
    }
    raw = encode_frame(msg)
    (length,) = struct.unpack(">I", raw[:4])
    assert length == len(raw) - 4
    parsed, rest = decode_frame(raw + b"tail")
    assert parsed == msg
    assert rest == b"tail"

    # Exactly MAX_FRAME_BYTES succeeds; MAX_FRAME_BYTES + 1 fails
    overhead = len(encode_frame({"a": ""})) - 4
    exact = encode_frame({"a": "x" * (MAX_FRAME_BYTES - overhead)})
    assert len(exact) - 4 == MAX_FRAME_BYTES
    decoded, tail = decode_frame(exact)
    assert len(decoded["a"]) == MAX_FRAME_BYTES - overhead
    assert tail == b""

    with pytest.raises(FrameTooLargeError):
        encode_frame({"a": "x" * (MAX_FRAME_BYTES - overhead + 1)})

    with pytest.raises(ProtocolError):
        decode_frame(b"\x00\x00\x00\x00")
    with pytest.raises(ProtocolError):
        decode_frame(b"\x00\x01")
    with pytest.raises(FrameTooLargeError):
        decode_frame(struct.pack(">I", MAX_FRAME_BYTES + 1) + b"{}")
    with pytest.raises(ProtocolError):
        decode_frame(struct.pack(">I", 10) + b"{}")


def test_exchange_frame_handles_partial_reads_and_writes():
    c2s_r, c2s_w = os.pipe()
    s2c_r, s2c_w = os.pipe()
    os.set_blocking(c2s_w, False)
    os.set_blocking(s2c_r, False)

    large_payload = {"op": "ECHO", "blob": "α" * 200_000}

    def peer():
        try:
            # Read request in tiny chunks
            hdr = bytearray()
            while len(hdr) < 4:
                hdr.extend(os.read(c2s_r, 1))
            (n,) = struct.unpack(">I", hdr)
            body = bytearray()
            while len(body) < n:
                body.extend(os.read(c2s_r, min(4096, n - len(body))))
            req = json.loads(body.decode("utf-8"))
            reply = encode_frame({"ok": True, "size": len(req["blob"])})
            # Drip-feed the 4-byte header 1 byte at a time, then body in chunks
            for i in range(4):
                os.write(s2c_w, reply[i : i + 1])
                time.sleep(0.005)
            pos = 4
            while pos < len(reply):
                os.write(s2c_w, reply[pos : pos + 7])
                pos += 7
                time.sleep(0.002)
        finally:
            os.close(c2s_r)
            os.close(s2c_w)

    t = threading.Thread(target=peer, daemon=True)
    t.start()
    try:
        res = exchange_frame(c2s_w, s2c_r, large_payload, time.monotonic() + 5.0)
        assert res == {"ok": True, "size": 200_000}
    finally:
        os.close(c2s_w)
        os.close(s2c_r)
        t.join(timeout=2.0)


def test_exchange_frame_rejects_oversized_header_and_trailing_bytes_and_timeout():
    # Case 1: oversized length header rejected immediately without sending 4 MiB
    c2s_r, c2s_w = os.pipe()
    s2c_r, s2c_w = os.pipe()
    os.set_blocking(c2s_w, False)
    os.set_blocking(s2c_r, False)

    def send_oversized():
        try:
            os.read(c2s_r, 4096)
            os.write(s2c_w, struct.pack(">I", MAX_FRAME_BYTES + 1))
            time.sleep(0.2)
        finally:
            os.close(c2s_r)
            os.close(s2c_w)

    t = threading.Thread(target=send_oversized, daemon=True)
    t.start()
    try:
        with pytest.raises(FrameTooLargeError):
            exchange_frame(c2s_w, s2c_r, {"op": "PING"}, time.monotonic() + 2.0)
    finally:
        os.close(c2s_w)
        os.close(s2c_r)
        t.join(timeout=2.0)

    # Case 2: trailing bytes after valid frame rejected
    c2s_r, c2s_w = os.pipe()
    s2c_r, s2c_w = os.pipe()
    os.set_blocking(c2s_w, False)
    os.set_blocking(s2c_r, False)

    def send_trailing():
        try:
            os.read(c2s_r, 4096)
            os.write(s2c_w, encode_frame({"ok": True}) + b"EXTRA")
        finally:
            os.close(c2s_r)
            os.close(s2c_w)

    t = threading.Thread(target=send_trailing, daemon=True)
    t.start()
    try:
        with pytest.raises(ProtocolError):
            exchange_frame(c2s_w, s2c_r, {"op": "PING"}, time.monotonic() + 2.0)
    finally:
        os.close(c2s_w)
        os.close(s2c_r)
        t.join(timeout=2.0)

    # Case 3: timeout on silent peer & non-finite deadline rejected
    c2s_r, c2s_w = os.pipe()
    s2c_r, s2c_w = os.pipe()
    os.set_blocking(c2s_w, False)
    os.set_blocking(s2c_r, False)
    try:
        with pytest.raises(ValueError):
            exchange_frame(c2s_w, s2c_r, {"op": "PING"}, float("inf"))
        with pytest.raises(TimeoutError):
            exchange_frame(c2s_w, s2c_r, {"op": "PING"}, time.monotonic() + 0.08)
    finally:
        os.close(c2s_r)
        os.close(c2s_w)
        os.close(s2c_r)
        os.close(s2c_w)


def test_compute_manifest_sha256_pins_olean_private_and_server_deterministically(tmp_path):
    lib1 = tmp_path / "lib1"
    lib2 = tmp_path / "lib2"
    (lib1 / "Init").mkdir(parents=True)
    (lib2 / "Std").mkdir(parents=True)
    (lib1 / "Init" / "Prelude.olean").write_bytes(b"prelude-pub")
    (lib1 / "Init" / "Prelude.olean.private").write_bytes(b"prelude-priv")
    (lib1 / "Init" / "Prelude.olean.server").write_bytes(b"prelude-srv")
    (lib2 / "Std" / "Data.olean").write_bytes(b"std-pub")

    h1 = compute_manifest_sha256([lib1, lib2], ["Init.Prelude", "Std.Data"])
    h2 = compute_manifest_sha256([lib1, lib2], ["Std.Data", "Init.Prelude", "Std.Data"])
    assert h1 == h2 and len(h1) == 64

    pin = ManifestPin.from_paths([lib1, lib2], ["Init.Prelude", "Std.Data"])
    assert pin.manifest_sha256 == h1
    assert [f for f, _ in pin.files] == [
        "Init/Prelude.olean",
        "Init/Prelude.olean.private",
        "Init/Prelude.olean.server",
        "Std/Data.olean",
    ]

    # Mutating .olean.private must change manifest digest
    (lib1 / "Init" / "Prelude.olean.private").write_bytes(b"prelude-priv-tampered")
    h3 = compute_manifest_sha256([lib1, lib2], ["Init.Prelude", "Std.Data"])
    assert h3 != h1

    with pytest.raises(FileNotFoundError):
        compute_manifest_sha256([lib1, lib2], ["Missing.Mod"])


# ---------------------------------------------------------------------------
# 2. IncrementalVbmStore: Batch Admit, data_version, Memoized Auth, Withdrawal, Scale, HMAC
# ---------------------------------------------------------------------------


def test_store_batch_admit_1000_blocks_under_100ms_and_indexes(tmp_path):
    db_path = tmp_path / "vbm.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)
    dummy_sha = _sha_bytes(b"synthetic-olean")

    admissions = []
    for i in range(1000):
        stmt = f"∀ n : Nat, n + {i} = {i} + n"
        verdict = {
            "ok": True,
            "key": f"Stored.b{i}",
            "direct": ["Nat.add_comm"],
            "deps": [],
            "transitive": [],
            "axioms": [],
            "closure": 4,
            "type_hash": str(1000 + i),
            "body_hash": str(2000 + i),
        }
        bid = make_block_id(_sha_bytes(f"blk-{i}".encode()))
        admissions.append(
            BlockAdmission(
                const_name=f"Stored.b{i}",
                family_id="fam_perf",
                slot=i,
                statement=stmt,
                verdict=verdict,
                recipe={"raw": f"Perf.t{i}", "script": "(exact Nat.add_comm)"},
                olean_path=stored_dir / "Stored" / f"B_{bid[4:]}.olean",
                olean_sha256=dummy_sha,
                block_id=bid,
            )
        )

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        t0 = time.perf_counter()
        blocks = store.admit_batch(admissions, verify_olean_on_disk=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert len(blocks) == 1000
        assert elapsed_ms < 100.0, f"1,000-block batch admit took {elapsed_ms:.1f} ms (>= 100 ms)"

        # Verify required composite and secondary indexes exist in SQLite
        idx_names = {
            row[0]
            for row in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_blocks_status_family_slot" in idx_names
        assert "idx_blocks_const_name" in idx_names
        assert "idx_blocks_statement_sha256" in idx_names
        assert "idx_blocks_active_family_const" in idx_names


def test_store_data_version_cache_hits_and_cross_connection_sync(tmp_path):
    db_path = tmp_path / "sync.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as reader,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer,
    ):
        reloads_before = reader.reload_count
        hits_before = reader.cache_hit_count
        assert reader.refresh() is True
        assert reader.refresh() is True
        assert reader.reload_count == reloads_before
        assert reader.cache_hit_count == hits_before + 2

        # Writer admits a block in a separate SQLite connection
        bid = make_block_id(_sha_bytes(b"cross-conn-0"))
        opath, osha = _make_stub_olean(writer, bid, "t0")
        writer.admit(
            BlockAdmission(
                const_name="Stored.t0",
                family_id="f1",
                slot=0,
                statement="∀ a : Bool, a = a",
                verdict={"ok": True, "key": "Stored.t0", "deps": [], "transitive": [], "axioms": []},
                recipe={"script": "(intros; rfl)"},
                olean_path=opath,
                olean_sha256=osha,
                block_id=bid,
            )
        )

        # Reader detects PRAGMA data_version change automatically and reloads once
        assert reader.refresh() is False
        assert reader.reload_count == reloads_before + 1
        assert reader.get_active_by_name("Stored.t0", family_id="f1") is not None
        # Subsequent read is a pure cache hit
        assert reader.refresh() is True


def test_store_memoized_authorized_closure_avoids_redundant_hmacs(tmp_path):
    db_path = tmp_path / "memo.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        # Build a 15-deep chain b0 -> b1 -> ... -> b14
        prev_id: str | None = None
        admissions = []
        for i in range(15):
            bid = make_block_id(_sha_bytes(f"chain-{i}".encode()))
            opath, osha = _make_stub_olean(store, bid, f"c{i}")
            deps = (prev_id,) if prev_id else ()
            admissions.append(
                BlockAdmission(
                    const_name=f"Stored.c{i}",
                    family_id="chain",
                    slot=i,
                    statement=f"P_{i}",
                    verdict={"ok": True, "key": f"Stored.c{i}", "deps": [], "transitive": [], "axioms": []},
                    recipe={"script": f"step_{i}"},
                    olean_path=opath,
                    olean_sha256=osha,
                    direct_dep_ids=deps,
                    block_id=bid,
                )
            )
            prev_id = bid
        store.admit_batch(admissions)

    # Reopen cold so _auth_memo starts empty
    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as cold:
        assert cold.hmac_verify_count == 0
        refs1 = cold.authorized_closure_refs(["Stored.c14"], family_id="chain")
        assert [r.const_name for r in refs1] == [f"Stored.c{i}" for i in range(15)]
        assert cold.hmac_verify_count == 15

        # Repeated closure queries within the same snapshot verify ZERO additional HMACs
        refs2 = cold.authorized_closure_refs(["Stored.c14", "Stored.c7"], family_id="chain")
        assert [r.const_name for r in refs2] == [f"Stored.c{i}" for i in range(15)]
        assert cold.hmac_verify_count == 15


def test_store_cascading_withdrawal_preserves_unrelated_oleans_untouched(tmp_path):
    db_path = tmp_path / "ten.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        # Ten.lean-shaped DAG: t0..t9 leaves + t10 (client) depending on t8 & t9 + t11 depending on t10
        ids: dict[str, str] = {}
        adms = []
        for i in range(10):
            cname = f"Stored.t{i}"
            bid = make_block_id(_sha_bytes(f"ten-{i}".encode()))
            opath, osha = _make_stub_olean(store, bid, f"t{i}")
            ids[cname] = bid
            adms.append(
                BlockAdmission(
                    const_name=cname,
                    family_id="ranktest",
                    slot=i,
                    statement=f"stmt_{i}",
                    verdict={"ok": True, "key": cname, "deps": [], "transitive": [], "axioms": []},
                    recipe={"script": "(intros; rfl)"},
                    olean_path=opath,
                    olean_sha256=osha,
                    block_id=bid,
                )
            )
        client_bid = make_block_id(_sha_bytes(b"ten-client"))
        c_path, c_sha = _make_stub_olean(store, client_bid, "t10")
        ids["Stored.t10"] = client_bid
        adms.append(
            BlockAdmission(
                const_name="Stored.t10",
                family_id="ranktest",
                slot=10,
                statement="stmt_client",
                verdict={
                    "ok": True,
                    "key": "Stored.t10",
                    "deps": ["Stored.t8", "Stored.t9"],
                    "transitive": ["Stored.t8", "Stored.t9"],
                    "axioms": [],
                },
                recipe={"script": "(intro v0 v1; exact ⟨(Stored.t8 v0 v1), (Stored.t9 v0 v1)⟩)"},
                olean_path=c_path,
                olean_sha256=c_sha,
                direct_dep_ids=(ids["Stored.t8"], ids["Stored.t9"]),
                block_id=client_bid,
            )
        )
        # Also test conservative script-mention retirement (t11 mentions Stored.t4 in script only)
        mention_bid = make_block_id(_sha_bytes(b"ten-mention"))
        m_path, m_sha = _make_stub_olean(store, mention_bid, "t11")
        ids["Stored.t11"] = mention_bid
        adms.append(
            BlockAdmission(
                const_name="Stored.t11",
                family_id="ranktest",
                slot=11,
                statement="stmt_mention",
                verdict={"ok": True, "key": "Stored.t11", "deps": [], "transitive": [], "axioms": []},
                recipe={"script": "(have _ := Stored.t4; intros; rfl)"},
                olean_path=m_path,
                olean_sha256=m_sha,
                block_id=mention_bid,
            )
        )
        store.admit_batch(adms)

        # Snapshot disk metadata (mtime_ns, ino, sha256) of all .olean files
        before_stat = {
            cname: (
                store.olean_path_for(bid).stat().st_mtime_ns,
                store.olean_path_for(bid).stat().st_ino,
                file_sha256(store.olean_path_for(bid)),
            )
            for cname, bid in ids.items()
        }

        # 1. Withdraw unrelated Stored.t4 -> retires t4 + script-mention consumer t11, preserves t10!
        rep_unrel = store.withdraw("Stored.t4", family_id="ranktest")
        assert set(rep_unrel.retired_const_names) == {"Stored.t4", "Stored.t11"}
        assert rep_unrel.extra_script_retired == ("Stored.t11",)
        assert store.get_active_by_name("Stored.t10", family_id="ranktest") is not None
        assert store.get_active_by_name("Stored.t4", family_id="ranktest") is None

        # Every surviving .olean file is completely untouched on disk
        for cname, bid in ids.items():
            if cname not in rep_unrel.retired_const_names:
                p = store.olean_path_for(bid)
                st = p.stat()
                assert (st.st_mtime_ns, st.st_ino, file_sha256(p)) == before_stat[cname]

        # 2. Withdraw required Stored.t8 -> cascades to Stored.t10!
        rep_req = store.withdraw("Stored.t8", family_id="ranktest")
        assert set(rep_req.retired_const_names) == {"Stored.t8", "Stored.t10"}
        assert rep_req.surviving_active_count == 8
        assert store.get_active_by_name("Stored.t10", family_id="ranktest") is None
        assert set(store.retired_const_names(family_id="ranktest")) == {
            "Stored.t4",
            "Stored.t8",
            "Stored.t10",
            "Stored.t11",
        }
        with pytest.raises(UnauthorizedBlockError):
            store.authorized_closure_refs(["Stored.t10"], family_id="ranktest")

        # Surviving blocks (e.g. Stored.t9) still authorize and their .oleans were never touched
        refs_t9 = store.authorized_closure_refs(
            ["Stored.t9"], family_id="ranktest", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs_t9] == ["Stored.t9"]
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 12


def test_store_scope_sha256_at_10000_blocks_is_constant_size(tmp_path):
    db_path = tmp_path / "scale10k.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)
    dummy_sha = _sha_bytes(b"scale-10k")

    adms = []
    for i in range(10_000):
        bid = make_block_id(_sha_bytes(f"scale10k-{i}".encode()))
        adms.append(
            BlockAdmission(
                const_name=f"Stored.s{i}",
                family_id="scale",
                slot=i,
                statement=f"∀ x : Nat, x + {i} = {i} + x",
                verdict={"ok": True, "key": f"Stored.s{i}", "deps": [], "transitive": [], "axioms": []},
                recipe={"script": "(exact Nat.add_comm)"},
                olean_path=stored_dir / "Stored" / f"B_{bid[4:]}.olean",
                olean_sha256=dummy_sha,
                block_id=bid,
            )
        )

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        store.admit_batch(adms, verify_olean_on_disk=False)
        digest_before = store.scope_sha256(family_id="scale")
        assert len(digest_before) == 64

        # Commitment event payload is < 100 bytes even with 10,000 active blocks!
        scope_commitment = json.dumps(
            {"scope_sha256": digest_before}, separators=(",", ":")
        ).encode("utf-8")
        assert len(scope_commitment) < 100

        full_start_scope = json.dumps(
            store.compact_scope_event(
                ["Stored.s0", "Stored.s1", "Stored.s2"], family_id="scale"
            ),
            separators=(",", ":"),
        ).encode("utf-8")
        assert len(full_start_scope) < 256

        # Withdrawing a single block immediately changes scope_sha256
        store.withdraw("Stored.s9999", family_id="scale", include_script_mentions=False)
        digest_after = store.scope_sha256(family_id="scale")
        assert digest_after != digest_before


def test_store_hmac_tampering_wrong_key_bad_axioms_and_corrupted_olean(tmp_path):
    db_path = tmp_path / "tamper.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        bid = make_block_id(_sha_bytes(b"honest-0"))
        opath, osha = _make_stub_olean(store, bid, "honest")
        store.admit(
            BlockAdmission(
                const_name="Stored.honest",
                family_id="sec",
                slot=0,
                statement="True",
                verdict={"ok": True, "key": "Stored.honest", "deps": [], "transitive": [], "axioms": []},
                recipe={"script": "(exact True.intro)"},
                olean_path=opath,
                olean_sha256=osha,
                block_id=bid,
            )
        )

        # Reject sorryAx and custom axioms at admission
        bad_bid = make_block_id(_sha_bytes(b"bad-ax"))
        bad_path, bad_sha = _make_stub_olean(store, bad_bid, "bad")
        for bad_ax in (["sorryAx"], ["MyEvilAxiom"], ["Lean.ofReduceBool"]):
            with pytest.raises(StoreIntegrityError):
                store.admit(
                    BlockAdmission(
                        const_name="Stored.bad",
                        family_id="sec",
                        slot=1,
                        statement="False",
                        verdict={"ok": True, "key": "Stored.bad", "deps": [], "transitive": [], "axioms": bad_ax},
                        recipe={"script": "sorry"},
                        olean_path=bad_path,
                        olean_sha256=bad_sha,
                        block_id=bad_bid,
                    )
                )

        # Corrupt .olean bytes on disk -> caught immediately
        orig_bytes = opath.read_bytes()
        opath.write_bytes(orig_bytes + b"X")
        with pytest.raises(OleanIntegrityError):
            store.authorized_closure_refs(
                ["Stored.honest"], family_id="sec", verify_olean_on_disk=True
            )
        opath.write_bytes(orig_bytes)

        # Wrong key on reopen -> TamperedReceiptError
        with pytest.raises(TamperedReceiptError):
            IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32))

        # Tamper with DB row from an external SQLite connection -> PRAGMA data_version + HMAC catch it
        ext = sqlite3.connect(str(db_path))
        try:
            ext.execute(
                "UPDATE blocks SET statement = 'False' WHERE block_id = ?",
                (bid,),
            )
            ext.commit()
        finally:
            ext.close()

        with pytest.raises(TamperedReceiptError):
            store.authorized_closure_refs(["Stored.honest"], family_id="sec")


# ---------------------------------------------------------------------------
# 3. Telemetry Schema & Span Conservation
# ---------------------------------------------------------------------------


def test_telemetry_span_recorder_jsonl_and_conservation_audit(tmp_path):
    rec = SpanRecorder()
    with rec.span("bank_open_ns"):
        time.sleep(0.002)
    with rec.span("probe_batch_ns"):
        time.sleep(0.005)
    with rec.span("audit_kernel_ns"):
        time.sleep(0.003)
    with rec.span("sqlite_commit_ns"):
        time.sleep(0.001)

    row = rec.finalize(
        fid="fam0",
        goal_id="g0",
        condition="useful",
        arm="vbm",
        scope_sha256="a" * 64,
        ok=True,
        stop_reason="verified",
        counts=TrialCounts(calls=0, checks=3),
        strict=True,
    )
    assert row.telemetry_complete is True
    assert row.zero_call_solve is True
    assert row.audit_conservation() == []

    writer = TelemetryWriter(tmp_path / "trials_v8.jsonl", validate=True)
    line = writer.append(row)
    parsed = json.loads(line)
    assert parsed["schema_version"] == "vbm.trial_telemetry.v8"
    assert parsed["spans_ns"]["rpc_ttft_ns"] is None
    assert parsed["cache_and_serving"]["prefix_cache_reuse_ratio"] is None
    assert parsed["cache_and_serving"]["prefix_cache_source"] == "unavailable"
    assert len(writer.read_all()) == 1

    # Violate > 5% residual on a 2-second trial -> caught by validate_telemetry
    bad_spans = SpansNs(
        probe_batch_ns=1_000_000_000,
        residual_unattributed_ns=1_000_000_000,
    )
    bad_row = TrialTelemetryV8(
        run_id="r1",
        fid="f1",
        goal_id="g1",
        condition="useful",
        arm="vbm",
        scope_sha256="b" * 64,
        ok=True,
        stop_reason="verified",
        arrival_ns=100,
        delivery_ns=2_000_000_100,
        total_delivery_ns=2_000_000_000,
        spans_ns=bad_spans,
    )
    errs = validate_telemetry(bad_row)
    assert any("exceeds limit" in e for e in errs)
    with pytest.raises(TelemetryValidationError):
        writer.append(bad_row)

    # Reject unknown stop_reason and silent zeroing when prefix_cache_source == unavailable
    bad_enum = TrialTelemetryV8(
        run_id="r2",
        fid="f1",
        goal_id="g2",
        condition="useful",
        arm="vbm",
        scope_sha256="b" * 64,
        ok=False,
        stop_reason="made_up_reason",
        arrival_ns=100,
        delivery_ns=200,
        total_delivery_ns=100,
        spans_ns=SpansNs(probe_batch_ns=100, residual_unattributed_ns=0),
        cache_and_serving=CacheAndServing(
            prefix_cache_source="unavailable",
            prefix_cache_reuse_ratio=0.0,
        ),
    )
    errs2 = validate_telemetry(bad_enum)
    assert any("stop_reason" in e for e in errs2)
    assert any("unavailable" in e for e in errs2)


# ---------------------------------------------------------------------------
# 4. LeanDaemonProcess & VbmLeanVerifierPool Supervisor Behavior (Stub Daemons)
# ---------------------------------------------------------------------------


_STUB_PROBE_CODE = r"""
import json, os, struct, sys, time

elab_mod, commit, manifest_sha, bin_sha = sys.argv[1:5]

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

while True:
    hdr = read_exact(4)
    if hdr is None:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(read_exact(n).decode("utf-8"))
    nonce = req["nonce"]
    op = req["op"]
    if op == "HEALTH_CHECK":
        write_frame({
            "nonce": nonce,
            "lean_commit": commit,
            "binary_sha256": bin_sha,
            "base_manifest_sha256": manifest_sha,
            "ok": True,
            "elapsed_ns": 1000,
            "cached_oleans": 0,
            "base_const_count": 10,
            "elab_const_count": 10,
        })
    elif op == "PROBE_BATCH":
        results = []
        for it in req["items"]:
            sc = it["script"]
            if sc == "SLEEP_FOREVER":
                time.sleep(30)
            if sc == "CRASH_NOW":
                os._exit(137)
            if sc == "BAD_NONCE":
                nonce = "0" * 32
            if sc == "GOOD_SCRIPT" or sc == "FORGED_HASH":
                results.append({
                    "ok": True,
                    "deps": ["Stored.t0"] if "Stored.t0" in it["allowed"] else [],
                    "direct": ["Stored.t0"] if "Stored.t0" in it["allowed"] else [],
                    "transitive": ["Stored.t0"] if "Stored.t0" in it["allowed"] else [],
                    "axioms": [],
                    "closure": 5,
                    "type_hash": "99999" if sc == "FORGED_HASH" else "11111",
                    "body_hash": "22222",
                    "elapsed_ns": 5000,
                })
                if req.get("stop_on_first_ok"):
                    break
            else:
                results.append({"ok": False, "feedback": "tactic failed", "elapsed_ns": 3000})
        write_frame({
            "nonce": nonce,
            "lean_commit": commit,
            "binary_sha256": bin_sha,
            "base_manifest_sha256": manifest_sha,
            "ok": True,
            "elapsed_ns": 9000,
            "results": results,
        })
"""

_STUB_AUDIT_CODE = r"""
import hashlib, json, os, pathlib, struct, sys

elab_mod, base_csv, commit, manifest_sha, bin_sha = sys.argv[1:6]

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

while True:
    hdr = read_exact(4)
    if hdr is None:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(read_exact(n).decode("utf-8"))
    nonce = req["nonce"]
    op = req["op"]
    if op == "HEALTH_CHECK":
        write_frame({
            "nonce": nonce,
            "lean_commit": commit,
            "binary_sha256": bin_sha,
            "base_manifest_sha256": manifest_sha,
            "ok": True,
            "elapsed_ns": 1000,
            "cached_oleans": 0,
            "base_const_count": 10,
            "elab_const_count": 12,
        })
    elif op == "AUDIT_AND_EMIT":
        out = pathlib.Path(req["out_olean"])
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = f"olean:{req['ident']}:{req['script']}".encode("utf-8")
        out.write_bytes(payload)
        osha = hashlib.sha256(payload).hexdigest()
        verdict = {
            "ok": True,
            "key": req["ident"],
            "direct": ["Stored.t0"] if "Stored.t0" in req["allowed"] else [],
            "deps": ["Stored.t0"] if "Stored.t0" in req["allowed"] else [],
            "transitive": ["Stored.t0"] if "Stored.t0" in req["allowed"] else [],
            "axioms": [],
            "closure": 5,
            "type_hash": "11111",
            "body_hash": "22222",
        }
        write_frame({
            "nonce": nonce,
            "lean_commit": commit,
            "binary_sha256": bin_sha,
            "base_manifest_sha256": manifest_sha,
            "ok": True,
            "elapsed_ns": 12000,
            "verdict": verdict,
            "olean_sha256": osha,
            "overlay_size": len(req.get("authorized_stored", [])),
            "elab_ns": 4000,
            "kernel_ns": 5000,
            "emit_ns": 3000,
        })
    elif op == "RECHECK_BATCH":
        refs = {r["const_name"]: r for r in req["authorized_stored"]}
        results = []
        for k in req["keys"]:
            verdict = {
                "ok": True,
                "key": k,
                "direct": ["Stored.t0"] if "Stored.t0" in refs and k != "Stored.t0" else [],
                "deps": ["Stored.t0"] if "Stored.t0" in refs and k != "Stored.t0" else [],
                "transitive": ["Stored.t0"] if "Stored.t0" in refs and k != "Stored.t0" else [],
                "axioms": [],
                "closure": 5,
                "type_hash": "11111",
                "body_hash": "22222",
            }
            results.append({"ok": True, "key": k, "verdict": verdict, "overlay_size": 1, "kernel_ns": 2000})
        write_frame({
            "nonce": nonce,
            "lean_commit": commit,
            "binary_sha256": bin_sha,
            "base_manifest_sha256": manifest_sha,
            "ok": True,
            "elapsed_ns": 4000,
            "results": results,
            "absent": sorted(req.get("retired", [])),
        })
"""


def test_pool_process_separation_attestation_crash_timeout_and_rss_respawn(tmp_path):
    probe_bin = _write_fake_daemon_script(tmp_path / "vbm-probe-daemon", _STUB_PROBE_CODE)
    audit_bin = _write_fake_daemon_script(tmp_path / "vbm-audit-daemon", _STUB_AUDIT_CODE)
    manifest_sha = "c" * 64

    # Same binary path must fail process separation invariant
    with pytest.raises(ValueError):
        VbmLeanVerifierPool(
            elab_mod="TestElab",
            kernel_base_mods=["Init"],
            manifest_sha256=manifest_sha,
            lean_paths=[tmp_path],
            probe_binary=probe_bin,
            audit_binary=probe_bin,
        )

    with VbmLeanVerifierPool(
        elab_mod="TestElab",
        kernel_base_mods=["Init"],
        manifest_sha256=manifest_sha,
        lean_paths=[tmp_path],
        probe_binary=probe_bin,
        audit_binary=audit_bin,
    ) as pool:
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        assert pool.probe_daemon.pid != pool.audit_daemon.pid
        audit_pid_initial = pool.audit_daemon.pid
        probe_pid_1 = pool.probe_daemon.pid

        # 1. Attestation mismatch (bad nonce) kills probe daemon immediately
        with pytest.raises(DaemonAttestationError):
            pool.probe_batch([ProbeItem(raw="T.g", script="BAD_NONCE")])
        assert pool.probe_daemon.pid is None
        assert pool.audit_daemon.pid == audit_pid_initial

        # 2. Automatic clean respawn on next call
        res, _ = pool.probe_batch([ProbeItem(raw="T.g", script="GOOD_SCRIPT")])
        assert len(res) == 1 and res[0].ok
        probe_pid_2 = pool.probe_daemon.pid
        assert probe_pid_2 is not None and probe_pid_2 != probe_pid_1

        # 3. Crash mid-probe raises ProbeInfraError, cleans up, then auto-respawns
        with pytest.raises(ProbeInfraError):
            pool.probe_batch([ProbeItem(raw="T.g", script="CRASH_NOW")])
        assert pool.probe_daemon.pid is None

        res2, _ = pool.probe_batch([ProbeItem(raw="T.g", script="GOOD_SCRIPT")])
        assert res2[0].ok
        probe_pid_3 = pool.probe_daemon.pid
        assert probe_pid_3 not in (probe_pid_1, probe_pid_2)

        # 4. Timeout kills process group and respawns cleanly
        with pytest.raises(TimeoutError):
            pool.probe_batch(
                [ProbeItem(raw="T.g", script="SLEEP_FOREVER")],
                deadline=time.monotonic() + 0.15,
            )
        assert pool.probe_daemon.pid is None
        with pytest.raises(ProcessLookupError):
            os.kill(probe_pid_3, 0)

        res3, _ = pool.probe_batch([ProbeItem(raw="T.g", script="GOOD_SCRIPT")])
        assert res3[0].ok
        assert pool.audit_daemon.pid == audit_pid_initial

        # 5. RSS cap triggers proactive clean respawn on next call
        pid_before_rss = pool.probe_daemon.pid
        pool.probe_daemon.rss_limit_bytes = 1024
        pool.probe_daemon._rss_probe = lambda _pid: 4096
        pool.probe_daemon._last_rss_bytes = None
        pool.probe_batch([ProbeItem(raw="T.g", script="GOOD_SCRIPT")])
        assert pool.probe_daemon.pid != pid_before_rss


def test_execute_trial_local_path_and_forged_probe_hash_rejection(tmp_path):
    probe_bin = _write_fake_daemon_script(tmp_path / "vbm-probe-daemon", _STUB_PROBE_CODE)
    audit_bin = _write_fake_daemon_script(tmp_path / "vbm-audit-daemon", _STUB_AUDIT_CODE)
    manifest_sha = "d" * 64
    key = os.urandom(32)

    with (
        IncrementalVbmStore(tmp_path / "bank.db", tmp_path / "stored", receipt_key=key) as store,
        VbmLeanVerifierPool(
            elab_mod="TestElab",
            kernel_base_mods=["Init"],
            manifest_sha256=manifest_sha,
            lean_paths=[tmp_path],
            probe_binary=probe_bin,
            audit_binary=audit_bin,
        ) as pool,
    ):
        # Warm daemons once
        pool.health_check()

        # Seed Stored.t0
        t0_bid = make_block_id(_sha_bytes(b"seed-t0"))
        t0_path, t0_sha = _make_stub_olean(store, t0_bid, "t0")
        store.admit(
            BlockAdmission(
                const_name="Stored.t0",
                family_id="fam1",
                slot=0,
                statement="∀ a : Nat, a = a",
                verdict={"ok": True, "key": "Stored.t0", "deps": [], "transitive": [], "axioms": []},
                recipe={"script": "(intros; rfl)"},
                olean_path=t0_path,
                olean_sha256=t0_sha,
                block_id=t0_bid,
            )
        )

        # Clean 0-cold-start trial flow
        outcome = execute_trial_local_path(
            pool,
            store,
            raw="Demo.client",
            ident="Stored.t1",
            family_id="fam1",
            slot=1,
            statement="∀ a : Nat, a = a",
            base_import="Init",
            visible_names=["Stored.t0"],
            held=["Demo.client"],
            candidate_scripts=["GOOD_SCRIPT"],
            verify_disk_readback=True,
        )
        assert outcome.ok is True
        assert outcome.block is not None and outcome.block.const_name == "Stored.t1"
        assert outcome.recheck_result is not None and outcome.recheck_result.ok
        assert outcome.telemetry.audit_conservation() == []
        assert outcome.telemetry.cache_and_serving.probe_daemon_warm is True
        assert outcome.telemetry.cache_and_serving.audit_baseke_warm is True
        assert outcome.telemetry.counts.checks == 3  # rfl, assumption, GOOD_SCRIPT

        # Forged probe type_hash mismatch must be caught by supervisor & unlink emitted .olean!
        forged = execute_trial_local_path(
            pool,
            store,
            raw="Demo.forged",
            ident="Stored.t2",
            family_id="fam1",
            slot=2,
            statement="∀ b : Nat, b = b",
            base_import="Init",
            visible_names=["Stored.t0"],
            held=["Demo.forged"],
            candidate_scripts=["FORGED_HASH"],
            verify_disk_readback=True,
        )
        assert forged.ok is False
        assert forged.block is None
        assert forged.audit_result is not None and not forged.audit_result.ok
        assert "type_hash mismatch" in (forged.error or "")
        assert store.get_active_by_name("Stored.t2", family_id="fam1") is None


def test_darwin_eperm_confirm_exit_window_does_not_resignal(tmp_path, monkeypatch):
    import vbm_v9.lean_pool as lp

    stub = _write_fake_daemon_script(tmp_path / "stub-daemon", _STUB_PROBE_CODE)
    daemon = LeanDaemonProcess(
        role="probe",
        binary_path=stub,
        argv_extra=["Mod", LEAN_COMMIT, "e" * 64, file_sha256(stub)],
        expected_manifest_sha256="e" * 64,
    )
    old = Mock(pid=220034)
    old.poll.return_value = -signal.SIGKILL
    old.stdin = Mock()
    old.stdout = Mock()
    daemon._proc = old

    signals: list[int] = []
    state = ["exiting"]

    def fake_killpg(pgid, sig):
        assert pgid == old.pid
        signals.append(sig)
        if state[0] == "exiting":
            raise PermissionError("group retiring")
        if state[0] == "gone":
            raise ProcessLookupError("gone")
        assert sig == 0

    monkeypatch.setattr(lp.os, "killpg", fake_killpg)
    daemon._stop()
    assert daemon._retiring_group == old.pid

    with pytest.raises(TimeoutError):
        daemon._confirm_exit(time.monotonic() + 0.04)
    state[0] = "visible"
    with pytest.raises(PermissionError):
        daemon._confirm_exit(time.monotonic() + 1.0)
    state[0] = "gone"
    daemon._confirm_exit(time.monotonic() + 1.0)
    assert daemon._retiring_group is None
    assert signals[0] == signal.SIGKILL
    assert set(signals[1:]) == {0}


def test_stop_skips_killpg_for_already_reaped_pid_and_handles_exiting_vs_live_eperm(
    tmp_path, monkeypatch
):
    import vbm_v9.lean_pool as lp

    stub = _write_fake_daemon_script(tmp_path / "stub-daemon", _STUB_PROBE_CODE)
    daemon = LeanDaemonProcess(
        role="probe",
        binary_path=stub,
        argv_extra=["Mod", LEAN_COMMIT, "e" * 64, file_sha256(stub)],
        expected_manifest_sha256="e" * 64,
    )

    reaped = Mock(pid=220035, returncode=-signal.SIGKILL)
    reaped.stdin = Mock()
    reaped.stdout = Mock()
    daemon._proc = reaped
    killpg_calls: list[tuple[int, int]] = []

    def record_killpg(pgid, sig):
        killpg_calls.append((pgid, sig))

    monkeypatch.setattr(lp.os, "killpg", record_killpg)
    daemon._stop()
    assert killpg_calls == []
    assert daemon._retiring_group is None
    reaped.stdin.close.assert_called_once()
    reaped.stdout.close.assert_called_once()
    reaped.wait.assert_not_called()

    exiting = Mock(pid=220036, returncode=None)
    exiting.poll.return_value = None
    exiting.wait.return_value = -signal.SIGKILL
    exiting.stdin = Mock()
    exiting.stdout = Mock()
    daemon._proc = exiting

    def eperm_then_gone(pgid, sig):
        assert pgid == exiting.pid
        if sig == signal.SIGKILL:
            raise PermissionError("exiting group")
        raise ProcessLookupError("gone")

    monkeypatch.setattr(lp.os, "killpg", eperm_then_gone)
    daemon._stop()
    assert daemon._retiring_group == exiting.pid
    exiting.wait.assert_called_once_with(timeout=1.0)
    daemon._confirm_exit(time.monotonic() + 1.0)
    assert daemon._retiring_group is None

    live = Mock(pid=220037, returncode=None)
    live.poll.return_value = None
    live.wait.side_effect = subprocess.TimeoutExpired(cmd="stub", timeout=1.0)
    live.stdin = Mock()
    live.stdout = Mock()
    daemon._proc = live

    def always_eperm(pgid, sig):
        raise PermissionError("live unkillable group")

    monkeypatch.setattr(lp.os, "killpg", always_eperm)
    with pytest.raises(PermissionError):
        daemon._stop()
    assert daemon._retiring_group == live.pid
    live.wait.assert_called_once_with(timeout=1.0)


def test_real_subprocess_unreaped_sigkill_close_survives_darwin_p_wexit_race(tmp_path):
    """Real subprocess regression for SIGKILL immediately followed by close() on Darwin."""
    mem_script = _write_fake_daemon_script(
        tmp_path / "mem-stub",
        """
        import sys, time
        _buf = [bytearray(1024 * 1024) for _ in range(128)]
        sys.stdout.buffer.write(b"READY\\n")
        sys.stdout.buffer.flush()
        time.sleep(30)
        """,
    )
    daemon = LeanDaemonProcess(
        role="probe",
        binary_path=mem_script,
        argv_extra=[],
        expected_manifest_sha256="e" * 64,
    )
    for _ in range(3):
        proc = subprocess.Popen(
            [str(mem_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stdout.readline() == b"READY\n"
        daemon._proc = proc
        pid = proc.pid
        os.kill(pid, signal.SIGKILL)
        daemon.close()
        assert daemon.pid is None
        assert daemon._retiring_group is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_v9_version_ua_defaults_and_env_resolution(tmp_path, monkeypatch):
    assert RELEASE_VERSION == "0.1.0-dev.10"
    assert DEFAULT_GIGALEAN_UA == "vbm-v9-standard/0.1.0-dev.10"
    assert SCHEMA_VERSION == "vbm.trial_telemetry.v8"
    assert CONTROLLER_POLICY_V8 == "lean-json-dev8-both-v1"
    assert STORE_POLICY_V8 == "vbm-v8-olean-dag-v1"
    assert hasattr(vbm_v9, "VbmV9Controller") and vbm_v9.VbmV9Controller is VbmV9Controller
    assert hasattr(vbm_v9, "VbmV9Status") and vbm_v9.VbmV9Status is VbmV9Status
    assert not hasattr(vbm_v9, "VbmV8Controller")
    assert not hasattr(vbm_v9, "VbmV8Status")

    assert DEFAULT_SYSROOT == Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0"
    assert DEFAULT_BIN_DIR == Path.home() / ".local" / "share" / "vbm" / "v9-bin"

    monkeypatch.delenv("VBM_V9_SYSROOT", raising=False)
    monkeypatch.delenv("LEAN_SYSROOT", raising=False)
    monkeypatch.delenv("VBM_V9_BIN_DIR", raising=False)
    assert resolve_sysroot() == DEFAULT_SYSROOT
    assert resolve_bin_dir() == DEFAULT_BIN_DIR

    monkeypatch.setenv("VBM_V9_SYSROOT", "")
    monkeypatch.setenv("LEAN_SYSROOT", "   ")
    monkeypatch.setenv("VBM_V9_BIN_DIR", "   ")
    assert resolve_sysroot() == DEFAULT_SYSROOT
    assert resolve_bin_dir() == DEFAULT_BIN_DIR

    lean_sysroot = tmp_path / "lean-env-sysroot"
    custom_sysroot = tmp_path / "sysroot"
    explicit_sysroot = tmp_path / "explicit-sysroot"
    custom_bin = tmp_path / "bin"
    explicit_bin = tmp_path / "explicit-bin"
    custom_bin.mkdir()
    probe = _write_fake_daemon_script(custom_bin / "vbm-probe-daemon", _STUB_PROBE_CODE)
    audit = _write_fake_daemon_script(custom_bin / "vbm-audit-daemon", _STUB_AUDIT_CODE)

    monkeypatch.delenv("VBM_V9_SYSROOT", raising=False)
    monkeypatch.setenv("LEAN_SYSROOT", str(lean_sysroot))
    assert resolve_sysroot() == lean_sysroot

    monkeypatch.setenv("VBM_V9_SYSROOT", "   ")
    assert resolve_sysroot() == lean_sysroot

    monkeypatch.setenv("VBM_V9_SYSROOT", str(custom_sysroot))
    monkeypatch.setenv("VBM_V9_BIN_DIR", str(custom_bin))
    assert resolve_sysroot() == custom_sysroot
    assert resolve_bin_dir() == custom_bin
    assert resolve_sysroot(explicit_sysroot) == explicit_sysroot
    assert resolve_bin_dir(explicit_bin) == explicit_bin

    pool = VbmLeanVerifierPool(
        elab_mod="TestElab",
        kernel_base_mods=["Init"],
        manifest_sha256="a" * 64,
        lean_paths=[tmp_path],
    )
    assert pool.sysroot == custom_sysroot
    assert pool.probe_binary == probe.resolve()
    assert pool.audit_binary == audit.resolve()


def test_v9_cli_status_and_serving_args(tmp_path, monkeypatch, capsys):
    custom_sysroot = tmp_path / "lean-sysroot"
    custom_bin = tmp_path / "v9-bin"
    custom_bin.mkdir()
    for name in ("vbm-probe-daemon", "vbm-audit-daemon", "vbm-recheck"):
        (custom_bin / name).write_bytes(b"stub")

    monkeypatch.setenv("VBM_V9_SYSROOT", str(custom_sysroot))
    monkeypatch.setenv("VBM_V9_BIN_DIR", str(custom_bin))
    assert cli_main(["status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["release"] == "v0.1.0-dev.10"
    assert out["lean_commit"] == LEAN_COMMIT
    assert out["sysroot"] == str(custom_sysroot)
    assert out["bin_dir"] == str(custom_bin)
    assert out["binaries_present"] == {
        "vbm-probe-daemon": True,
        "vbm-audit-daemon": True,
        "vbm-recheck": True,
    }

    assert cli_main(["serving-args", "/models/synthetic", "--port", "8123"]) == 0
    srv = json.loads(capsys.readouterr().out)
    assert srv["profile"] == "spark_fp8_per_channel"
    assert "--port" in srv["argv"] and "8123" in srv["argv"]


def test_v8_store_compatibility_disposable_fixture(tmp_path):
    """A disposable SQLite store sealed with exact dev.8 identity/row HMACs opens cleanly in vbm_v9."""
    db_path = tmp_path / "legacy_v8.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)
    Path(str(db_path) + ".receipt-key").write_bytes(key)

    bid = make_block_id(_sha_bytes(b"legacy-v8-block"))
    mod_name = mod_name_for_block_id(bid)
    olean_path = stored_dir / "Stored" / f"B_{bid[4:]}.olean"
    olean_path.parent.mkdir(parents=True, exist_ok=True)
    olean_bytes = b"legacy-v8-olean-payload"
    olean_path.write_bytes(olean_bytes)
    olean_sha = _sha_bytes(olean_bytes)

    stmt = "∀ n : Nat, n = n"
    stmt_sha = compute_statement_sha256(stmt)
    verdict_json = json.dumps(
        {"axioms": [], "deps": [], "key": "Stored.legacy", "ok": True, "transitive": []},
        sort_keys=True,
        separators=(",", ":"),
    )
    recipe_json = json.dumps({"script": "(intros; rfl)"}, sort_keys=True, separators=(",", ":"))
    direct_deps_json = "[]"
    axioms_json = "[]"

    identity_mac = hmac.digest(
        key,
        json.dumps(["vbm_v8_store_identity", "vbm-v8-olean-dag-v1", LEAN_COMMIT], separators=(",", ":")).encode("utf-8"),
        "sha256",
    )
    row_mac = hmac.digest(
        key,
        json.dumps(
            [
                "vbm-v8-olean-dag-v1",
                LEAN_COMMIT,
                bid,
                "Stored.legacy",
                mod_name,
                "legacy_fam",
                0,
                stmt,
                stmt_sha,
                str(olean_path),
                olean_sha,
                verdict_json,
                recipe_json,
                direct_deps_json,
                axioms_json,
                "active",
            ],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8"),
        "sha256",
    )

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value BLOB NOT NULL);
            CREATE TABLE blocks (
                block_id TEXT PRIMARY KEY,
                const_name TEXT NOT NULL,
                mod_name TEXT NOT NULL UNIQUE,
                family_id TEXT NOT NULL,
                slot INTEGER NOT NULL,
                statement TEXT NOT NULL,
                statement_sha256 TEXT NOT NULL,
                olean_path TEXT NOT NULL,
                olean_sha256 TEXT NOT NULL,
                verdict_json TEXT NOT NULL,
                recipe_json TEXT NOT NULL,
                direct_deps_json TEXT NOT NULL,
                axioms_json TEXT NOT NULL,
                lean_commit TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_ns INTEGER NOT NULL,
                mac BLOB NOT NULL
            );
            CREATE TABLE edges (
                parent_id TEXT NOT NULL REFERENCES blocks(block_id),
                child_id TEXT NOT NULL REFERENCES blocks(block_id),
                PRIMARY KEY (parent_id, child_id)
            );
            """
        )
        conn.execute("INSERT INTO meta(key, value) VALUES ('identity_mac', ?)", (identity_mac,))
        conn.execute(
            """
            INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bid,
                "Stored.legacy",
                mod_name,
                "legacy_fam",
                0,
                stmt,
                stmt_sha,
                str(olean_path),
                olean_sha,
                verdict_json,
                recipe_json,
                direct_deps_json,
                axioms_json,
                LEAN_COMMIT,
                "active",
                123456789,
                row_mac,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    with IncrementalVbmStore(db_path, stored_dir) as store:
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 1
        refs = store.authorized_closure_refs(
            ["Stored.legacy"], family_id="legacy_fam", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.legacy"]
        assert refs[0].sha256 == olean_sha


def test_build_lean_daemons_script_validates_commit_and_preserves_parent_dir(tmp_path):
    script = ROOT_PY / "scripts" / "build_lean_daemons.sh"
    out_bin = tmp_path / "out-bin"
    work_parent = tmp_path / "work-parent"
    work_parent.mkdir()
    sentinel = work_parent / "keep-me.txt"
    sentinel.write_text("must survive build script", encoding="utf-8")

    bad_sysroot = tmp_path / "bad-sysroot"
    (bad_sysroot / "bin").mkdir(parents=True)
    bad_lean = bad_sysroot / "bin" / "lean"
    bad_lean.write_text(
        "#!/usr/bin/env bash\necho 'Lean (version 4.36.0, commit 0000000000000000000000000000000000000000, Release)'\n",
        encoding="utf-8",
    )
    bad_lean.chmod(0o755)
    bad_lake = bad_sysroot / "bin" / "lake"
    bad_lake.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    bad_lake.chmod(0o755)

    res_bad = subprocess.run(
        [str(script), str(out_bin), str(work_parent)],
        env={**os.environ, "VBM_V9_SYSROOT": str(bad_sysroot)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bad.returncode != 0
    assert LEAN_COMMIT in res_bad.stderr
    assert sentinel.read_text(encoding="utf-8") == "must survive build script"
    assert not out_bin.exists()

    good_sysroot = tmp_path / "good-sysroot"
    (good_sysroot / "bin").mkdir(parents=True)
    good_lean = good_sysroot / "bin" / "lean"
    good_lean.write_text(
        f"#!/usr/bin/env bash\necho 'Lean (version 4.36.0, arm64, commit {LEAN_COMMIT}, Release)'\n",
        encoding="utf-8",
    )
    good_lean.chmod(0o755)
    good_lake = good_sysroot / "bin" / "lake"
    good_lake.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            mkdir -p .lake/build/bin
            for b in vbm-probe-daemon vbm-audit-daemon vbm-recheck; do
              printf '#!/usr/bin/env bash\\necho %s\\n' "$b" > ".lake/build/bin/$b"
              chmod 0755 ".lake/build/bin/$b"
            done
            """
        ),
        encoding="utf-8",
    )
    good_lake.chmod(0o755)

    res_good = subprocess.run(
        [str(script), str(out_bin), str(work_parent)],
        env={**os.environ, "VBM_V9_SYSROOT": str(good_sysroot)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_good.returncode == 0, res_good.stderr
    for name in ("vbm-probe-daemon", "vbm-audit-daemon", "vbm-recheck"):
        p = out_bin / name
        assert p.is_file() and os.access(p, os.X_OK)
    assert sentinel.read_text(encoding="utf-8") == "must survive build script"
    assert list(work_parent.iterdir()) == [sentinel]
