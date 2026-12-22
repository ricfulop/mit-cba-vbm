"""Focused regression tests for live transitive .olean disk verification in IncrementalVbmStore."""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import sys

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

import vbm_v9.store as store_mod
from vbm_v9 import (
    BlockAdmission,
    IncrementalVbmStore,
    OleanIntegrityError,
    StoredBlock,
    UnauthorizedBlockError,
    file_sha256,
    make_block_id,
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_admission(
    store: IncrementalVbmStore,
    *,
    const_name: str,
    family_id: str,
    slot: int,
    dep_ids: tuple[str, ...] = (),
) -> tuple[BlockAdmission, Path, bytes]:
    bid = make_block_id(_sha_bytes(f"{family_id}:{slot}:{const_name}:{dep_ids}".encode()))
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"synthetic-olean:{bid}:{const_name}".encode("utf-8")
    path.write_bytes(payload)
    admission = BlockAdmission(
        const_name=const_name,
        family_id=family_id,
        slot=slot,
        statement=f"theorem {const_name} : True",
        verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
        recipe={"script": "(exact True.intro)"},
        olean_path=path,
        olean_sha256=_sha_bytes(payload),
        direct_dep_ids=dep_ids,
        block_id=bid,
    )
    return admission, path, payload


def _build_three_hop_chain(
    store: IncrementalVbmStore, *, family_id: str = "chain"
) -> tuple[list[StoredBlock], dict[str, bytes]]:
    blocks: list[StoredBlock] = []
    orig_bytes: dict[str, bytes] = {}
    prev_id: str | None = None
    for slot in range(4):
        adm, _path, payload = _make_admission(
            store,
            const_name=f"Stored.g{slot}",
            family_id=family_id,
            slot=slot,
            dep_ids=(prev_id,) if prev_id is not None else (),
        )
        blk = store.admit(adm, verify_olean_on_disk=True)
        blocks.append(blk)
        orig_bytes[blk.block_id] = payload
        prev_id = blk.block_id
    return blocks, orig_bytes


def _spy_file_sha256(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    counts: Counter[Path] = Counter()
    real_file_sha256 = store_mod.file_sha256

    def counting_file_sha256(path: str | Path) -> str:
        resolved = Path(path).resolve()
        counts[resolved] += 1
        return real_file_sha256(path)

    monkeypatch.setattr(store_mod, "file_sha256", counting_file_sha256)
    return counts


def _assert_disk_apis_reject_corrupt_ancestor(
    store: IncrementalVbmStore,
    leaf: StoredBlock,
    *,
    family_id: str,
    next_slot: int,
) -> None:
    with pytest.raises(OleanIntegrityError):
        store.is_authorized([leaf.block_id], verify_olean_on_disk=True)
    with pytest.raises(OleanIntegrityError):
        store.authorized_closure_refs(
            [leaf.const_name], family_id=family_id, verify_olean_on_disk=True
        )
    with pytest.raises(OleanIntegrityError):
        store.verify_all_receipts(verify_olean_on_disk=True)

    dep_adm, _path, _payload = _make_admission(
        store,
        const_name=f"Stored.g{next_slot}",
        family_id=family_id,
        slot=next_slot,
        dep_ids=(leaf.block_id,),
    )
    with pytest.raises(OleanIntegrityError):
        store.admit(dep_adm, verify_olean_on_disk=True)
    assert dep_adm.block_id is not None
    assert store.get_block(dep_adm.block_id) is None


def test_three_hop_ancestor_corruption_and_removal_after_warm_non_disk_check(tmp_path: Path):
    db_path = tmp_path / "warm_nodisk.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, orig_bytes = _build_three_hop_chain(writer)
        g0, g3 = blocks[0], blocks[3]

        Path(g0.olean_path).write_bytes(b"CORRUPTED-AFTER-ADMIT")
        _assert_disk_apis_reject_corrupt_ancestor(writer, g3, family_id="chain", next_slot=4)
        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as cold:
        assert cold.get_active_by_name(g3.const_name, family_id="chain") is not None
        assert cold.is_authorized([g3.block_id], verify_olean_on_disk=False) is True
        refs = cold.authorized_closure_refs(
            [g3.const_name], family_id="chain", verify_olean_on_disk=False
        )
        assert [r.const_name for r in refs] == ["Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3"]
        hmacs_before = cold.hmac_verify_count
        assert hmacs_before == 4

        Path(g0.olean_path).write_bytes(b"CORRUPTED-3HOP-ANCESTOR")
        with pytest.raises(OleanIntegrityError):
            cold.is_authorized([g3.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            cold.authorized_closure_refs(
                [g3.const_name], family_id="chain", verify_olean_on_disk=True
            )
        assert cold.hmac_verify_count == hmacs_before
        _assert_disk_apis_reject_corrupt_ancestor(cold, g3, family_id="chain", next_slot=5)

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        assert cold.get_active_by_name(g3.const_name, family_id="chain") is not None
        hmacs_before_unlink = cold.hmac_verify_count
        assert cold.is_authorized([g3.block_id], verify_olean_on_disk=False) is True
        assert cold.hmac_verify_count == hmacs_before_unlink

        Path(g0.olean_path).unlink()
        with pytest.raises(OleanIntegrityError):
            cold.is_authorized([g3.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            cold.authorized_closure_refs(
                [g3.const_name], family_id="chain", verify_olean_on_disk=True
            )
        assert cold.hmac_verify_count == hmacs_before_unlink
        _assert_disk_apis_reject_corrupt_ancestor(cold, g3, family_id="chain", next_slot=6)


def test_three_hop_ancestor_corruption_and_removal_after_earlier_disk_check(tmp_path: Path):
    db_path = tmp_path / "warm_with_disk.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, orig_bytes = _build_three_hop_chain(writer)
        g0, g3 = blocks[0], blocks[3]

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is True
        refs = store.authorized_closure_refs(
            [g3.const_name], family_id="chain", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3"]
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 4
        hmacs_after_warm = store.hmac_verify_count

        Path(g0.olean_path).write_bytes(b"CORRUPTED-AFTER-EARLIER-DISK-CHECK")
        with pytest.raises(OleanIntegrityError):
            store.is_authorized([g3.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            store.authorized_closure_refs(
                [g3.const_name], family_id="chain", verify_olean_on_disk=True
            )
        assert store.hmac_verify_count == hmacs_after_warm
        _assert_disk_apis_reject_corrupt_ancestor(store, g3, family_id="chain", next_slot=4)

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is True
        hmacs_before_unlink = store.hmac_verify_count
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is True
        assert store.hmac_verify_count == hmacs_before_unlink

        Path(g0.olean_path).unlink()
        with pytest.raises(OleanIntegrityError):
            store.is_authorized([g3.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            store.authorized_closure_refs(
                [g3.const_name], family_id="chain", verify_olean_on_disk=True
            )
        assert store.hmac_verify_count == hmacs_before_unlink
        _assert_disk_apis_reject_corrupt_ancestor(store, g3, family_id="chain", next_slot=5)


def test_diamond_shared_ancestor_checked_once_per_call_cold_and_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "diamond.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        a_adm, _, _ = _make_admission(writer, const_name="Stored.a", family_id="diamond", slot=0)
        a = writer.admit(a_adm, verify_olean_on_disk=True)
        b_adm, _, _ = _make_admission(
            writer, const_name="Stored.b", family_id="diamond", slot=1, dep_ids=(a.block_id,)
        )
        b = writer.admit(b_adm, verify_olean_on_disk=True)
        c_adm, _, _ = _make_admission(
            writer, const_name="Stored.c", family_id="diamond", slot=2, dep_ids=(a.block_id,)
        )
        c = writer.admit(c_adm, verify_olean_on_disk=True)
        d_adm, _, _ = _make_admission(
            writer,
            const_name="Stored.d",
            family_id="diamond",
            slot=3,
            dep_ids=(b.block_id, c.block_id),
        )
        d = writer.admit(d_adm, verify_olean_on_disk=True)

    expected_paths = {
        Path(blk.olean_path).resolve() for blk in (a, b, c, d)
    }

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        counts = _spy_file_sha256(monkeypatch)

        assert store.is_authorized([d.block_id], verify_olean_on_disk=True) is True
        assert set(counts) == expected_paths
        assert all(counts[p] == 1 for p in expected_paths), dict(counts)
        assert store.hmac_verify_count == 4

        counts.clear()
        assert store.is_authorized([d.block_id, b.block_id], verify_olean_on_disk=True) is True
        assert set(counts) == expected_paths
        assert all(counts[p] == 1 for p in expected_paths), dict(counts)
        assert store.hmac_verify_count == 4

        counts.clear()
        refs = store.authorized_closure_refs(
            ["Stored.d", "Stored.c"], family_id="diamond", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.a", "Stored.b", "Stored.c", "Stored.d"]
        assert set(counts) == expected_paths
        assert all(counts[p] == 1 for p in expected_paths), dict(counts)
        assert store.hmac_verify_count == 4

        counts.clear()
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 4
        assert set(counts) == expected_paths
        assert all(counts[p] == 1 for p in expected_paths), dict(counts)

        e_adm, e_path, _ = _make_admission(
            store, const_name="Stored.e", family_id="diamond", slot=4, dep_ids=(b.block_id,)
        )
        f_adm, f_path, _ = _make_admission(
            store, const_name="Stored.f", family_id="diamond", slot=5, dep_ids=(c.block_id,)
        )
        counts.clear()
        admitted = store.admit_batch([e_adm, f_adm], verify_olean_on_disk=True)
        assert [blk.const_name for blk in admitted] == ["Stored.e", "Stored.f"]
        batch_expected = {
            Path(a.olean_path).resolve(),
            Path(b.olean_path).resolve(),
            Path(c.olean_path).resolve(),
            e_path.resolve(),
            f_path.resolve(),
        }
        assert set(counts) == batch_expected
        assert all(counts[p] == 1 for p in batch_expected), dict(counts)

        Path(a.olean_path).write_bytes(b"CORRUPTED-DIAMOND-ROOT")
        with pytest.raises(OleanIntegrityError):
            store.is_authorized([d.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            store.authorized_closure_refs(
                ["Stored.d"], family_id="diamond", verify_olean_on_disk=True
            )


def test_recovered_ancestor_file_reauthorizes_cleanly(tmp_path: Path):
    db_path = tmp_path / "recover.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, orig_bytes = _build_three_hop_chain(writer)
        g0, g3 = blocks[0], blocks[3]

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is True
        hmacs_warm = store.hmac_verify_count

        Path(g0.olean_path).write_bytes(b"CORRUPTED-TEMP")
        with pytest.raises(OleanIntegrityError):
            store.is_authorized([g3.block_id], verify_olean_on_disk=True)

        Path(g0.olean_path).unlink()
        with pytest.raises(OleanIntegrityError):
            store.authorized_closure_refs(
                [g3.const_name], family_id="chain", verify_olean_on_disk=True
            )

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is True
        refs = store.authorized_closure_refs(
            [g3.const_name], family_id="chain", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3"]
        assert store.hmac_verify_count == hmacs_warm
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 4

        g4_adm, _, _ = _make_admission(
            store, const_name="Stored.g4", family_id="chain", slot=4, dep_ids=(g3.block_id,)
        )
        g4 = store.admit(g4_adm, verify_olean_on_disk=True)
        assert g4.const_name == "Stored.g4"


def test_ordinary_no_disk_checks_remain_fast_and_skip_disk_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "nodisk.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, _orig_bytes = _build_three_hop_chain(writer)
        g0, g3 = blocks[0], blocks[3]

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        counts = _spy_file_sha256(monkeypatch)

        refs1 = store.authorized_closure_refs([g3.const_name], family_id="chain")
        assert [r.const_name for r in refs1] == ["Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3"]
        assert store.hmac_verify_count == 4
        assert counts == {}

        Path(g0.olean_path).write_bytes(b"CORRUPTED-UNREAD-BY-NODISK")
        assert store.is_authorized([g3.block_id]) is True
        assert store.get_active_by_name(g3.const_name, family_id="chain") is not None
        refs2 = store.authorized_closure_refs([g3.const_name], family_id="chain")
        assert [r.const_name for r in refs2] == ["Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3"]
        assert store.hmac_verify_count == 4
        assert store.verify_all_receipts(verify_olean_on_disk=False) == 4
        assert counts == {}

        with pytest.raises(OleanIntegrityError):
            store.is_authorized([g3.block_id], verify_olean_on_disk=True)


def test_withdrawal_cascading_and_cross_connection_invalidation_preserved(tmp_path: Path):
    db_path = tmp_path / "withdraw_disk.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as primary,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as reader,
    ):
        blocks, _orig_bytes = _build_three_hop_chain(primary)
        g0, g3 = blocks[0], blocks[3]
        u_adm, _, _ = _make_admission(primary, const_name="Stored.u0", family_id="chain", slot=10)
        u0 = primary.admit(u_adm, verify_olean_on_disk=True)

        u0_path = Path(u0.olean_path)
        u0_before = (u0_path.stat().st_mtime_ns, u0_path.stat().st_ino, file_sha256(u0_path))

        assert primary.is_authorized([g3.block_id, u0.block_id], verify_olean_on_disk=True) is True
        assert reader.is_authorized([g3.block_id, u0.block_id], verify_olean_on_disk=True) is True

        report = primary.withdraw(g0.const_name, family_id="chain")
        assert set(report.retired_const_names) == {
            "Stored.g0",
            "Stored.g1",
            "Stored.g2",
            "Stored.g3",
        }
        assert report.surviving_active_count == 1

        Path(g0.olean_path).unlink()

        for store in (primary, reader):
            assert store.is_authorized([g3.block_id], verify_olean_on_disk=False) is False
            assert store.is_authorized([g3.block_id], verify_olean_on_disk=True) is False
            with pytest.raises(UnauthorizedBlockError):
                store.authorized_closure_refs(
                    [g3.const_name], family_id="chain", verify_olean_on_disk=True
                )
            assert store.is_authorized([u0.block_id], verify_olean_on_disk=True) is True
            refs_u0 = store.authorized_closure_refs(
                [u0.const_name], family_id="chain", verify_olean_on_disk=True
            )
            assert [r.const_name for r in refs_u0] == ["Stored.u0"]
            assert store.verify_all_receipts(verify_olean_on_disk=True) == 5

        u0_after = (u0_path.stat().st_mtime_ns, u0_path.stat().st_ino, file_sha256(u0_path))
        assert u0_after == u0_before
