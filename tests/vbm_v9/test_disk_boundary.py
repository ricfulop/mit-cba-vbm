"""Focused tests for unified on-disk .olean boundary checks across IncrementalVbmStore."""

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
    make_block_id,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _spy_sha256(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    counts: Counter[Path] = Counter()
    real = store_mod.file_sha256

    def counting(path: str | Path) -> str:
        counts[Path(path).resolve()] += 1
        return real(path)

    monkeypatch.setattr(store_mod, "file_sha256", counting)
    return counts


def _make_admission(
    *,
    const_name: str,
    family_id: str,
    slot: int,
    olean_path: Path,
    payload: bytes,
    dep_ids: tuple[str, ...] = (),
) -> BlockAdmission:
    bid = make_block_id(_sha(f"{family_id}:{slot}:{const_name}:{dep_ids}".encode()))
    return BlockAdmission(
        const_name=const_name,
        family_id=family_id,
        slot=slot,
        statement=f"theorem {const_name} : True",
        verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
        recipe={"script": "(exact True.intro)"},
        olean_path=olean_path,
        olean_sha256=_sha(payload),
        direct_dep_ids=dep_ids,
        block_id=bid,
    )


def _admit_valid(
    store: IncrementalVbmStore,
    *,
    const_name: str,
    family_id: str = "fam",
    slot: int = 0,
    dep_ids: tuple[str, ...] = (),
) -> StoredBlock:
    bid = make_block_id(_sha(f"{family_id}:{slot}:{const_name}:{dep_ids}".encode()))
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"valid:{bid}:{const_name}".encode("utf-8")
    path.write_bytes(payload)
    return store.admit(
        BlockAdmission(
            const_name=const_name,
            family_id=family_id,
            slot=slot,
            statement=f"theorem {const_name} : True",
            verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
            recipe={"script": "(exact True.intro)"},
            olean_path=path,
            olean_sha256=_sha(payload),
            direct_dep_ids=dep_ids,
            block_id=bid,
        ),
        verify_olean_on_disk=True,
    )


def test_real_old_bypass_escaped_and_symlink_paths_blocked_across_all_disk_apis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "bypass.db"
    stored_dir = tmp_path / "stored"
    outside_dir = tmp_path / "outside"
    sibling_dir = tmp_path / "stored_evil"
    outside_dir.mkdir()
    sibling_dir.mkdir()

    ext_file = outside_dir / "secret.olean"
    ext_bytes = b"outside-secret-olean"
    ext_file.write_bytes(ext_bytes)

    sib_file = sibling_dir / "sib.olean"
    sib_bytes = b"sibling-secret-olean"
    sib_file.write_bytes(sib_bytes)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store:
        sym_link = stored_dir / "Stored" / "escape.olean"
        sym_link.symlink_to(ext_file)
        sub_link = stored_dir / "Stored" / "sub_escape"
        sub_link.symlink_to(outside_dir)
        loop_a = stored_dir / "Stored" / "loop_a.olean"
        loop_b = stored_dir / "Stored" / "loop_b.olean"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        dir_path = stored_dir / "Stored" / "dir.olean"
        dir_path.mkdir(parents=True, exist_ok=True)

        counts = _spy_sha256(monkeypatch)
        invalid_cases = [
            ("outside", ext_file, ext_bytes),
            ("sibling", sib_file, sib_bytes),
            ("traversal", stored_dir / "Stored" / ".." / ".." / "outside" / "secret.olean", ext_bytes),
            ("symlink", sym_link, ext_bytes),
            ("subdir_symlink", sub_link / "secret.olean", ext_bytes),
            ("relative", Path("Stored/rel.olean"), b"rel"),
            ("loop", loop_a, b"loop"),
            ("directory", dir_path, b"dir"),
        ]

        for idx, (tag, bad_path, data) in enumerate(invalid_cases):
            counts.clear()
            adm = _make_admission(
                const_name=f"Stored.in_{tag}",
                family_id=f"in_{tag}",
                slot=idx,
                olean_path=bad_path,
                payload=data,
            )
            with pytest.raises(OleanIntegrityError):
                store.admit(adm, verify_olean_on_disk=True)
            assert counts == {}, f"{tag} hashed path despite failure: {dict(counts)}"
            assert store.get_block(adm.block_id or "") is None

        seeded_children: list[tuple[str, StoredBlock]] = []
        for idx, (tag, bad_path, data) in enumerate(invalid_cases):
            root_adm = _make_admission(
                const_name=f"Stored.seed_root_{tag}",
                family_id=f"seed_{tag}",
                slot=0,
                olean_path=bad_path,
                payload=data,
            )
            root = store.admit(root_adm, verify_olean_on_disk=False)
            child_path = store.olean_path_for(make_block_id(_sha(f"seed_child:{tag}".encode())))
            child_bytes = f"child:{tag}".encode("utf-8")
            child_path.write_bytes(child_bytes)
            child = store.admit(
                _make_admission(
                    const_name=f"Stored.seed_child_{tag}",
                    family_id=f"seed_{tag}",
                    slot=1,
                    olean_path=child_path,
                    payload=child_bytes,
                    dep_ids=(root.block_id,),
                ),
                verify_olean_on_disk=False,
            )
            seeded_children.append((tag, child))

        for tag, child in seeded_children:
            counts.clear()
            assert store.is_authorized([child.block_id], verify_olean_on_disk=False) is True
            assert counts == {}

            with pytest.raises(OleanIntegrityError):
                store.is_authorized([child.block_id], verify_olean_on_disk=True)
            assert ext_file.resolve() not in counts and sib_file.resolve() not in counts

            counts.clear()
            with pytest.raises(OleanIntegrityError):
                store.authorized_closure_refs(
                    [child.const_name], family_id=child.family_id, verify_olean_on_disk=True
                )
            assert counts == {}, f"{tag} hashed files before containment check: {dict(counts)}"

            dep_path = store.olean_path_for(make_block_id(_sha(f"dep:{tag}".encode())))
            dep_bytes = f"dep:{tag}".encode("utf-8")
            dep_path.write_bytes(dep_bytes)
            dep_adm = _make_admission(
                const_name=f"Stored.dep_{tag}",
                family_id=child.family_id,
                slot=2,
                olean_path=dep_path,
                payload=dep_bytes,
                dep_ids=(child.block_id,),
            )
            counts.clear()
            with pytest.raises(OleanIntegrityError):
                store.admit(dep_adm, verify_olean_on_disk=True)
            assert ext_file.resolve() not in counts and sib_file.resolve() not in counts
            assert store.get_block(dep_adm.block_id or "") is None

        counts.clear()
        with pytest.raises(OleanIntegrityError):
            store.verify_all_receipts(verify_olean_on_disk=True)
        assert ext_file.resolve() not in counts and sib_file.resolve() not in counts


def test_regular_paths_and_in_root_symlinks_and_no_stored_dir_preserved(tmp_path: Path):
    db_path = tmp_path / "regular.db"
    stored_dir = tmp_path / "stored"
    with IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store:
        root = _admit_valid(store, const_name="Stored.r0", slot=0)
        alias_link = stored_dir / "Stored" / "alias_r1.olean"
        real_r1 = stored_dir / "Stored" / "real_r1.olean"
        r1_bytes = b"in-root-symlink-target"
        real_r1.write_bytes(r1_bytes)
        alias_link.symlink_to(real_r1)
        child = store.admit(
            _make_admission(
                const_name="Stored.r1",
                family_id="fam",
                slot=1,
                olean_path=alias_link,
                payload=r1_bytes,
                dep_ids=(root.block_id,),
            ),
            verify_olean_on_disk=True,
        )
        assert store.is_authorized([child.block_id], verify_olean_on_disk=True) is True
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 2
        refs = store.authorized_closure_refs(
            ["Stored.r1"], family_id="fam", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.r0", "Stored.r1"]

    ext_file = tmp_path / "free.olean"
    ext_bytes = b"free-no-stored-dir"
    ext_file.write_bytes(ext_bytes)
    with IncrementalVbmStore(tmp_path / "noroot.db", stored_dir=None, receipt_key=os.urandom(32)) as no_root:
        blk = no_root.admit(
            _make_admission(
                const_name="Stored.free",
                family_id="free",
                slot=0,
                olean_path=ext_file,
                payload=ext_bytes,
            ),
            verify_olean_on_disk=True,
        )
        assert no_root.is_authorized([blk.block_id], verify_olean_on_disk=True) is True
        assert no_root.verify_all_receipts(verify_olean_on_disk=True) == 1
        assert len(no_root.authorized_closure_refs(["Stored.free"], verify_olean_on_disk=True)) == 1

        ext_file.write_bytes(b"corrupted")
        with pytest.raises(OleanIntegrityError):
            no_root.is_authorized([blk.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            no_root.verify_all_receipts(verify_olean_on_disk=True)


def test_permission_error_classified_as_olean_integrity_error_across_all_apis(tmp_path: Path):
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("chmod 0o000 permission check requires non-root user")

    db_path = tmp_path / "perm.db"
    stored_dir = tmp_path / "stored"
    with IncrementalVbmStore(db_path, stored_dir, receipt_key=os.urandom(32)) as store:
        root = _admit_valid(store, const_name="Stored.p0", slot=0)
        child = _admit_valid(store, const_name="Stored.p1", slot=1, dep_ids=(root.block_id,))
        root_path = Path(root.olean_path)

        inc_path = store.olean_path_for(make_block_id(_sha(b"unreadable-inc")))
        inc_bytes = b"unreadable-incoming"
        inc_path.write_bytes(inc_bytes)
        inc_path.chmod(0o000)
        try:
            with pytest.raises(OleanIntegrityError):
                store.admit(
                    _make_admission(
                        const_name="Stored.incUnr",
                        family_id="fam",
                        slot=2,
                        olean_path=inc_path,
                        payload=inc_bytes,
                    ),
                    verify_olean_on_disk=True,
                )
        finally:
            inc_path.chmod(0o644)

        root_path.chmod(0o000)
        try:
            with pytest.raises(OleanIntegrityError):
                store.is_authorized([child.block_id], verify_olean_on_disk=True)
            with pytest.raises(OleanIntegrityError):
                store.verify_all_receipts(verify_olean_on_disk=True)
            with pytest.raises(OleanIntegrityError):
                store.authorized_closure_refs(
                    ["Stored.p1"], family_id="fam", verify_olean_on_disk=True
                )
            dep_path = store.olean_path_for(make_block_id(_sha(b"dep-after-unr")))
            dep_bytes = b"dep-after-unr"
            dep_path.write_bytes(dep_bytes)
            with pytest.raises(OleanIntegrityError):
                store.admit(
                    _make_admission(
                        const_name="Stored.p2",
                        family_id="fam",
                        slot=2,
                        olean_path=dep_path,
                        payload=dep_bytes,
                        dep_ids=(child.block_id,),
                    ),
                    verify_olean_on_disk=True,
                )
            assert store.is_authorized([child.block_id], verify_olean_on_disk=False) is True
        finally:
            root_path.chmod(0o644)


def test_hot_reads_once_per_diamond_and_admit_batch_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "hot_rollback.db"
    stored_dir = tmp_path / "stored"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        a = _admit_valid(writer, const_name="Stored.a", family_id="dia", slot=0)
        b = _admit_valid(writer, const_name="Stored.b", family_id="dia", slot=1, dep_ids=(a.block_id,))
        c = _admit_valid(writer, const_name="Stored.c", family_id="dia", slot=2, dep_ids=(a.block_id,))
        d = _admit_valid(
            writer, const_name="Stored.d", family_id="dia", slot=3, dep_ids=(b.block_id, c.block_id)
        )

    diamond_paths = {Path(blk.olean_path).resolve() for blk in (a, b, c, d)}

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        counts = _spy_sha256(monkeypatch)
        assert store.is_authorized([d.block_id], verify_olean_on_disk=True) is True
        assert store.hmac_verify_count == 4
        assert set(counts) == diamond_paths and all(counts[p] == 1 for p in diamond_paths)

        counts.clear()
        assert store.is_authorized([d.block_id, b.block_id], verify_olean_on_disk=True) is True
        assert store.hmac_verify_count == 4
        assert set(counts) == diamond_paths and all(counts[p] == 1 for p in diamond_paths)

        counts.clear()
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 4
        assert set(counts) == diamond_paths and all(counts[p] == 1 for p in diamond_paths)

        hmacs_after_audit = store.hmac_verify_count
        counts.clear()
        refs = store.authorized_closure_refs(
            ["Stored.d", "Stored.c"], family_id="dia", verify_olean_on_disk=True
        )
        assert [r.const_name for r in refs] == ["Stored.a", "Stored.b", "Stored.c", "Stored.d"]
        assert store.hmac_verify_count == hmacs_after_audit
        assert set(counts) == diamond_paths and all(counts[p] == 1 for p in diamond_paths)

        counts.clear()
        assert store.is_authorized([d.block_id], verify_olean_on_disk=False) is True
        assert store.verify_all_receipts(verify_olean_on_disk=False) == 4
        assert counts == {}

        good_path = store.olean_path_for(make_block_id(_sha(b"batch-good")))
        good_bytes = b"batch-good"
        good_path.write_bytes(good_bytes)
        good_adm = _make_admission(
            const_name="Stored.batchGood",
            family_id="dia",
            slot=4,
            olean_path=good_path,
            payload=good_bytes,
            dep_ids=(d.block_id,),
        )
        ext = outside_dir / "batch_escape.olean"
        ext.write_bytes(b"batch-escape")
        bad_adm = _make_admission(
            const_name="Stored.batchBad",
            family_id="dia",
            slot=5,
            olean_path=ext,
            payload=b"batch-escape",
            dep_ids=(good_adm.block_id or "",),
        )
        with pytest.raises(OleanIntegrityError):
            store.admit_batch([good_adm, bad_adm], verify_olean_on_disk=True)

        assert store.get_active_by_name("Stored.batchGood", family_id="dia") is None
        assert store.get_active_by_name("Stored.batchBad", family_id="dia") is None
        assert len(store.list_active(family_id="dia")) == 4
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 4
