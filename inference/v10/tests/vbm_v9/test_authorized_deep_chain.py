"""Regression tests for iterative transitive authorization over deep chains and DAGs."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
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
    StoreIntegrityError,
    TamperedReceiptError,
    UnauthorizedBlockError,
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
    payload = f"o:{slot}:{const_name}".encode("utf-8")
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


def _spy_file_sha256(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    counts: Counter[Path] = Counter()
    real_file_sha256 = store_mod.file_sha256

    def counting_file_sha256(path: str | Path) -> str:
        counts[Path(path)] += 1
        return real_file_sha256(path)

    monkeypatch.setattr(store_mod, "file_sha256", counting_file_sha256)
    return counts


def _build_linear_chain(
    store: IncrementalVbmStore,
    *,
    length: int,
    family_id: str = "deep",
) -> tuple[list[StoredBlock], bytes]:
    admissions: list[BlockAdmission] = []
    root_bytes = b""
    prev_id: str | None = None
    for slot in range(length):
        adm, _path, payload = _make_admission(
            store,
            const_name=f"Stored.c{slot}",
            family_id=family_id,
            slot=slot,
            dep_ids=(prev_id,) if prev_id is not None else (),
        )
        if slot == 0:
            root_bytes = payload
        admissions.append(adm)
        prev_id = adm.block_id
    blocks = store.admit_batch(admissions, verify_olean_on_disk=True)
    return blocks, root_bytes


def test_deep_1150_chain_cold_warm_and_corrupt_root_from_tip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain_len = 1150
    orig_limit = sys.getrecursionlimit()
    assert orig_limit < chain_len

    db_path = tmp_path / "deep_chain.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, root_bytes = _build_linear_chain(writer, length=chain_len)
        root, leaf = blocks[0], blocks[-1]

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        counts = _spy_file_sha256(monkeypatch)

        assert store.is_authorized([leaf.block_id], verify_olean_on_disk=False) is True
        assert store.hmac_verify_count == chain_len
        assert counts == {}

        assert store.is_authorized([leaf.block_id], verify_olean_on_disk=False) is True
        assert store.hmac_verify_count == chain_len
        assert counts == {}

        assert store.is_authorized([leaf.block_id], verify_olean_on_disk=True) is True
        assert store.hmac_verify_count == chain_len
        assert len(counts) == chain_len
        assert all(c == 1 for c in counts.values())

        counts.clear()
        refs = store.authorized_closure_refs(
            [leaf.const_name], family_id="deep", verify_olean_on_disk=True
        )
        assert len(refs) == chain_len
        assert refs[0].block_id == root.block_id
        assert refs[-1].block_id == leaf.block_id
        assert store.hmac_verify_count == chain_len
        assert len(counts) == chain_len
        assert all(c == 1 for c in counts.values())

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as cold:
        counts = _spy_file_sha256(monkeypatch)

        assert cold.is_authorized([leaf.block_id], verify_olean_on_disk=True) is True
        assert cold.hmac_verify_count == chain_len
        assert len(counts) == chain_len
        assert all(c == 1 for c in counts.values())

        root_path = Path(root.olean_path)
        root_path.write_bytes(b"CORRUPTED-DEEP-ROOT")
        assert cold.is_authorized([leaf.block_id], verify_olean_on_disk=False) is True
        assert cold.hmac_verify_count == chain_len
        with pytest.raises(OleanIntegrityError):
            cold.is_authorized([leaf.block_id], verify_olean_on_disk=True)
        with pytest.raises(OleanIntegrityError):
            cold.authorized_closure_refs(
                [leaf.const_name], family_id="deep", verify_olean_on_disk=True
            )
        assert cold.hmac_verify_count == chain_len

        root_path.unlink()
        with pytest.raises(OleanIntegrityError):
            cold.is_authorized([leaf.block_id], verify_olean_on_disk=True)

        root_path.write_bytes(root_bytes)
        assert cold.is_authorized([leaf.block_id], verify_olean_on_disk=True) is True
        assert cold.hmac_verify_count == chain_len

        counts.clear()
        assert cold.verify_all_receipts(verify_olean_on_disk=True) == chain_len
        assert cold.hmac_verify_count == 2 * chain_len
        assert len(counts) == chain_len
        assert all(c == 1 for c in counts.values())

        cold._auth_memo.clear()
        orig_root = cold._blocks[root.block_id]
        cold._blocks[root.block_id] = replace(orig_root, direct_dep_ids=(leaf.block_id,))
        try:
            with pytest.raises(StoreIntegrityError, match="dependency cycle"):
                cold._authorized([leaf.block_id], verify_olean_on_disk=False)
        finally:
            cold._blocks[root.block_id] = orig_root

    assert sys.getrecursionlimit() == orig_limit


def test_stacked_diamonds_stay_linear_and_hash_each_block_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages = 600
    expected_nodes = 1 + 3 * stages
    db_path = tmp_path / "diamonds.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        admissions: list[BlockAdmission] = []
        slot = 0
        root_adm, _root_path, root_bytes = _make_admission(
            writer, const_name="Stored.n0", family_id="dia", slot=slot
        )
        admissions.append(root_adm)
        assert root_adm.block_id is not None
        prev_id = root_adm.block_id
        slot += 1

        for k in range(stages):
            left_adm, _, _ = _make_admission(
                writer, const_name=f"Stored.l{k}", family_id="dia", slot=slot, dep_ids=(prev_id,)
            )
            slot += 1
            right_adm, _, _ = _make_admission(
                writer, const_name=f"Stored.r{k}", family_id="dia", slot=slot, dep_ids=(prev_id,)
            )
            slot += 1
            assert left_adm.block_id is not None and right_adm.block_id is not None
            join_adm, _, _ = _make_admission(
                writer,
                const_name=f"Stored.n{k + 1}",
                family_id="dia",
                slot=slot,
                dep_ids=(left_adm.block_id, right_adm.block_id),
            )
            slot += 1
            admissions.extend((left_adm, right_adm, join_adm))
            assert join_adm.block_id is not None
            prev_id = join_adm.block_id

        blocks = writer.admit_batch(admissions, verify_olean_on_disk=True)
        root, tip = blocks[0], blocks[-1]

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as cold:
        counts = _spy_file_sha256(monkeypatch)

        assert cold.is_authorized([tip.block_id], verify_olean_on_disk=True) is True
        assert cold.hmac_verify_count == expected_nodes
        assert len(counts) == expected_nodes
        assert all(c == 1 for c in counts.values())

        counts.clear()
        assert cold.is_authorized([tip.block_id], verify_olean_on_disk=True) is True
        assert cold.hmac_verify_count == expected_nodes
        assert len(counts) == expected_nodes
        assert all(c == 1 for c in counts.values())

        Path(root.olean_path).write_bytes(b"CORRUPTED-DIAMOND-BASE")
        with pytest.raises(OleanIntegrityError):
            cold.is_authorized([tip.block_id], verify_olean_on_disk=True)
        Path(root.olean_path).write_bytes(root_bytes)
        assert cold.is_authorized([tip.block_id], verify_olean_on_disk=True) is True


def test_iterative_walk_preserves_cycle_detection_and_deterministic_failures(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cycles_and_failures.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        a_adm, _, _ = _make_admission(store, const_name="Stored.a", family_id="f", slot=0)
        a = store.admit(a_adm)
        b_adm, _, _ = _make_admission(
            store, const_name="Stored.b", family_id="f", slot=1, dep_ids=(a.block_id,)
        )
        b = store.admit(b_adm)
        c_adm, _, _ = _make_admission(
            store, const_name="Stored.c", family_id="f", slot=2, dep_ids=(b.block_id,)
        )
        c = store.admit(c_adm)

        store._auth_memo.clear()
        orig_a = store._blocks.pop(a.block_id)
        try:
            assert store._authorized([c.block_id], verify_olean_on_disk=False) is False
            assert c.block_id not in store._auth_memo
            assert b.block_id not in store._auth_memo
        finally:
            store._blocks[a.block_id] = orig_a

        store._auth_memo.clear()
        c_path = Path(c.olean_path)
        c_orig = c_path.read_bytes()
        store._blocks[c.block_id] = replace(c, mac=b"\x00" * 32)
        c_path.write_bytes(b"ALSO-CORRUPT-ON-DISK")
        try:
            with pytest.raises(TamperedReceiptError):
                store._authorized([c.block_id], verify_olean_on_disk=True)
            assert c.block_id not in store._auth_memo
        finally:
            store._blocks[c.block_id] = c
            c_path.write_bytes(c_orig)

        store._auth_memo.clear()
        store._blocks[a.block_id] = replace(a, direct_dep_ids=(a.block_id,))
        try:
            with pytest.raises(StoreIntegrityError, match="dependency cycle"):
                store._authorized([a.block_id], verify_olean_on_disk=False)
        finally:
            store._blocks[a.block_id] = a

        a_cyclic_deps = (c.block_id,)
        a_cyclic_deps_json = f'["{c.block_id}"]'
        a_cyclic_mac = store._compute_row_mac(
            block_id=a.block_id,
            const_name=a.const_name,
            mod_name=a.mod_name,
            family_id=a.family_id,
            slot=a.slot,
            statement=a.statement,
            statement_sha256=a.statement_sha256,
            olean_path=a.olean_path,
            olean_sha256=a.olean_sha256,
            verdict_json=a.verdict_json,
            recipe_json=a.recipe_json,
            direct_deps_json=a_cyclic_deps_json,
            axioms_json=a.axioms_json,
            lean_commit=a.lean_commit,
            status=a.status,
        )
        store._blocks[a.block_id] = replace(
            a,
            direct_dep_ids=a_cyclic_deps,
            direct_deps_json=a_cyclic_deps_json,
            mac=a_cyclic_mac,
        )
        try:
            store._auth_memo.clear()
            with pytest.raises(StoreIntegrityError, match="dependency cycle"):
                store._authorized([c.block_id], verify_olean_on_disk=False)

            for bid in (a.block_id, b.block_id, c.block_id):
                store._auth_memo[bid] = True
            with pytest.raises(StoreIntegrityError, match="dependency cycle"):
                store._authorized([c.block_id], verify_olean_on_disk=True)
        finally:
            store._blocks[a.block_id] = a
            store._auth_memo.clear()

        store.withdraw(a.const_name, family_id="f")
        assert store.is_authorized([c.block_id], verify_olean_on_disk=True) is False
        with pytest.raises(UnauthorizedBlockError):
            store.authorized_closure_refs(
                [c.const_name], family_id="f", verify_olean_on_disk=True
            )
