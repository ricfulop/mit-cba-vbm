"""Deterministic regression tests for cross-connection snapshot refresh after local commits."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

from vbm_v9 import (
    BlockAdmission,
    IncrementalVbmStore,
    StoredBlock,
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
    script: str = "(exact True.intro)",
) -> BlockAdmission:
    bid = make_block_id(
        _sha_bytes(f"{family_id}:{slot}:{const_name}:{dep_ids}:{script}".encode())
    )
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"synthetic-olean:{bid}:{const_name}".encode("utf-8")
    path.write_bytes(payload)
    return BlockAdmission(
        const_name=const_name,
        family_id=family_id,
        slot=slot,
        statement=f"theorem {const_name} : True",
        verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
        recipe={"script": script},
        olean_path=path,
        olean_sha256=_sha_bytes(payload),
        direct_dep_ids=dep_ids,
        block_id=bid,
    )


class _SqlScheduleProxy:
    """Thin connection proxy used only to schedule another connection around one SQL step."""

    def __init__(
        self,
        real_conn: Any,
        callback: Callable[[], None],
        *,
        after_sql: str | None = None,
        before_sql: str | None = None,
    ) -> None:
        self._real = real_conn
        self._callback = callback
        self._after_sql = after_sql
        self._before_sql = before_sql
        self.fired = False
        self.in_transaction_when_fired: bool | None = None

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        normalized = " ".join(sql.split()).upper()
        if not self.fired and self._before_sql is not None and normalized == self._before_sql:
            self.fired = True
            self.in_transaction_when_fired = bool(self._real.in_transaction)
            self._callback()
        result = self._real.execute(sql, *args, **kwargs)
        if not self.fired and self._after_sql is not None and normalized == self._after_sql:
            self.fired = True
            self.in_transaction_when_fired = bool(self._real.in_transaction)
            self._callback()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@contextmanager
def _schedule_after_commit(
    store: IncrementalVbmStore, callback: Callable[[], None]
) -> Iterator[_SqlScheduleProxy]:
    proxy = _SqlScheduleProxy(store.conn, callback, after_sql="COMMIT")
    with patch.object(store, "conn", proxy):
        yield proxy


@contextmanager
def _schedule_before_sql(
    store: IncrementalVbmStore, sql: str, callback: Callable[[], None]
) -> Iterator[_SqlScheduleProxy]:
    proxy = _SqlScheduleProxy(
        store.conn, callback, before_sql=" ".join(sql.split()).upper()
    )
    with patch.object(store, "conn", proxy):
        yield proxy


def _admit_cascade_chain(
    store: IncrementalVbmStore,
    *,
    prefix: str,
    family_id: str,
    start_slot: int,
) -> tuple[StoredBlock, StoredBlock, StoredBlock, StoredBlock]:
    root = store.admit(
        _make_admission(
            store, const_name=f"Stored.{prefix}_root", family_id=family_id, slot=start_slot
        )
    )
    child = store.admit(
        _make_admission(
            store,
            const_name=f"Stored.{prefix}_child",
            family_id=family_id,
            slot=start_slot + 1,
            dep_ids=(root.block_id,),
        )
    )
    grandchild = store.admit(
        _make_admission(
            store,
            const_name=f"Stored.{prefix}_grandchild",
            family_id=family_id,
            slot=start_slot + 2,
            dep_ids=(child.block_id,),
        )
    )
    script_dep = store.admit(
        _make_admission(
            store,
            const_name=f"Stored.{prefix}_script",
            family_id=family_id,
            slot=start_slot + 3,
            script=f"(have _ := {child.const_name}; exact True.intro)",
        )
    )
    return root, child, grandchild, script_dep


def test_admit_post_commit_foreign_withdraw_invalidates_snapshot_and_descendants(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "admit_race.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        x_root, x_child, x_grandchild, x_script = _admit_cascade_chain(
            conn_a, prefix="x", family_id="fam", start_slot=0
        )
        assert conn_b.is_authorized([x_grandchild.block_id, x_script.block_id], verify_olean_on_disk=True) is True
        assert conn_a.is_authorized([x_grandchild.block_id, x_script.block_id], verify_olean_on_disk=True) is True

        reloads_before = conn_a.reload_count
        y_adm = _make_admission(conn_a, const_name="Stored.y_indep", family_id="fam", slot=10)
        with _schedule_after_commit(
            conn_a, lambda: conn_b.withdraw(x_root.const_name, family_id="fam")
        ) as sched:
            y_blk = conn_a.admit(y_adm)
        assert sched.fired is True

        for retired in (x_root, x_child, x_grandchild, x_script):
            assert conn_b.is_authorized([retired.block_id], verify_olean_on_disk=True) is False
            assert conn_a.is_authorized([retired.block_id], verify_olean_on_disk=True) is False
            assert conn_a.get_active_by_name(retired.const_name, family_id="fam") is None
            with pytest.raises(UnauthorizedBlockError):
                conn_a.authorized_closure_refs(
                    [retired.const_name], family_id="fam", verify_olean_on_disk=True
                )

        assert conn_a.is_authorized([y_blk.block_id], verify_olean_on_disk=True) is True
        assert conn_b.is_authorized([y_blk.block_id], verify_olean_on_disk=True) is True
        assert conn_a.scope_sha256(family_id="fam") == conn_b.scope_sha256(family_id="fam")
        assert conn_a.reload_count == reloads_before + 1

        assert conn_a.is_authorized([y_blk.block_id], verify_olean_on_disk=True) is True
        assert conn_a.is_authorized([x_grandchild.block_id], verify_olean_on_disk=True) is False
        assert conn_a.reload_count == reloads_before + 1


def test_admit_batch_post_commit_foreign_withdraw_invalidates_snapshot(tmp_path: Path) -> None:
    db_path = tmp_path / "admit_batch_race.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        x_root, x_child, x_grandchild, x_script = _admit_cascade_chain(
            conn_a, prefix="xb", family_id="fam", start_slot=0
        )
        assert conn_b.is_authorized([x_grandchild.block_id], verify_olean_on_disk=True) is True

        y1_adm = _make_admission(conn_a, const_name="Stored.yb1", family_id="fam", slot=10)
        assert y1_adm.block_id is not None
        y2_adm = _make_admission(
            conn_a,
            const_name="Stored.yb2",
            family_id="fam",
            slot=11,
            dep_ids=(y1_adm.block_id,),
        )
        reloads_before = conn_a.reload_count
        with _schedule_after_commit(
            conn_a, lambda: conn_b.withdraw(x_root.const_name, family_id="fam")
        ) as sched:
            y1, y2 = conn_a.admit_batch([y1_adm, y2_adm])
        assert sched.fired is True

        for retired in (x_root, x_child, x_grandchild, x_script):
            assert conn_b.is_authorized([retired.block_id], verify_olean_on_disk=True) is False
            assert conn_a.is_authorized([retired.block_id], verify_olean_on_disk=True) is False

        assert conn_a.is_authorized([y1.block_id, y2.block_id], verify_olean_on_disk=True) is True
        assert conn_a.scope_sha256(family_id="fam") == conn_b.scope_sha256(family_id="fam")
        assert conn_a.reload_count == reloads_before + 1


def test_withdraw_post_commit_foreign_withdraw_invalidates_snapshot_and_descendants(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "withdraw_race.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        x_root, x_child, x_grandchild, x_script = _admit_cascade_chain(
            conn_a, prefix="wx", family_id="fam", start_slot=0
        )
        y_root = conn_a.admit(
            _make_admission(conn_a, const_name="Stored.wy_root", family_id="fam", slot=10)
        )
        y_child = conn_a.admit(
            _make_admission(
                conn_a,
                const_name="Stored.wy_child",
                family_id="fam",
                slot=11,
                dep_ids=(y_root.block_id,),
            )
        )
        survivor = conn_a.admit(
            _make_admission(conn_a, const_name="Stored.wsurvivor", family_id="fam", slot=20)
        )
        assert conn_b.is_authorized(
            [x_grandchild.block_id, x_script.block_id, y_child.block_id, survivor.block_id],
            verify_olean_on_disk=True,
        ) is True
        assert conn_a.is_authorized(
            [x_grandchild.block_id, x_script.block_id, y_child.block_id, survivor.block_id],
            verify_olean_on_disk=True,
        ) is True

        reloads_before = conn_a.reload_count
        with _schedule_after_commit(
            conn_a, lambda: conn_b.withdraw(x_root.const_name, family_id="fam")
        ) as sched:
            report = conn_a.withdraw(y_root.const_name, family_id="fam")
        assert sched.fired is True
        assert set(report.retired_const_names) == {y_root.const_name, y_child.const_name}

        for retired in (x_root, x_child, x_grandchild, x_script, y_root, y_child):
            assert conn_b.is_authorized([retired.block_id], verify_olean_on_disk=True) is False
            assert conn_a.is_authorized([retired.block_id], verify_olean_on_disk=True) is False
            assert conn_a.get_active_by_name(retired.const_name, family_id="fam") is None
            with pytest.raises(UnauthorizedBlockError):
                conn_a.authorized_closure_refs(
                    [retired.const_name], family_id="fam", verify_olean_on_disk=True
                )

        assert conn_a.is_authorized([survivor.block_id], verify_olean_on_disk=True) is True
        assert conn_b.is_authorized([survivor.block_id], verify_olean_on_disk=True) is True
        assert conn_a.scope_sha256(family_id="fam") == conn_b.scope_sha256(family_id="fam")
        assert conn_a.reload_count == reloads_before + 1

        assert conn_a.is_authorized([survivor.block_id], verify_olean_on_disk=True) is True
        assert conn_a.is_authorized([x_grandchild.block_id], verify_olean_on_disk=True) is False
        assert conn_a.reload_count == reloads_before + 1


def test_uncontended_local_commits_avoid_extra_reloads(tmp_path: Path) -> None:
    db_path = tmp_path / "uncontended.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        reloads_initial = conn_a.reload_count
        hits_before = conn_a.cache_hit_count

        b0 = conn_a.admit(_make_admission(conn_a, const_name="Stored.u0", family_id="fam", slot=0))
        assert conn_a.is_authorized([b0.block_id], verify_olean_on_disk=True) is True

        b1_adm = _make_admission(
            conn_a, const_name="Stored.u1", family_id="fam", slot=1, dep_ids=(b0.block_id,)
        )
        assert b1_adm.block_id is not None
        b2_adm = _make_admission(
            conn_a,
            const_name="Stored.u2",
            family_id="fam",
            slot=2,
            dep_ids=(b1_adm.block_id,),
        )
        b1, b2 = conn_a.admit_batch([b1_adm, b2_adm])
        assert conn_a.is_authorized([b2.block_id], verify_olean_on_disk=True) is True

        conn_a.withdraw(b1.const_name, family_id="fam")
        assert conn_a.is_authorized([b1.block_id], verify_olean_on_disk=True) is False
        assert conn_a.is_authorized([b2.block_id], verify_olean_on_disk=True) is False
        assert conn_a.is_authorized([b0.block_id], verify_olean_on_disk=True) is True
        assert conn_a.reload_count == reloads_initial
        assert conn_a.cache_hit_count > hits_before

        b3 = conn_b.admit(_make_admission(conn_b, const_name="Stored.u3", family_id="fam", slot=3))
        b4 = conn_a.admit(_make_admission(conn_a, const_name="Stored.u4", family_id="fam", slot=4))
        assert conn_a.reload_count == reloads_initial + 1
        assert conn_a.is_authorized([b3.block_id, b4.block_id], verify_olean_on_disk=True) is True
        conn_a.withdraw(b4.const_name, family_id="fam")
        assert conn_a.is_authorized([b4.block_id], verify_olean_on_disk=True) is False
        assert conn_a.is_authorized([b3.block_id], verify_olean_on_disk=True) is True
        assert conn_a.reload_count == reloads_initial + 1


def test_direct_refresh_reads_blocks_and_edges_in_one_consistent_snapshot(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "refresh_consistent.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        root = conn_b.admit(
            _make_admission(conn_b, const_name="Stored.r0", family_id="fam", slot=0)
        )
        child_adm = _make_admission(
            conn_b,
            const_name="Stored.r1",
            family_id="fam",
            slot=1,
            dep_ids=(root.block_id,),
        )
        admitted_child: list[StoredBlock] = []

        assert conn_a.conn.in_transaction is False
        reloads_before = conn_a.reload_count
        with _schedule_before_sql(
            conn_a,
            "SELECT parent_id, child_id FROM edges",
            lambda: admitted_child.append(conn_b.admit(child_adm)),
        ) as sched:
            assert conn_a.refresh() is False

        assert sched.fired is True
        assert sched.in_transaction_when_fired is True
        assert conn_a.conn.in_transaction is False
        assert len(admitted_child) == 1
        child = admitted_child[0]
        assert conn_a.reload_count == reloads_before + 1

        assert conn_a.refresh() is False
        assert conn_a.conn.in_transaction is False
        assert conn_a.reload_count == reloads_before + 2
        assert conn_a.is_authorized([root.block_id, child.block_id], verify_olean_on_disk=True) is True
        assert conn_a.refresh() is True
        assert conn_a.conn.in_transaction is False
        assert conn_a.reload_count == reloads_before + 2


def test_direct_refresh_isolates_after_data_version_and_preserves_nested_tx(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "refresh_nested.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_a,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as conn_b,
    ):
        root = conn_b.admit(
            _make_admission(conn_b, const_name="Stored.n0", family_id="fam", slot=0)
        )
        child_adm = _make_admission(
            conn_b,
            const_name="Stored.n1",
            family_id="fam",
            slot=1,
            dep_ids=(root.block_id,),
        )
        admitted_child: list[StoredBlock] = []

        with _schedule_before_sql(
            conn_a,
            "SELECT * FROM blocks",
            lambda: admitted_child.append(conn_b.admit(child_adm)),
        ) as sched:
            assert conn_a.refresh() is False

        assert sched.fired is True
        assert sched.in_transaction_when_fired is True
        assert conn_a.conn.in_transaction is False
        child = admitted_child[0]
        assert child.block_id not in conn_a._blocks
        assert root.block_id in conn_a._blocks

        assert conn_a.refresh() is False
        assert conn_a.is_authorized([child.block_id], verify_olean_on_disk=True) is True

        conn_a.conn.execute("BEGIN")
        try:
            hits_before = conn_a.cache_hit_count
            assert conn_a.refresh() is True
            assert conn_a.conn.in_transaction is True
            assert conn_a.cache_hit_count == hits_before + 1
        finally:
            if conn_a.conn.in_transaction:
                conn_a.conn.execute("ROLLBACK")
        assert conn_a.conn.in_transaction is False
