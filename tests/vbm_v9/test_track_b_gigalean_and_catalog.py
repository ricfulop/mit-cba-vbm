"""Track B unit and live integration tests for GigaLeanClient and TieredPublicCatalog."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

from vbm_v9 import (
    GigaLeanClient,
    GigaLeanOfflineError,
    PublicEntry,
    StaleSnapshotError,
    TieredPublicCatalog,
)

_RUN_NETWORK_TESTS = os.environ.get("VBM_RUN_NETWORK_TESTS", "").strip().lower() in (
    "1",
    "true",
    "yes",
)
_NETWORK_SKIP = pytest.mark.skipif(
    not _RUN_NETWORK_TESTS,
    reason="live api.gigalean.org tests are opt-in (set VBM_RUN_NETWORK_TESTS=1)",
)


# ---------------------------------------------------------------------------
# Unit tests (100% offline, deterministic)
# ---------------------------------------------------------------------------


def test_offline_mode_blocks_remote_gigalean_calls():
    with GigaLeanClient(offline=True) as client:
        assert client.user_agent == "vbm-v9-standard/0.1.0-dev.10"
        with pytest.raises(GigaLeanOfflineError):
            client.health()
        with pytest.raises(GigaLeanOfflineError):
            client.type_search('"Nat.add_comm"')
        with pytest.raises(GigaLeanOfflineError):
            client.get_decls_batch([("leanprover/lean4", "Nat.add_comm")])


def test_l0_catalog_zero_novelty_page_skip_and_held_isolation():
    entries = [
        PublicEntry(name=f"Nat.lem_{i}", statement=f"∀ n : Nat, n + {i} = {i} + n")
        for i in range(10)
    ]
    entries.append(PublicEntry(name="Nat.held_secret", statement="∀ n : Nat, n + 0 = n"))
    cat = TieredPublicCatalog(entries, mode="sealed_offline")

    # Held entry must NEVER be returned
    p0 = cat.search_local_page("Nat.held_secret", held=["Nat.held_secret"], page_size=6)
    assert all(e.name != "Nat.held_secret" for e in p0.entries)

    # Zero-novelty page skip: expose the entire first page of 6 -> next search skips page 0!
    cat.reset_session_cursors()
    first = cat.search_local_page("Nat.lem", held=["Nat.held_secret"], page_size=6)
    assert len(first.entries) == 6 and first.skipped_empty_pages == 0

    cat.reset_session_cursors()
    skipped = cat.search_local_page(
        "Nat.lem",
        exposed=[e.name for e in first.entries],
        held=["Nat.held_secret"],
        page_size=6,
    )
    assert skipped.skipped_empty_pages == 1
    assert len(skipped.entries) == 4
    assert set(e.name for e in skipped.entries).isdisjoint(e.name for e in first.entries)


def test_multi_name_exact_resolution_in_sealed_offline_mode():
    entries = [
        PublicEntry(name="Nat.add_comm", statement="∀ m n : Nat, m + n = n + m"),
        PublicEntry(name="Nat.mul_comm", statement="∀ m n : Nat, m * n = n * m"),
        PublicEntry(name="Nat.secret_held", statement="∀ n : Nat, n = n"),
    ]
    cat = TieredPublicCatalog(entries, mode="sealed_offline")
    got = cat.resolve_missing(
        ["Nat.add_comm", "Nat.mul_comm", "Nat.secret_held", "Nat.does_not_exist"],
        held=["Nat.secret_held"],
        allow_remote=True,
    )
    assert [e.name for e in got] == ["Nat.add_comm", "Nat.mul_comm"]
    assert all(e.source == "local_l0" and e.trust_tier == "T0_LOCAL_CATALOG" for e in got)


# ---------------------------------------------------------------------------
# Live Track B integration tests against api.gigalean.org (v1.2.0)
# ---------------------------------------------------------------------------


@pytest.mark.network
@_NETWORK_SKIP
def test_live_gigalean_health_snapshot_and_exclude_private():
    with GigaLeanClient(offline=False) as client:
        h = client.health()
        assert h.ok is True
        assert h.snapshot_id is not None and h.snapshot_id.startswith("snap-")

        res_priv_off = client.type_search(
            '"List.length_map"', repo="leanprover/lean4", exclude_private=False, limit=6
        )
        res_priv_on = client.type_search(
            '"List.length_map"', repo="leanprover/lean4", exclude_private=True, limit=6
        )
        assert res_priv_on.snapshot_id == h.snapshot_id
        assert len(res_priv_on.hits) >= 1
        assert res_priv_on.hits[0].name == "List.length_map"
        assert res_priv_on.hits[0].source_header != ""
        assert all(not hit.is_private for hit in res_priv_on.hits)
        # Private duplicate removed when exclude_private=True
        names_off = [x.name for x in res_priv_off.hits]
        names_on = [x.name for x in res_priv_on.hits]
        assert names_on.count("List.length_map") == 1
        assert names_off.count("List.length_map") >= 1


@pytest.mark.network
@_NETWORK_SKIP
def test_live_gigalean_batch_lookup_and_stale_snapshot_guard():
    with GigaLeanClient(offline=False) as client:
        h = client.health()
        wanted = [
            ("leanprover/lean4", "Nat.add_comm"),
            ("leanprover/lean4", "Nat.lt_of_le_of_lt"),
            ("leanprover/lean4", "List.map_append"),
            ("leanprover/lean4", "Bool.not_not"),
        ]
        res = client.get_decls_batch(wanted, snapshot_id=h.snapshot_id, exclude_private=True)
        assert res.snapshot_id == h.snapshot_id
        assert len(res.items) == 4
        assert all(it.found and it.source_header for it in res.items)

        # Fail-closed stale_snapshot check
        with pytest.raises(StaleSnapshotError):
            client.get_decls_batch(
                wanted[:1], snapshot_id="snap-0000000000000000", exclude_private=True
            )


@pytest.mark.network
@_NETWORK_SKIP
def test_live_gigalean_concurrent_w4_zero_locks():
    queries = ['"add_comm"', '"mul_comm"', '"length_append"', '"map_append"'] * 2
    with GigaLeanClient(offline=False) as client:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(
                    client.type_search, q, repo="leanprover/lean4", exclude_private=True, limit=4
                )
                for q in queries
            ]
            outs = [f.result() for f in futs]
        assert len(outs) == 8
        assert all(len(o.hits) >= 1 for o in outs)
        snaps = {o.snapshot_id for o in outs}
        assert len(snaps) == 1
        assert client.stats.rpc_count == 8


@pytest.mark.network
@_NETWORK_SKIP
def test_live_hybrid_catalog_held_filter_on_remote_discovery():
    with TieredPublicCatalog([], mode="hybrid_live") as cat:
        hits = cat.discover_gigalean(
            '"Nat.add_comm"',
            repo="leanprover/lean4",
            held=["Nat.add_comm"],
            limit=6,
        )
        assert all(e.name != "Nat.add_comm" for e in hits)
        hits_allowed = cat.discover_gigalean(
            '"Nat.add_comm"', repo="leanprover/lean4", held=[], limit=6
        )
        assert any(
            e.name == "Nat.add_comm"
            and e.source == "gigalean_l1"
            and e.trust_tier == "T5_GIGALEAN_HINT"
            for e in hits_allowed
        )
