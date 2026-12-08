"""Lane 1: Typed Fast<->Slow Closed-Loop CLM Bridge (Ed25519 Receipts + W_inc Quarantine + Retraction).

Connects verified fast-loop execution receipts (`scripts/live_multitier.py` `ReceiptStore` with
real `ssh-keygen` Ed25519 SSHSIG signatures + `SQLiteBlockStore` / `BlockDAG` provenance and
`training_rows` exclusion) directly to pretrained `DualAnchorLoRALinear` slow-loop consolidation
(`clm/pretrained_slow_loop.py`).

Implements the shared Lane 1 contract (#14583 @chirp, #14747 @thrum, #14776 @tilde):
  - `ReceiptExample`: typed frozen record joining signed receipt + store node + quarantine window.
  - `harvest(window, required_tier)`: returns only active, signature-verified, SHA-256-verified,
    past-quarantine (`window >= quarantine_until`), tier-monotonic examples, calling
    `store.add_training_row(episode_id, node)`.
  - `purge_retracted(replay_pool, store)`: mutates provenance-tagged `replay_pool` in-place,
    removing any row whose node is no longer active or has `excluded = 1` in `training_rows`,
    and drops empty stage lists so replay sampling can never hit `IndexError`.
  - `to_stage_rows(examples)`: emits `scope_isolated` `{prompt, completion, episode_id, node, ...}`
    rows consumed directly by `run_dual_anchor_arm(..., stage_rows_fn=..., replay_store=...)`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from clm.schema import Block, Evidence, NodeKey, Tier, compute_content_hash, make_block_id
from clm.store import SQLiteBlockStore
from live_multitier import (  # type: ignore[import-not-found]
    RECEIPT_CHECKER,
    ReceiptStore,
    ensure_keys,
    receipt_payload,
    verify_receipts,
    verify_signature,
)


@dataclass(frozen=True)
class ReceiptExample:
    """Verified fast-loop execution example eligible for slow-loop consolidation after W_inc."""

    receipt_id: str  # Ed25519-signed SQLite receipt row seq (e.g. "rcpt:12")
    node: NodeKey  # SQLiteBlockStore (block_id, version)
    family: str
    tier: Tier
    prompt: str  # solver-format user turn
    trace: tuple[str, ...]  # scope-isolated assistant turn(s)
    artifact_sha256: str
    admitted_window: int
    quarantine_until: int
    episode_id: str = ""
    effective_tier: Tier = Tier.T2_CODE_TESTED
    row_id: int = -1  # training_rows.row_id assigned at harvest; the arm's provenance key (as str)


def route_key_to_family(route_key: str) -> str:
    """Map live_multitier route_key strings to canonical family labels (matches #14776)."""
    if route_key.startswith("poly|"):
        return "poly"
    if route_key.startswith("sum"):
        return "sum"
    if "parity" in route_key:
        return "parity"
    if "clamp" in route_key:
        return "clamp"
    if "|" in route_key:
        return route_key.split("|", 1)[0]
    return route_key


def _is_node_training_active(store: SQLiteBlockStore, episode_id: str, node: NodeKey) -> bool:
    """Return True iff `node` is active in `blocks` AND has no excluded `training_rows` entry."""
    blk = store.get_block(node[0], node[1])
    if blk is None or blk.status != "active":
        return False
    row = store.conn.execute(
        """
        SELECT COUNT(*) AS n_excl
        FROM training_rows
        WHERE block_id = ? AND block_version = ? AND excluded = 1
          AND (? = '' OR episode_id = ?)
        """,
        (node[0], int(node[1]), episode_id, episode_id),
    ).fetchone()
    if row is not None and int(row["n_excl"]) > 0:
        return False
    return True


def purge_retracted(replay_pool: list[list[Any]], store: SQLiteBlockStore) -> int:
    """LEGACY (closed_loop-owned pools only). Mutate `replay_pool` in-place, removing retracted/excluded rows
    and empty stage lists.

    Do NOT call this on run_dual_anchor_arm's replay pool: that pool is stage-indexed (un_merge purges
    replay_pool[s]) and dropping empty lists would shift indices. The arm purges through `row_filter`
    (`active_ids(store)`) and its own un-merge purge instead.

    Each replay entry is expected to be a 3-tuple `(episode_id, node, feature)` where
    `node: NodeKey = (block_id, version)`. Also tolerates dict entries carrying `episode_id`/`node`.
    Returns the exact number of dropped rows.
    """
    dropped = 0
    kept_stages: list[list[Any]] = []
    for stage_list in replay_pool:
        kept_rows: list[Any] = []
        for item in stage_list:
            if isinstance(item, tuple) and len(item) == 3:
                ep_id, node, _feat = item
            elif isinstance(item, dict) and "node" in item:
                ep_id = str(item.get("episode_id", ""))
                node = item["node"]
            else:
                kept_rows.append(item)
                continue
            if _is_node_training_active(store, ep_id, node):
                kept_rows.append(item)
            else:
                dropped += 1
        if kept_rows:
            kept_stages.append(kept_rows)
    replay_pool[:] = kept_stages
    return dropped


def assert_zero_retracted(
    stage_rows: list[dict[str, Any]],
    replay_pool: list[list[Any]],
    store: SQLiteBlockStore,
) -> None:
    """Hard guardrail: fail closed if any retracted/excluded row appears in stage batch or replay."""
    for row in stage_rows:
        if "row_id" in row and str(row["row_id"]) not in active_ids(store)([str(row["row_id"])]):
            raise AssertionError(f"Retracted or excluded row leaked into stage batch: row_id={row['row_id']}")
        node = row.get("node")
        if node is None:
            continue
        ep_id = str(row.get("episode_id", ""))
        if not _is_node_training_active(store, ep_id, node):
            raise AssertionError(f"Retracted or excluded row leaked into stage batch: ep={ep_id} node={node}")
    for stage_list in replay_pool:
        if not stage_list:
            raise AssertionError("Empty stage list remained in replay_pool after purge_retracted")
        for item in stage_list:
            if isinstance(item, tuple) and len(item) == 3:
                ep_id, node, _feat = item
                if not _is_node_training_active(store, ep_id, node):
                    raise AssertionError(f"Retracted or excluded row leaked into replay_pool: ep={ep_id} node={node}")


def to_stage_rows(examples: list[ReceiptExample]) -> list[dict[str, Any]]:
    """One trainer row per harvested example: {prompt, completion, row_id}.

    harvest() emits one ReceiptExample per scope-isolated sub-call, so `trace` normally has one turn;
    multi-turn traces are joined with newlines. `row_id` is the training_rows key that `active_ids`
    gates, so the arm's pre-stage purge and pre-merge audit see the store's retraction state.
    """
    return [
        {"prompt": ex.prompt, "completion": "\n".join(ex.trace), "row_id": str(ex.row_id)}
        for ex in examples
    ]


def active_ids(store: SQLiteBlockStore) -> Callable[[list[str]], set[str]]:
    """Return the `row_filter` for run_dual_anchor_arm: allow a row id iff its training row exists,
    is not excluded, and its block is `active`. Unknown or non-integer ids fail closed."""

    def _filter(ids: list[str]) -> set[str]:
        allowed: set[str] = set()
        for rid in ids:
            try:
                key = int(rid)
            except (TypeError, ValueError):
                continue
            row = store.conn.execute(
                "SELECT t.excluded, b.status FROM training_rows t JOIN blocks b "
                "ON b.id = t.block_id AND b.version = t.block_version WHERE t.row_id = ?",
                (key,),
            ).fetchone()
            if row is not None and int(row[0]) == 0 and row[1] == "active":
                allowed.add(str(rid))
        return allowed

    return _filter


class ClosedLoopBridge:
    """Stateful bridge joining Ed25519 `ReceiptStore` with `SQLiteBlockStore` & `BlockDAG`."""

    def __init__(
        self,
        receipt_db_path: Path,
        private_dir: Path,
        public_dir: Path,
        store: SQLiteBlockStore | None = None,
        w_inc: int = 1,
    ) -> None:
        self.receipt_db_path = Path(receipt_db_path)
        self.private_dir = Path(private_dir)
        self.public_dir = Path(public_dir)
        ensure_keys(self.private_dir, self.public_dir)
        self.receipts = ReceiptStore(self.receipt_db_path, self.private_dir)
        self.store = store if store is not None else SQLiteBlockStore(":memory:")
        self.w_inc = int(w_inc)
        self._step = 0
        # Metadata join table: receipt_seq -> {node, route_key, family, prompt, trace, admitted_window, quarantine_until, episode_id}
        self._records_by_seq: dict[int, dict[str, Any]] = {}
        self._node_to_route_key: dict[NodeKey, str] = {}
        self._route_key_to_node: dict[str, NodeKey] = {}
        self._harvested_seqs: set[int] = set()
        self._row_to_seq: dict[str, int] = {}
        self.unmerge_log: list[dict[str, Any]] = []
        self.retraction_events: list[dict[str, Any]] = []
        # Safety audit counters
        self.ssh_signature_failures = 0
        self.artifact_hash_failures = 0
        self.quarantined_skipped = 0
        self.tier_rejected = 0
        self.effective_tier_violations = 0

    def close(self) -> None:
        self.receipts.conn.close()

    def admit_skill(
        self,
        *,
        route_key: str,
        family: str,
        tier: Tier,
        artifact: str,
        prompt: str,
        trace: tuple[str, ...],
        admitted_window: int,
        depends_on: list[NodeKey] | None = None,
        quarantine_windows: int | None = None,
        episode_id: str | None = None,
    ) -> ReceiptExample:
        """Sign an Ed25519 receipt and commit a verified skill block with W_inc quarantine."""
        self._step += 1
        deps = list(depends_on or [])
        seq = self.receipts.commit(route_key, int(tier), artifact)
        if seq is None:
            raise ValueError(f"ReceiptStore rejected weaker commit for route_key={route_key} at tier={tier}")
        digest = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
        chash = compute_content_hash(f"{route_key}:seq{seq}:{prompt}", artifact, deps)
        bid = make_block_id(chash)
        ev = Evidence(
            tier=Tier(tier),
            checker=RECEIPT_CHECKER,
            checker_version="clm-closed-loop-v1",
            log_uri=f"receipt://{seq}",
            checked_at=f"window-{admitted_window}-step-{self._step}",
            reproducible_cmd="ssh-keygen -Y verify",
            axioms_used=(),
        )
        # Compute effective_tier via BlockDAG first to enforce strict monotonicity
        eff = self.store.dag.add_node((bid, 1), Tier(tier), deps, status="active")
        if eff < Tier(tier):
            self.effective_tier_violations += 1
        for dep in deps:
            dep_blk = self.store.get_block(dep[0], dep[1])
            if dep_blk is not None and eff < dep_blk.effective_tier:
                self.effective_tier_violations += 1

        q_until = admitted_window + (self.w_inc if quarantine_windows is None else int(quarantine_windows))
        ep_id = episode_id or f"ep_w{admitted_window}_s{seq}"
        meta = {
            "receipt_seq": seq,
            "route_key": route_key,
            "family": family,
            "admitted_window": admitted_window,
            "quarantine_until": q_until,
            "episode_id": ep_id,
            "artifact_sha256": digest,
        }
        cur = self.store.conn.cursor()
        cur.execute(
            """
            INSERT INTO blocks (
                id, version, name, kind, nl_claim, formal_statement, interface_json,
                artifact_uri, artifact_text, content_hash, evidence_json, depends_on_json,
                provenance_json, embedding_json, status, usage_count, tags_json,
                alignment_json, effective_tier, created_at_step
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bid,
                1,
                f"{family}_{seq}",
                "function",
                prompt,
                route_key,
                json.dumps({"route_key": route_key, "family": family}),
                f"receipt://{seq}",
                artifact,
                chash,
                json.dumps(
                    [
                        {
                            "tier": int(ev.tier),
                            "checker": ev.checker,
                            "checker_version": ev.checker_version,
                            "log_uri": ev.log_uri,
                            "checked_at": ev.checked_at,
                            "reproducible_cmd": ev.reproducible_cmd,
                            "axioms_used": [],
                        }
                    ]
                ),
                json.dumps([[d[0], int(d[1])] for d in deps]),
                json.dumps(meta),
                json.dumps([0.0, 0.0, 0.0, 0.0]),
                "active",
                0,
                json.dumps([family, route_key]),
                json.dumps({"receipt_seq": seq, "quarantine_until": q_until}),
                int(eff),
                self._step,
            ),
        )
        for dep in deps:
            cur.execute(
                "INSERT OR IGNORE INTO edges (dep_id, dep_version, child_id, child_version) VALUES (?, ?, ?, ?)",
                (dep[0], int(dep[1]), bid, 1),
            )
        self.store.conn.commit()

        node: NodeKey = (bid, 1)
        self._records_by_seq[seq] = {
            "node": node,
            "route_key": route_key,
            "family": family,
            "tier": Tier(tier),
            "effective_tier": eff,
            "prompt": prompt,
            "trace": tuple(trace),
            "artifact_sha256": digest,
            "admitted_window": admitted_window,
            "quarantine_until": q_until,
            "episode_id": ep_id,
        }
        self._node_to_route_key[node] = route_key
        self._route_key_to_node[route_key] = node
        return ReceiptExample(
            receipt_id=f"rcpt:{seq}",
            node=node,
            family=family,
            tier=Tier(tier),
            prompt=prompt,
            trace=tuple(trace),
            artifact_sha256=digest,
            admitted_window=admitted_window,
            quarantine_until=q_until,
            episode_id=ep_id,
            effective_tier=eff,
        )

    def retract_node(self, node: NodeKey, reason: str) -> dict[str, Any]:
        """Retract a skill in BOTH ReceiptStore (signed Ed25519 retraction) and SQLiteBlockStore DAG."""
        route_key = self._node_to_route_key.get(node)
        retract_seq = self.receipts.retract(route_key, reason) if route_key is not None else None
        report = self.store.dag.retract(node[0], reason=reason, store=self.store, version=node[1])
        return {
            "node": node,
            "route_key": route_key,
            "retract_seq": retract_seq,
            "retracted_nodes": list(report.retracted_nodes),
            "suspect_nodes": list(report.suspect_nodes),
            "excluded_training_rows": report.excluded_training_rows,
        }

    def verify_row_signature(self, seq: int) -> tuple[bool, str]:
        """Verify canonical payload, artifact SHA-256, and real ssh-keygen Ed25519 signature for `seq`."""
        row = self.receipts.conn.execute(
            """
            SELECT seq, kind, route_key, target_seq, tier, checker, artifact,
                   artifact_sha256, created_at, payload, signature
            FROM receipts WHERE seq = ?
            """,
            (seq,),
        ).fetchone()
        if row is None:
            return False, "missing_receipt"
        r_seq, kind, key, target, tier, checker, artifact, digest, created, payload, signature = row
        actual_digest = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
        if actual_digest != digest:
            self.artifact_hash_failures += 1
            return False, "artifact_sha256_mismatch"
        expected_payload = receipt_payload(r_seq, kind, key, target, tier, checker, digest, created)
        if payload != expected_payload:
            self.ssh_signature_failures += 1
            return False, "payload_mismatch"
        if not verify_signature(payload, signature, self.public_dir):
            self.ssh_signature_failures += 1
            return False, "ssh_signature_invalid"
        return True, "ok"

    def harvest(
        self,
        window: int,
        *,
        required_tier: Tier = Tier.T2_CODE_TESTED,
        only_unharvested: bool = False,
        verify_signatures: bool = True,
    ) -> list[ReceiptExample]:
        """Harvest active, signature-verified, past-quarantine receipt examples for `window`.

        Every harvested example is registered via `self.store.add_training_row(episode_id, node)`
        so subsequent retractions automatically mark `excluded = 1`.
        """
        self.receipts.reload()
        active_seqs = {seq for seq, _art in self.receipts.active.values()}
        out: list[ReceiptExample] = []

        for seq in sorted(active_seqs):
            if only_unharvested and seq in self._harvested_seqs:
                continue
            meta = self._records_by_seq.get(seq)
            if meta is None:
                continue
            node: NodeKey = meta["node"]
            blk = self.store.get_block(node[0], node[1])
            if blk is None or blk.status != "active":
                continue
            if blk.effective_tier < blk.tier:
                self.effective_tier_violations += 1
                continue
            if int(blk.effective_tier) > int(required_tier):
                self.tier_rejected += 1
                continue
            if window < int(meta["quarantine_until"]):
                self.quarantined_skipped += 1
                continue
            if verify_signatures:
                ok, _reason = self.verify_row_signature(seq)
                if not ok:
                    continue
            if not _is_node_training_active(self.store, meta["episode_id"], node):
                continue

            row_id = self.store.add_training_row(meta["episode_id"], node)
            self._row_to_seq[str(row_id)] = seq
            self._harvested_seqs.add(seq)
            out.append(
                ReceiptExample(
                    receipt_id=f"rcpt:{seq}",
                    node=node,
                    family=meta["family"],
                    tier=meta["tier"],
                    prompt=meta["prompt"],
                    trace=meta["trace"],
                    artifact_sha256=meta["artifact_sha256"],
                    admitted_window=meta["admitted_window"],
                    quarantine_until=meta["quarantine_until"],
                    episode_id=meta["episode_id"],
                    effective_tier=blk.effective_tier,
                    row_id=row_id,
                )
            )
        return out

    def arm_hooks(
        self,
        *,
        window_offset: int = 1,
        fast_loop_fn: Callable[[int], Any] | None = None,
        retract_events_fn: Callable[[int], Any] | None = None,
        generate_fn: Callable[[int], Any] | None = None,
        requeue_survivors: bool = True,
        required_tier: Tier = Tier.T2_CODE_TESTED,
    ) -> dict[str, Callable[..., Any]]:
        """Hooks for run_dual_anchor_arm(stage_rows_fn=..., row_filter=..., retract_fn=...).

        Ordering per stage t: [stage_rows_fn(t): harvest window t+offset -> rows] -> train -> pre-merge
        audit -> merge -> [retract_fn(t): run fast_loop_fn(t+offset+1) (admits/retracts happen HERE, at a
        boundary, never mid-stage) -> return every merged stage holding a now-disallowed row] -> exact
        un_merge of those stages. Whole-stage un-merge also removes that stage's surviving rows; with
        requeue_survivors they become harvestable again in the next window (re-synthesis policy).

        Preferred split (@thud #14917): `retract_events_fn(t)` runs ONLY the boundary retractions inside
        retract_fn(t) (before the arm un-merges), and `generate_fn(t)` runs the fast-loop window for stage t at
        the START of stage_rows_fn(t), i.e. AFTER any un-merge, so every fast-loop window is generated and scored
        with post-retraction weights. `fast_loop_fn` (legacy) runs both inside retract_fn, i.e. pre-un-merge.
        """
        row_filter = active_ids(self.store)
        stage_row_ids: dict[int, list[str]] = {}
        unmerged: set[int] = set()
        self.unmerge_log: list[dict[str, Any]] = []
        self.retraction_events: list[dict[str, Any]] = []

        def stage_rows_fn(stage_idx: int, _pair: tuple[int, int]) -> list[dict[str, Any]]:
            if generate_fn is not None:
                generate_fn(stage_idx)
            ex = self.harvest(stage_idx + window_offset, required_tier=required_tier, only_unharvested=True)
            rows = to_stage_rows(ex)
            stage_row_ids[stage_idx] = [r["row_id"] for r in rows]
            return rows

        def retract_fn(stage_idx: int, trained_ids_by_stage: dict[int, set[str]] | None = None) -> list[int]:
            if retract_events_fn is not None:
                retract_events_fn(stage_idx)
            if fast_loop_fn is not None:
                fast_loop_fn(stage_idx + window_offset + 1)
            out: list[int] = []
            event_bad: set[str] = set()
            requeued_total = 0
            stages = set(stage_row_ids) | set(trained_ids_by_stage or {})
            for s in sorted(stages):
                if s > stage_idx or s in unmerged:
                    continue
                own = stage_row_ids.get(s, [])
                # Rows that actually shaped stage s's update: sampled task + replay rows when the arm reports
                # them (delayed-retraction cascade, @thud #14853); otherwise the stage's own harvested rows.
                touched = sorted(trained_ids_by_stage[s]) if trained_ids_by_stage and s in trained_ids_by_stage else own
                if not touched:
                    continue
                allowed = row_filter(touched)
                bad = [i for i in touched if i not in allowed]
                if not bad:
                    continue
                own_set = set(own)
                out.append(s)
                unmerged.add(s)
                own_allowed = row_filter(own) if own else set()
                survivors = [i for i in own if i in own_allowed]
                requeued = 0
                if requeue_survivors:
                    for rid in survivors:
                        seq = self._row_to_seq.get(rid)
                        if seq is not None and seq in self._harvested_seqs:
                            self._harvested_seqs.discard(seq)
                            requeued += 1
                event_bad.update(bad)
                requeued_total += requeued
                self.unmerge_log.append({
                    "after_stage": stage_idx, "stage": s, "retracted_rows": len(bad),
                    "cause": "own" if any(b in own_set for b in bad) else "replay",
                    "survivor_rows": len(survivors), "requeued": requeued,
                })
            if out:
                # Cost readout (@thrum #14876): cascade size vs retraction latency (windows admit -> retract).
                retract_window = stage_idx + window_offset + 1
                harvest_stage = {rid: s for s, ids in stage_row_ids.items() for rid in ids}
                lat = []
                for rid in event_bad:
                    seq = self._row_to_seq.get(rid)
                    meta = self._records_by_seq.get(seq) if seq is not None else None
                    if meta is not None:
                        lat.append(retract_window - int(meta["admitted_window"]))
                first_stage = min((harvest_stage[r] for r in event_bad if r in harvest_stage), default=None)
                self.retraction_events.append({
                    "after_stage": stage_idx,
                    "retract_window": retract_window,
                    "revoked_rows_trained": len(event_bad),
                    "cascade_size": len(out),
                    "cascade_stages": list(out),
                    "stages_since_first_harvest": (stage_idx - first_stage) if first_stage is not None else None,
                    "latency_windows_min": min(lat) if lat else None,
                    "latency_windows_max": max(lat) if lat else None,
                    "requeued_rows": requeued_total,
                })
            return out

        return {"stage_rows_fn": stage_rows_fn, "row_filter": row_filter, "retract_fn": retract_fn}

    def audit_receipt_db(self) -> dict[str, Any]:
        """Run full cryptographic audit of all receipts in SQLite via live_multitier.verify_receipts."""
        return verify_receipts(self.receipt_db_path, self.public_dir)
