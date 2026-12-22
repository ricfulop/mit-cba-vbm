"""Shared fixtures for VBM v9 read-only preview authorization tests."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

import vbm_v9
import vbm_v9.preview
from vbm_v9 import store as vbm_store
from vbm_v9.preview import BuildIdentity, ScopePolicy, SessionContext
from vbm_v9.protocol import resolve_sysroot

DEFAULT_LEAN36 = Path(
    os.environ.get("VBM_LEAN36_BIN", str(resolve_sysroot() / "bin" / "lean"))
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subprocess_python_env() -> dict[str, str]:
    """Environment preserving the active vbm_v9 and vbm_v9.preview import roots."""
    roots: list[str] = []
    for mod in (vbm_v9, vbm_v9.preview):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        p = Path(mod_file).resolve()
        root = str(p.parents[2] if mod is vbm_v9.preview else p.parents[1])
        if root not in roots:
            roots.append(root)
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        for entry in existing.split(os.pathsep):
            if entry and entry not in roots:
                roots.append(entry)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(roots)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def seed_synthetic_block(
    store: vbm_store.IncrementalVbmStore,
    *,
    const_name: str,
    family_id: str,
    slot: int,
    statement: str,
    proof: str,
    dep_ids: tuple[str, ...] = (),
    axioms: tuple[str, ...] = ("propext",),
    lean_commit: str = vbm_store.LEAN_COMMIT,
    recipe_extra: dict[str, object] | None = None,
) -> vbm_store.StoredBlock:
    """Create a deterministic synthetic .olean file and admit it into a disposable store."""
    recipe: dict[str, object] = {"proof": proof}
    if recipe_extra:
        recipe.update(recipe_extra)
    verdict = {"ok": True, "axioms": list(axioms)}
    text = f"{statement} := {proof}"
    bid = vbm_store.make_block_id(vbm_store.compute_content_hash(statement, text, dep_ids))
    olean_path = store.olean_path_for(bid)
    olean_path.parent.mkdir(parents=True, exist_ok=True)
    olean_path.write_bytes(
        f"SYNTHETIC-OLEAN:{bid}:{const_name}:{family_id}:{slot}:{proof}\n".encode("utf-8")
    )
    admission = vbm_store.BlockAdmission(
        const_name=const_name,
        family_id=family_id,
        slot=slot,
        statement=statement,
        block_id=bid,
        direct_dep_ids=dep_ids,
        verdict=verdict,
        recipe=recipe,
        olean_path=olean_path,
        olean_sha256=file_sha256(olean_path),
        lean_commit=lean_commit,
    )
    return store.admit(admission, verify_olean_on_disk=True)


@pytest.fixture
def default_build() -> BuildIdentity:
    return BuildIdentity(
        lean_commit=vbm_store.LEAN_COMMIT,
        toolchain="leanprover/lean4:v4.36.0",
        base_manifest_sha256="a" * 64,
        imported_builds=(("Init.Data.Nat.Dvd", "b" * 64),),
    )


@pytest.fixture
def default_context() -> SessionContext:
    return SessionContext(
        session_id="sess-pilot-01",
        recipient_id="paper-fresh-01",
        goal_type="m ≤ n",
        local_decls=(("hn", "0 < n"), ("hd", "m ∣ n")),
        local_instances=("instLENat",),
        options=(("pp.universes", "false"),),
        checkpoint_id="intro-0",
    )


@pytest.fixture
def default_policy() -> ScopePolicy:
    return ScopePolicy(family_id="pilot", max_slot=4)


@pytest.fixture
def disposable_chain(tmp_path: Path):
    """Disposable WAL store with a 3-hop chain A (slot 1) -> B (slot 2) -> C (slot 3)."""
    db_path = tmp_path / "vbm.sqlite"
    stored_dir = tmp_path / "stored"
    store = vbm_store.IncrementalVbmStore(db_path=db_path, stored_dir=stored_dir)
    a = seed_synthetic_block(
        store,
        const_name="Demo.rootBound",
        family_id="pilot",
        slot=1,
        statement="theorem Demo.rootBound {m n : Nat} (hn : 0 < n) (hd : m ∣ n) : m ≤ n",
        proof="Nat.le_of_dvd hn hd",
    )
    b = seed_synthetic_block(
        store,
        const_name="Demo.midStep",
        family_id="pilot",
        slot=2,
        statement="theorem Demo.midStep {m n : Nat} (hn : 0 < n) (hd : m ∣ n) : m ≤ n",
        proof="Demo.rootBound hn hd",
        dep_ids=(a.block_id,),
    )
    c = seed_synthetic_block(
        store,
        const_name="Demo.leafConsequence",
        family_id="pilot",
        slot=3,
        statement="theorem Demo.leafConsequence {m n : Nat} (hn : 0 < n) (hd : m ∣ n) : m ≤ n",
        proof="Demo.midStep hn hd",
        dep_ids=(b.block_id,),
    )
    try:
        yield {
            "db_path": db_path,
            "stored_dir": stored_dir,
            "store": store,
            "a": a,
            "b": b,
            "c": c,
        }
    finally:
        store.close()
