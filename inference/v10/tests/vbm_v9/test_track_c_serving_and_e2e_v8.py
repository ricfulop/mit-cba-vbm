"""Track C serving unit tests and full end-to-end VBM v8 (Tracks A + B + C) integration test."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

from vbm_v9 import (
    DEFAULT_SPARK_PROFILE,
    LEAN_COMMIT,
    QWEN35_MAMBA_PAGE_TOKENS,
    IncrementalVbmStore,
    ParallelDelegateRunner,
    PublicEntry,
    TelemetryWriter,
    TieredPublicCatalog,
    VbmLeanVerifierPool,
    VbmV9Controller,
    align_prefix_tokens,
    compute_manifest_sha256,
    extract_tactic_proof,
    get_serving_profile,
    resolve_bin_dir,
    resolve_sysroot,
    validate_telemetry,
)

SYSROOT = resolve_sysroot()
BIN_DIR = resolve_bin_dir()
LEAN_BIN = SYSROOT / "bin" / "lean"
_REQUIRED_BINS = (
    BIN_DIR / "vbm-probe-daemon",
    BIN_DIR / "vbm-audit-daemon",
    BIN_DIR / "vbm-recheck",
    LEAN_BIN,
)
_BINS_AVAILABLE = all(p.is_file() for p in _REQUIRED_BINS)
_RUN_NETWORK_TESTS = os.environ.get("VBM_RUN_NETWORK_TESTS", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


# ---------------------------------------------------------------------------
# Track C Serving Unit Tests
# ---------------------------------------------------------------------------


def test_default_spark_profile_is_fp8_per_channel_pc():
    prof = get_serving_profile()
    assert prof.name == DEFAULT_SPARK_PROFILE == "spark_fp8_per_channel"
    assert prof.quantization == "fp8_per_channel"
    assert prof.enforce_eager is False
    assert prof.enable_prefix_caching is True
    assert prof.gpu_memory_utilization == pytest.approx(0.85)
    assert prof.max_num_batched_tokens == 8192
    assert prof.mamba_page_tokens == 832

    argv = prof.vllm_args("/models/RLM-27B", port=9001)
    assert "--quantization" in argv and "fp8_per_channel" in argv
    assert "--enable-prefix-caching" in argv
    assert "--enforce-eager" not in argv
    assert len(prof.profile_sha256()) == 64


def test_align_prefix_tokens_to_qwen35_832_page():
    raw = list(range(3072))
    aligned = align_prefix_tokens(raw, pad_token_id=0)
    assert len(aligned) % QWEN35_MAMBA_PAGE_TOKENS == 0
    assert len(aligned) == 4 * 832  # 3328
    assert aligned[:3072] == raw
    # Already aligned stays unchanged
    assert len(align_prefix_tokens(aligned, pad_token_id=0)) == len(aligned)


def test_extract_tactic_proof_dedent_regression_t09():
    # Exact Track C Rung 3 output shape that failed without dedent
    model_reply = (
        "```lean\n"
        "theorem t09 : True := by\n"
        "  rw [Nat.add_mul]\n"
        "  exact ⟨stored_p1 P x y z t ht h, stored_p2 P x y z t ht h, stored_p3 P x y z t ht h⟩\n"
        "```"
    )
    tactic = extract_tactic_proof(model_reply)
    lines = tactic.splitlines()
    assert lines[0] == "rw [Nat.add_mul]"
    assert lines[1].startswith("exact ")  # zero stray leading indentation!


def test_parallel_delegate_runner_concurrency_and_error_isolation():
    runner = ParallelDelegateRunner(max_siblings=4, call_timeout_s=5.0)
    t0 = time.monotonic()

    def worker(x: int) -> int:
        time.sleep(0.05)
        if x == 2:
            raise ValueError("synthetic child failure")
        return x * 10

    res = runner.run_siblings([0, 1, 2, 3], worker)
    wall = time.monotonic() - t0
    assert wall < 0.18  # ran concurrently, not 0.20s serial
    assert [r.ok for r in res] == [True, True, False, True]
    assert res[0].value == 0 and res[3].value == 30
    assert "ValueError" in (res[2].error or "")


# ---------------------------------------------------------------------------
# Full End-to-End VBM v8 Integration Test (Track A + Track B Live + Track C)
# ---------------------------------------------------------------------------


_E2E_LEAN = """\
import Init
namespace V8E2E
theorem leaf_comm : ∀ m n : Nat, m + n = n + m := Nat.add_comm
theorem leaf_strict : ∀ {n m : Nat}, n < m → n + 1 < m + 1 := fun {_ _} h => Nat.succ_lt_succ h
theorem leaf_weak : ∀ {n m : Nat}, n ≤ m → n + 1 ≤ m + 1 := fun {_ _} h => Nat.succ_le_succ h
theorem goal_chain : ∀ {i j k : Nat}, i < j → j ≤ k → i + 1 < k + 1 :=
  fun {_ _ _} h0 h1 => Nat.lt_of_lt_of_le (Nat.succ_lt_succ h0) (Nat.succ_le_succ h1)
end V8E2E
"""


def _compile_e2e_fixture(tmp_path: Path) -> tuple[Path, list[Path], str]:
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    src = fixture_dir / "V8E2E.lean"
    src.write_text(_E2E_LEAN, encoding="utf-8")
    env = {
        "PATH": f"{SYSROOT / 'bin'}:{os.defpath}",
        "HOME": str(Path.home()),
        "LEAN_SYSROOT": str(SYSROOT),
        "LEAN_PATH": str(fixture_dir),
        "LEAN_NUM_THREADS": "1",
    }
    subprocess.run(
        [str(LEAN_BIN), "-o", str(fixture_dir / "V8E2E.olean"), str(src)],
        cwd=fixture_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    stored_dir = tmp_path / "stored"
    lean_paths = [stored_dir, fixture_dir, SYSROOT / "lib" / "lean"]
    manifest_sha = compute_manifest_sha256(lean_paths, ["Init", "V8E2E"])
    return fixture_dir, lean_paths, manifest_sha


@pytest.mark.skipif(
    not _BINS_AVAILABLE,
    reason=f"Native E2E test requires Lean binaries in {BIN_DIR} and Lean 4.37.1 at {LEAN_BIN}",
)
def test_full_v9_offline_end_to_end_tracks_a_b_c(tmp_path):
    """Offline native E2E: sealed L0 catalog -> Track A T0 daemons -> VbmV9Controller ->
    IncrementalVbmStore -> cascading withdrawal -> offline -t0 vbm-recheck -> telemetry audit.
    """
    fixture_dir, lean_paths, manifest_sha = _compile_e2e_fixture(tmp_path)
    stored_dir = tmp_path / "stored"
    held = ["V8E2E.leaf_comm", "V8E2E.leaf_strict", "V8E2E.leaf_weak", "V8E2E.goal_chain"]
    telem_file = tmp_path / "v9_offline_e2e_telemetry.jsonl"
    local_l0 = [
        PublicEntry(name="Nat.succ_lt_succ", statement="n < m → n + 1 < m + 1"),
        PublicEntry(name="Nat.succ_le_succ", statement="n ≤ m → n + 1 ≤ m + 1"),
        PublicEntry(name="Nat.lt_of_lt_of_le", statement="i < j → j ≤ k → i < k"),
    ]

    with (
        IncrementalVbmStore(tmp_path / "v9.db", stored_dir, receipt_key=os.urandom(32)) as store,
        VbmLeanVerifierPool(
            elab_mod="V8E2E",
            kernel_base_mods=["Init"],
            manifest_sha256=manifest_sha,
            lean_paths=lean_paths,
            bin_dir=BIN_DIR,
            sysroot=SYSROOT,
            lean_commit=LEAN_COMMIT,
            cwd=fixture_dir,
        ) as pool,
        TieredPublicCatalog(local_l0, mode="sealed_offline") as catalog,
    ):
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        ctrl = VbmV9Controller(
            pool=pool,
            store=store,
            catalog=catalog,
            serving_profile=DEFAULT_SPARK_PROFILE,
            telemetry_writer=TelemetryWriter(telem_file),
        )

        resolved = ctrl.resolve_missing_public(
            ["Nat.succ_lt_succ", "Nat.succ_le_succ", "Nat.lt_of_lt_of_le"],
            held=held,
            allow_remote=True,
        )
        assert {e.name for e in resolved} == {
            "Nat.succ_lt_succ",
            "Nat.succ_le_succ",
            "Nat.lt_of_lt_of_le",
        }
        assert all(e.source == "local_l0" for e in resolved)

        s1 = ctrl.prove_and_admit(
            raw="V8E2E.leaf_strict",
            ident="Stored.strictSucc",
            family_id="e2e",
            slot=0,
            statement="∀ {n m : Nat}, n < m → n + 1 < m + 1",
            base_import="Init",
            visible_names=[],
            held=held,
            allowed_public=["Nat.succ_lt_succ"],
            candidate_scripts=["(intro n m h; exact Nat.succ_lt_succ h)"],
            include_quick_tactics=False,
        )
        s2 = ctrl.prove_and_admit(
            raw="V8E2E.leaf_weak",
            ident="Stored.weakSucc",
            family_id="e2e",
            slot=1,
            statement="∀ {n m : Nat}, n ≤ m → n + 1 ≤ m + 1",
            base_import="Init",
            visible_names=[],
            held=held,
            allowed_public=["Nat.succ_le_succ"],
            candidate_scripts=["(intro n m h; exact Nat.succ_le_succ h)"],
            include_quick_tactics=False,
        )
        assert s1.ok and s2.ok

        client_out = ctrl.prove_and_admit(
            raw="V8E2E.goal_chain",
            ident="Stored.clientChain",
            family_id="e2e",
            slot=2,
            statement="∀ {i j k : Nat}, i < j → j ≤ k → i + 1 < k + 1",
            base_import="Init",
            visible_names=["Stored.strictSucc", "Stored.weakSucc"],
            held=held,
            allowed_public=["Nat.lt_of_lt_of_le"],
            candidate_scripts=[
                "(intro v0 v1 v2 h0 h1; exact Nat.lt_of_lt_of_le (Stored.strictSucc h0) (Stored.weakSucc h1))"
            ],
            include_quick_tactics=True,
        )
        assert client_out.ok and client_out.block is not None
        assert client_out.block.verdict["deps"] == ["Stored.strictSucc", "Stored.weakSucc"]
        assert client_out.block.verdict["axioms"] == []
        assert validate_telemetry(client_out.telemetry) == []

        st = ctrl.status(family_id="e2e")
        assert st.serving_profile == "spark_fp8_per_channel"
        assert st.probe_daemon_running and st.audit_daemon_running
        assert st.active_private_blocks == 3
        assert st.gigalean_stats == {"rpc_count": 0, "mode": "sealed_offline"}

        wd = ctrl.withdraw("Stored.strictSucc", family_id="e2e")
        assert set(wd.retired_const_names) == {"Stored.strictSucc", "Stored.clientChain"}

        off = ctrl.offline_recheck(family_id="e2e", held=held)
        assert off["ok"] is True
        assert set(off["absent"]) == {"Stored.strictSucc", "Stored.clientChain"}
        assert [r["key"] for r in off["results"]] == ["Stored.weakSucc"]


@pytest.mark.network
@pytest.mark.skipif(
    not _RUN_NETWORK_TESTS,
    reason="live api.gigalean.org E2E test is opt-in (set VBM_RUN_NETWORK_TESTS=1)",
)
@pytest.mark.skipif(
    not _BINS_AVAILABLE,
    reason=f"Native E2E test requires Lean binaries in {BIN_DIR} and Lean 4.37.1 at {LEAN_BIN}",
)
def test_full_v8_end_to_end_tracks_a_b_c(tmp_path):
    """End-to-end: Live GigaLean discovery -> TieredPublicCatalog -> Track A T0 daemons ->
    IncrementalVbmStore -> cascading withdrawal -> offline -t0 vbm-recheck -> telemetry audit.
    """
    fixture_dir, lean_paths, manifest_sha = _compile_e2e_fixture(tmp_path)
    stored_dir = tmp_path / "stored"
    held = ["V8E2E.leaf_comm", "V8E2E.leaf_strict", "V8E2E.leaf_weak", "V8E2E.goal_chain"]
    telem_file = tmp_path / "v8_e2e_telemetry.jsonl"

    # Seed L0 with a minimal local entry and let L1 live GigaLean resolve Nat.lt_of_lt_of_le!
    local_l0 = [PublicEntry(name="Nat.succ_lt_succ", statement="n < m → n + 1 < m + 1")]

    with (
        IncrementalVbmStore(tmp_path / "v8.db", stored_dir, receipt_key=os.urandom(32)) as store,
        VbmLeanVerifierPool(
            elab_mod="V8E2E",
            kernel_base_mods=["Init"],
            manifest_sha256=manifest_sha,
            lean_paths=lean_paths,
            bin_dir=BIN_DIR,
            sysroot=SYSROOT,
            lean_commit=LEAN_COMMIT,
            cwd=fixture_dir,
        ) as pool,
        TieredPublicCatalog(local_l0, mode="hybrid_live") as catalog,
    ):
        ph, ah = pool.health_check()
        assert ph.ok and ah.ok
        ctrl = VbmV9Controller(
            pool=pool,
            store=store,
            catalog=catalog,
            serving_profile=DEFAULT_SPARK_PROFILE,
            telemetry_writer=TelemetryWriter(telem_file),
        )

        # 1. Track B live GigaLean batch resolution for missing connector theorem
        resolved = ctrl.resolve_missing_public(
            ["Nat.succ_lt_succ", "Nat.succ_le_succ", "Nat.lt_of_lt_of_le"],
            held=held,
            allow_remote=True,
        )
        names = {e.name for e in resolved}
        assert {"Nat.succ_lt_succ", "Nat.succ_le_succ", "Nat.lt_of_lt_of_le"} <= names
        # Nat.succ_lt_succ came from L0; Nat.lt_of_lt_of_le came from live GigaLean L1 (T5 hint)
        by_n = {e.name: e for e in resolved}
        assert by_n["Nat.succ_lt_succ"].source == "local_l0"
        assert by_n["Nat.lt_of_lt_of_le"].source == "gigalean_l1"
        assert by_n["Nat.lt_of_lt_of_le"].trust_tier == "T5_GIGALEAN_HINT"

        # 2. Track A T0 admission of 2 private blocks + 1 composed client citing GigaLean-discovered connector
        s1 = ctrl.prove_and_admit(
            raw="V8E2E.leaf_strict",
            ident="Stored.strictSucc",
            family_id="e2e",
            slot=0,
            statement="∀ {n m : Nat}, n < m → n + 1 < m + 1",
            base_import="Init",
            visible_names=[],
            held=held,
            allowed_public=["Nat.succ_lt_succ"],
            candidate_scripts=["(intro n m h; exact Nat.succ_lt_succ h)"],
            include_quick_tactics=False,
        )
        s2 = ctrl.prove_and_admit(
            raw="V8E2E.leaf_weak",
            ident="Stored.weakSucc",
            family_id="e2e",
            slot=1,
            statement="∀ {n m : Nat}, n ≤ m → n + 1 ≤ m + 1",
            base_import="Init",
            visible_names=[],
            held=held,
            allowed_public=["Nat.succ_le_succ"],
            candidate_scripts=["(intro n m h; exact Nat.succ_le_succ h)"],
            include_quick_tactics=False,
        )
        assert s1.ok and s2.ok

        client_out = ctrl.prove_and_admit(
            raw="V8E2E.goal_chain",
            ident="Stored.clientChain",
            family_id="e2e",
            slot=2,
            statement="∀ {i j k : Nat}, i < j → j ≤ k → i + 1 < k + 1",
            base_import="Init",
            visible_names=["Stored.strictSucc", "Stored.weakSucc"],
            held=held,
            allowed_public=["Nat.lt_of_lt_of_le"],
            candidate_scripts=[
                "(intro v0 v1 v2 h0 h1; exact Nat.lt_of_lt_of_le (Stored.strictSucc h0) (Stored.weakSucc h1))"
            ],
            include_quick_tactics=True,
        )
        assert client_out.ok and client_out.block is not None
        assert client_out.block.verdict["deps"] == ["Stored.strictSucc", "Stored.weakSucc"]
        assert client_out.block.verdict["axioms"] == []
        assert validate_telemetry(client_out.telemetry) == []

        # 3. Verify unified status reflects all 3 tracks
        st = ctrl.status(family_id="e2e")
        assert st.serving_profile == "spark_fp8_per_channel"
        assert st.probe_daemon_running and st.audit_daemon_running
        assert st.active_private_blocks == 3
        assert st.gigalean_stats["rpc_count"] >= 1
        assert st.gigalean_stats["last_snapshot_id"].startswith("snap-")

        # 4. Instant cascading withdrawal of Stored.strictSucc retires clientChain with 0 surviving rebuilds
        wd = ctrl.withdraw("Stored.strictSucc", family_id="e2e")
        assert set(wd.retired_const_names) == {"Stored.strictSucc", "Stored.clientChain"}

        # 5. Independent offline -t0 vbm-recheck over surviving block + absent checks
        off = ctrl.offline_recheck(family_id="e2e", held=held)
        assert off["ok"] is True
        assert set(off["absent"]) == {"Stored.strictSucc", "Stored.clientChain"}
        assert [r["key"] for r in off["results"]] == ["Stored.weakSucc"]
