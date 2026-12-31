"""Tests for statement-specification alignment, name-invariant reuse, capacity-floor
monitoring, evaluation rigor (dual-scope, multi-run, anonymization, contamination),
toolchain drift cascade retraction, and local-first authoritative proof state.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

from vbm_v9 import (
    DEFAULT_LEAN_TOOLCHAIN,
    HOSTED_REGISTRY_POLICY,
    LEAN_COMMIT,
    BlockAdmission,
    CapacityFloorMonitor,
    IncrementalVbmStore,
    TurboLeanGate,
    TurnProgressSample,
    anonymize_block_names,
    audit_contamination_risk,
    audit_statement_alignment,
    compare_named_vs_anonymized,
    compute_content_hash,
    estimate_goal_complexity,
    export_authoritative_repo,
    extract_structural_signature,
    find_turbo_lean_binary,
    generate_fresh_symbol_variant,
    import_hosted_bundle_as_untrusted,
    make_block_id,
    mod_name_for_block_id,
    multi_run_comparison,
    rank_preview_statements,
    recheck_local_repo,
    summarize_dual_scope_eval,
)
from vbm_v9.cli import main as cli_main


def _make_stub_olean(store: IncrementalVbmStore, bid: str, tag: str) -> tuple[Path, str]:
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = f"stub-olean:{bid}:{tag}".encode("utf-8")
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. Statement-Specification Alignment & TurboLeanGate.spec_card
# ---------------------------------------------------------------------------


def test_pure_python_spec_alignment_and_informal_checks() -> None:
    vac = audit_statement_alignment(
        "theorem bad_vac (n : Nat) (h : n < 0) : n = 5 := by omega",
        informal_statement="For every positive real n, n = 5.",
    )
    assert vac.ok is False
    assert vac.alignment_status == "high_risk"
    assert any(f["code"] == "vacuous_hypothesis" for f in vac.findings)
    assert vac.informal_alignment["aligned"] is False
    assert vac.informal_alignment["mismatch_count"] >= 2
    assert "derivability" in vac.verification_scope.lower()
    assert vac.unchecked_boundaries

    sub = audit_statement_alignment("theorem trunc_sub (a b : Nat) : a - b + b = a := by omega")
    assert any(f["code"] == "nat_truncated_subtraction" for f in sub.findings)

    ok_rep = audit_statement_alignment(
        "theorem add_comm_clean (a b : Nat) : a + b = b + a := Nat.add_comm a b",
        informal_statement="For all natural numbers a and b, a + b = b + a.",
    )
    assert ok_rep.ok is True
    assert ok_rep.alignment_status == "aligned_no_flags"


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_turbo_lean_spec_card_and_merged_alignment() -> None:
    gate = TurboLeanGate()
    src = "theorem add_zero_sc (n : Nat) : n + 0 = n := Nat.add_zero n\n"
    card = gate.spec_card(src)
    assert card.available is True
    assert card.audit_ok is True
    assert card.hygiene_clean is True
    assert card.cards
    assert card.cards[0]["assessment"] == "non_vacuous_and_tight"
    merged = audit_statement_alignment(src, spec_card=card.to_dict())
    assert merged.ok is True
    assert merged.spec_card is not None


# ---------------------------------------------------------------------------
# 2. Name-Invariant Structural Reuse & Capacity-Floor Monitoring
# ---------------------------------------------------------------------------


def test_name_invariant_ranking_matches_under_anonymization() -> None:
    goal = "∀ (a b c : Nat), (a + b) * c = a * c + b * c"
    named_blocks = [
        {
            "candidate": "Stored.right_distrib_mul_add_helper",
            "statement": "theorem right_distrib_mul_add_helper (x y z : Nat) : (x + y) * z = x * z + y * z",
        },
        {
            "candidate": "Stored.list_append_length_unrelated",
            "statement": "theorem list_append_length_unrelated (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length",
        },
        {
            "candidate": "Stored.nat_mul_add_step",
            "statement": "theorem nat_mul_add_step (p q r : Nat) : p * (q + r) = p * q + p * r",
        },
    ]
    anon_blocks, opaque_to_orig = anonymize_block_names(named_blocks)
    orig_to_opaque = {orig: opaque for opaque, orig in opaque_to_orig.items()}
    assert len(opaque_to_orig) == 3
    assert all(b["candidate"].startswith("Stored.B_") for b in anon_blocks)

    ranked_named = rank_preview_statements(goal, named_blocks, top_k=3, name_invariant=True)
    ranked_anon = rank_preview_statements(goal, anon_blocks, top_k=3, name_invariant=True)

    # Identical structural scores and order despite complete identifier anonymization!
    assert [orig_to_opaque[item.candidate] for item in ranked_named] == [
        item.candidate for item in ranked_anon
    ]
    assert [item.structural_score for item in ranked_named] == [
        item.structural_score for item in ranked_anon
    ]
    assert ranked_anon[0].candidate != orig_to_opaque["Stored.list_append_length_unrelated"]
    assert "rw" in ranked_anon[0].rewrite_hint or "=" in ranked_anon[0].rewrite_hint

    sig1 = extract_structural_signature("theorem f (a b : Nat) : a + b = b + a")
    sig2 = extract_structural_signature("theorem g (u v : Nat) : u + v = v + u")
    assert sig1.alpha_skeleton == sig2.alpha_skeleton
    assert sig1.relation == "eq"


def test_capacity_floor_monitor_detects_frontier_floor_vs_progress() -> None:
    hard_goal = (
        "∀ (G : Type*) [Group G] (H K : Subgroup G) (f : G →* G) (x y z : G), "
        "∃ w, f (x * y) = w ∧ w ∈ H ⊔ K ∧ (x ∈ H → y ∈ K → z * w = w * z)"
    )
    comp = estimate_goal_complexity(hard_goal)
    assert comp >= 20.0

    # 1) Small model below capacity floor (0 prefix, high error, library blocks unused)
    mon_floor = CapacityFloorMonitor(min_turns_for_escalation=2)
    mon_floor.record(
        TurnProgressSample(
            turn=1,
            prefix_depth=0,
            open_goals=4,
            error_rate=1.0,
            blocks_retrieved=5,
            blocks_referenced=0,
            goal_complexity=comp,
        )
    )
    dec_floor = mon_floor.record(
        TurnProgressSample(
            turn=2,
            prefix_depth=0,
            open_goals=4,
            error_rate=1.0,
            blocks_retrieved=5,
            blocks_referenced=0,
            goal_complexity=comp,
        )
    )
    assert dec_floor.action == "escalate_model"
    assert dec_floor.below_capacity_floor is True
    assert dec_floor.library_rescue_unlikely is True

    # 2) Model making genuine prefix progress -> continue
    mon_prog = CapacityFloorMonitor(min_turns_for_escalation=2)
    mon_prog.record(
        TurnProgressSample(
            turn=1,
            prefix_depth=2,
            open_goals=3,
            error_rate=0.5,
            blocks_retrieved=3,
            blocks_referenced=1,
            goal_complexity=25.0,
        )
    )
    dec_prog = mon_prog.record(
        TurnProgressSample(
            turn=2,
            prefix_depth=4,
            open_goals=1,
            error_rate=0.25,
            blocks_retrieved=3,
            blocks_referenced=2,
            goal_complexity=25.0,
        )
    )
    assert dec_prog.action == "continue"
    assert dec_prog.below_capacity_floor is False


# ---------------------------------------------------------------------------
# 3. Evaluation Rigor: Dual Scope, Multi-Run, Anonymization & Contamination
# ---------------------------------------------------------------------------


def test_eval_protocol_dual_scope_multirun_anonymization_and_contamination() -> None:
    # Dual-scope evaluation: conditional reuse_possible vs unconditional arbitrary_unselected
    records = [
        {"target_id": "t1", "scope": "reuse_possible", "baseline_solved": False, "vbm_solved": True, "baseline_tokens": 1000, "vbm_tokens": 1200},
        {"target_id": "t2", "scope": "reuse_possible", "baseline_solved": False, "vbm_solved": True, "baseline_tokens": 1000, "vbm_tokens": 1100},
        {"target_id": "t3", "scope": "reuse_possible", "baseline_solved": True, "vbm_solved": True, "baseline_tokens": 900, "vbm_tokens": 950},
        {"target_id": "u1", "scope": "arbitrary_unselected", "baseline_solved": True, "vbm_solved": True, "baseline_tokens": 800, "vbm_tokens": 900},
        {"target_id": "u2", "scope": "arbitrary_unselected", "baseline_solved": False, "vbm_solved": False, "baseline_tokens": 1500, "vbm_tokens": 1700},
    ]
    dual = summarize_dual_scope_eval(records, seed=42)
    assert dual["conditional_reuse_possible"]["n_targets"] == 3
    assert dual["unconditional_arbitrary"]["n_targets"] == 2
    assert dual["conditional_reuse_possible"]["delta_pp"] > dual["unconditional_arbitrary"]["delta_pp"]
    assert dual["has_unselected_control"] is True

    # Missing unselected arm triggers explicit caveat
    only_reuse = summarize_dual_scope_eval(records[:3], seed=42)
    assert only_reuse["has_unselected_control"] is False
    assert any("conditional reuse" in c.lower() for c in only_reuse["scope_caveats"])

    # Single-run comparison emits single_run_warning; multi-run computes pass@k and variance
    single = multi_run_comparison([[1, 0, 0, 0]], [[1, 1, 1, 0]], k_values=(1,), seed=7)
    assert single["single_run_warning"] is True
    assert single["warnings"]

    multi = multi_run_comparison(
        [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 0, 1, 0]],
        k_values=(1, 3),
        seed=7,
    )
    assert multi["single_run_warning"] is False
    assert multi["n_runs"] == 3
    assert multi["treatment"]["pass@3"] >= multi["treatment"]["pass@1"]
    assert "majority_mcnemar_p" in multi["paired_test"]

    # Named vs anonymized name-reliance measurement
    anon_cmp = compare_named_vs_anonymized([1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], seed=1)
    assert anon_cmp["name_dependence_pp"] == pytest.approx(33.33, abs=0.1)

    # Contamination risk + fresh symbol variant generation
    ref = "theorem mathlib_add_comm (a b : Nat) : a + b = b + a"
    contam = audit_contamination_risk(
        ref,
        reference_corpus=[ref],
        source_date_iso="2024-06-01",
        model_cutoff_iso="2026-01-01",
    )
    assert contam["provenance_status"] == "high_overlap_flagged"
    assert contam["max_ngram_containment"] == pytest.approx(1.0)
    assert contam["fresh_symbol_control_recommended"] is True

    variant = generate_fresh_symbol_variant(ref, seed=123)
    assert variant["variant"] != ref
    assert "fresh_target_" in variant["variant"]
    assert "mathlib_add_comm" not in variant["variant"]


# ---------------------------------------------------------------------------
# 4. Store Toolchain Drift Cascade & Local-First Authoritative Repo Recheck
# ---------------------------------------------------------------------------


def test_store_toolchain_drift_and_local_repo_export_import_recheck(tmp_path: Path) -> None:
    store = IncrementalVbmStore(tmp_path / "store.db", tmp_path / "store_root")
    try:
        # Admit a valid 4.37.1 root block + a stale 4.36.0 block + a 4.37.1 dependent on the 4.36.0 block
        b_good = make_block_id(compute_content_hash("add_zero_ok", "good_437_seed", ()))
        p_good, s_good = _make_stub_olean(store, b_good, "good")
        store.admit(
            BlockAdmission(
                const_name="Stored.add_zero_ok",
                family_id="demo",
                slot=0,
                statement="theorem Stored.add_zero_ok (n : Nat) : n + 0 = n",
                verdict={"ok": True, "axioms": []},
                recipe={
                    "lean_toolchain": DEFAULT_LEAN_TOOLCHAIN,
                    "lean_code": "theorem add_zero_ok (n : Nat) : n + 0 = n := Nat.add_zero n",
                },
                olean_path=p_good,
                olean_sha256=s_good,
                block_id=b_good,
                mod_name=mod_name_for_block_id(b_good),
                lean_commit=LEAN_COMMIT,
            )
        )

        b_old = make_block_id(compute_content_hash("old_lemma_436", "old_436_seed", ()))
        p_old, s_old = _make_stub_olean(store, b_old, "old")
        store.admit(
            BlockAdmission(
                const_name="Stored.old_lemma_436",
                family_id="demo",
                slot=1,
                statement="theorem Stored.old_lemma_436 (a b : Nat) : a + b = b + a",
                verdict={"ok": True, "axioms": []},
                recipe={
                    "lean_toolchain": "leanprover/lean4:v4.36.0",
                    "lean_code": "theorem old_lemma_436 (a b : Nat) : a + b = b + a := Nat.add_comm a b",
                },
                olean_path=p_old,
                olean_sha256=s_old,
                block_id=b_old,
                mod_name=mod_name_for_block_id(b_old),
                lean_commit=LEAN_COMMIT,
            )
        )

        b_dep = make_block_id(compute_content_hash("dep_on_old", "dep_on_436_seed", (b_old,)))
        p_dep, s_dep = _make_stub_olean(store, b_dep, "dep")
        store.admit(
            BlockAdmission(
                const_name="Stored.dep_on_old",
                family_id="demo",
                slot=2,
                statement="theorem Stored.dep_on_old (a b : Nat) : a + b = b + a",
                verdict={"ok": True, "axioms": []},
                recipe={
                    "lean_toolchain": DEFAULT_LEAN_TOOLCHAIN,
                    "lean_code": "theorem dep_on_old (a b : Nat) : a + b = b + a := old_lemma_436 a b",
                },
                olean_path=p_dep,
                olean_sha256=s_dep,
                direct_dep_names=("Stored.old_lemma_436",),
                block_id=b_dep,
                mod_name=mod_name_for_block_id(b_dep),
                lean_commit=LEAN_COMMIT,
            )
        )

        # Audit detects drift on b_old (4.36.0)
        drift = store.audit_toolchain_drift(target_toolchain=DEFAULT_LEAN_TOOLCHAIN)
        assert drift.drifted_block_ids == (b_old,)
        assert drift.retired_block_ids == ()

        # Retract on toolchain change cascades to b_dep while preserving b_good and HMAC receipts!
        ret = store.retract_on_toolchain_change(target_toolchain=DEFAULT_LEAN_TOOLCHAIN)
        assert set(ret.retired_block_ids) == {b_old, b_dep}
        assert ret.surviving_active_count == 1
        assert store.verify_all_receipts(verify_olean_on_disk=True) == 3

        # Export surviving authoritative state to a version-controllable local Lean 4 repo
        repo_dir = tmp_path / "exported_repo"
        exp = export_authoritative_repo(store, repo_dir, lean_toolchain=DEFAULT_LEAN_TOOLCHAIN)
        assert exp.block_count == 1
        assert (repo_dir / "lean-toolchain").read_text(encoding="utf-8").strip() == DEFAULT_LEAN_TOOLCHAIN
        assert (repo_dir / "lakefile.toml").is_file()
        assert (repo_dir / "turbo-lean.toml").is_file()
        assert (repo_dir / "Blocks.lean").is_file()
        assert (repo_dir / "vbm_manifest.json").is_file()
        assert (repo_dir / "recheck_local.sh").is_file()

        # Recheck exported repo locally (live turbo-lean when installed, else manifest integrity)
        has_tl = bool(find_turbo_lean_binary())
        recheck = recheck_local_repo(repo_dir, use_turbo_lean=has_tl)
        assert recheck.manifest_intact is True
        assert recheck.toolchain_matches_manifest is True
        if has_tl:
            assert recheck.ok is True, recheck
            assert recheck.verified_locally is True
            assert recheck.engine == "turbo-lean"

        # Tampering with an exported .lean file fails closed on local recheck!
        (repo_dir / "Blocks.lean").write_text("-- tampered\n", encoding="utf-8")
        tampered = recheck_local_repo(repo_dir, use_turbo_lean=False)
        assert tampered.ok is False
        assert tampered.manifest_intact is False
        assert "Blocks.lean" in tampered.tampered_files
    finally:
        store.close()

    # Hosted registry bundle import enforces T5 untrusted tier + toolchain pinning
    hosted_bundle = {
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "files": {"Blocks/b1.lean": "theorem b1 : True := trivial\n"},
        "file_sha256s": {
            "Blocks/b1.lean": hashlib.sha256(b"theorem b1 : True := trivial\n").hexdigest()
        },
        "blocks": [
            {
                "block_id": "b1",
                "statement": "theorem b1 : True",
                "lean_code": "theorem b1 : True := trivial",
                "lean_toolchain": "leanprover/lean4:v4.36.0",
            }
        ],
    }
    plan = import_hosted_bundle_as_untrusted(
        hosted_bundle,
        expected_toolchain=DEFAULT_LEAN_TOOLCHAIN,
        require_toolchain_match=True,
    )
    assert plan.trust_tier == HOSTED_REGISTRY_POLICY["trust_tier"]
    assert plan.requires_local_kernel_recheck is True
    assert plan.toolchain_match is False
    assert plan.accepted_for_local_recheck == []
    assert len(plan.rejected_blocks) == 1
    assert any("toolchain" in r.lower() for r in plan.rejected_blocks[0]["reasons"])


def test_cli_new_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lean_file = tmp_path / "sample.lean"
    lean_file.write_text("theorem cli_ok (a b : Nat) : a + b = b + a := Nat.add_comm a b\n", encoding="utf-8")

    rc1 = cli_main(["spec-audit", str(lean_file), "--no-spec-card"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["alignment_status"] == "aligned_no_flags"

    records_file = tmp_path / "records.json"
    records_file.write_text(
        json.dumps(
            {
                "records": [
                    {"target_id": "t1", "scope": "reuse_possible", "baseline_solved": False, "vbm_solved": True},
                    {"target_id": "u1", "scope": "arbitrary_unselected", "baseline_solved": True, "vbm_solved": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    rc2 = cli_main(["eval-report", str(records_file)])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert "conditional_reuse_possible" in out2["dual_scope"]
    assert "unconditional_arbitrary" in out2["dual_scope"]
