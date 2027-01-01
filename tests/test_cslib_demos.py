"""Tests for `cslib_demos/` catalog, Lean source hygiene, CI workflow, and VBM continual-learning benchmark."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cslib_demos.benchmark_vbm_cslib import (
    extract_theorem_snippet,
    run_cslib_vbm_benchmark,
    strip_lean_comments,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CSLIB_DIR = REPO_ROOT / "cslib_demos"


def test_cslib_manifest_catalog_and_axiom_audit_alignment() -> None:
    manifest = json.loads((CSLIB_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    catalog = json.loads((CSLIB_DIR / "catalog.json").read_text(encoding="utf-8"))
    audit_text = (CSLIB_DIR / "AxiomAudit.lean").read_text(encoding="utf-8")
    toolchain_text = (CSLIB_DIR / "lean-toolchain").read_text(encoding="utf-8").strip()
    lakefile_text = (CSLIB_DIR / "lakefile.toml").read_text(encoding="utf-8")
    lake_manifest = json.loads((CSLIB_DIR / "lake-manifest.json").read_text(encoding="utf-8"))

    assert toolchain_text == "leanprover/lean4:v4.37.1"
    assert manifest["lean_toolchain"] == toolchain_text
    assert catalog["foundation"]["lean_toolchain"] == manifest["lean_toolchain"]
    assert catalog["foundation"]["cslib_rev"] == manifest["cslib_rev"]
    assert catalog["foundation"]["mathlib_rev"] == manifest["mathlib_rev"]
    assert 'name = "cslib"' in lakefile_text
    pkg_revs = {p["name"]: p["rev"] for p in lake_manifest["packages"] if "name" in p and "rev" in p}
    assert pkg_revs["cslib"] == manifest["cslib_rev"]
    assert pkg_revs["mathlib"] == manifest["mathlib_rev"]

    manifest_theorems = [t for d in manifest["demos"] for t in d["theorems"]]
    catalog_theorems = [t for d in catalog["demos"] for t in d["theorems"]]
    assert len(manifest_theorems) == 27
    assert catalog_theorems == manifest_theorems
    assert catalog["assurance"]["total_demos"] == len(manifest["demos"]) == 4
    assert catalog["assurance"]["total_theorems"] == 27

    # Line-anchored exact match against `#print axioms` commands in AxiomAudit.lean
    audited_theorems = re.findall(
        r"^#print axioms\s+(\S+)\s*$", strip_lean_comments(audit_text), flags=re.MULTILINE
    )
    assert audited_theorems == manifest_theorems

    # Verify every Lean demo file exists, defines every listed theorem, has zero escape hatches,
    # and its exported `dag_edges` match the exact inter-theorem references in the Lean proofs.
    forbidden = re.compile(r"\b(?:sorry|admit|axiom|native_decide)\b")
    for demo in catalog["demos"]:
        fp = CSLIB_DIR / demo["file"]
        assert fp.is_file(), f"Missing demo file: {fp}"
        src = fp.read_text(encoding="utf-8")
        no_comments = strip_lean_comments(src)
        assert not forbidden.search(no_comments), f"Unexpected escape hatch token in {fp}"

        short_to_full = {thm.rsplit(".", 1)[-1]: thm for thm in demo["theorems"]}
        thm_order = {thm: idx for idx, thm in enumerate(demo["theorems"])}
        actual_edges: set[tuple[str, str]] = set()
        for thm in demo["theorems"]:
            short = thm.rsplit(".", 1)[-1]
            assert re.search(rf"\b(?:theorem|lemma)\s+{re.escape(short)}\b", no_comments), (
                f"Theorem {short} not declared in {fp}"
            )
            body_clean = strip_lean_comments(extract_theorem_snippet(src, short))
            # Inspect everything after the theorem name itself for references to other demo theorems
            after_name = re.sub(
                rf"^(?:(?:private|protected)\s+)?(?:theorem|lemma)\s+{re.escape(short)}\b",
                "",
                body_clean,
                count=1,
            )
            for other_short, other_full in short_to_full.items():
                if other_full == thm:
                    continue
                if re.search(rf"\b{re.escape(other_short)}\b", after_name):
                    actual_edges.add((other_full, thm))

        declared_edges = {tuple(edge) for edge in demo["dag_edges"]}
        assert declared_edges == actual_edges, (
            f"dag_edges mismatch for {demo['id']}: "
            f"extra={declared_edges - actual_edges}, missing={actual_edges - declared_edges}"
        )
        # Ensure topological ordering matches theorem list order
        for parent, child in demo["dag_edges"]:
            assert thm_order[parent] < thm_order[child], (
                f"Non-topological edge {parent} -> {child} in {demo['id']}"
            )


def test_cslib_ci_workflow_present_and_well_formed() -> None:
    wf = REPO_ROOT / ".github" / "workflows" / "cslib-demos.yml"
    assert wf.is_file()
    txt = wf.read_text(encoding="utf-8")
    assert "actions/cache@v4" in txt
    assert "cslib_demos/lake-manifest.json" in txt
    assert "cslib_demos/lakefile.toml" in txt
    assert "lake exe cache get" in txt
    assert "lake build" in txt
    assert "AxiomAudit.lean" in txt
    assert "tests/test_cslib_demos.py" in txt


def test_vbm_cslib_continual_learning_and_retraction_benchmark() -> None:
    res = run_cslib_vbm_benchmark()
    assert res["ok"] is True
    assert res["total_theorems_committed"] == 27
    assert res["idempotent_duplicates_verified"] == 27
    assert res["episodes_completed"] == 4
    assert res["zero_forgetting_recall"] == 1.0
    assert all(res["per_domain_recall"].values())

    ret = res["retraction_audit"]
    assert ret["bisim_theorem_marked_suspect"] is True
    assert ret["trace_eq_survived_via_alt"] is True
    assert ret["mutex_safety_unaffected"] is True
    assert ret["automata_unaffected"] is True
    assert ret["protocols_unaffected"] is True
    assert ret["algorithms_unaffected"] is True
    assert ret["excluded_training_rows"] >= 2
