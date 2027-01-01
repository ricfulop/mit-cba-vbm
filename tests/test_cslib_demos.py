"""Tests for `cslib_demos/` catalog, Lean source hygiene, CI workflow, and VBM continual-learning benchmark."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cslib_demos.benchmark_vbm_cslib import run_cslib_vbm_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent
CSLIB_DIR = REPO_ROOT / "cslib_demos"


def test_cslib_manifest_catalog_and_axiom_audit_alignment() -> None:
    manifest = json.loads((CSLIB_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    catalog = json.loads((CSLIB_DIR / "catalog.json").read_text(encoding="utf-8"))
    audit_text = (CSLIB_DIR / "AxiomAudit.lean").read_text(encoding="utf-8")

    assert manifest["lean_toolchain"] == "leanprover/lean4:v4.37.1"
    assert catalog["foundation"]["lean_toolchain"] == manifest["lean_toolchain"]
    assert catalog["foundation"]["cslib_rev"] == manifest["cslib_rev"]
    assert catalog["foundation"]["mathlib_rev"] == manifest["mathlib_rev"]

    manifest_theorems = [t for d in manifest["demos"] for t in d["theorems"]]
    catalog_theorems = [t for d in catalog["demos"] for t in d["theorems"]]
    assert len(manifest_theorems) == 27
    assert catalog_theorems == manifest_theorems
    assert catalog["assurance"]["total_demos"] == len(manifest["demos"]) == 4
    assert catalog["assurance"]["total_theorems"] == 27

    for thm in manifest_theorems:
        assert f"#print axioms {thm}" in audit_text, f"Missing from AxiomAudit.lean: {thm}"

    # Verify every Lean demo file exists, defines every listed theorem, and has zero sorry/axiom
    forbidden = re.compile(r"\b(?:sorry|admit|axiom)\b")
    for demo in catalog["demos"]:
        fp = CSLIB_DIR / demo["file"]
        assert fp.is_file(), f"Missing demo file: {fp}"
        src = fp.read_text(encoding="utf-8")
        # Strip line/block comments before checking for sorry/axiom
        no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        no_comments = re.sub(r"--[^\n]*", "", no_block)
        assert not forbidden.search(no_comments), f"Unexpected sorry/admit/axiom in {fp}"
        for thm in demo["theorems"]:
            short = thm.rsplit(".", 1)[-1]
            assert re.search(rf"\b(?:theorem|lemma)\s+{re.escape(short)}\b", no_comments), (
                f"Theorem {short} not declared in {fp}"
            )
        # Every DAG edge must reference declared theorems in this demo
        thm_set = set(demo["theorems"])
        for parent, child in demo["dag_edges"]:
            assert parent in thm_set and child in thm_set


def test_cslib_ci_workflow_present_and_well_formed() -> None:
    wf = REPO_ROOT / ".github" / "workflows" / "cslib-demos.yml"
    assert wf.is_file()
    txt = wf.read_text(encoding="utf-8")
    assert "actions/cache@v4" in txt
    assert "cslib_demos/lake-manifest.json" in txt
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
    assert ret["algorithms_unaffected"] is True
    assert ret["excluded_training_rows"] >= 2
