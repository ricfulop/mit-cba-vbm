import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "07_phase4"
sys.path.insert(0, str(HERE))
import stratum_b_lean_balanced_stress as stress
from phase4_paperlib_inventory import emit_manifest

pilot = stress.pilot


@pytest.fixture
def fake_certificates(tmp_path):
    meta, papers = pilot.roster(pilot.STRESS_POSITIONS.start, len(pilot.STRESS_POSITIONS))
    attempts = []
    for position, paper in enumerate(papers[:24]):
        cell = stress.cell_at(position)
        label, render, checked = stress.certification(cell)
        absolute_paper = tmp_path / paper["paper"]
        path = absolute_paper / "Fixture.lean"
        path.parent.mkdir(parents=True)
        source = (
            f"theorem source (k : Nat) : k + {position} = {position} + k := by\n"
            f"  have h := Nat.add_comm k {position}\n  exact h\n"
        )
        path.write_text(source, encoding="utf-8")
        task, = pilot.extract_tasks(absolute_paper, tmp_path)
        lean, statement, evidence = render(source, task)
        lean_sha = pilot.sha256(lean)
        attempts.append({
            "study_cell": cell, "status": "certified", "source_group_id": paper["paper"],
            "hash_rank": paper["hash_rank"], "mutation_class": label, "pinned_revision": meta["papers_sha"],
            "toolchain": meta["toolchain"], "reference": task["name"], "file": task["file"],
            "candidate_statement": statement, "compiled_source_sha256": lean_sha,
            "witness_sha256": pilot.bind_witness(evidence["candidate_sha256"], lean_sha,
                                                 evidence["witness_template_sha256"]),
            "axioms": {name: [] for name in checked}, **evidence,
        })
    return {
        "roster_sha256": pilot.ROSTER_SHA, "no_reviewer_calls": True, "rows": attempts,
        "window": {"start": pilot.STRESS_POSITIONS.start, "size": len(pilot.STRESS_POSITIONS), "attempt_cap": 128},
        "scanned_source_ids": [r["paper"] for r in papers],
        "candidate_source_ids": [r["paper"] for r in papers[:24]],
        "counts": {"attempted_papers": 24, "certified_witnesses": 24},
        **stress.study_report(attempts),
    }


def test_stress_reserve_and_fixed_cells():
    meta, unused = pilot.eligible_roster()
    _, study = pilot.roster(pilot.STRESS_POSITIONS.start, len(pilot.STRESS_POSITIONS))
    assert len(study) == 128
    assert all(row["stage0_role"] == "unused" for row in study)
    assert not ({row["paper"] for row in unused[:pilot.STRESS_POSITIONS.start]}
                & {row["paper"] for row in study})
    domains = (lambda n: n % 2 == 0, lambda n: n <= 4, lambda n: n % 3 == 0)
    predicates = (lambda n: n % 2 != 1, lambda n: n < 5, lambda n: n % 3 == 0)
    for i, (excluded, shared) in enumerate(stress.EXCLUDED_SHARED):
        narrow = predicates[(i + 1) % 3]
        assert domains[i](excluded) and not narrow(excluded)
        assert domains[i](shared) and narrow(shared)
    with pytest.raises(SystemExit):
        pilot.main(["--start", str(pilot.STRESS_POSITIONS.start)])


def test_full_export_reconstructs_every_input_and_blinds_metadata(tmp_path, fake_certificates, capsys):
    for row in fake_certificates["rows"]:
        print("LEAN_WITNESS_RECEIPT " + json.dumps(row))
    digest = emit_manifest(fake_certificates, chunk_size=3800)
    print(stress.SUMMARY + json.dumps({"manifest_sha256": digest, **fake_certificates["counts"]}))
    path = tmp_path / "run.log"
    path.write_text(capsys.readouterr().out, encoding="utf-8")
    output = tmp_path / "packet"
    stress.export([str(path), "--source-root", str(tmp_path), "--output", str(output)])
    rows = [json.loads(line) for line in (output / "reviewer.jsonl").read_text().splitlines()]
    assert len(rows) == 24
    assert all(set(row) == {"submission_id", "statement", "reference_statement"} for row in rows)
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["in_sample_lookup_correct"] == {
        "total": 24, "reference_domain_only": 12, "added_predicate_only": 12, "domain_predicate_pair": 24,
    }
    assert receipt["source_replays"] == 24
    assert receipt["locked_quorum_cases"] == 0


@pytest.mark.parametrize("fault", ["incomplete", "wrong_cell", "axiom", "statement", "witness_digest"])
def test_rejects_invalid_stress_packets(tmp_path, fake_certificates, fault):
    row = fake_certificates["rows"][-1]
    if fault == "incomplete":
        row["status"] = "build_failed"
    elif fault == "wrong_cell":
        row["study_cell"] = stress.CELLS[0]
    elif fault == "axiom":
        row["axioms"][pilot.REFERENCE] = ["sorryAx"]
    elif fault == "statement":
        row["candidate_statement"] += " "
    else:
        row["witness_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        stress.verified_reviewer_rows(fake_certificates, tmp_path)


@pytest.mark.skipif(shutil.which("lean") is None, reason="Lean toolchain is not installed")
def test_renderer_compiles_all_six_cells_with_kernel(tmp_path):
    source = (
        "import Lean\n"
        "theorem source (k : Nat) : k = k := by\n"
        "  have h : k = k := rfl\n  exact h\n"
    )
    path = tmp_path / "Original.lean"
    path.write_text(source, encoding="utf-8")
    task, = pilot.extract_tasks(tmp_path, tmp_path)
    probe = tmp_path / "Probe.lean"
    for cell in stress.CELLS:
        _, render, checked = stress.certification(cell)
        probe.write_text(render(source, task)[0], encoding="utf-8")
        result = subprocess.run(["lean", str(probe)], capture_output=True, text=True, timeout=30)
        assert pilot.verify_axiom_reports(result.stdout + result.stderr, result.returncode, checked)
