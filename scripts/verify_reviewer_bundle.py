"""Offline reviewer bundle verifier for Verified Block Models (VBM).

Checks core library imports, offline unit tests, manuscript/figure PDFs,
verified metrics JSON, paper-cited run UUID coverage, and archived run logs.
Works in both the full standalone archive repository (with ``data/``) and the
lightweight code worktree (where ``data/`` checks are cleanly skipped).

Usage:
    python3 scripts/verify_reviewer_bundle.py
"""

from __future__ import annotations

import csv
import gzip
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _check_imports() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    required = [
        "vbm",
        "vbm.cache",
        "vbm.compactor",
        "vbm.dag",
        "vbm.experiments",
        "vbm.retriever",
        "vbm.schema",
        "vbm.store",
        "vbm.verifiers",
    ]
    for mod in required:
        importlib.import_module(mod)

    optional = [
        ("vbm/general_anchor.py", "vbm.general_anchor"),
        ("vbm/hybrid_slow_loop.py", "vbm.hybrid_slow_loop"),
        ("vbm/retention_panel.py", "vbm.retention_panel"),
    ]
    loaded_opt = []
    for rel, mod in optional:
        if (ROOT / rel).exists():
            importlib.import_module(mod)
            loaded_opt.append(mod)
    print(f"[PASS] Core imports ({len(required)} required, {len(loaded_opt)} optional scale modules)")


def _check_pytest() -> None:
    test_file = ROOT / "tests" / "test_vbm.py"
    if not test_file.exists():
        raise AssertionError(f"Missing unit suite: {test_file}")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(test_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"pytest failed:\n{proc.stdout}\n{proc.stderr}")
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"
    print(f"[PASS] Offline unit suite (tests/test_vbm.py): {summary}")


def _check_pdfs_and_figures() -> None:
    expected = [
        "paper.pdf",
        "supplementary.pdf",
        "figs/fig1_vbm_overview.pdf",
        "figs/fig2_retrieval_and_speed.pdf",
        "figs/fig3_learning_without_forgetting.pdf",
        "figs/fig4_safety_and_self_healing.pdf",
        "figs/fig5_economics_and_1t_scaling.pdf",
        "figs/fig6_phase4_vbm_v2_27b.pdf",
        "figs/fig7_phase4_vbm_v2_100stage.pdf",
    ]
    for rel in expected:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 1024:
            raise AssertionError(f"Missing or empty PDF deliverable: {p}")
    print(f"[PASS] Manuscript, supplementary, and vector figures present ({len(expected)} PDFs)")


def _check_metrics_and_paper_uuids() -> list[str]:
    metrics_p = ROOT / "results" / "verified_metrics.json"
    if metrics_p.exists():
        json.loads(metrics_p.read_text(encoding="utf-8"))
        metrics_msg = "results/verified_metrics.json valid JSON"
    else:
        metrics_msg = "results/verified_metrics.json not present in worktree"

    paper_tex = ROOT / "paper.tex"
    if not paper_tex.exists():
        raise AssertionError("Missing paper.tex")
    paper_uuids = sorted(set(UUID_RE.findall(paper_tex.read_text(encoding="utf-8"))))
    if len(paper_uuids) != 69:
        raise AssertionError(f"Expected 69 cited run UUIDs in paper.tex, found {len(paper_uuids)}")
    print(f"[PASS] {metrics_msg}; extracted {len(paper_uuids)} unique cited run UUIDs from paper.tex")
    return paper_uuids


def _check_data_archive(paper_uuids: list[str]) -> None:
    data_dir = ROOT / "data"
    if not data_dir.exists():
        print("[SKIP] data/ archive directory not present in lightweight worktree")
        return

    manifest_p = data_dir / "runs_manifest.csv"
    logs_dir = data_dir / "run_logs"
    if not manifest_p.exists() or not logs_dir.exists():
        raise AssertionError("Incomplete data/ archive: expected runs_manifest.csv and run_logs/")

    rows = list(csv.DictReader(manifest_p.open(encoding="utf-8")))
    if len(rows) != 432:
        raise AssertionError(f"Expected 432 rows in runs_manifest.csv, found {len(rows)}")
    done_ids = {r["run_id"] for r in rows if r["status"] == "done"}
    if len(done_ids) != 285:
        raise AssertionError(f"Expected 285 done runs in runs_manifest.csv, found {len(done_ids)}")

    log_files = sorted(logs_dir.glob("*.log.gz"))
    if len(log_files) != 288:
        raise AssertionError(f"Expected 288 compressed logs in data/run_logs/, found {len(log_files)}")

    log_ids = {p.name[:-7] for p in log_files}
    missing_cited = sorted(set(paper_uuids) - log_ids)
    missing_done = sorted(done_ids - log_ids)
    if missing_cited or missing_done:
        raise AssertionError(f"Missing logs: cited={missing_cited}, done={missing_done}")

    for p in log_files:
        with gzip.open(p, "rb") as gz:
            chunk = gz.read(64)
            if not chunk:
                raise AssertionError(f"Empty compressed log: {p}")

    required_dirs = [
        data_dir / "experiments_tree.txt",
        data_dir / "audit_reports",
        data_dir / "frontier_h2h" / "lane4c-h2h-88-w6",
        data_dir / "quorum_and_receipts",
    ]
    for p in required_dirs:
        if not p.exists():
            raise AssertionError(f"Missing required archive artifact: {p}")

    print(
        f"[PASS] Full data/ archive verified: 432 manifest runs, 285/285 done logs, "
        f"69/69 paper-cited UUIDs, 288/288 valid .log.gz streams"
    )


def main() -> int:
    _check_imports()
    _check_pytest()
    _check_pdfs_and_figures()
    paper_uuids = _check_metrics_and_paper_uuids()
    _check_data_archive(paper_uuids)
    print("REVIEWER BUNDLE VERIFICATION: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
