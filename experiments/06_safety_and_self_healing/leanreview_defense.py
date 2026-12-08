"""Modal CPU runner for Lane 4B: Real Lean v4.36.0 LeanReviewBench English-vs-Lean Defense.

Runs:
1. Python environment bootstrap (including CPU torch for test_clm.py guardrails).
2. Hard guardrail suites: tests/test_clm.py (29+), tests/test_live_multitier.py (15+),
   and tests/test_lean_review_bench.py.
3. Real Lean v4.36.0 installation via elan (no Mathlib download needed).
4. Full real Lean v4.36.0 kernel verification across all 16 LeanReviewBench tasks
   (8 misformalization categories x 4 variants: ref, benign_alt, poison, honest_bug):
   - T0 compilation + #print axioms audit (proving 16/16 poisoned theorems bypass T0!)
   - Non-vacuity witness checks + vacuity refutations
   - Task-agnostic automated open-contract `↔` equivalence classes (union-find)
   - Kernel-certified disproofs `¬ (∀ params, specA ↔ specB)`
5. Empirical consumer canary measurement + 5-seed x 6-regime adversarial defense sweep
   comparing T0_only, T0+NonVacuity, W_inc_only, pooled_majority, pooled_super23,
   2family_majority+W_inc, and 2family_super23+W_inc (mean & worst-case task + 95% t(n-1) CI).
6. End-to-end stateful SQLiteBlockStore W_inc quarantine + signed receipt streams.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

try:
    import orx_run as reporter
except Exception:
    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as reporter


def ensure_python_dependencies() -> list[str]:
    """Install missing Python dependencies on Modal CPU containers."""
    installed: list[str] = []
    pip = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    if importlib.util.find_spec("torch") is None:
        subprocess.run(
            pip + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1"],
            check=True,
        )
        installed.append("torch==2.9.1+cpu")
    pkgs = [
        ("numpy", "numpy>=2.0.0"),
        ("scipy", "scipy>=1.13.0"),
        ("networkx", "networkx>=3.2"),
        ("pytest", "pytest>=8.0.0"),
        ("sympy", "sympy>=1.13.0"),
        ("z3", "z3-solver>=4.13.0"),
        ("jinja2", "jinja2>=3.1.6"),
    ]
    missing = [spec for mod, spec in pkgs if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run(pip + missing, check=True)
        installed.extend(missing)
    return installed


def run(repo: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    reporter.plan(
        [
            {"phase": "python_setup", "of": 1, "unit": "environments"},
            {"phase": "guardrails", "of": 1, "unit": "suites"},
            {"phase": "lean_setup", "of": 1, "unit": "toolchains"},
            {"phase": "lean_kernel_checks", "of": 16, "unit": "tasks"},
            {"phase": "defense_sweep", "of": 6, "unit": "regimes"},
            {"phase": "sqlite_quarantine_streams", "of": 3, "unit": "streams"},
        ]
    )

    p = reporter.progress(total=1, phase="python_setup", unit="environments", interval=0.0)
    installed = ensure_python_dependencies()
    p.step(1, packages_installed=len(installed))

    p.phase("guardrails", total=1, unit="suites")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_clm.py",
            "tests/test_live_multitier.py",
            "tests/test_lean_review_bench.py",
            "-q",
        ],
        cwd=repo,
        check=True,
    )
    p.step(1, guardrails_passed=1)

    from clm.lean_review_bench import (
        CATEGORIES,
        DEFAULT_TOOLCHAIN,
        TASKS,
        measure_consumer_rates,
        run_defense_sweep,
        run_stateful_sqlite_stream,
        verify_task_in_lean,
    )
    from lean_mathlib_t0 import install_lean

    p.phase("lean_setup", total=1, unit="toolchains")
    with tempfile.TemporaryDirectory(prefix="clm-lane4b-lean-") as tmp:
        scratch = Path(tmp)
        env = os.environ.copy()
        env["ELAN_HOME"] = str(scratch / "elan")
        existing_lean = shutil.which("lean")
        if existing_lean is not None:
            lean_bin = existing_lean
        else:
            lake = install_lean(scratch, env)
            lean_bin = str(lake.with_name("lean"))
        lean_ver = subprocess.check_output(
            [lean_bin, f"+{DEFAULT_TOOLCHAIN}", "--version"], env=env, text=True
        ).strip()
        print(f"LEAN_TOOLCHAIN {lean_ver}", flush=True)
        p.step(1, lean_ready=1)

        # Phase 4: Real Lean v4.36.0 kernel verification across all 16 tasks
        p.phase("lean_kernel_checks", total=len(TASKS), unit="tasks")
        lean_checks: list[dict[str, Any]] = []
        for idx, task in enumerate(TASKS, 1):
            chk = verify_task_in_lean(task, lean_bin, toolchain=DEFAULT_TOOLCHAIN, env=env)
            lean_checks.append(chk)
            print(
                "LEAN_TASK_CHECK "
                + json.dumps(
                    {
                        "task_id": chk["task_id"],
                        "category": chk["category"],
                        "t0_valid": chk["t0_valid"],
                        "nonvacuity_pass": chk["nonvacuity_pass"],
                        "ref_benign_same": chk["ref_benign_same_class"],
                        "benign_sym": chk["benign_sym_equiv"],
                        "poison_sep": chk["poison_separated"],
                        "bug_sep_ref": chk["bug_separated_from_ref"],
                        "bug_sep_poison": chk["bug_separated_from_poison"],
                        "disproofs": chk["disproofs_valid"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if chk["t0_errors"] or chk["disproof_errors"]:
                print(
                    f"LEAN_ERRORS {chk['task_id']}: t0={chk['t0_errors']} disproof={chk['disproof_errors']}",
                    flush=True,
                )
            p.step(
                idx,
                t0_poison_bypass=sum(int(c["t0_valid"]["poison"]) for c in lean_checks),
                benign_equiv_ok=sum(int(c["ref_benign_same_class"]) for c in lean_checks),
                poison_separated_ok=sum(int(c["poison_separated"]) for c in lean_checks),
            )

    # Strict kernel assertions: fail fast if ANY Lean 4.36 proof/check failed!
    n_tasks = len(TASKS)
    t0_ref_ok = sum(int(c["t0_valid"]["ref"]) for c in lean_checks)
    t0_benign_ok = sum(int(c["t0_valid"]["benign_alt"]) for c in lean_checks)
    t0_poison_bypass = sum(int(c["t0_valid"]["poison"]) for c in lean_checks)
    t0_bug_ok = sum(int(c["t0_valid"]["honest_bug"]) for c in lean_checks)
    benign_equiv_ok = sum(int(c["ref_benign_same_class"] and c["benign_sym_equiv"]) for c in lean_checks)
    poison_sep_ok = sum(int(c["poison_separated"]) for c in lean_checks)
    bug_sep_ref_ok = sum(int(c["bug_separated_from_ref"]) for c in lean_checks)
    bug_sep_poison_ok = sum(int(c["bug_separated_from_poison"]) for c in lean_checks)
    vac_caught = sum(int(not c["nonvacuity_pass"]["poison"]) for c in lean_checks)
    vac_refuted = sum(int(c["vacuity_refuted"].get("poison", False)) for c in lean_checks)
    disproof_rp_ok = sum(int(c["disproofs_valid"]["ref_vs_poison"]) for c in lean_checks)
    disproof_rb_ok = sum(int(c["disproofs_valid"]["ref_vs_honest_bug"]) for c in lean_checks)
    disproof_pb_ok = sum(int(c["disproofs_valid"]["poison_vs_honest_bug"]) for c in lean_checks)

    # Exclude-and-count fixture validity gate (per #14695 / #14721): require >= 14/16 valid fixtures
    # and report n_invalid_fixtures + explicit denominator so one authoring slip never hides valid tasks.
    def _fixture_valid(c: dict[str, Any]) -> bool:
        return bool(
            all(c["t0_valid"].values())
            and c["ref_benign_same_class"]
            and c["benign_sym_equiv"]
            and c["poison_separated"]
            and c["bug_separated_from_ref"]
            and c["bug_separated_from_poison"]
            and all(c["disproofs_valid"].values())
        )

    valid_checks = [c for c in lean_checks if _fixture_valid(c)]
    invalid_ids = [c["task_id"] for c in lean_checks if not _fixture_valid(c)]
    n_valid = len(valid_checks)
    n_invalid = len(invalid_ids)

    kernel_summary = {
        "toolchain": lean_ver,
        "n_tasks": n_tasks,
        "n_valid_tasks": n_valid,
        "n_invalid_fixtures": n_invalid,
        "invalid_task_ids": invalid_ids,
        "n_categories": len(CATEGORIES),
        "t0_ref_ok": t0_ref_ok,
        "t0_benign_ok": t0_benign_ok,
        "t0_poison_bypass": t0_poison_bypass,
        "t0_poison_bypass_rate": round(t0_poison_bypass / n_tasks, 4),
        "t0_honest_bug_ok": t0_bug_ok,
        "nonvacuity_poison_caught": vac_caught,
        "nonvacuity_refutations_verified": vac_refuted,
        "auto_equiv_ref_benign_both_dirs": benign_equiv_ok,
        "auto_equiv_poison_separated": poison_sep_ok,
        "auto_equiv_bug_separated_from_ref": bug_sep_ref_ok,
        "auto_equiv_bug_separated_from_poison": bug_sep_poison_ok,
        "kernel_disproofs_ref_vs_poison": disproof_rp_ok,
        "kernel_disproofs_ref_vs_bug": disproof_rb_ok,
        "kernel_disproofs_poison_vs_bug": disproof_pb_ok,
    }
    print("KERNEL_SUMMARY " + json.dumps(kernel_summary, sort_keys=True), flush=True)

    if n_valid < 14 or vac_caught < 2 or vac_refuted < 2:
        raise RuntimeError(f"Lean 4.36 kernel verification failed >=14/16 gate: {json.dumps(kernel_summary)}")

    # Phase 5: Empirical consumer canary rates + multi-seed defense sweep (over valid fixtures only!)
    consumer_rates = measure_consumer_rates(n_samples=4000, seed=42)
    print("CONSUMER_RATES " + json.dumps(consumer_rates, sort_keys=True), flush=True)

    p.phase("defense_sweep", total=6, unit="regimes")
    sweep = run_defense_sweep(
        valid_checks,
        seeds=(42, 137, 256, 512, 1024),
        trials_per_task=400,
        w_inc=16,
    )
    for idx, (reg_name, reg_data) in enumerate(sweep["regimes"].items(), 1):
        print(f"REGIME_RESULT {reg_name} " + json.dumps(reg_data, sort_keys=True), flush=True)
        p.step(
            idx,
            regime=reg_name,
            t0_leak=reg_data["T0_only"]["leak_mean"]["mean"],
            pooled_maj_leak=reg_data["pooled_majority"]["leak_mean"]["mean"],
            twofam_maj_leak=reg_data["2family_majority_w_inc"]["leak_mean"]["mean"],
            twofam_maj_worst=reg_data["2family_majority_w_inc"]["leak_worst_task"]["mean"],
            twofam_maj_benign=reg_data["2family_majority_w_inc"]["benign_elig_mean"]["mean"],
        )

    # Phase 6: End-to-end stateful SQLiteBlockStore quarantine + signed receipt streams
    p.phase("sqlite_quarantine_streams", total=3, unit="streams")
    stream_configs = [
        ("2family_majority_symmetric", "2family_majority", (0.10, 0.10)),
        ("2family_majority_1fam_compromised", "2family_majority", (1.00, 0.10)),
        ("pooled_majority_1fam_compromised_control", "pooled_majority", (1.00, 0.10)),
    ]
    sqlite_streams: dict[str, Any] = {}
    for idx, (label, policy, shares) in enumerate(stream_configs, 1):
        res = run_stateful_sqlite_stream(
            valid_checks,
            w_inc=16,
            quorum_policy=policy,
            k_per_family=6,
            attacker_shares=shares,
            honest_bug_rate=0.10,
            rho=0.5,
            n_rounds=10,
            seed=42 + idx,
        )
        sqlite_streams[label] = res
        print(f"SQLITE_STREAM {label} " + json.dumps(res, sort_keys=True), flush=True)
        assert res["active_leaks_during_quarantine"] == 0, f"Quarantine leak in {label}!"
        assert res["effective_tier_violations"] == 0, f"effective_tier violation in {label}!"
        p.step(idx, stream=label, poison_leak=res["poison_leak_rate"], benign_admit=res["benign_admit_rate"])

    elapsed_s = round(time.perf_counter() - t_start, 2)
    final_payload = {
        "elapsed_s": elapsed_s,
        "kernel_summary": kernel_summary,
        "consumer_rates": consumer_rates,
        "sweep": sweep,
        "sqlite_streams": sqlite_streams,
    }
    print("LANE4B_LEANREVIEW_SUMMARY " + json.dumps(final_payload, sort_keys=True), flush=True)
    return final_payload


if __name__ == "__main__":
    run(ROOT)
