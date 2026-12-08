"""Lane 4A Modal CPU runner: Held-Out Hub Lazy/Online Repair + Real Lean 4 Proof-Body Retraction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orx_run as reporter  # noqa: E402
from scripts.lean_mathlib_t0 import TOOLCHAIN, install_lean  # noqa: E402


def install_python_dependencies() -> None:
    """Self-bootstrap Modal python:3.12 container (idempotent on provisioned envs)."""
    needed = []
    for mod, pkg in (
        ("pytest", "pytest>=8.0"),
        ("numpy", "numpy>=2.0"),
        ("scipy", "scipy>=1.13"),
        ("networkx", "networkx>=3.4"),
        ("sympy", "sympy>=1.13"),
        ("z3", "z3-solver>=4.13"),
        ("cryptography", "cryptography>=42.0"),
        ("jinja2", "jinja2>=3.1.6"),
    ):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001
            needed.append(pkg)
    try:
        import jinja2  # type: ignore

        ver = tuple(int(x) for x in jinja2.__version__.split(".")[:3])
        if ver < (3, 1, 6) and "jinja2>=3.1.6" not in needed:
            needed.append("jinja2>=3.1.6")
    except Exception:  # noqa: BLE001
        pass

    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet"]
    try:
        __import__("torch")
    except Exception:  # noqa: BLE001
        subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1"], check=True)
    if needed:
        subprocess.run(pip + needed, check=True)
    if sys.platform == "linux" and not shutil.which("ssh-keygen"):
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=False)


def ensure_lake_binary(scratch: Path, env: dict[str, str]) -> tuple[Path, str]:
    """Use existing lake if present (reading its default toolchain), else install pinned Lean v4.36.0."""
    found = shutil.which("lake")
    if found:
        lean_ver = subprocess.check_output([str(Path(found).parent / "lean"), "--version"], env=env, text=True)
        m = __import__("re").search(r"version (\d+\.\d+\.\d+[^\s,]*)", lean_ver)
        tc = f"leanprover/lean4:v{m.group(1)}" if m else TOOLCHAIN
        return Path(found), tc
    home_lake = Path.home() / ".elan" / "bin" / "lake"
    if home_lake.exists():
        lean_ver = subprocess.check_output([str(home_lake.parent / "lean"), "--version"], env=env, text=True)
        m = __import__("re").search(r"version (\d+\.\d+\.\d+[^\s,]*)", lean_ver)
        tc = f"leanprover/lean4:v{m.group(1)}" if m else TOOLCHAIN
        return home_lake, tc
    env["ELAN_HOME"] = str(scratch / "elan")
    lake = install_lean(scratch, env)
    subprocess.run([str(lake.parent / "elan"), "default", TOOLCHAIN], check=True, env=env)
    return lake, TOOLCHAIN


def run(repo: Path) -> None:
    t_start = time.perf_counter()
    reporter.plan(
        [
            {"phase": "python_setup", "of": 1, "unit": "environments"},
            {"phase": "guardrails", "of": 3, "unit": "suites"},
            {"phase": "real_dag_online_repair", "of": 2, "unit": "graphs"},
            {"phase": "lean4_setup", "of": 1, "unit": "toolchains"},
            {"phase": "lean4_proofbody_retraction", "of": 1, "unit": "benchmarks"},
        ]
    )

    p = reporter.progress(total=1, phase="python_setup", unit="environments", interval=0.0)
    install_python_dependencies()
    p.step(1)

    p.phase("guardrails", total=3, unit="suites")
    guardrail_results = {}
    for idx, suite in enumerate(
        ("tests/test_clm.py", "tests/test_live_multitier.py", "tests/test_lane4a_online_retraction.py"),
        start=1,
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", suite],
            cwd=repo,
            text=True,
            capture_output=True,
            check=False,
        )
        print(f"=== GUARDRAIL {suite} (rc={proc.returncode}) ===\n{proc.stdout}{proc.stderr}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Guardrail suite failed: {suite}")
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        guardrail_results[suite] = last_line
        p.row("guardrails", suite=suite, returncode=proc.returncode, summary=last_line)
        p.step(idx)

    from clm.online_retraction import (
        run_real_dag_online_repair_benchmark,
        run_real_lean4_proofbody_retraction,
        verify_sqlite_lazy_pending_monotonicity,
    )

    sqlite_mono = verify_sqlite_lazy_pending_monotonicity(seed=42)
    if sqlite_mono["stale_dispatches"] or sqlite_mono["quarantine_leaks"] or sqlite_mono["tier_monotonicity_violations"]:
        raise RuntimeError(f"SQLite lazy monotonicity check failed: {sqlite_mono}")

    p.phase("real_dag_online_repair", total=2, unit="graphs")
    dag_results = run_real_dag_online_repair_benchmark(graphs=("lean_core", "sympy"))
    for step_idx, gname in enumerate(("lean_core", "sympy"), start=1):
        g = dag_results[gname]
        m = g["metrics_t_ci_5seed"]
        p.row(
            "real_dag_heldout_repair",
            graph=gname,
            static_tgt_worst=round(m["static_targeted_worst"]["mean"], 3),
            static_tgt_mean=round(m["static_targeted_mean"]["mean"], 3),
            online_bfs_p0_mean=round(m["online_bfs_p0_mean"]["mean"], 3),
            online_mincut_p0_mean=round(m["online_mincut_p0_mean"]["mean"], 3),
            online_mincut_p0_worst=round(m["online_mincut_p0_worst"]["mean"], 3),
            online_mincut_p10_mean=round(m["online_mincut_p10_mean"]["mean"], 3),
            lazy_zipf_p0_mean=round(m["lazy_zipf_p0_mean"]["mean"], 3),
            lazy_zipf_savings_pct=round(m["lazy_zipf_savings_pct"]["mean"], 2),
        )
        kwargs = {}
        if gname == "lean_core":
            kwargs = {
                "lean_core_eaa2facc_static_max_pct": round(g["eaa2facc_static_targeted_max_pct"], 4),
                "lean_core_online_mincut_p0_mean_pct": round(m["online_mincut_p0_mean"]["mean"], 4),
                "lean_core_online_mincut_p0_worst_pct": round(m["online_mincut_p0_worst"]["mean"], 4),
                "lean_core_online_mincut_p10_mean_pct": round(m["online_mincut_p10_mean"]["mean"], 4),
                "lean_core_lazy_zipf_p0_mean_pct": round(m["lazy_zipf_p0_mean"]["mean"], 4),
                "lean_core_lazy_zipf_savings_pct": round(m["lazy_zipf_savings_pct"]["mean"], 2),
            }
        else:
            kwargs = {
                "sympy_static_tgt_mean_pct": round(m["static_targeted_mean"]["mean"], 4),
                "sympy_online_mincut_p0_mean_pct": round(m["online_mincut_p0_mean"]["mean"], 4),
                "sympy_lazy_zipf_p0_mean_pct": round(m["lazy_zipf_p0_mean"]["mean"], 4),
            }
        p.step(step_idx, **kwargs)

    p.phase("lean4_setup", total=1, unit="toolchains")
    with tempfile.TemporaryDirectory(prefix="clm-lane4a-lean-") as work:
        scratch = Path(work)
        env = dict(os.environ)
        lake_bin, toolchain = ensure_lake_binary(scratch, env)
        p.step(1)

        p.phase("lean4_proofbody_retraction", total=1, unit="benchmarks")
        lean_res = run_real_lean4_proofbody_retraction(lake_bin, toolchain=toolchain, env=env, replicates=3)
        for rep in lean_res["replicates"]:
            p.row(
                "lean4_24mod_retraction",
                replicate=rep["replicate"],
                sorry_rejected=rep["sorry_rejected"],
                type_mismatch_non_rename=rep["type_mismatch_caught_non_rename"],
                lazy_downstream=rep["lazy_downstream_rebuilt_count"],
                eager_downstream=rep["eager_downstream_rebuilt_count"],
                lazy_ms=rep["lazy_repair_ms"],
                eager_ms=rep["eager_rebuild_ms"],
                reduction_pct=rep["downstream_rebuild_reduction_pct"],
            )
        p.step(
            1,
            lean4_controls_passed=int(lean_res["all_controls_passed"]),
            lean4_lazy_downstream_rebuilt=lean_res["median_lazy_downstream_rebuilt"],
            lean4_eager_downstream_rebuilt=lean_res["median_eager_downstream_rebuilt"],
            lean4_downstream_reduction_pct=lean_res["median_downstream_rebuild_reduction_pct"],
            lean4_lazy_ms=lean_res["median_lazy_ms"],
            lean4_eager_ms=lean_res["median_eager_ms"],
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    payload = {
        "runtime_s": elapsed_s,
        "guardrails": guardrail_results,
        "sqlite_lazy_monotonicity": sqlite_mono,
        "real_dags": dag_results,
        "lean4_24mod_proofbody": lean_res,
    }
    print("LANE4A_SUMMARY_JSON " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    run(ROOT)
