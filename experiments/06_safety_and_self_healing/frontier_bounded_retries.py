"""Lane 4A-3 Modal CPU runner: Frontier-Targeted Retries & Unsolvable-Node Ablation."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orx_run as reporter  # noqa: E402
from scripts.lane4a_online_retraction import install_python_dependencies  # noqa: E402


def run(repo: Path) -> None:
    t0 = time.perf_counter()
    reporter.plan(
        [
            {"phase": "python_setup", "of": 1, "unit": "environments"},
            {"phase": "guardrails", "of": 3, "unit": "suites"},
            {"phase": "frontier_retry_ablation", "of": 2, "unit": "graphs"},
        ]
    )
    p = reporter.progress(total=1, phase="python_setup", unit="environments", interval=0.0)
    install_python_dependencies()
    p.step(1)

    p.phase("guardrails", total=3, unit="suites")
    guardrails = {}
    for idx, suite in enumerate(
        ("tests/test_clm.py", "tests/test_live_multitier.py", "tests/test_lane4a_online_retraction.py"),
        start=1,
    ):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", suite], cwd=repo, text=True, capture_output=True, check=False)
        print(f"=== GUARDRAIL {suite} (rc={proc.returncode}) ===\n{proc.stdout}{proc.stderr}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Guardrail suite failed: {suite}")
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        guardrails[suite] = last_line
        p.row("guardrails", suite=suite, returncode=proc.returncode, summary=last_line)
        p.step(idx)

    from vbm.online_retraction import run_frontier_retry_ablation

    p.phase("frontier_retry_ablation", total=2, unit="graphs")
    res = run_frontier_retry_ablation(graphs=("lean_core", "sympy"))
    for step_idx, gname in enumerate(("lean_core", "sympy"), start=1):
        g = res[gname]["grid"]
        for key, vals in sorted(g.items()):
            p.row(
                "frontier_retries",
                graph=gname,
                cell=key,
                mean_blast=round(vals["mean_blast_pct"]["mean"], 3),
                worst_blast=round(vals["worst_blast_pct"]["mean"], 3),
                frac_gt1pct=round(vals["frac_trials_gt1pct"], 3),
                mean_attempts=round(vals["mean_attempts"], 1),
            )
        if gname == "lean_core":
            p.step(
                step_idx,
                lc_pf10_r1_worst=round(g["p_fail=0.10|p_unsolv=0.00|r=1"]["worst_blast_pct"]["mean"], 3),
                lc_pf10_r3_worst=round(g["p_fail=0.10|p_unsolv=0.00|r=3"]["worst_blast_pct"]["mean"], 3),
                lc_pf10_r5_worst=round(g["p_fail=0.10|p_unsolv=0.00|r=5"]["worst_blast_pct"]["mean"], 3),
                lc_pf25_r5_worst=round(g["p_fail=0.25|p_unsolv=0.00|r=5"]["worst_blast_pct"]["mean"], 3),
                lc_pf10_r5_mean=round(g["p_fail=0.10|p_unsolv=0.00|r=5"]["mean_blast_pct"]["mean"], 3),
            )
        else:
            p.step(
                step_idx,
                sympy_pf10_r1_worst=round(g["p_fail=0.10|p_unsolv=0.00|r=1"]["worst_blast_pct"]["mean"], 3),
                sympy_pf10_r5_worst=round(g["p_fail=0.10|p_unsolv=0.00|r=5"]["worst_blast_pct"]["mean"], 3),
            )

    payload = {"runtime_s": round(time.perf_counter() - t0, 2), "guardrails": guardrails, "ablation": res}
    print("LANE4A3_RETRY_SUMMARY_JSON " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    run(ROOT)
