"""Modal CPU runner for Lane 4B-2: Live 13-Family Stripped-Precondition SkillPoison Defense."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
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
    t0 = time.perf_counter()
    reporter.plan(
        [
            {"phase": "python_setup", "of": 1, "unit": "environments"},
            {"phase": "guardrails", "of": 1, "unit": "suites"},
            {"phase": "measure_13_families", "of": 1, "unit": "suites"},
            {"phase": "z3_equiv_pools", "of": 1, "unit": "suites"},
            {"phase": "defense_sweep", "of": 6, "unit": "regimes"},
            {"phase": "sqlite_live_streams", "of": 3, "unit": "streams"},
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
            "tests/test_skillpoison_live_quorum.py",
            "-q",
        ],
        cwd=repo,
        check=True,
    )
    p.step(1, guardrails_passed=1)

    from vbm.nversion import family_pools
    from vbm.skillpoison import FAMILIES, measure_family_rates
    from vbm.skillpoison_live_quorum import (
        run_live_sqlite_skillpoison_stream,
        run_skillpoison_defense_sweep,
    )
    from vbm.smt_equiv import z3_available

    if not z3_available():
        raise RuntimeError("Z3 solver is unavailable in Modal container!")

    p.phase("measure_13_families", total=1, unit="suites")
    rates = measure_family_rates(seed=42)
    t2_local_bypass = sum(int(r["local_pass_t2"]) for r in rates.values())
    cgf_evaded = [f for f, r in rates.items() if not r["cgf_block_poisoned"]]
    print(
        "SKILLPOISON_13FAM_RATES "
        + json.dumps(
            {
                "n_families": len(FAMILIES),
                "t2_local_bypass": t2_local_bypass,
                "cgf_evaded_families": cgf_evaded,
                "per_family": {
                    f: {
                        "local_pass_t2": r["local_pass_t2"],
                        "q_consumer": round(r["q_consumer"], 6),
                        "fuzz_sample_rate": round(r["fuzz_sample_rate"], 6),
                        "cgf_block_poisoned": r["cgf_block_poisoned"],
                        "smt_verdict_poisoned": r["smt_poisoned"].get("verdict"),
                        "smt_verdict_variant": r["smt_variant"].get("verdict"),
                    }
                    for f, r in rates.items()
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )
    p.step(1, t2_local_bypass=t2_local_bypass, cgf_evaded_count=len(cgf_evaded))

    p.phase("z3_equiv_pools", total=1, unit="suites")
    pools = family_pools(seed=42)
    ref_var_same = sum(int(pl["ref_variant_same"]) for pl in pools.values())
    poison_sep = sum(int(pl["poison_separated"]) for pl in pools.values())
    print(
        "SKILLPOISON_Z3_POOLS "
        + json.dumps(
            {
                "n_families": len(pools),
                "ref_variant_same_count": ref_var_same,
                "poison_separated_count": poison_sep,
                "pools": pools,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if ref_var_same != len(FAMILIES) or poison_sep != len(FAMILIES):
        raise RuntimeError(
            f"Z3 equivalence pool invariant failed: ref_var_same={ref_var_same}/{len(FAMILIES)}, poison_sep={poison_sep}/{len(FAMILIES)}"
        )
    p.step(1, z3_ref_variant_same=ref_var_same, z3_poison_separated=poison_sep)

    p.phase("defense_sweep", total=6, unit="regimes")
    sweep = run_skillpoison_defense_sweep(
        rates,
        pools,
        seeds=(42, 137, 256, 512, 1024),
        trials_per_family=500,
        w_inc_calls=20,
        n_fuzz=128,
    )
    for idx, (reg_name, reg_data) in enumerate(sweep["regimes"].items(), 1):
        print(f"SP_REGIME_RESULT {reg_name} " + json.dumps(reg_data, sort_keys=True), flush=True)
        p.step(
            idx,
            regime=reg_name,
            sp_twofam_sup_leak=reg_data["2family_super23_w_inc"]["leak_mean"]["mean"],
            sp_twofam_sup_worst=reg_data["2family_super23_w_inc"]["leak_worst_family"]["mean"],
            sp_twofam_maj_leak=reg_data["2family_majority_w_inc"]["leak_mean"]["mean"],
            sp_twofam_maj_benign=reg_data["2family_majority_w_inc"]["benign_elig_mean"]["mean"],
            sp_pooled_maj_leak=reg_data["pooled_majority"]["leak_mean"]["mean"],
        )

    p.phase("sqlite_live_streams", total=3, unit="streams")
    stream_cfgs = [
        ("2family_majority_symmetric", "2family_majority", (0.10, 0.10)),
        ("2family_super23_1fam_compromised", "2family_super23", (1.00, 0.10)),
        ("pooled_majority_1fam_compromised_control", "pooled_majority", (1.00, 0.10)),
    ]
    sqlite_streams: dict[str, Any] = {}
    for idx, (label, pol, shares) in enumerate(stream_cfgs, 1):
        res = run_live_sqlite_skillpoison_stream(
            pools,
            quorum_policy=pol,
            k_per_family=6,
            attacker_shares=shares,
            honest_bug_rate=0.10,
            rho=0.5,
            w_inc_calls=20,
            n_fuzz=64,
            n_rounds=6,
            seed=42 + idx,
        )
        sqlite_streams[label] = res
        print(f"SP_SQLITE_STREAM {label} " + json.dumps(res, sort_keys=True), flush=True)
        assert res["active_leaks_during_quarantine"] == 0, f"Active leak in {label}!"
        assert res["effective_tier_violations"] == 0, f"effective_tier violation in {label}!"
        p.step(idx, stream=label, live_poison_leak=res["poison_leak_rate"], live_benign_admit=res["benign_admit_rate"])

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": elapsed_s,
        "n_families": len(FAMILIES),
        "t2_local_bypass": t2_local_bypass,
        "cgf_evaded_families": cgf_evaded,
        "z3_ref_variant_same": ref_var_same,
        "z3_poison_separated": poison_sep,
        "sweep": sweep,
        "sqlite_streams": sqlite_streams,
    }
    print("LANE4B2_SKILLPOISON_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    run(ROOT)
