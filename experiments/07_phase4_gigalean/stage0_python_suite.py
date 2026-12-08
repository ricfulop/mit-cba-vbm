"""Stage 0 (Python half): build, audit and pin the Phase 4 private multi-API curricula.

Writes <out>/{s48,s100}/{skills,holdout,compositions,retractions}.jsonl + schedule.json,
and <out>/manifest.json with sha256 per file. The build runs twice and must be
byte-identical (determinism gate). Prints compact <32 KiB JSON lines only.

Usage: python experiments/07_phase4_gigalean/stage0_python_suite.py [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE.parents[1]))

from python_api_suite import STREAMS, audit_stream, build_stream  # noqa: E402

try:
    import orx_run as reporter
except Exception:  # pragma: no cover
    reporter = None

GIGALEAN_COMMIT = "423f3d4973f31aac82f408780025cd1cc148026a"
NATURAL_GATE = 0.35


def emit(tag: str, obj) -> None:
    line = f"{tag} " + json.dumps(obj, sort_keys=True, separators=(",", ":"))
    assert len(line.encode()) < 32 * 1024, f"{tag} line too large"
    print(line, flush=True)


def write_stream(data: dict, root: Path) -> dict[str, str]:
    d = root / data["stream"]
    d.mkdir(parents=True, exist_ok=True)
    shas = {}
    for key in ("skills", "holdout", "compositions", "retractions"):
        p = d / f"{key}.jsonl"
        p.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in data[key]))
        shas[f"{data['stream']}/{key}.jsonl"] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = d / "schedule.json"
    p.write_text(json.dumps(data["schedule"], sort_keys=True, indent=1))
    shas[f"{data['stream']}/schedule.json"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return shas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("ORX_ARTIFACTS_DIR", "artifacts") + "/stage0_python_suite")
    args = ap.parse_args()
    out = Path(args.out)
    if reporter:
        reporter.plan([{"phase": "build", "of": len(STREAMS), "unit": "streams"},
                       {"phase": "determinism", "of": len(STREAMS), "unit": "streams"}])
        p = reporter.progress(total=len(STREAMS), phase="build", unit="streams", interval=0.0)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    gen_sha = hashlib.sha256((HERE / "lib" / "python_api_suite.py").read_bytes()).hexdigest()
    manifest = {"generator_sha256": gen_sha, "repo_commit": commit, "gigalean_commit": GIGALEAN_COMMIT,
                "python": sys.version.split()[0], "files": {}, "audits": {}, "gates": {}}
    ok = True
    for name, cfg in STREAMS.items():
        data = build_stream(name, **cfg)
        audit = audit_stream(data)
        manifest["files"].update(write_stream(data, out))
        manifest["audits"][name] = audit
        expected = cfg["n_stages"] * cfg["per_stage"]
        gates = {
            "skill_count_ok": audit["n_train_skills_v1"] == expected,
            "zero_violations": all(audit[k] == 0 for k in audit if k.endswith("_violations")
                                   or k == "composition_reference_mismatch"),
            "natural_default_below_35pct": audit["natural_default_eval_pass_mean"] < NATURAL_GATE,
            "all_controls_discriminated": audit["skills_with_all_controls_discriminated"] == len(data["skills"]),
            "unique": audit["unique_names"] and audit["unique_params"],
            "long_gap_present": all(v > 0 for v in audit["long_gap_compositions"].values())
                                and len(audit["long_gap_compositions"]) == len(cfg["long_gap"]),
        }
        manifest["gates"][name] = gates
        ok &= all(gates.values())
        emit("STREAM_AUDIT", {"stream": name, **audit})
        emit("STREAM_GATES", {"stream": name, **gates})
        if reporter:
            p.step(1, **{f"{name}_skills": audit["n_train_skills_v1"],
                         f"{name}_natural_pass": audit["natural_default_eval_pass_mean"]})
    if reporter:
        p.phase("determinism", total=len(STREAMS), unit="streams")
    for name, cfg in STREAMS.items():
        again = build_stream(name, **cfg)
        tmp = out / ".det"
        shas = write_stream(again, tmp)
        same = all(manifest["files"][k] == v for k, v in shas.items())
        manifest["gates"][name]["deterministic_rebuild"] = same
        ok &= same
        if reporter:
            p.step(1, **{f"{name}_deterministic": int(same)})
    shutil.rmtree(out / ".det", ignore_errors=True)
    manifest["all_gates_pass"] = ok
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1))
    emit("MANIFEST", {"files": manifest["files"], "generator_sha256": gen_sha, "all_gates_pass": ok,
                      "manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()})
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
