"""Join Lean Stage 0 / calibration run logs onto the unique task ids (#16366).

Runs launched before f6511dc keyed tasks by h(file::name), which collides for same-name
declarations in one file (Glivenko.lean `not_exists_isPseudocomplementOf_a`, offsets 49267/61792).
This maps every legacy id that names exactly one manifest task to its new id and drops ambiguous
ones: their calibration generation was overwritten, and their Stage 0 sorry check shared a temp
file, so neither counts as evidence (both go to `recheck`).

Usage: python lean_calib_join.py MANIFEST.json OUT_DIR LOG [LOG ...]
  LOG holds `STAGE0 CALIB_RESULTS <part> [...]` (calibration) or `STAGE0 LEAN_TASKS <part> [...]` (Stage 0).
Writes OUT_DIR/<log stem>.join.json: summary, per-task pass (new ids), the recomputed <35% kept set.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from curricula import calibrate  # noqa: E402

def _h(text: str) -> str:  # == stage0_lean_curriculum.h (that module needs the run-time orx_run)
    return hashlib.sha256(text.encode()).hexdigest()


def task_key(t: dict) -> str:  # == stage0_lean_curriculum.task_key
    return "lean26:" + _h(f"{t['file']}::{t['name']}::{t['span'][0]}")[:12]


def legacy_task_key(t: dict) -> str:
    return "lean26:" + _h(t["file"] + "::" + t["name"])[:12]


LINE = re.compile(r"STAGE0 (CALIB_RESULTS|LEAN_TASKS) \d+ (\[.*\])\s*$")


def parse(log: Path) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for line in log.read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if m:
            out[m.group(1)].extend(json.loads(m.group(2)))
    return out


def id_map(manifest: list[dict]) -> tuple[dict[str, str], set[str]]:
    by_legacy = collections.defaultdict(list)
    for t in manifest:
        by_legacy[t.get("legacy_task_id", t["task_id"])].append(t["task_id"])
    ambiguous = {k for k, v in by_legacy.items() if len(v) > 1}
    mapping = {k: v[0] for k, v in by_legacy.items() if len(v) == 1}
    mapping |= {t["task_id"]: t["task_id"] for t in manifest}  # logs already on new ids pass through
    return mapping, ambiguous


def join_calibration(rows: list[dict], manifest: list[dict]) -> dict:
    mapping, ambiguous = id_map(manifest)
    by_id = {t["task_id"]: t for t in manifest}
    recheck = sorted(n for t in manifest if t.get("legacy_task_id") in ambiguous for n in [t["task_id"]])
    passes, dropped, unknown = {}, 0, []
    for r in rows:
        if r["task_id"] in ambiguous:
            dropped += 1
            continue
        new = mapping.get(r["task_id"])
        if new is None:
            unknown.append(r["task_id"])
            continue
        if r.get("pass") is not None:
            passes[new] = float(r["pass"])
    by_split = {}
    for sp in ("curriculum", "holdout"):
        xs = [p for k, p in passes.items() if by_id[k]["split"] == sp]
        by_split[sp] = {"n": len(xs), "pass": int(sum(xs)), "pass_at_1": round(sum(xs) / max(1, len(xs)), 4)}
    pool = [t for t in manifest if t["split"] == "curriculum" and t["task_id"] in passes]
    kept = calibrate(pool, passes, 0.35)
    return {"summary": {"rows": len(rows), "scored": len(passes), "dropped_ambiguous_rows": dropped,
                        "unknown_ids": unknown, "recheck": recheck, "by_split": by_split,
                        "calibrated_kept": len(kept),
                        "calibrated_kept_mean": round(sum(passes[t["task_id"]] for t in kept) / max(1, len(kept)), 4)},
            "pass": passes, "kept": [t["task_id"] for t in kept]}


def join_stage0(rows: list[dict], manifest: list[dict]) -> dict:
    _, ambiguous = id_map(manifest)
    known = {t["task_id"] for t in manifest}
    out, recheck = [], []
    for r in rows:
        new = task_key(r)  # Stage 0 rows carry file/name/span, so the new id is exact
        legacy = legacy_task_key(r)
        row = r | {"task_id": new, "legacy_task_id": legacy}
        if legacy in ambiguous:  # shared temp file: the logged check may belong to the other declaration
            row["check"] = dict(r.get("check") or {}) | {"ok": None, "needs_recheck": True}
            recheck.append(new)
        out.append(row)
    # Stage 0 emits only tasks whose sorry variant passed the axiom gate (`ok`), without the check
    # dict; a row counts as verified unless it needs a recheck.
    ok = [r for r in out if (r.get("check") or {}).get("ok", True) is True]
    return {"summary": {"rows": len(out), "verified_tasks": len(ok), "recheck": sorted(recheck),
                        "not_in_manifest": sorted({r["task_id"] for r in out} - known)},
            "tasks": out}


def main(manifest: str, out_dir: str, *logs: str) -> None:
    tasks = json.loads(Path(manifest).read_text())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for log in map(Path, logs):
        parsed = parse(log)
        res = {}
        if parsed.get("CALIB_RESULTS"):
            res["calibration"] = join_calibration(parsed["CALIB_RESULTS"], tasks)
        if parsed.get("LEAN_TASKS"):
            res["stage0"] = join_stage0(parsed["LEAN_TASKS"], tasks)
        dest = Path(out_dir) / f"{log.stem}.join.json"
        dest.write_text(json.dumps(res, indent=1, sort_keys=True))
        print(json.dumps({"log": str(log), "out": str(dest),
                          **{k: v["summary"] for k, v in res.items()}}, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
