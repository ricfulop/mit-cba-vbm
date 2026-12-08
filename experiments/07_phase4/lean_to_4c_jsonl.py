"""Convert the Stage 0 Lean manifest to @caret's Lane 4C task JSONL schema.

Usage: python lean_to_4c_jsonl.py MANIFEST.json FORMAL_PAPERS_2026_CHECKOUT OUT.jsonl [KEPT_IDS.json]
Fields: task_id, domain=lean4, split (calibration|eval|holdout), prompt (file prefix + statement,
same text the calibration run sends), expected=null, pinned_sha, deps=[[repo, path]], synthetic=false,
plus Lean extras (file, name, span, file_sha256, statement_sha256) for the checker.
Split: Stage 0 holdout -> holdout; curriculum tasks in KEPT_IDS (the <35% calibrated set) -> eval;
other curriculum tasks -> calibration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("orx_run", type(sys)("orx_run"))

import stage0_lean_curriculum as s0  # noqa: E402

REPO = "google-deepmind/formal-papers-2026"


def prompt_for(src: str, task: dict, prefix_chars: int = 16000) -> str:
    # Mirrors lean_calibrate.make_prompt without importing its vLLM config.
    import re
    header_end = 0
    for m in re.finditer(r"(?m)^import .*$", src):
        header_end = m.end()
    body = src[header_end:task["span"][0]]
    if len(body) > prefix_chars:
        body = "\n-- [earlier declarations omitted]\n" + body[-prefix_chars:]
    return (f"File `{task['file']}` (Lean 4, Mathlib):\n```lean\n{src[:header_end]}{body}{task['statement']} := by\n```\n"
            "Write the tactic proof.")


def main(manifest: str, checkout: str, out: str, kept: str | None = None) -> None:
    tasks = json.loads(Path(manifest).read_text())
    kept_ids = set(json.loads(Path(kept).read_text())) if kept else None
    root = Path(checkout)
    n = {"calibration": 0, "eval": 0, "holdout": 0}
    with open(out, "w") as fh:
        for t in sorted(tasks, key=lambda t: (t["base_rank"], t["task_id"])):
            src = (root / t["file"]).read_text(encoding="utf-8")
            if s0.h(src) != t["file_sha256"]:
                raise SystemExit(f"file hash mismatch: {t['file']}")
            body = src[t["span"][0]:t["span"][1]]
            statement = body[:body.find(":= by")].rstrip()
            split = ("holdout" if t["split"] == "holdout"
                     else "eval" if kept_ids is None or t["task_id"] in kept_ids else "calibration")
            n[split] += 1
            row = {"task_id": t["task_id"], "domain": "lean4", "split": split,
                   "prompt": prompt_for(src, t | {"statement": statement}), "expected": None,
                   "pinned_sha": s0.PAPERS_SHA, "deps": [[REPO, t["file"]]], "synthetic": False,
                   "file": t["file"], "name": t["name"], "span": t["span"],
                   "file_sha256": t["file_sha256"], "statement_sha256": t["statement_sha256"]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Old (file::name) ids collide (#16366); the 4C Task schema has no slot for them, so the
    # new->legacy map goes in a sidecar for joining runs that predate the fix.
    migration = {t["task_id"]: t["legacy_task_id"] for t in tasks if t.get("legacy_task_id")}
    if migration:
        Path(out + ".id_migration.json").write_text(json.dumps(migration, indent=0, sort_keys=True))
    print(json.dumps({"rows": sum(n.values()), **n, "migrated_ids": len(migration), "out": out}))


if __name__ == "__main__":
    main(*sys.argv[1:])
