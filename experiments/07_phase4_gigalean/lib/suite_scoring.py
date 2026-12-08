"""Scoring + zero-shot calibration hook for the Phase 4 private multi-API suite.

Lane 1/2 containers call ``calibrate(skills, generate)`` with the frozen base model's
``generate(prompt) -> code`` before stage 1. The suite gate is mean base pass@1 < 0.35;
``drop_ids`` lists per-skill outliers (pass@1 >= 0.35) to exclude from G_ret denominators.

Candidate code runs in a fresh ``python -I`` subprocess with a wall-clock timeout.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Callable, Iterable

_RUNNER = r"""
import json, sys
spec = json.loads(sys.stdin.read())
ns = {}
try:
    exec(spec["code"], ns)
    fn = ns[spec["name"]]
except Exception as e:
    print(json.dumps({"compile_error": type(e).__name__})); sys.exit(0)
hits = []
for x, y in spec["cases"]:
    try:
        hits.append(json.loads(json.dumps(fn(x))) == y)
    except Exception:
        hits.append(False)
print(json.dumps({"hits": hits}))
"""


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.S)
    return m[-1] if m else text


def score(name: str, code: str, cases: list, timeout: float = 5.0) -> float:
    """Fraction of ``cases`` ([[input, expected], ...]) the candidate's ``name`` reproduces."""
    try:
        out = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=json.dumps(
            {"code": extract_code(code), "name": name, "cases": cases}), capture_output=True,
            text=True, timeout=timeout)
        res = json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return 0.0
    hits = res.get("hits") or []
    return sum(hits) / len(cases) if hits else 0.0


def calibrate(skills: Iterable[dict], generate: Callable[[str], str], gate: float = 0.35) -> dict:
    per = {}
    for s in skills:
        per[s["skill_id"]] = score(s["name"], generate(s["prompt"]), s["eval"])
    mean = sum(per.values()) / max(len(per), 1)
    return {"mean_pass": mean, "gate": gate, "gate_pass": mean < gate,
            "drop_ids": sorted(k for k, v in per.items() if v >= gate), "per_skill": per}
