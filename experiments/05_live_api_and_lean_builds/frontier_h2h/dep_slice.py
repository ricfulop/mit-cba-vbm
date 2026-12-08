"""Build the dependency-closed slice for the VBM dependency-reuse comparison, once, with a receipt.

A composition in the Python suite is evaluated at a stage and uses two skills, inner and outer. The stream order is
train, then evaluate: a stage's new skills are trained before that stage's compositions are evaluated. So "earlier
in the stream" here means introduced at or before the composition's eval stage. Every composition's eval stage
holds a skill it uses, so a strictly earlier stage is not available; the receipt counts that.

A composition is eligible when it is not invalidated, both dependencies are training skills introduced by its eval
stage, and neither dependency is retracted at or before that stage. The draw takes whole compositions (all eight
eval rows of each) per stream, in proportion to the eligible counts, by seeded hash order. Repeats are exact copies
of a seeded set of selected rows, placed after the last row of their stage, so each repeat's original is earlier
and no retraction falls between them. Every holdout row is kept, in source order.

The dependency pack holds what a dependency arm may see for each skill it uses: the skill's prompt, its training
pairs and its stage and retraction fields. It never carries eval pairs or the reference source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .sample_manifest import allocate, ticket

DEFAULT_N_COMPS = 14
DEFAULT_N_REPEATS = 8
DEFAULT_SEED = 7
RULE = (
    "compositions eligible when not invalidated, both dependencies are training skills introduced at or before the "
    "eval stage, and neither is retracted at or before it; seeded hash-order draw of whole compositions per stream in "
    "proportion to eligible counts; seeded repeats of selected rows placed after the last row of their stage; every "
    "holdout row kept in source order"
)
PACK_FIELDS = ("skill_id", "name", "signature", "prompt", "train", "stage", "retracted_at", "role", "supersedes",
               "version")
REPEAT_SUFFIX = "~r1"
EVAL_ROWS_PER_COMP = 8
LONG_GAP_KIND = "long_gap"
CAUSAL_DEFINITION = (
    "Stream order is train, then evaluate: a stage's skills are trained before that stage's compositions are "
    "evaluated. A dependency is therefore causally available to a composition when its skill is introduced at or "
    "before the composition's eval stage and is not retracted by then. The stricter reading, introduced before the "
    "eval stage, is reported separately as comps_with_both_dependencies_strictly_earlier."
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def comp_id_of(task_id: str) -> str:
    """'comp:<comp_id>#e<k>' -> '<comp_id>'."""
    return task_id[len("comp:"):].split("#", 1)[0]


def dependency_facts(comp: dict, skills: dict[str, dict]) -> dict[str, dict] | None:
    """The inner and outer skill rows when the composition is eligible, else None."""
    eval_stage = comp["eval_at_stage"]
    if comp["invalidated_at_stage"] is not None:
        return None
    facts = {}
    for role in ("inner", "outer"):
        skill = skills[comp[role]]
        if skill["role"] != "train" or skill["stage"] > eval_stage:
            return None
        if skill["retracted_at"] is not None and skill["retracted_at"] <= eval_stage:
            return None
        facts[role] = skill
    return facts


def is_long_gap(comp: dict) -> bool:
    """True for a composition the suite labels as a long-gap family (kind 'long_gap_*')."""
    return str(comp.get("kind", "")).startswith(LONG_GAP_KIND)


def build(population_text: str, suites: dict[str, tuple[dict, list[dict]]], n_comps: int, n_repeats: int,
          seed: int) -> tuple[str, str, dict]:
    """(manifest text, dependency pack text, receipt fields) for the slice."""
    evals_by_comp: dict[str, list[tuple[int, str, dict]]] = {}
    holdout_raw: list[str] = []
    for raw in population_text.splitlines(keepends=True):
        if not raw.strip():
            continue
        if not raw.endswith("\n"):
            raw += "\n"
        row = json.loads(raw)
        if row["split"] == "holdout":
            holdout_raw.append(raw)
        elif row["split"] == "eval" and row["task_id"].startswith("comp:"):
            k = int(row["task_id"].rsplit("#e", 1)[1])
            evals_by_comp.setdefault(comp_id_of(row["task_id"]), []).append((k, raw, row))

    eligible: dict[str, list[dict]] = {}
    skills_all: dict[str, dict] = {}
    for stream, (skills, comps) in suites.items():
        skills_all.update(skills)
        eligible[stream] = [comp for comp in comps
                            if comp["comp_id"] in evals_by_comp and dependency_facts(comp, skills) is not None]
    sizes = {stream: len(pool) for stream, pool in eligible.items()}
    shares, quotas = allocate(sizes, n_comps)

    chosen: list[dict] = []
    for stream in sorted(eligible):
        ranked = sorted(eligible[stream], key=lambda comp: ticket(seed, comp["comp_id"]))
        for comp in ranked[: shares[stream]]:
            chosen.append({**comp, "_stream": stream})

    base: list[tuple[int, str, int, str, dict]] = []
    for comp in chosen:
        members = sorted(evals_by_comp[comp["comp_id"]], key=lambda item: item[0])
        if [k for k, _, _ in members] != list(range(EVAL_ROWS_PER_COMP)):
            raise ValueError(f"composition {comp['comp_id']} does not have eval rows e0 to e"
                             f"{EVAL_ROWS_PER_COMP - 1}: {[k for k, _, _ in members]}")
        for k, raw, row in members:
            base.append((comp["eval_at_stage"], comp["comp_id"], k, raw, row))
    base.sort(key=lambda item: (item[0], item[1], item[2]))

    repeat_src = sorted(base, key=lambda item: ticket(seed, "repeat:" + item[4]["task_id"]))[:n_repeats]
    repeat_ids = {item[4]["task_id"] for item in repeat_src}
    lines: list[str] = []
    repeats: list[dict] = []
    for stage in sorted({item[0] for item in base}):
        block = [item for item in base if item[0] == stage]
        lines += [item[3] for item in block]
        for item in block:
            if item[4]["task_id"] in repeat_ids:
                row = dict(item[4])
                row["task_id"] = item[4]["task_id"] + REPEAT_SUFFIX
                lines.append(json.dumps(row, sort_keys=True) + "\n")
                repeats.append({"of": item[4]["task_id"], "repeat_task_id": row["task_id"], "eval_stage": stage})
    lines += holdout_raw
    manifest_text = "".join(lines)

    dep_ids: list[str] = []
    for comp in chosen:
        for role in ("inner", "outer"):
            if comp[role] not in dep_ids:
                dep_ids.append(comp[role])
    pack_text = "".join(
        json.dumps({field: skills_all[sid][field] for field in PACK_FIELDS}, sort_keys=True) + "\n"
        for sid in dep_ids
    )

    comps_info = []
    for comp in chosen:
        facts = dependency_facts(comp, skills_all)
        comps_info.append({
            "comp_id": comp["comp_id"], "stream": comp["_stream"], "eval_at_stage": comp["eval_at_stage"],
            "gap": comp.get("gap"), "rows": len(evals_by_comp[comp["comp_id"]]),
            "inner": comp["inner"], "inner_stage": facts["inner"]["stage"],
            "inner_retracted_at": facts["inner"]["retracted_at"],
            "outer": comp["outer"], "outer_stage": facts["outer"]["stage"],
            "outer_retracted_at": facts["outer"]["retracted_at"],
        })
    dep_fields = [(c, role) for c in comps_info for role in ("inner", "outer")]
    strictly_earlier = sum(1 for c in comps_info
                           if c["inner_stage"] < c["eval_at_stage"] and c["outer_stage"] < c["eval_at_stage"])
    base_rows = len(base)
    long_eligible = sorted(c["comp_id"] for pool in eligible.values() for c in pool if is_long_gap(c))
    long_chosen = [c for c in chosen if is_long_gap(c)]
    return manifest_text, pack_text, {
        "causal_definition": CAUSAL_DEFINITION,
        "long_gap": {
            "definition": "compositions the suite labels kind 'long_gap_*': their two dependencies are introduced "
                          "far apart in the stream",
            "eligible": len(long_eligible),
            "eligible_ids": long_eligible,
            "chosen": len(long_chosen),
            "chosen_ids": [c["comp_id"] for c in long_chosen],
            "chosen_gaps": sorted({c.get("gap") for c in long_chosen}, key=lambda g: (g is None, g or 0)),
        },
        "eligible_comps": sizes,
        "shares": {stream: shares[stream] for stream in sorted(shares)},
        "quota": {stream: round(float(quotas[stream]), 4) for stream in sorted(quotas)},
        "comps": comps_info,
        "repeats": repeats,
        "counts": {"eval_rows": base_rows + len(repeats), "base_rows": base_rows, "repeat_rows": len(repeats),
                   "holdout_rows": len(holdout_raw), "dependency_skills": len(dep_ids)},
        "closure": {
            "comps": len(comps_info),
            "dependencies_introduced_by_eval_stage": sum(
                1 for c, role in dep_fields if c[f"{role}_stage"] <= c["eval_at_stage"]),
            "dependencies_not_retracted_before_eval": sum(
                1 for c, role in dep_fields
                if c[f"{role}_retracted_at"] is None or c[f"{role}_retracted_at"] > c["eval_at_stage"]),
            "comps_with_both_dependencies_strictly_earlier": strictly_earlier,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the dependency-closed slice and write its receipt once.")
    parser.add_argument("--population", type=Path, required=True, help="clean population manifest JSONL")
    parser.add_argument("--suite-root", type=Path, required=True, help="Stage 0 suite directory")
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--out-pack", type=Path, required=True)
    parser.add_argument("--out-receipt", type=Path, required=True)
    parser.add_argument("--n-comps", type=int, default=DEFAULT_N_COMPS)
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    for path in (args.out_manifest, args.out_pack, args.out_receipt):
        if path.exists():
            print(f"refusing to overwrite {path}: a locked slice is written once", file=sys.stderr)
            return 2
    population_bytes = args.population.read_bytes()
    suites = {}
    for stream in ("s48", "s100"):
        skills = {row["skill_id"]: row for row in _rows(args.suite_root / stream / "skills.jsonl")}
        suites[stream] = (skills, _rows(args.suite_root / stream / "compositions.jsonl"))
    try:
        manifest_text, pack_text, parts = build(population_bytes.decode("utf-8"), suites, args.n_comps,
                                                args.n_repeats, args.seed)
    except (ValueError, KeyError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    manifest_bytes, pack_bytes = manifest_text.encode("utf-8"), pack_text.encode("utf-8")
    receipt = {
        "rule": RULE,
        "seed": args.seed,
        "n_comps": args.n_comps,
        "n_repeats": args.n_repeats,
        "source": {"population": {"path": str(args.population), "sha256": _sha256(population_bytes)},
                   "suite_root": str(args.suite_root),
                   "suite_manifest_sha256": _sha256((args.suite_root / "manifest.json").read_bytes())},
        "output": {"manifest": {"path": str(args.out_manifest), "sha256": _sha256(manifest_bytes)},
                   "pack": {"path": str(args.out_pack), "sha256": _sha256(pack_bytes)}},
        **parts,
    }
    receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    for path, body in ((args.out_manifest, manifest_bytes), (args.out_pack, pack_bytes),
                       (args.out_receipt, receipt_bytes)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    print(json.dumps({"manifest": str(args.out_manifest), "receipt": str(args.out_receipt),
                      "counts": parts["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
