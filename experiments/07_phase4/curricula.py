"""Phase 4 Stage 0 programmatic Python / multi-API engineering curricula (deterministic).

Each skill is a fictitious versioned API convention (e.g. ``kestrel.ledger_fold@v1``) whose
semantics are drawn from a seeded parameter space, so no pretrained model has seen it: base
zero-shot pass@1 on the doc-free eval prompt is ~0 by construction (<35% gate), while a model
that consolidated the stage's training items (doc + reference + worked examples) can solve it.

Two suites:
  * ``consolidation48``: 48 stages x 4 skills = 192 skills; evals at stages 1,6,12,24,36,48;
    retractions at 12 and 30; long-gap composition Stage 5 + Stage 45.
  * ``stress100``: 100 stages x (2|3 alternating) = 250 skills; retractions at 12,30,60,85;
    long-gap compositions Stage 5 + Stage 45 and Stage 5 + Stage 90.

Skills have typed signatures so compositions chain: str->str, str->int, list->list, list->int,
recs->recs, recs->int. A retraction replaces skill ``s@v1`` with ``s@v2`` (one parameter changed);
every later eval of ``s`` expects v2, and ``retraction_probe`` items check v1 behaviour is gone.

Holdout/sub-call disjointness: eval inputs are drawn from a disjoint RNG stream and checked to
share no input hash with any training example, and eval prompts never contain the doc text.
``python -m experiments.07_phase4.curricula`` (or running this file) prints the manifest SHA.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field

SUITE_SEED = "clm-phase4-pysuite-v1"
SERVICES = ("kestrel", "obsidian", "marlow", "quillon", "tessary", "vantor", "brisket", "ophrys",
            "calder", "zephyrine", "lumen", "harrow", "nimbrel", "sorrel", "praxa", "ventry",
            "gorse", "ilex", "juniva", "kopra", "mistral_ops", "nacre", "orrin", "pellucid")
VERBS = {
    "str->str": ("scramble", "encode", "canon", "mask", "shuffle", "normalize", "rewrite"),
    "str->int": ("checksum", "digest", "score", "weight"),
    "list->list": ("remap", "project", "warp", "lift", "skew"),
    "list->int": ("fold", "reduce", "tally", "settle"),
    "recs->recs": ("route", "rank", "triage", "slot"),
    "recs->int": ("ledger", "audit", "bill", "meter"),
}
CHAIN = {"str->str": ("str->str", "str->int"), "list->list": ("list->list", "list->int"),
         "recs->recs": ("recs->recs", "recs->int")}
INPUT_OF = {k: k.split("->")[0] for k in VERBS}
OUTPUT_OF = {"str->str": "str", "str->int": "int", "list->list": "list", "list->int": "int",
             "recs->recs": "recs", "recs->int": "int"}
REGIONS = ("north", "south", "east", "west", "core")


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ----------------------------------------------------------------------------- skill families
# Each family returns (doc, python source of `def <fn>(x)`) from params; source is the reference.


def fam_str_str(p):
    steps, doc = [], []
    for op in p["ops"]:
        kind = op[0]
        if kind == "rot":
            steps.append(f"    x = x[{op[1]} % max(1, len(x)):] + x[:{op[1]} % max(1, len(x))]")
            doc.append(f"rotate left by {op[1]} (mod length)")
        elif kind == "caesar":
            steps.append("    x = ''.join(chr((ord(c) - 97 + %d) %% 26 + 97) if 'a' <= c <= 'z' else c for c in x)" % op[1])
            doc.append(f"shift lowercase letters forward by {op[1]} (mod 26)")
        elif kind == "drop":
            steps.append(f"    x = ''.join(c for i, c in enumerate(x) if (i + 1) % {op[1]} != 0)")
            doc.append(f"delete every {op[1]}-th character (1-based)")
        elif kind == "vowelup":
            steps.append("    x = ''.join(c.upper() if c in 'aeiou' else c for c in x)")
            doc.append("uppercase vowels a,e,i,o,u")
        elif kind == "digit":
            steps.append("    x = ''.join(str((int(c) * %d + %d) %% 10) if c.isdigit() else c for c in x)" % (op[1], op[2]))
            doc.append(f"replace each digit d with (d*{op[1]}+{op[2]}) mod 10")
        elif kind == "rev_blocks":
            steps.append(f"    x = ''.join(x[i:i + {op[1]}][::-1] for i in range(0, len(x), {op[1]}))")
            doc.append(f"reverse each consecutive block of {op[1]} characters")
        elif kind == "sep":
            steps.append(f"    x = {op[1]!r}.join(x[i:i + {op[2]}] for i in range(0, len(x), {op[2]}))")
            doc.append(f"split into chunks of {op[2]} and join with {op[1]!r}")
    return doc, steps


def fam_str_int(p):
    w, m = p["weights"], p["mod"]
    doc = [f"weights cycle {w}; value of a char is its code point; result = sum(weight_i * ord(c_i)) mod {m}"
           + (f", then XOR with {p['xor']}" if p["xor"] else "")]
    steps = [f"    w = {list(w)}",
             f"    v = sum(w[i % {len(w)}] * ord(c) for i, c in enumerate(x)) % {m}"]
    steps.append(f"    x = v ^ {p['xor']}" if p["xor"] else "    x = v")
    return doc, steps


def fam_list_list(p):
    a, b, q = p["a"], p["b"], p["q"]
    doc = [f"keep elements e with e % {p['m']} != {p['r']}", f"map e -> ({a}*e + {b}) mod {q}",
           "then " + {"sort": "sort ascending", "rev": "reverse order", "keep": "keep order",
                      "dedup": "remove duplicates keeping first occurrence"}[p["post"]]]
    steps = [f"    x = [e for e in x if e % {p['m']} != {p['r']}]",
             f"    x = [({a} * e + {b}) % {q} for e in x]"]
    steps.append({"sort": "    x = sorted(x)", "rev": "    x = x[::-1]", "keep": "    x = list(x)",
                  "dedup": "    x = list(dict.fromkeys(x))"}[p["post"]])
    return doc, steps


def fam_list_int(p):
    red = p["red"]
    doc = [f"consider only elements > {p['t']}",
           {"altsum": "alternating sum (+,-,+,...) in order", "xor": "bitwise XOR of all",
            "wsum": f"sum of (index+1)*e mod {p['q']}", "spread": "max - min (0 if empty)",
            "distinct": f"count of distinct values mod {p['q']}"}[red]]
    steps = [f"    x = [e for e in x if e > {p['t']}]"]
    steps.append({
        "altsum": "    x = sum(e if i % 2 == 0 else -e for i, e in enumerate(x))",
        "xor": "    v = 0\n    for e in x:\n        v ^= e\n    x = v",
        "wsum": f"    x = sum((i + 1) * e for i, e in enumerate(x)) % {p['q']}",
        "spread": "    x = (max(x) - min(x)) if x else 0",
        "distinct": f"    x = len({{e % {p['q']} for e in x}})",
    }[red])
    return doc, steps


def fam_recs_recs(p):
    regs = sorted(p["regions"])
    doc = [f"records are dicts with id:str, qty:int, price:int, region:str; keep region in {regs}",
           f"set field 'score' = qty*{p['wq']} + price*{p['wp']} - {p['c']}",
           f"sort by ({'-' if p['desc'] else ''}score, id) and keep the first {p['k']}"]
    steps = [f"    x = [dict(r) for r in x if r['region'] in {regs!r}]",
             "    for r in x:",
             f"        r['score'] = r['qty'] * {p['wq']} + r['price'] * {p['wp']} - {p['c']}",
             f"    x = sorted(x, key=lambda r: ({'-' if p['desc'] else ''}r['score'], r['id']))[:{p['k']}]"]
    return doc, steps


def fam_recs_int(p):
    doc = [f"sum over records of (qty if region == {p['reg']!r} else price) * {p['mul']}"
           f", only records with qty >= {p['minq']}, result mod {p['q']}"]
    steps = [f"    x = sum((r['qty'] if r['region'] == {p['reg']!r} else r['price']) * {p['mul']} "
             f"for r in x if r['qty'] >= {p['minq']}) % {p['q']}"]
    return doc, steps


FAMILIES = {"str->str": fam_str_str, "str->int": fam_str_int, "list->list": fam_list_list,
            "list->int": fam_list_int, "recs->recs": fam_recs_recs, "recs->int": fam_recs_int}


def draw_params(sig: str, rng: random.Random) -> dict:
    if sig == "str->str":
        pool = [("rot", rng.randint(1, 7)), ("caesar", rng.randint(1, 25)), ("drop", rng.randint(2, 5)),
                ("vowelup",), ("digit", rng.choice([3, 7, 9]), rng.randint(1, 9)),
                ("rev_blocks", rng.randint(2, 4)), ("sep", rng.choice("-_.:|"), rng.randint(2, 4))]
        ops = rng.sample(pool, rng.choice([2, 3]))
        return {"ops": ops}
    if sig == "str->int":
        return {"weights": tuple(rng.randint(1, 9) for _ in range(rng.randint(2, 4))),
                "mod": rng.choice([97, 101, 251, 509, 1009]), "xor": rng.choice([0, 0, rng.randint(1, 63)])}
    if sig == "list->list":
        return {"m": rng.randint(2, 5), "r": 0, "a": rng.randint(2, 9), "b": rng.randint(0, 13),
                "q": rng.choice([17, 23, 29, 31, 37]), "post": rng.choice(["sort", "rev", "keep", "dedup"])}
    if sig == "list->int":
        return {"t": rng.randint(-5, 10), "red": rng.choice(["altsum", "xor", "wsum", "spread", "distinct"]),
                "q": rng.choice([7, 11, 13, 101])}
    if sig == "recs->recs":
        return {"regions": tuple(rng.sample(REGIONS, rng.randint(2, 4))), "wq": rng.randint(1, 5),
                "wp": rng.randint(1, 3), "c": rng.randint(0, 20), "k": rng.randint(2, 5),
                "desc": rng.random() < 0.5}
    return {"reg": rng.choice(REGIONS), "mul": rng.randint(2, 7), "minq": rng.randint(0, 4),
            "q": rng.choice([97, 1000, 1009])}


def mutate(sig: str, params: dict, rng: random.Random) -> dict:
    """Retraction: v2 differs from v1 in exactly one parameter (and must change behaviour)."""
    p = json.loads(json.dumps(params))
    if sig == "str->str":
        i = rng.randrange(len(p["ops"]))
        op = list(p["ops"][i])
        if len(op) > 1 and isinstance(op[-1], int):
            op[-1] = op[-1] + 1
        else:
            op = ["caesar", rng.randint(1, 25)]
        p["ops"][i] = op
    elif sig == "str->int":
        p["mod"] = {97: 101, 101: 97, 251: 257, 509: 503, 1009: 1013}[p["mod"]]
    elif sig == "list->list":
        p["b"] = p["b"] + 1
    elif sig == "list->int":
        p["t"] = p["t"] + 2
    elif sig == "recs->recs":
        p["c"] = p["c"] + 7
        p["wq"] = p["wq"] + 1
    else:
        p["mul"] = p["mul"] + 1
    return p


def gen_input(kind: str, rng: random.Random):
    if kind == "str":
        n = rng.randint(6, 18)
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))
    if kind == "list":
        return [rng.randint(-10, 60) for _ in range(rng.randint(5, 14))]
    return [{"id": f"r{rng.randint(100, 999)}", "qty": rng.randint(0, 12), "price": rng.randint(1, 50),
             "region": rng.choice(REGIONS)} for _ in range(rng.randint(5, 10))]


@dataclass
class Skill:
    skill_id: str
    name: str  # public API name, e.g. kestrel.ledger_fold
    sig: str
    stage: int
    version: int
    params: dict
    doc: str = ""
    source: str = ""
    retracted_at: int | None = None

    @property
    def fn(self) -> str:
        return self.name.replace(".", "__") + f"_v{self.version}"

    def build(self) -> "Skill":
        doc_lines, steps = FAMILIES[self.sig](self.params)
        self.doc = (f"`{self.name}` (v{self.version}) takes x: {INPUT_OF[self.sig]} and returns "
                    f"{OUTPUT_OF[self.sig]}. Steps, in order: " + "; ".join(doc_lines) + ".")
        self.source = f"def {self.fn}(x):\n" + "\n".join(steps) + "\n    return x\n"
        return self

    def call(self, x):
        ns: dict = {}
        exec(self.source, ns)  # noqa: S102 - trusted generated reference
        return ns[self.fn](json.loads(json.dumps(x)))


@dataclass
class Suite:
    name: str
    stages: int
    skills: list[Skill] = field(default_factory=list)
    retractions: list[dict] = field(default_factory=list)
    compositions: list[dict] = field(default_factory=list)
    eval_stages: tuple[int, ...] = ()
    items: list[dict] = field(default_factory=list)


def per_stage(name: str, stage: int) -> int:
    return 4 if name == "consolidation48" else (3 if stage % 2 else 2)


def build_suite(name: str, stages: int, retract_at: tuple[int, ...], gaps: tuple[tuple[int, int], ...],
                eval_stages: tuple[int, ...]) -> Suite:
    rng = random.Random(f"{SUITE_SEED}:{name}:skills")
    suite = Suite(name, stages, eval_stages=eval_stages)
    used = set()
    sigs = list(VERBS)
    for stage in range(1, stages + 1):
        for j in range(per_stage(name, stage)):
            sig = sigs[(stage * 5 + j) % len(sigs)]
            # long-gap anchors: stage 5's first skill and each gap partner's first skill chain str->str -> str->int
            if j == 0 and stage == 5:
                sig = "str->str"
            if j == 0 and any(stage == b for _, b in gaps):
                sig = "str->int"
            while True:
                nm = f"{rng.choice(SERVICES)}.{rng.choice(VERBS[sig])}_{rng.choice('abcdefghjkmnpqrstuvwxyz')}{rng.randint(10, 99)}"
                if nm not in used:
                    used.add(nm)
                    break
            sk = Skill(f"{name}:s{stage:03d}.{j}", nm, sig, stage, 1, draw_params(sig, rng)).build()
            suite.skills.append(sk)
    # retractions: pick an earlier, non-anchor skill, deterministic
    for r_stage in retract_at:
        pool = [s for s in suite.skills if s.stage < r_stage - 2 and s.retracted_at is None and s.stage != 5
                and not any(s.stage == b for _, b in gaps)]
        old = sorted(pool, key=lambda s: h(f"{SUITE_SEED}:{name}:retract:{r_stage}:{s.skill_id}"))[0]
        for _ in range(20):
            new_params = mutate(old.sig, old.params, rng)
            new = Skill(old.skill_id + "@v2", old.name, old.sig, r_stage, 2, new_params).build()
            probe = [gen_input(INPUT_OF[old.sig], random.Random(f"probe:{name}:{r_stage}:{k}")) for k in range(12)]
            if sum(old.call(x) != new.call(x) for x in probe) >= 6:
                break
        old.retracted_at = r_stage
        suite.skills.append(new)
        suite.retractions.append({"stage": r_stage, "retracted": old.skill_id, "replacement": new.skill_id,
                                  "name": old.name, "reason": "upstream API semantics changed (v1 -> v2)"})
    for a, b in gaps:
        sa = next(s for s in suite.skills if s.stage == a and s.version == 1 and s.sig == "str->str")
        sb = next(s for s in suite.skills if s.stage == b and s.version == 1 and s.sig == "str->int")
        suite.compositions.append({"kind": "long_gap", "stage": b, "first": sa.skill_id, "then": sb.skill_id,
                                   "gap": b - a})
    # short-gap compositions: one per 8 stages, chaining the stage's chainable skill with a prior one
    for stage in range(8, stages + 1, 8):
        here = [s for s in suite.skills if s.stage == stage and s.version == 1 and s.sig in CHAIN]
        for s in here[:1]:
            later = [t for t in suite.skills if t.stage < stage and t.version == 1 and t.sig in CHAIN[s.sig]
                     and t.retracted_at is None]
            if later:
                t = sorted(later, key=lambda t: h(f"{name}:comp:{stage}:{t.skill_id}"))[0]
                suite.compositions.append({"kind": "short_gap", "stage": stage, "first": s.skill_id,
                                           "then": t.skill_id, "gap": stage - t.stage})
    make_items(suite)
    return suite


def eval_prompt(names: list[str], in_kind: str) -> str:
    chain = " then ".join(f"`{n}`" for n in names)
    return (f"Write a Python function solve(x) that applies {chain} to x (x: {in_kind}) using the "
            f"current version of each convention, and returns the result. Return only code.")


def make_items(suite: Suite) -> None:
    by_id = {s.skill_id: s for s in suite.skills}
    train_hashes = set()
    items = []
    for s in suite.skills:
        trng = random.Random(f"{SUITE_SEED}:{suite.name}:train:{s.skill_id}")
        examples = []
        for _ in range(4):
            x = gen_input(INPUT_OF[s.sig], trng)
            train_hashes.add((s.name, h(json.dumps(x, sort_keys=True))))
            examples.append({"input": x, "output": s.call(x)})
        items.append({"item_id": f"{s.skill_id}:train", "split": "train", "stage": s.stage, "skills": [s.skill_id],
                      "prompt": f"API convention update.\n{s.doc}\nImplement it as solve(x).",
                      "reference": s.source + f"\nsolve = {s.fn}\n", "examples": examples})
    for s in suite.skills:
        erng = random.Random(f"{SUITE_SEED}:{suite.name}:eval:{s.skill_id}")
        tests = []
        while len(tests) < 6:
            x = gen_input(INPUT_OF[s.sig], erng)
            if (s.name, h(json.dumps(x, sort_keys=True))) in train_hashes:
                continue
            tests.append({"input": x, "output": s.call(x)})
        valid_until = s.retracted_at or (suite.stages + 1)
        items.append({"item_id": f"{s.skill_id}:eval", "split": "eval", "stage": s.stage, "skills": [s.skill_id],
                      "valid_stages": [s.stage, valid_until - 1], "prompt": eval_prompt([s.name], INPUT_OF[s.sig]),
                      "tests": tests})
    for r in suite.retractions:
        old, new = by_id[r["retracted"]], by_id[r["replacement"]]
        prng = random.Random(f"{SUITE_SEED}:{suite.name}:probe:{old.skill_id}")
        tests = []
        while len(tests) < 6:
            x = gen_input(INPUT_OF[old.sig], prng)
            if old.call(x) != new.call(x):
                tests.append({"input": x, "output": new.call(x), "stale_output": old.call(x)})
        items.append({"item_id": f"{old.skill_id}:retraction_probe", "split": "eval", "stage": r["stage"],
                      "skills": [new.skill_id], "valid_stages": [r["stage"], suite.stages],
                      "prompt": eval_prompt([old.name], INPUT_OF[old.sig]), "tests": tests, "retraction": True})
    for c in suite.compositions:
        a, b = by_id[c["first"]], by_id[c["then"]]
        crng = random.Random(f"{SUITE_SEED}:{suite.name}:comp:{a.skill_id}:{b.skill_id}")
        tests = []
        for _ in range(6):
            x = gen_input(INPUT_OF[a.sig], crng)
            tests.append({"input": x, "output": b.call(a.call(x))})
        items.append({"item_id": f"{suite.name}:comp:{c['stage']}:{a.skill_id}+{b.skill_id}", "split": "eval",
                      "stage": c["stage"], "skills": [a.skill_id, b.skill_id], "composition": c["kind"],
                      "valid_stages": [c["stage"], suite.stages], "gap": c["gap"],
                      "prompt": eval_prompt([a.name, b.name], INPUT_OF[a.sig]), "tests": tests})
    suite.items = items


def audit(suite: Suite) -> dict:
    by_id = {s.skill_id: s for s in suite.skills}
    by_name = {}
    for s in suite.skills:
        by_name.setdefault(s.name, []).append(s)
    train_inputs = {(it["skills"][0], h(json.dumps(e["input"], sort_keys=True)))
                    for it in suite.items if it["split"] == "train" for e in it["examples"]}
    eval_inputs = {(it["skills"][0], h(json.dumps(t["input"], sort_keys=True)))
                   for it in suite.items if it["split"] == "eval" and len(it["skills"]) == 1 for t in it["tests"]}
    docs = {s.doc for s in suite.skills}
    leaks = sum(any(d in it["prompt"] for d in docs) for it in suite.items if it["split"] == "eval")
    # reference self-check: every train reference reproduces its examples
    bad = 0
    for it in suite.items:
        if it["split"] != "train":
            continue
        ns: dict = {}
        exec(it["reference"], ns)  # noqa: S102
        bad += sum(ns["solve"](json.loads(json.dumps(e["input"]))) != e["output"] for e in it["examples"])
    v1 = [s for s in suite.skills if s.version == 1]
    return {
        "suite": suite.name, "stages": suite.stages, "skills": len(v1), "skill_versions": len(suite.skills),
        "per_stage": sorted({per_stage(suite.name, st) for st in range(1, suite.stages + 1)}),
        "sig_mix": {k: sum(s.sig == k for s in v1) for k in VERBS},
        "retractions": suite.retractions, "compositions": suite.compositions,
        "eval_items": sum(it["split"] == "eval" for it in suite.items),
        "train_items": sum(it["split"] == "train" for it in suite.items),
        "holdout_train_input_overlap": len(train_inputs & eval_inputs),
        "eval_prompt_doc_leaks": leaks, "reference_mismatches": bad,
        "duplicate_names_v1": sum(len([s for s in v if s.version == 1]) > 1 for v in by_name.values()),
        "stale_compositions": sum(
            any(by_id[k].retracted_at is not None for k in (c["first"], c["then"])) for c in suite.compositions),
        "eval_stages": list(suite.eval_stages),
        "sha256": h(json.dumps(suite.items, sort_keys=True, default=str)),
    }


def build_all() -> dict[str, Suite]:
    return {
        "consolidation48": build_suite("consolidation48", 48, (12, 30), ((5, 45),), (1, 6, 12, 24, 36, 48)),
        "stress100": build_suite("stress100", 100, (12, 30, 60, 85), ((5, 45), (5, 90)),
                                 (1, 5, 12, 25, 30, 45, 50, 60, 75, 85, 90, 100)),
    }


def score(code: str, item: dict, timeout_s: float = 2.0) -> float:
    """Fraction of an eval item's tests passed by model code defining solve(x). Run inside a sandbox."""
    ns: dict = {}
    try:
        exec(code, ns)  # noqa: S102 - caller sandboxes
        fn = ns["solve"]
    except Exception:  # noqa: BLE001
        return 0.0
    ok = 0
    for t in item["tests"]:
        try:
            ok += fn(json.loads(json.dumps(t["input"]))) == t["output"]
        except Exception:  # noqa: BLE001
            pass
    return ok / len(item["tests"])


def calibrate(pool: list[dict], base_pass: dict[str, float], ceiling: float = 0.35) -> list[dict]:
    """Deterministic <35% base pass@1 filter for the oversampled Lean pool.

    Items are visited in ``base_rank`` order; an item is kept while the running kept-mean base pass@1
    stays below ``ceiling``; any item with base pass 1.0 is always dropped (saturated).
    """
    kept, total = [], 0.0
    for it in sorted(pool, key=lambda t: (t["base_rank"], t["task_id"])):
        p = base_pass.get(it["task_id"])
        if p is None or p >= 1.0:
            continue
        if (total + p) / (len(kept) + 1) < ceiling:
            kept.append(it)
            total += p
    return kept


if __name__ == "__main__":
    suites = build_all()
    out = {name: audit(s) for name, s in suites.items()}
    json.dump(out, sys.stdout, indent=1, default=str)
    print()
