"""Deterministic private multi-API engineering curriculum for Phase 4 continual tournaments.

Each skill is one function of a fictional private service API whose contract hides
arbitrary seeded constants (fee tiers, hash multipliers, weekend sets, ...). The
prompt names the function and its purpose but none of the constants, so a base model
can only pass by having learned the contract from the stage's training examples.

Streams
-------
* ``s48``  : 48 consolidation stages x 4 skills = 192 skills, retractions at 12/30.
* ``s100`` : 100-stage stress stream x 3 skills = 300 skills, retractions at 12/30/60/85.

Both streams carry forced type-compatible long-gap pairs (Stage 5 + Stage 45, and
Stage 5 + Stage 90 for s100), per-eval-stage compositions with an earlier skill,
never-trained holdout skills, and exact 0/N disjointness audits:
train vs eval inputs per skill, composition root inputs vs the inner skill's train
inputs, and composition sub-call inputs (inner output) vs the outer skill's train inputs.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable

# Value types: I=int, S=str, L=list[int]
API_NAMES = (
    "ledgr", "quarry", "vaultkit", "tessel", "orrin", "plume", "brisk", "cinder",
    "dovetail", "ember", "fathom", "gantry", "halyard", "isthmus", "jetty", "kestrel",
    "lantern", "marrow", "nimbus", "obelisk", "parapet", "quiver", "rampart", "sextant",
)
N_TRAIN = 16
N_EVAL = 8
N_POOL = 48


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _safe(f: Callable) -> Callable:
    """Control variants may be ill-formed on some inputs; treat a crash as a distinct output."""
    def g(x):
        try:
            return f(x)
        except Exception as e:  # noqa: BLE001
            return ("__error__", type(e).__name__)
    return g


def compile_src(src: str, name: str) -> Callable:
    ns: dict[str, Any] = {}
    exec(compile(src, f"<skill {name}>", "exec"), ns)  # trusted, generated here
    return ns[name]


# ---------------------------------------------------------------- input samplers
def _rand_int(r: random.Random) -> int:
    return r.choice((r.randint(0, 99), r.randint(100, 9_999), r.randint(10_000, 250_000)))


def _rand_str(r: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.,;:/"
    words = ["".join(r.choice(alphabet) for _ in range(r.randint(1, 7))) for _ in range(r.randint(1, 5))]
    return r.choice((" ", ",", ";", "|", "/")).join(words)


def _rand_list(r: random.Random) -> list[int]:
    return [r.randint(0, 40) for _ in range(r.randint(1, 12))]


def _rand_flags(r: random.Random) -> list[int]:
    return sorted(r.sample(range(8), r.randint(0, 8)))


def _rand_attempt(r: random.Random) -> int:
    return r.randint(0, 200)


SAMPLERS = {"I": _rand_int, "S": _rand_str, "L": _rand_list, "F": _rand_flags, "A": _rand_attempt}


# ---------------------------------------------------------------- skill families
@dataclass(frozen=True)
class Family:
    key: str
    tin: str   # sampler key for inputs (F = flag list, also typed L)
    tout: str
    purpose: str
    sample: Callable[[random.Random], dict]
    render: Callable[[str, dict], str]
    natural: dict  # the "obvious" convention a model would guess without training

    @property
    def in_type(self) -> str:
        return {"F": "L", "A": "I"}.get(self.tin, self.tin)


def _fee_sample(r):
    t1 = r.choice((500, 1_000, 2_500, 5_000)); t2 = t1 * r.choice((4, 8, 20))
    return {"t1": t1, "t2": t2, "r0": r.randint(150, 450), "r1": r.randint(90, 300),
            "r2": r.randint(40, 200), "rnd": r.choice(("floor", "ceil", "half_even")),
            "min_fee": r.choice((0, 5, 25, 30, 50))}


def _fee_render(n, p):
    rnd = {"floor": "", "ceil": "    if r:\n        q += 1\n",
           "half_even": "    if 2 * r > 10000 or (2 * r == 10000 and q % 2):\n        q += 1\n"}[p["rnd"]]
    return (f"def {n}(amount):\n    if amount < {p['t1']}:\n        bp = {p['r0']}\n"
            f"    elif amount < {p['t2']}:\n        bp = {p['r1']}\n    else:\n        bp = {p['r2']}\n"
            f"    q, r = divmod(amount * bp, 10000)\n{rnd}    return max(q, {p['min_fee']})\n")


def _hash_sample(r):
    return {"seed": r.randint(1, 9_999), "mul": r.choice((33, 37, 131, 257, 1_000_003)),
            "mod": r.choice((65_521, 1_000_003, 2_147_483_647, 999_983))}


def _hash_render(n, p):
    return (f"def {n}(text):\n    h = {p['seed']}\n    for ch in text:\n"
            f"        h = (h * {p['mul']} + ord(ch)) % {p['mod']}\n    return h\n")


def _slug_sample(r):
    return {"case": r.choice(("lower", "upper")), "sep": r.choice(("_", ".", "~", "+")),
            "maxlen": r.choice((6, 9, 12, 16)), "prefix": r.choice(("", "k", "x9", "id"))}


def _slug_render(n, p):
    return (f"def {n}(text):\n    out, prev = [], False\n    for ch in text.{p['case']}():\n"
            f"        if ch.isalnum():\n            out.append(ch)\n            prev = False\n"
            f"        elif out and not prev:\n            out.append({p['sep']!r})\n            prev = True\n"
            f"    s = ''.join(out).strip({p['sep']!r})[:{p['maxlen']}]\n    return {p['prefix']!r} + s\n")


def _rot_sample(r):
    return {"k": r.randint(1, 25), "d": r.randint(1, 9), "b": r.randint(2, 5)}


def _rot_render(n, p):
    return (f"def {n}(text):\n    out = []\n    for ch in text:\n"
            f"        if 'a' <= ch <= 'z':\n            out.append(chr((ord(ch) - 97 + {p['k']}) % 26 + 97))\n"
            f"        elif 'A' <= ch <= 'Z':\n            out.append(chr((ord(ch) - 65 + {p['k']}) % 26 + 65))\n"
            f"        elif ch.isdigit():\n            out.append(str((int(ch) + {p['d']}) % 10))\n"
            f"        else:\n            out.append(ch)\n    s = ''.join(out)\n"
            f"    return ''.join(s[i:i + {p['b']}][::-1] for i in range(0, len(s), {p['b']}))\n")


def _backoff_sample(r):
    return {"base": r.choice((50, 75, 120, 200, 250)), "fac": r.choice((2, 3)),
            "cap": r.choice((5_000, 12_000, 30_000, 45_000)), "amax": r.choice((10, 16, 24)),
            "j": r.randint(3, 97), "jm": r.choice((37, 101, 250))}


def _backoff_render(n, p):
    return (f"def {n}(attempt):\n    a = min(attempt, {p['amax']})\n"
            f"    return min({p['cap']}, {p['base']} * {p['fac']} ** a) + (attempt * {p['j']}) % {p['jm']}\n")


def _biz_sample(r):
    return {"n": r.randint(2, 15), "weekend": sorted(r.choice(((5, 6), (4, 5), (6,), (0, 6), (3, 4)))),
            "hol": sorted(r.sample(range(365), r.randint(2, 6)))}


def _biz_render(n, p):
    return (f"def {n}(day):\n    left, d = {p['n']}, day\n    while left:\n        d += 1\n"
            f"        if d % 7 not in {tuple(p['weekend'])!r} and d % 365 not in {tuple(p['hol'])!r}:\n"
            f"            left -= 1\n    return d\n")


def _dfa_sample(r):
    k = r.randint(3, 5); e = r.randint(2, 4)
    names = r.sample(["idle", "armed", "held", "draining", "sealed", "open", "fault", "parked"], k)
    return {"states": names, "e": e, "table": [[r.randrange(k) for _ in range(e)] for _ in range(k)],
            "start": r.randrange(k)}


def _dfa_render(n, p):
    return (f"def {n}(events):\n    states = {p['states']!r}\n    table = {p['table']!r}\n"
            f"    s = {p['start']}\n    for ch in events:\n        s = table[s][ord(ch) % {p['e']}]\n"
            f"    return states[s]\n")


def _csv_sample(r):
    return {"delims": r.choice((" ;", ",|", "/ ", ";|", ", ")), "idx": r.randint(-2, 2),
            "fx": r.choice(("upper", "title", "swapcase", "strip"))}


def _csv_render(n, p):
    return (f"def {n}(line):\n    parts = [line]\n    for dl in {p['delims']!r}:\n"
            f"        parts = [q for part in parts for q in part.split(dl)]\n"
            f"    parts = [q for q in parts if q]\n    if not parts:\n        return ''\n"
            f"    return parts[{p['idx']} % len(parts)].{p['fx']}()\n")


def _flag_sample(r):
    return {"perm": r.sample(range(12), 8), "mask": r.randint(0, 4095)}


def _flag_render(n, p):
    return (f"def {n}(flags):\n    pos = {p['perm']!r}\n    v = 0\n    for f in flags:\n"
            f"        v |= 1 << pos[f % 8]\n    return v ^ {p['mask']}\n")


def _roll_sample(r):
    return {"w": r.randint(2, 6), "s": r.randint(1, 3), "agg": r.choice(("max", "range", "sum_mod")),
            "mod": r.choice((7, 11, 13, 17, 19, 23, 29))}


def _roll_render(n, p):
    agg = {"max": "max(win)", "range": "max(win) - min(win)", "sum_mod": f"sum(win) % {p.get('mod', 17)}"}[p["agg"]]
    return (f"def {n}(xs):\n    out = []\n    for i in range(0, max(len(xs) - {p['w']} + 1, 1), {p['s']}):\n"
            f"        win = xs[i:i + {p['w']}]\n        out.append({agg})\n    return out\n")


def _dedupe_sample(r):
    return {"keep": r.choice(("first", "last")), "m": r.randint(2, 13), "off": r.randint(0, 12),
            "desc": r.choice((True, False))}


def _dedupe_render(n, p):
    seq = "xs" if p["keep"] == "first" else "xs[::-1]"
    return (f"def {n}(xs):\n    seen, out = set(), []\n    for x in {seq}:\n        if x not in seen:\n"
            f"            seen.add(x)\n            out.append(x)\n"
            f"    return sorted(out, key=lambda x: ((x + {p.get('off', 0)}) % {p['m']}, {'-x' if p['desc'] else 'x'}))\n")


def _digit_sample(r):
    return {"b": r.choice((3, 6, 7, 9, 12)), "c": r.randint(1, 999), "m": r.choice((1_009, 7_919, 65_537))}


def _digit_render(n, p):
    return (f"def {n}(x):\n    v, digs = abs(x), []\n    while v:\n        v, d = divmod(v, {p['b']})\n"
            f"        digs.append(d)\n    r = 0\n    for d in digs:\n        r = r * {p['b']} + d\n"
            f"    return (r + {p['c']}) % {p['m']}\n")


def _bucket_sample(r):
    k = r.randint(3, 5)
    bounds = sorted(r.sample(range(10, 200_000), k - 1))
    labels = r.sample(["amber", "basalt", "cobalt", "dune", "ember", "flint", "garnet", "heron", "indigo"], k)
    return {"bounds": bounds, "labels": labels, "incl": r.choice((True, False))}


def _bucket_render(n, p):
    op = "<=" if p["incl"] else "<"
    return (f"def {n}(value):\n    for b, lab in zip({p['bounds']!r}, {p['labels'][:-1]!r}):\n"
            f"        if value {op} b:\n            return lab\n    return {p['labels'][-1]!r}\n")


FAMILIES: dict[str, Family] = {f.key: f for f in (
    Family("fee", "I", "I", "return the processing fee in cents for a payment amount in cents under the published fee schedule",
           _fee_sample, _fee_render, {"t1": 10**12, "t2": 10**13, "r0": 290, "r1": 290, "r2": 290, "rnd": "half_even", "min_fee": 30}),
    Family("hash", "S", "I", "return the integer routing checksum of a text key",
           _hash_sample, _hash_render, {"seed": 0, "mul": 31, "mod": 2**32}),
    Family("slug", "S", "S", "return the canonical resource slug for a free-text title",
           _slug_sample, _slug_render, {"case": "lower", "sep": "-", "maxlen": 64, "prefix": ""}),
    Family("rot", "S", "S", "return the transport-obfuscated form of a payload string",
           _rot_sample, _rot_render, {"k": 13, "d": 5, "b": 1}),
    Family("backoff", "A", "I", "return the retry delay in milliseconds for a 0-based attempt number",
           _backoff_sample, _backoff_render, {"base": 100, "fac": 2, "cap": 30_000, "amax": 30, "j": 0, "jm": 1}),
    Family("biz", "I", "I", "return the settlement day index reached after the standard number of business days from a day index",
           _biz_sample, _biz_render, {"n": 5, "weekend": [5, 6], "hol": []}),
    Family("dfa", "S", "S", "return the final lifecycle state after replaying a string of event codes",
           _dfa_sample, _dfa_render, {"states": ["idle", "open"], "e": 2, "table": [[0, 1], [0, 1]], "start": 0}),
    Family("csv", "S", "S", "return the routing field extracted from a delimited header line",
           _csv_sample, _csv_render, {"delims": ",", "idx": 0, "fx": "strip"}),
    Family("flags", "F", "I", "return the packed permission word for a list of permission flag ids 0-7",
           _flag_sample, _flag_render, {"perm": list(range(8)), "mask": 0}),
    Family("roll", "L", "L", "return the windowed telemetry summary series for a list of samples",
           _roll_sample, _roll_render, {"w": 3, "s": 1, "agg": "max", "mod": 17}),
    Family("dedupe", "L", "L", "return the deduplicated ids in the service's canonical review order",
           _dedupe_sample, _dedupe_render, {"keep": "first", "m": 1, "off": 0, "desc": False}),
    Family("digit", "I", "I", "return the shard id derived from a numeric account id",
           _digit_sample, _digit_render, {"b": 10, "c": 0, "m": 1_000_003}),
    Family("bucket", "I", "S", "return the risk tier label for a numeric exposure value",
           _bucket_sample, _bucket_render, {"bounds": [1_000, 10_000], "labels": ["low", "medium", "high"], "incl": False}),
)}

ARG = {"fee": "amount", "hash": "text", "slug": "text", "rot": "text", "backoff": "attempt", "biz": "day",
       "dfa": "events", "csv": "line", "flags": "flags", "roll": "xs", "dedupe": "xs", "digit": "x", "bucket": "value"}
TYPE_NAME = {"I": "int", "S": "str", "L": "list[int]"}

# Forced, type-compatible families at long-gap anchor stages (cycled to slot count).
LONG_GAP_EARLY = ("fee", "slug", "dedupe", "hash")
LONG_GAP_LATE = ("digit", "rot", "roll", "bucket")


@dataclass
class Skill:
    skill_id: str
    name: str
    api: str
    family: str
    stage: int
    version: int
    params: dict
    src: str
    signature: str
    prompt: str
    train: list = field(default_factory=list)   # [[input, output], ...]
    eval: list = field(default_factory=list)
    controls_discriminated: int = 0
    n_controls: int = 0
    natural_eval_pass: float = 0.0
    role: str = "train"   # train | holdout
    retracted_at: int | None = None
    supersedes: str | None = None

    def fn(self) -> Callable:
        return compile_src(self.src, self.name)

    def record(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _make_skill(stream: str, stage: int, slot: int, family: str, version: int = 1,
                role: str = "train", forbid_params: set | None = None,
                forbid_inputs: set | None = None, api: str | None = None) -> Skill:
    fam = FAMILIES[family]
    r = random.Random(f"{stream}:{stage}:{slot}:{family}:v{version}:{role}")
    pr = random.Random(f"probe:{family}")
    probe = [SAMPLERS[fam.tin](pr) for _ in range(64)]
    natf = _safe(compile_src(fam.render("_nat", fam.natural), "_nat"))
    for _ in range(200):
        params = fam.sample(r)
        if _sha(params) == _sha(fam.natural) or (forbid_params and _sha([family, params]) in forbid_params):
            continue
        cand_f = compile_src(fam.render("_cand", params), "_cand")
        if any(cand_f(x) != natf(x) for x in probe):  # must differ from the obvious convention
            break
    api_draw = API_NAMES[r.randrange(len(API_NAMES))]
    api = api or api_draw  # a v2 keeps its v1 service identity
    tag = "h" if role == "holdout" else "s"
    name = f"{api}_{family}_{stream}{tag}{stage:03d}{chr(97 + slot)}" + (f"_v{version}" if version > 1 else "")
    src = fam.render(name, params)
    fn = compile_src(src, name)
    sig = f"def {name}({ARG[family]}: {TYPE_NAME[fam.in_type]}) -> {TYPE_NAME[fam.tout]}"
    prompt = (f"Write `{sig}` for the internal `{api}` service API: {fam.purpose}. "
              f"Follow {api}'s documented contract exactly.")
    skill = Skill(f"{stream}/{name}", name, api, family, stage, version, params, src, sig, prompt, role=role)

    # train inputs first; eval chosen from a disjoint candidate pool to discriminate controls
    # forbid_inputs (holdout skills) restricts only the eval candidates, never-trained anyway
    seen: set[str] = set()
    pool: list = []
    tries = 0
    while len(pool) < N_TRAIN + N_POOL and tries < 20000:
        tries += 1
        x = SAMPLERS[fam.tin](r)
        k = json.dumps(x)
        if k in seen or (len(pool) >= N_TRAIN and forbid_inputs and k in forbid_inputs):
            continue
        seen.add(k)
        pool.append(x)
    train_x, cand = pool[:N_TRAIN], pool[N_TRAIN:]
    if len(cand) < N_EVAL:
        raise RuntimeError(f"{name}: only {len(cand)} eval candidates")
    skill.train = [[x, fn(x)] for x in train_x]
    ref_c = [fn(x) for x in cand]

    # controls: the natural default + 2 single-param perturbations that differ on the candidate pool
    controls = [_safe(compile_src(fam.render(name, fam.natural), name))]
    cr = random.Random(f"ctrl:{skill.skill_id}")
    keys = sorted(params)
    for _ in range(60):
        if len(controls) >= 3:
            break
        key = keys[cr.randrange(len(keys))]
        fresh = fam.sample(cr)
        if fresh[key] == params[key]:
            continue
        alt = dict(params); alt[key] = fresh[key]
        try:
            altfn = _safe(compile_src(fam.render(name, alt), name))
            if any(altfn(x) != y for x, y in zip(cand, ref_c)):
                controls.append(altfn)
        except Exception:
            continue
    # greedy: one discriminating case per control (if any), then random fill, in pool order
    chosen: list[int] = []
    for ctl in controls:
        if any(ctl(cand[i]) != ref_c[i] for i in chosen):
            continue
        for i in range(len(cand)):
            if i not in chosen and ctl(cand[i]) != ref_c[i]:
                chosen.append(i)
                break
    for i in range(len(cand)):
        if len(chosen) >= N_EVAL:
            break
        if i not in chosen:
            chosen.append(i)
    chosen = sorted(chosen[:N_EVAL])
    skill.eval = [[cand[i], ref_c[i]] for i in chosen]
    nat = controls[0]
    skill.natural_eval_pass = sum(nat(x) == y for x, y in skill.eval) / len(skill.eval)
    skill.controls_discriminated = sum(any(c(x) != y for x, y in skill.eval) for c in controls)
    skill.n_controls = len(controls)
    return skill


def _family_plan(stream: str, n_stages: int, per_stage: int, long_gap_late: tuple[int, ...]) -> dict[int, list[str]]:
    keys = sorted(FAMILIES)
    r = random.Random(f"plan:{stream}")
    plan: dict[int, list[str]] = {}
    for st in range(1, n_stages + 1):
        if st == 5:
            plan[st] = [LONG_GAP_EARLY[i % 4] for i in range(per_stage)]
        elif st in long_gap_late:
            plan[st] = [LONG_GAP_LATE[i % 4] for i in range(per_stage)]
        else:
            plan[st] = r.sample(keys, per_stage)
    return plan


def _compose(stream: str, kind: str, inner: Skill, outer: Skill, n: int, tag: str) -> dict | None:
    """Composition outer(inner(x)); eval roots avoid inner's train inputs, sub-calls avoid outer's."""
    fi, fo = FAMILIES[inner.family], FAMILIES[outer.family]
    if fi.tout != fo.in_type:
        return None
    if fo.tin == "F":
        return None  # flags need ids 0-7; no producer guarantees that
    f_in, f_out = inner.fn(), outer.fn()
    inner_train = {json.dumps(x) for x, _ in inner.train}
    outer_train = {json.dumps(x) for x, _ in outer.train}
    r = random.Random(f"comp:{stream}:{inner.skill_id}:{outer.skill_id}:{tag}")
    cases, seen, tries = [], set(), 0
    while len(cases) < n and tries < 4000:
        tries += 1
        x = SAMPLERS[fi.tin](r)
        kx = json.dumps(x)
        if kx in seen or kx in inner_train:
            continue
        mid = f_in(x)
        if json.dumps(mid) in outer_train:
            continue
        seen.add(kx)
        cases.append([x, f_out(mid)])
    if len(cases) < n:
        return None
    name = f"{outer.name}__after__{inner.name}"
    sig = f"def {name}({ARG[inner.family]}: {TYPE_NAME[fi.in_type]}) -> {TYPE_NAME[fo.tout]}"
    return {"comp_id": f"{stream}/{kind}/{inner.name}->{outer.name}", "kind": kind, "tag": tag,
            "inner": inner.skill_id, "outer": outer.skill_id,
            "inner_stage": inner.stage, "outer_stage": outer.stage,
            "gap": abs(outer.stage - inner.stage), "eval_at_stage": max(inner.stage, outer.stage),
            "signature": sig,
            "prompt": (f"Write `{sig}`: return `{outer.name}({inner.name}({ARG[inner.family]}))`, "
                       f"composing the `{inner.api}` and `{outer.api}` contracts you were trained on."),
            "eval": cases}


def build_stream(stream: str, n_stages: int, per_stage: int, retract_at: tuple[int, ...],
                 eval_stages: tuple[int, ...], long_gap: tuple[int, ...], n_holdout: int = 12,
                 refresh_every: int = 16) -> dict:
    plan = _family_plan(stream, n_stages, per_stage, long_gap)
    skills: list[Skill] = []
    by_stage: dict[int, list[Skill]] = {}
    used_params: set[str] = set()
    for st in range(1, n_stages + 1):
        row = []
        for slot, fam in enumerate(plan[st]):
            s = _make_skill(stream, st, slot, fam, forbid_params=used_params)
            used_params.add(_sha([fam, s.params]))
            row.append(s)
        by_stage[st] = row
        skills.extend(row)

    anchors = {5, *long_gap}
    retractions: list[dict] = []
    comps: list[dict] = []

    def live_at(s: Skill, st: int) -> bool:
        return s.stage <= st and (s.retracted_at is None or s.retracted_at > st)

    def retract(R: int) -> None:
        # one retraction targets a skill already used by an evaluated composition (cascade),
        # the other a random earlier skill; long-gap anchor stages are never retracted.
        r = random.Random(f"retract:{stream}:{R}")
        def ok(s: Skill) -> bool:
            return (s.stage < R - 1 and s.stage not in anchors and s.retracted_at is None
                    and s.version == 1)
        by_id = {s.skill_id: s for s in skills}
        used = sorted({k for c in comps if c["eval_at_stage"] < R
                       for k in (c["inner"], c["outer"]) if ok(by_id[k])})
        picks = [by_id[r.choice(used)]] if used else []
        rest = [s for s in skills if ok(s) and s not in picks]
        picks += r.sample(rest, 2 - len(picks))
        for old in picks:
            new = _make_skill(stream, old.stage, ord(old.name[-1]) - 97, old.family, version=2, api=old.api,
                              forbid_params=used_params | {_sha([old.family, old.params])})
            used_params.add(_sha([new.family, new.params]))
            new.stage = R
            new.supersedes = old.skill_id
            old.retracted_at = R
            v1 = old.fn()
            retractions.append({"stage": R, "retracted": old.skill_id, "replacement": new.skill_id,
                                "family": old.family, "admitted_stage": old.stage,
                                "v1_agrees_on_v2_eval": sum(v1(x) == y for x, y in new.eval) / len(new.eval)})
            skills.append(new)
            by_stage[R].append(new)

    def eval_comps(E: int) -> None:
        r = random.Random(f"evalcomp:{stream}:{E}")
        current = [s for s in by_stage[E] if s.version == 1]
        earlier = [s for s in skills if s.stage < E and live_at(s, E)]
        made = 0
        for _ in range(400):
            if made >= 2 or not earlier:
                break
            a, b = r.choice(earlier), r.choice(current)
            inner, outer = (a, b) if r.random() < 0.5 else (b, a)
            c = _compose(stream, f"eval_stage_{E}", inner, outer, N_EVAL, f"e{E}m{made}")
            if c and c["comp_id"] not in {x["comp_id"] for x in comps}:
                comps.append(c)
                made += 1

    def long_gap_comps(late: int) -> None:
        for a in by_stage[5]:
            for b in by_stage[late]:
                if b.version != 1:
                    continue
                for inner, outer in ((a, b), (b, a)):
                    c = _compose(stream, f"long_gap_5+{late}", inner, outer, N_EVAL, "fixed")
                    if c:
                        comps.append(c)

    # chronological: a retraction belongs to its stage and precedes that stage's evals
    for st in range(1, n_stages + 1):
        if st in retract_at:
            retract(st)
        if st in long_gap:
            long_gap_comps(st)
        if st in eval_stages and st >= 2:
            eval_comps(st)

    holdout = [_make_skill(stream, 0, i, sorted(FAMILIES)[i % len(FAMILIES)], role="holdout",
                           forbid_params=used_params) for i in range(n_holdout)]

    retracted = {x["retracted"]: x["stage"] for x in retractions}
    for c in comps:
        hit = [retracted[k] for k in (c["inner"], c["outer"]) if k in retracted]
        c["invalidated_at_stage"] = min(hit) if hit else None


    schedule = {"n_stages": n_stages, "skills_per_stage": per_stage, "eval_stages": list(eval_stages),
                "retraction_stages": list(retract_at), "anchor_refresh_stages":
                list(range(refresh_every, n_stages + 1, refresh_every)), "long_gap_pairs": [[5, L] for L in long_gap]}
    return {"stream": stream, "schedule": schedule, "skills": [s.record() for s in skills],
            "holdout": [s.record() for s in holdout], "compositions": comps, "retractions": retractions}


def audit_stream(data: dict) -> dict:
    """Exact 0/N disjointness + contract checks. Every *_violations count must be 0."""
    out: dict[str, Any] = {}
    sk = {s["skill_id"]: s for s in data["skills"]}
    hold = data["holdout"]
    v_io = sum(bool({json.dumps(x) for x, _ in s["train"]} & {json.dumps(x) for x, _ in s["eval"]})
               for s in [*data["skills"], *hold])
    out["train_eval_input_overlap_violations"] = v_io
    out["skills_checked"] = len(data["skills"]) + len(hold)
    # reference re-execution
    bad = 0
    for s in [*data["skills"], *hold]:
        f = compile_src(s["src"], s["name"])
        bad += sum(f(x) != y for x, y in s["train"] + s["eval"])
    out["reference_mismatch_violations"] = bad
    # holdout disjointness: names, params, and inputs never seen in training
    train_params = {_sha([s["family"], s["params"]]) for s in data["skills"]}
    train_inputs = {json.dumps(x) for s in data["skills"] for x, _ in s["train"]}
    out["holdout_param_collision_violations"] = sum(_sha([h["family"], h["params"]]) in train_params for h in hold)
    out["holdout_name_collision_violations"] = sum(h["name"] in {s["name"] for s in data["skills"]} for h in hold)
    # informational: same raw input fed to a *different* trained function is not leakage
    out["info_holdout_eval_inputs_seen_by_other_skills"] = sum(json.dumps(x) in train_inputs for h in hold for x, _ in h["eval"])
    # composition root + sub-call disjointness
    root_v = sub_v = ncase = 0
    for c in data["compositions"]:
        inner, outer = sk[c["inner"]], sk[c["outer"]]
        fi = compile_src(inner["src"], inner["name"]); fo = compile_src(outer["src"], outer["name"])
        itrain = {json.dumps(x) for x, _ in inner["train"]}
        otrain = {json.dumps(x) for x, _ in outer["train"]}
        for x, y in c["eval"]:
            ncase += 1
            root_v += json.dumps(x) in itrain
            mid = fi(x)
            sub_v += json.dumps(mid) in otrain
            bad += fo(mid) != y
    out["composition_cases"] = ncase
    out["composition_root_input_violations"] = root_v
    out["composition_subcall_violations"] = sub_v
    out["composition_reference_mismatch"] = bad - out["reference_mismatch_violations"]
    nat = [s["natural_eval_pass"] for s in data["skills"]]
    out["natural_default_eval_pass_mean"] = round(sum(nat) / len(nat), 4)
    out["natural_default_eval_pass_max"] = max(nat)
    out["skills_with_all_controls_discriminated"] = sum(
        s["controls_discriminated"] == s["n_controls"] for s in data["skills"])
    out["skills_with_3_controls"] = sum(s["n_controls"] == 3 for s in data["skills"])
    out["natural_default_eval_pass_ge_0p5"] = sum(x >= 0.5 for x in nat)
    out["unique_names"] = len({s["name"] for s in data["skills"]}) == len(data["skills"])
    out["unique_params"] = len({_sha([s["family"], s["params"]]) for s in data["skills"]}) == len(data["skills"])
    lg = [c for c in data["compositions"] if c["kind"].startswith("long_gap")]
    out["long_gap_compositions"] = {k: sum(c["kind"] == k for c in lg) for k in sorted({c["kind"] for c in lg})}
    out["eval_stage_compositions"] = len(data["compositions"]) - len(lg)
    out["compositions_invalidated_by_retraction"] = sum(c["invalidated_at_stage"] is not None for c in data["compositions"])
    out["retractions"] = len(data["retractions"])
    out["v1_agreement_on_v2_eval_mean"] = round(
        sum(x["v1_agrees_on_v2_eval"] for x in data["retractions"]) / max(len(data["retractions"]), 1), 4)
    fams: dict[str, int] = {}
    for s in data["skills"]:
        fams[s["family"]] = fams.get(s["family"], 0) + 1
    out["family_counts"] = fams
    out["n_train_skills_v1"] = sum(s["version"] == 1 for s in data["skills"])
    return out


STREAMS = {
    "s48": dict(n_stages=48, per_stage=4, retract_at=(12, 30), eval_stages=(1, 6, 12, 24, 36, 48), long_gap=(45,)),
    "s100": dict(n_stages=100, per_stage=3, retract_at=(12, 30, 60, 85),
                 eval_stages=(1, 5, 6, 12, 24, 36, 45, 48, 60, 72, 85, 90, 100), long_gap=(45, 90)),
}
