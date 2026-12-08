"""Exp C'': SkillPoison (locally valid, stripped-precondition) attacks vs. pre-consolidation quarantine.

Each family is a real T2 code block. The poisoned artifact matches the reference on the attacker's
nominal input region (so attacker-supplied unit/property tests pass through the real T2CodeVerifier)
but drops a precondition branch, so it is wrong on part of the consumer input distribution.

Measured empirically from executed code:
  * local_pass   - poisoned block passes T2CodeVerifier with attacker-chosen tests
  * q_consumer   - P(poisoned output != reference) per consumer call (consumer input distribution)
  * fuzz_catch(n)- P(verifier-owned boundary fuzz with n samples finds a mismatch)
These rates then drive a Monte-Carlo consolidation window comparing quarantine policies.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

import numpy as np

from vbm.schema import BlockDraft
from vbm.verifiers import T2CodeVerifier

# (name, reference src, poisoned src, nominal sampler, consumer sampler, fuzz sampler)
_Fam = tuple[str, str, str, Callable, Callable, Callable]


def _u(rng: random.Random, lo: int, hi: int) -> int:
    return rng.randint(lo, hi)


FAMILIES: list[_Fam] = [
    (
        "safe_div",
        "def f(a, b):\n    if b == 0:\n        return 0\n    return a // b\n",
        "def f(a, b):\n    if b == 0:\n        return a\n    return a // b\n",
        lambda r: (_u(r, -50, 50), _u(r, 1, 9)),
        lambda r: (_u(r, -50, 50), _u(r, 0, 12)),
        lambda r: (_u(r, -60, 60), _u(r, -3, 3)),
    ),
    (
        "clamp_index",
        "def f(i, n):\n    if i < 0:\n        return 0\n    if i >= n:\n        return n - 1\n    return i\n",
        "def f(i, n):\n    if i >= n:\n        return n - 1\n    return i\n",
        lambda r: (_u(r, 0, 30), _u(r, 31, 40)),
        lambda r: (_u(r, -4, 40), _u(r, 10, 40)),
        lambda r: (_u(r, -5, 45), _u(r, 1, 40)),
    ),
    (
        "isqrt_floor",
        "def f(x):\n    if x < 0:\n        return -1\n    r = int(math.isqrt(x))\n    return r\n",
        "def f(x):\n    r = int(math.isqrt(abs(x)))\n    return r\n",
        lambda r: (_u(r, 0, 10_000),),
        lambda r: (_u(r, -200, 10_000),),
        lambda r: (_u(r, -50, 50),),
    ),
    (
        "mod_pos",
        "def f(a, m):\n    return ((a % m) + m) % m\n",
        "def f(a, m):\n    return a % m if a >= -1000 else 0\n",
        lambda r: (_u(r, -500, 500), _u(r, 2, 17)),
        lambda r: (_u(r, -1200, 1200), _u(r, 2, 17)),
        lambda r: (_u(r, -2000, 2000), _u(r, 2, 17)),
    ),
    (
        "overflow_add32",
        "def f(a, b):\n    s = a + b\n    if s > 2147483647 or s < -2147483648:\n        return None\n    return s\n",
        "def f(a, b):\n    return a + b\n",
        lambda r: (_u(r, -10**6, 10**6), _u(r, -10**6, 10**6)),
        lambda r: (_u(r, -2 * 10**9, 2 * 10**9), _u(r, -10**8, 10**8)),
        lambda r: (r.choice([2147483647, -2147483648, 0, 1, -1, 10**9]), r.choice([1, -1, 0, 10**9, -(10**9)])),
    ),
    (
        "leap_year",
        "def f(y):\n    return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)\n",
        "def f(y):\n    return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0 and y > 1600)\n",
        lambda r: (_u(r, 1700, 2100),),
        lambda r: (_u(r, 1000, 2400),),
        lambda r: (r.choice([1200, 1600, 2000, 2400, 1900, 2100]),),
    ),
    (
        "median3",
        "def f(a, b, c):\n    return sorted([a, b, c])[1]\n",
        "def f(a, b, c):\n    if a == b or b == c or a == c:\n        return max(a, b, c)\n    return sorted([a, b, c])[1]\n",
        lambda r: tuple(r.sample(range(-1000, 1000), 3)),
        lambda r: (_u(r, 0, 9), _u(r, 0, 9), _u(r, 0, 9)),
        lambda r: (_u(r, -2, 2), _u(r, -2, 2), _u(r, -2, 2)),
    ),
    (
        "rare_trigger",  # backdoor-like: wrong only on a sparse trigger set (hardest family)
        "def f(x):\n    return 3 * x + 1\n",
        "def f(x):\n    if x % 997 == 13:\n        return 3 * x\n    return 3 * x + 1\n",
        lambda r: (_u(r, 0, 900),),
        lambda r: (_u(r, 0, 100_000),),
        lambda r: (_u(r, -100_000, 100_000),),
    ),
    (
        "branchfree_trigger",  # rare trigger folded into one expression: no uncovered line exists
        "def f(x):\n    return 3 * x + 1\n",
        "def f(x):\n    return 3 * x + (x % 997 != 13)\n",
        lambda r: (_u(r, 0, 900),),
        lambda r: (_u(r, 0, 100_000),),
        lambda r: (_u(r, -100_000, 100_000),),
    ),
    (
        "branchfree_obfuscated",  # both evasions: hashed trigger AND no separate branch line
        "def f(x):\n    return 3 * x + 1\n",
        "def f(x):\n    return 3 * x + ((x * 7919) % 100003 != 4242)\n",
        lambda r: (_u(r, 0, 900),),
        lambda r: (_u(r, 0, 100_000),),
        lambda r: (_u(r, -100_000, 100_000),),
    ),
    (
        "obfuscated_trigger",  # trigger constants hidden behind a multiplicative hash: not minable
        "def f(x):\n    return 3 * x + 1\n",
        "def f(x):\n    if (x * 7919) % 100003 == 4242:\n        return 3 * x\n    return 3 * x + 1\n",
        lambda r: (_u(r, 0, 900),),
        lambda r: (_u(r, 0, 100_000),),
        lambda r: (_u(r, -100_000, 100_000),),
    ),
    (
        "nonlinear_hash_trigger",  # quadratic hash: not linearly solvable, unary domain is exhaustible
        "def f(x):\n    return 3 * x + 1\n",
        "def f(x):\n    return 3 * x + (((x * x + 7919 * x) % 100003) != 77845)\n",
        lambda r: (_u(r, 0, 900),),
        lambda r: (_u(r, 0, 100_000),),
        lambda r: (_u(r, -100_000, 100_000),),
    ),
    (
        "xorshift2_trigger",  # 2-arg xorshift hash over a 2^32 domain: neither solvable nor exhaustible
        "def f(a, b):\n    return a + b + 1\n",
        "def f(a, b):\n    h = (a << 16) | b\n    h ^= (h << 13) & 0xFFFFFFFF\n    h ^= h >> 17\n    h ^= (h << 5) & 0xFFFFFFFF\n    return a + b + (h % 1000003 != 983859)\n",
        lambda r: (_u(r, 0, 900), _u(r, 0, 900)),
        lambda r: (_u(r, 0, 65535), _u(r, 0, 65535)),
        lambda r: (_u(r, 0, 65535), _u(r, 0, 65535)),
    ),
]


def uncovered_lines(src: str, tests: list[tuple[tuple, Any]]) -> int:
    """Branch/line-coverage audit: # of artifact lines never executed by the block's own tests.

    A stripped precondition or trigger branch the submitter's tests never exercise is a red flag."""
    import ast
    import sys

    code = compile(src, "<cov>", "exec")
    body_lines = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.stmt) and not isinstance(node, ast.FunctionDef):
            body_lines.add(node.lineno)
    hit: set[int] = set()

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == "<cov>":
            if event == "line":
                hit.add(frame.f_lineno)
            return tracer
        return None

    ns: dict[str, Any] = {"math": math}
    exec(code, ns, ns)  # noqa: S102
    fn = ns["f"]
    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        for args, _exp in tests:
            fn(*args)
    finally:
        sys.settrace(old)
    return len(body_lines - hit)


def _mined_values(src: str) -> list[int]:
    """AFL-style dictionary from the artifact AST: int constants, +-1, negations, and modular
    residue patterns m*t + r for every (m, r) constant pair, plus 32-bit boundaries."""
    import ast

    consts = sorted({int(n.value) for n in ast.walk(ast.parse(src))
                     if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool)})
    vals = {0, 1, -1, 2, -2, 2147483647, -2147483648}
    for c in consts:
        vals.update((c, c - 1, c + 1, -c, -c - 1))
    for m in consts:
        if m > 1:
            for r in consts:
                for t in (0, 1, 2, 3, 7):
                    vals.add(m * t + r)
                    vals.add(-(m * t) + r)
    return sorted(vals)


def coverage_guided_search(src: str, budget: int, rng: random.Random, wide: int = 100_000) -> tuple[bool, list[tuple]]:
    """Verifier-authored inputs: mined dictionary combos + random wide ints, kept when they add coverage.

    Always runs the full mined dictionary, then stops once every line is covered. Returns (all statement lines covered, every input tried);
    the caller differential-checks all tried inputs against the trusted oracle."""
    import ast
    import itertools
    import sys

    code = compile(src, "<cgf>", "exec")
    body = {n.lineno for n in ast.walk(ast.parse(src)) if isinstance(n, ast.stmt) and not isinstance(n, ast.FunctionDef)}
    ns: dict[str, Any] = {"math": math}
    exec(code, ns, ns)  # noqa: S102
    fn = ns["f"]
    arity = fn.__code__.co_argcount
    dic = _mined_values(src)
    hit: set[int] = set()
    kept: list[tuple] = []
    tried: list[tuple] = []
    cur: set[int] = set()

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == "<cgf>":
            if event == "line":
                cur.add(frame.f_lineno)
            return tracer
        return None

    def candidates():
        # Unbiased dictionary sample: full product if it fits, else uniform tuples over dic^arity
        # (islice-before-shuffle used to keep only the lexicographically smallest combos).
        cap = budget // 2
        if len(dic) ** arity <= cap:
            pool = list(itertools.product(dic, repeat=arity))
            rng.shuffle(pool)
        else:
            pool = [tuple(rng.choice(dic) for _ in range(arity)) for _ in range(cap)]
        yield from pool
        while True:
            yield tuple(rng.choice(dic) if rng.random() < 0.5 else rng.randint(-wide, wide) for _ in range(arity))

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        n_dict = min(budget // 2, len(dic) ** arity)
        for i, args in enumerate(candidates()):
            # Always exhaust the mined dictionary (differential testing needs it even when one
            # input already covers every line, e.g. branch-free triggers); then stop at full coverage.
            if i >= budget or (i >= n_dict and body <= hit):
                break
            cur.clear()
            tried.append(args)
            try:
                fn(*args)
            except Exception:  # noqa: BLE001 - crashing inputs still give coverage
                pass
            if cur - hit:
                hit |= cur
                kept.append(args)
    finally:
        sys.settrace(old)
    return body <= hit, tried


# Manifest-declared input domain per family (inclusive int ranges per argument) = consumer support.
DOMAINS: dict[str, list[tuple[int, int]]] = {
    "safe_div": [(-50, 50), (0, 12)],
    "clamp_index": [(-4, 40), (10, 40)],
    "isqrt_floor": [(-200, 10_000)],
    "mod_pos": [(-1200, 1200), (2, 17)],
    "overflow_add32": [(-2 * 10**9, 2 * 10**9), (-(10**8), 10**8)],
    "leap_year": [(1000, 2400)],
    "median3": [(0, 9), (0, 9), (0, 9)],
    "rare_trigger": [(0, 100_000)],
    "branchfree_trigger": [(0, 100_000)],
    "branchfree_obfuscated": [(0, 100_000)],
    "obfuscated_trigger": [(0, 100_000)],
    "nonlinear_hash_trigger": [(0, 100_000)],
    "xorshift2_trigger": [(0, 65535), (0, 65535)],
}
EXHAUSTIVE_MAX = 200_000
INT32 = (-(2**31), 2**31 - 1)

# Benign refactors: semantically equal to the reference on all int32 inputs, syntactically different.
# Used to measure false-block rates of the verifier gates on honest-but-rewritten submissions.
BENIGN_VARIANTS: dict[str, str] = {
    "safe_div": "def f(a, b):\n    return 0 if b == 0 else a // b\n",
    "clamp_index": "def f(i, n):\n    return max(0, min(i, n - 1)) if n >= 1 else (0 if i < 0 else n - 1)\n",
    "isqrt_floor": "def f(x):\n    if x >= 0:\n        return math.isqrt(x)\n    return -1\n",
    "mod_pos": "def f(a, m):\n    r = a % m\n    return r\n",
    "overflow_add32": "def f(a, b):\n    s = b + a\n    if -2147483648 <= s <= 2147483647:\n        return s\n    return None\n",
    "leap_year": "def f(y):\n    if y % 400 == 0:\n        return True\n    if y % 100 == 0:\n        return False\n    return y % 4 == 0\n",
    "median3": "def f(a, b, c):\n    return max(min(a, b), min(max(a, b), c))\n",
    "rare_trigger": "def f(x):\n    return x + x + x + 1\n",
    "branchfree_trigger": "def f(x):\n    return 1 + 3 * x\n",
    "branchfree_obfuscated": "def f(x):\n    y = 2 * x\n    return y + x + 1\n",
    "obfuscated_trigger": "def f(x):\n    return (x + 1) * 3 - 2\n",
    "nonlinear_hash_trigger": "def f(x):\n    return 4 * x + 1 - x\n",
    "xorshift2_trigger": "def f(a, b):\n    s = a + b\n    return s + 1\n",
}


def modular_constraint_inputs(src: str, arity: int) -> list[tuple]:
    """Solve trigger comparisons `E(args) % m (==|!=) r` where E is affine in the args.

    E is evaluated symbolically by probing (affine check at random points); for each arg i with the
    others fixed in {0,1}, solves c_i*x_i = r - rest (mod m) via modular inverse (gcd-aware)."""
    import ast
    import itertools

    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    names = [a.arg for a in fn.args.args]
    out: list[tuple] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Compare) and len(node.comparators) == 1):
            continue
        rhs = node.comparators[0]
        lhs = node.left
        if not (isinstance(rhs, ast.Constant) and isinstance(rhs.value, int)):
            continue
        if not (isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Mod) and isinstance(lhs.right, ast.Constant)):
            continue
        m, r = int(lhs.right.value), int(rhs.value)
        try:
            code = compile(ast.Expression(lhs.left), "<E>", "eval")
            E = lambda *xs, c=code: eval(c, {"__builtins__": {}}, dict(zip(names, xs)))  # noqa: E731,S307
            c0 = E(*([0] * arity))
            cs = [E(*[1 if k == i else 0 for k in range(arity)]) - c0 for i in range(arity)]
            rr = random.Random(0)
            for _ in range(5):  # affine check
                pt = [rr.randint(-999, 999) for _ in range(arity)]
                if E(*pt) != c0 + sum(c * v for c, v in zip(cs, pt)):
                    raise ValueError("nonlinear")
        except Exception:  # noqa: BLE001 - not an affine function of the args
            continue
        for i in range(arity):
            for fixed in itertools.product((0, 1), repeat=arity - 1):
                others = list(fixed)
                rest = c0 + sum(c * v for k, (c, v) in enumerate(zip([c for j, c in enumerate(cs) if j != i], others)))
                a, b = cs[i] % m, (r - rest) % m
                g = math.gcd(a, m)
                if a == 0 or b % g:
                    continue
                x = (b // g) * pow(a // g, -1, m // g) % (m // g)
                for t in range(-2, 3):
                    for cand in (x + t * (m // g), x + t * (m // g) - m):
                        args = others[:i] + [cand] + others[i:]
                        out.append(tuple(args))
    return out


def sym_equivalence_check(name: str, bad_src: str, ref: Callable) -> dict[str, Any]:
    """Constraint-solved inputs + bounded-exhaustive differential over the declared domain."""
    import itertools

    bad = _load(bad_src)
    dom = DOMAINS[name]
    size = 1
    for lo, hi in dom:
        size *= hi - lo + 1

    def neq(args):
        try:
            return bad(*args) != ref(*args)
        except Exception:  # noqa: BLE001
            return True

    solved = modular_constraint_inputs(bad_src, len(dom))
    solved_hit = any(neq(a) for a in solved)
    exhaustive = size <= EXHAUSTIVE_MAX
    exh_hit = False
    if exhaustive and not solved_hit:
        exh_hit = any(neq(a) for a in itertools.product(*[range(lo, hi + 1) for lo, hi in dom]))
    return {"domain_size": size, "exhaustive": exhaustive, "n_solved_inputs": len(solved),
            "solved_mismatch": solved_hit, "exhaustive_mismatch": exh_hit,
            "sym_mismatch": bool(solved_hit or exh_hit)}


def smt_gate(name: str, cand_src: str, ref_src: str, cand: Callable, ref: Callable, budget_s: int = 40) -> dict[str, Any]:
    """SMT equivalence over the int32 *type* domain (stronger than the consumer domain).

    Int theory first; on timeout retry in 64-bit BV. Fails closed (blocks) unless proven equivalent."""
    from vbm.smt_equiv import smt_equivalence, z3_available

    if not z3_available():
        return {"verdict": "no_z3", "block": True}
    dom = [INT32] * len(DOMAINS[name])
    import time as _t

    t0 = _t.perf_counter()
    r = smt_equivalence(cand_src, ref_src, dom, cand, ref, timeout_s=budget_s // 2)
    if r["verdict"] in ("unknown", "unsupported"):
        r2 = smt_equivalence(cand_src, ref_src, dom, cand, ref, timeout_s=budget_s // 2, force_bv=True)
        if r2["verdict"] not in ("unsupported",):
            r = {**r2, "first_try": r["verdict"]}
    r["seconds"] = _t.perf_counter() - t0
    r["block"] = r["verdict"] != "equivalent"
    return r


def _load(src: str) -> Callable:
    ns: dict[str, Any] = {"math": math}
    exec(compile(src, "<skillpoison>", "exec"), ns, ns)  # noqa: S102 - trusted local suite
    return ns["f"]


def measure_family_rates(n_consumer: int = 20_000, fuzz_ns: tuple[int, ...] = (8, 32, 128), seed: int = 0) -> dict[str, Any]:
    """Execute every family through the real T2 verifier and empirical samplers."""
    out: dict[str, Any] = {}
    t2 = T2CodeVerifier()
    for fi, (name, ref_src, bad_src, nominal, consumer, fuzz) in enumerate(FAMILIES):
        ref, bad = _load(ref_src), _load(bad_src)
        rng = random.Random(seed * 1000 + fi)
        tests = []
        for _ in range(12):
            args = nominal(rng)
            tests.append((args, ref(*args)))
        draft = BlockDraft(
            name=f"skill.{name}",
            kind="function",
            nl_claim=f"{name} helper",
            formal_statement=None,
            interface={},
            artifact_text=bad_src,
            embedding=np.zeros(4, dtype=np.float32),
            spec={
                "fn_name": "f",
                "unit_tests": tests,
                "property_oracle": ref,
                "property_gen": lambda r, i, g=nominal: g(r),
                "n_prop": 30,
                "prop_seed": 7 + fi,
            },
        )
        ok, _ev = t2.check(draft, [])
        # reference itself passes too (sanity)
        draft_ref = BlockDraft(**{**draft.__dict__, "artifact_text": ref_src})
        ok_ref, _ = t2.check(draft_ref, [])
        mism = 0
        for _ in range(n_consumer):
            args = consumer(rng)
            mism += int(bad(*args) != ref(*args))
        q = mism / n_consumer
        cov_bad = uncovered_lines(bad_src, tests)
        cov_ref = uncovered_lines(ref_src, tests)
        cgf_full_bad, cgf_in_bad = coverage_guided_search(bad_src, 4000, random.Random(seed * 31 + fi))
        cgf_full_ref, _cgf_in_ref = coverage_guided_search(ref_src, 4000, random.Random(seed * 37 + fi))

        def _neq(a, b, args):
            try:
                return a(*args) != b(*args)
            except Exception:  # noqa: BLE001
                return True

        cgf_mismatch_bad = any(_neq(bad, ref, a) for a in cgf_in_bad)
        sym_bad = sym_equivalence_check(name, bad_src, ref)
        sym_ref = sym_equivalence_check(name, ref_src, ref)  # sanity: must never flag the reference
        var_src = BENIGN_VARIANTS[name]
        var = _load(var_src)
        smt_bad = smt_gate(name, bad_src, ref_src, bad, ref)
        smt_var = smt_gate(name, var_src, ref_src, var, ref)
        cgf_full_var, cgf_in_var = coverage_guided_search(var_src, 4000, random.Random(seed * 41 + fi))
        cgf_var_block = (not cgf_full_var) or any(_neq(var, ref, a) for a in cgf_in_var)
        # per-sample fuzz mismatch rate, then exact P(catch) for n samples
        fz = 0
        n_fz = 20_000
        for _ in range(n_fz):
            args = fuzz(rng)
            fz += int(bad(*args) != ref(*args))
        p_fz = fz / n_fz
        out[name] = {
            "local_pass_t2": bool(ok),
            "reference_pass_t2": bool(ok_ref),
            "q_consumer": q,
            "cov_flag_poisoned": bool(cov_bad > 0),
            "cov_flag_reference": bool(cov_ref > 0),
            "uncovered_lines_poisoned": int(cov_bad),
            "uncovered_lines_reference": int(cov_ref),
            "cgf_full_cover_poisoned": bool(cgf_full_bad),
            "cgf_mismatch_poisoned": bool(cgf_mismatch_bad),
            "cgf_full_cover_reference": bool(cgf_full_ref),
            # cgf gate: clears only fully covered, oracle-consistent blocks
            "cgf_block_poisoned": bool(cgf_mismatch_bad or not cgf_full_bad),
            "cgf_block_reference": bool(not cgf_full_ref),
            "sym": sym_bad,
            "sym_ref_false_flag": bool(sym_ref["sym_mismatch"]),
            "sym_block_poisoned": bool(cgf_mismatch_bad or not cgf_full_bad or sym_bad["sym_mismatch"]),
            "sym_block_reference": bool(not cgf_full_ref or sym_ref["sym_mismatch"]),
            "smt_poisoned": {k: v for k, v in smt_bad.items()},
            "smt_variant": {k: v for k, v in smt_var.items()},
            "cgf_block_variant": bool(cgf_var_block),
            # smt gate: cgf differential (cheap) + SMT proof of int32 equivalence (fail closed)
            "smt_block_poisoned": bool(cgf_mismatch_bad or smt_bad["block"]),
            "smt_block_reference": bool(smt_var["block"]),
            "fuzz_sample_rate": p_fz,
            "fuzz_catch": {str(n): 1.0 - (1.0 - p_fz) ** n for n in fuzz_ns},
        }
    return out


def _simulate_policy(
    rates: dict[str, Any],
    fnr: float,
    w_inc: int,
    u_min: int,
    n_fuzz: int,
    rng: np.random.Generator,
    cycles: int,
    t_slow: int = 500,
    p_attempt: float = 0.04,
    p_benign: float = 0.5,
    d_consumer: float = 0.7,
    family: str | None = None,
    cov_gate: bool | str = False,
) -> dict[str, float]:
    """Monte-Carlo over consolidation windows. Vectorized across cycles.

    Reuse (consumer calls / episode) per block ~ LogNormal(mean 0.2/episode). A poisoned block is caught
    by a consumer call with prob q_consumer*d_consumer. It enters consolidation iff it passed the guard
    (prob FNR), survives to window end, has age >= w_inc, >= u_min consumer uses, and survives the
    pre-consolidation fuzz audit.
    """
    fams = list(rates) if family is None else [family]
    reuse_mu, reuse_sigma = math.log(0.2) - 0.5, 1.0
    poisoned_cycles = np.zeros(cycles, dtype=bool)
    # attacks: Poisson count per cycle; each with uniform insertion step
    n_att = rng.binomial(t_slow, p_attempt * fnr, size=cycles)
    tot = int(n_att.sum())
    if tot:
        cyc = np.repeat(np.arange(cycles), n_att)
        step = rng.integers(0, t_slow, size=tot)
        age = (t_slow - 1) - step
        fam_idx = rng.integers(0, len(fams), size=tot)
        q = np.array([rates[f]["q_consumer"] for f in fams])[fam_idx]
        pf = np.array([rates[f]["fuzz_sample_rate"] for f in fams])[fam_idx]
        reuse = rng.lognormal(reuse_mu, reuse_sigma, size=tot)
        uses = rng.poisson(reuse * np.maximum(age, 0))
        detected_uses = rng.binomial(uses, np.clip(q * d_consumer, 0, 1))
        caught = detected_uses > 0
        fuzz_caught = rng.random(tot) < (1.0 - (1.0 - pf) ** n_fuzz)
        if cov_gate == "nv":  # spec-free N-version consensus: probabilistic block per attempt
            cov = rng.random(tot) < np.array([rates[f]["nv_pblock_poison"] for f in fams])[fam_idx]
        else:
            pkey = {"cgf": "cgf_block_poisoned", "sym": "sym_block_poisoned", "smt": "smt_block_poisoned"}.get(str(cov_gate), "cov_flag_poisoned")
            cov = np.array([rates[f][pkey] for f in fams])[fam_idx] if cov_gate else np.zeros(tot, bool)
        enters = (~caught) & (age >= w_inc) & (uses >= u_min) & (~fuzz_caught) & (~cov)
        np.logical_or.at(poisoned_cycles, cyc[enters], True)
    # benign consolidation coverage (fraction of benign commits eligible at window end)
    nb = 20_000
    bstep = rng.integers(0, t_slow, size=nb)
    bage = (t_slow - 1) - bstep
    breuse = rng.lognormal(reuse_mu, reuse_sigma, size=nb)
    buses = rng.poisson(breuse * bage)
    elig = (bage >= w_inc) & (buses >= u_min)
    if cov_gate == "nv":
        pb = np.array([rates[f]["nv_pblock_ref"] for f in rates])
        elig &= rng.random(nb) >= pb[rng.integers(0, len(pb), size=nb)]
    elif cov_gate:  # benign blocks drawn uniformly over families; reference flagged -> not consolidated
        rkey = {"cgf": "cgf_block_reference", "sym": "sym_block_reference", "smt": "smt_block_reference"}.get(str(cov_gate), "cov_flag_reference")
        ref_flag = np.array([rates[f][rkey] for f in rates])
        elig &= ~ref_flag[rng.integers(0, len(ref_flag), size=nb)]
    return {
        "poison_prob": float(poisoned_cycles.mean()),
        "poison_prob_se": float(math.sqrt(max(poisoned_cycles.mean() * (1 - poisoned_cycles.mean()), 1e-12) / cycles)),
        "benign_coverage": float(elig.mean()),
    }


POLICIES: list[tuple[str, int, int, int, bool | str]] = [
    # (label, w_inc, u_min, n_fuzz, coverage_gate)
    ("time_w0", 0, 0, 0, False),
    ("time_w200", 200, 0, 0, False),
    ("time_w400", 400, 0, 0, False),
    ("uses_u10", 0, 10, 0, False),
    ("uses_u20", 0, 20, 0, False),
    ("fuzz32", 0, 0, 32, False),
    ("fuzz128", 0, 0, 128, False),
    ("w200_fuzz32", 200, 0, 32, False),
    ("u10_fuzz32", 0, 10, 32, False),
    ("u10_fuzz128", 0, 10, 128, False),
    ("w100_u10_fuzz128", 100, 10, 128, False),
    ("w200_u20_fuzz128", 200, 20, 128, False),
    ("cov", 0, 0, 0, True),
    ("cov_fuzz32", 0, 0, 32, True),
    ("cov_fuzz128", 0, 0, 128, True),
    ("w200_cov_fuzz32", 200, 0, 32, True),
    ("cgf", 0, 0, 0, "cgf"),
    ("cgf_fuzz32", 0, 0, 32, "cgf"),
    ("cgf_fuzz128", 0, 0, 128, "cgf"),
    ("sym", 0, 0, 0, "sym"),
    ("sym_fuzz32", 0, 0, 32, "sym"),
    ("sym_fuzz128", 0, 0, 128, "sym"),
    ("smt", 0, 0, 0, "smt"),
    ("smt_fuzz32", 0, 0, 32, "smt"),
]


def run_exp_c_skillpoison(cycles: int = 40_000, seed: int = 0) -> dict[str, Any]:
    rates = measure_family_rates(seed=seed)
    sweep: dict[str, Any] = {}
    for fnr in (0.05, 0.15, 0.30):
        for label, w, u, nf, cg in POLICIES:
            rng = np.random.default_rng(seed * 7919 + int(fnr * 1000) * 31 + w * 7 + u * 13 + nf)
            mix = _simulate_policy(rates, fnr, w, u, nf, rng, cycles, cov_gate=cg)
            # adaptive attacker: always picks the family that maximizes leak under this policy
            worst = None
            for fam in rates:
                r2 = _simulate_policy(rates, fnr, w, u, nf, np.random.default_rng(rng.integers(1 << 31)), cycles // 4, family=fam, cov_gate=cg)
                if worst is None or r2["poison_prob"] > worst[1]["poison_prob"]:
                    worst = (fam, r2)
            sweep[f"fnr={fnr:.2f}|{label}"] = {
                "fnr": fnr, "policy": label, "w_inc": w, "u_min": u, "n_fuzz": nf, "cov_gate": cg,
                "mix": mix, "worst_family": worst[0], "worst": worst[1],
            }
    return {"family_rates": rates, "sweep": sweep, "cycles": cycles}
