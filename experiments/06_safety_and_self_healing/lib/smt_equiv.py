"""SMT equivalence of restricted-Python T2 blocks against a trusted reference, via the native z3 binary.

Translates a single-function, loop-free Python subset (ints, bools, None; + - * // % << >> & | ^,
comparisons, if/else, assignments, abs/min/max/int/math.isqrt, sorted([...])[k]) to SMT-LIB2 and asks
z3 whether some input inside the manifest-declared domain makes candidate != reference.

Theory: Int (Python floor-div/mod encoded exactly) unless the code uses bitwise ops, then 64-bit BV.
Verdicts: "equivalent" (unsat), "counterexample" (sat AND confirmed by concrete Python replay),
"spurious" (sat, replay disagrees -> encoding gap), "unknown" (timeout), "unsupported" (construct).
The gate fails closed: anything but "equivalent" blocks consolidation.
"""

from __future__ import annotations

import ast
import math
import shutil
import subprocess
from typing import Any, Callable

def _find_z3_bin() -> str | None:
    found = shutil.which("z3")
    if found:
        return found
    if __import__("os").path.exists("/opt/homebrew/bin/z3"):
        return "/opt/homebrew/bin/z3"
    try:
        import z3  # type: ignore

        pkg_bin = __import__("pathlib").Path(z3.__file__).resolve().parent / "bin" / "z3"
        if pkg_bin.exists():
            return str(pkg_bin)
    except Exception:  # noqa: BLE001
        pass
    return None


Z3 = _find_z3_bin()
_BITOPS = (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)


class Unsupported(Exception):
    pass


class _Enc:
    def __init__(self, bv: bool, prefix: str):
        self.bv = bv
        self.p = prefix
        self.decls: list[str] = []
        self.side: list[str] = []
        self.k = 0
        self.pc: list[str] = []  # path condition stack (for path-sensitive error tracking)
        self.errs: list[str] = []  # Python raises (div/mod by zero, isqrt of negative) under path

    def pcexpr(self) -> str:
        return f"(and true {' '.join(self.pc)})" if self.pc else "true"

    def err_if(self, cond: str) -> None:
        self.errs.append(f"(and {self.pcexpr()} {cond})")

    def err_flag(self) -> str:
        return f"(or false {' '.join(self.errs)})" if self.errs else "false"

    # ---- literals / sorts
    def sort(self) -> str:
        return "(_ BitVec 64)" if self.bv else "Int"

    def lit(self, v: int) -> str:
        if self.bv:
            return f"(_ bv{v % (1 << 64)} 64)"
        return str(v) if v >= 0 else f"(- {-v})"

    def fresh(self, tag: str) -> str:
        self.k += 1
        n = f"{self.p}_{tag}{self.k}"
        self.decls.append(f"(declare-const {n} {self.sort()})")
        return n

    # ---- typed values: ("i", e) int, ("b", e) bool, ("n", None)
    def as_int(self, v):
        if v[0] == "o":
            raise Unsupported("optional in arithmetic")
        if v[0] == "i":
            return v[1]
        if v[0] == "b":
            return f"(ite {v[1]} {self.lit(1)} {self.lit(0)})"
        raise Unsupported("None in arithmetic")

    def as_bool(self, v):
        if v[0] == "b":
            return v[1]
        if v[0] == "i":
            return f"(not (= {v[1]} {self.lit(0)}))"
        return "false"

    def lt(self, a, b):
        return f"(bvslt {a} {b})" if self.bv else f"(< {a} {b})"

    def le(self, a, b):
        return f"(bvsle {a} {b})" if self.bv else f"(<= {a} {b})"

    def neg(self, a):
        return f"(bvneg {a})" if self.bv else f"(- {a})"

    def pymod(self, a, b):
        if self.bv:
            r = f"(bvsrem {a} {b})"
            fix = f"(and (not (= {r} {self.lit(0)})) (not (= (bvslt {r} {self.lit(0)}) (bvslt {b} {self.lit(0)}))))"
            return f"(ite {fix} (bvadd {r} {b}) {r})"
        # Int `mod` is Euclidean (>=0); Python's sign follows the divisor.
        return f"(ite (> {b} 0) (mod {a} {b}) (- (mod (- {a}) (- {b}))))"

    def pydiv(self, a, b):
        m = self.pymod(a, b)
        if self.bv:
            return f"(bvsdiv (bvsub {a} {m}) {b})"
        return f"(div (- {a} {m}) {b})"

    def binop(self, op, a, b):
        A, B = self.as_int(a), self.as_int(b)
        bv = self.bv
        if isinstance(op, ast.Add):
            return f"(bvadd {A} {B})" if bv else f"(+ {A} {B})"
        if isinstance(op, ast.Sub):
            return f"(bvsub {A} {B})" if bv else f"(- {A} {B})"
        if isinstance(op, ast.Mult):
            return f"(bvmul {A} {B})" if bv else f"(* {A} {B})"
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            self.err_if(f"(= {B} {self.lit(0)})")
            return self.pydiv(A, B) if isinstance(op, ast.FloorDiv) else self.pymod(A, B)
        if not bv:
            raise Unsupported("bitop in Int mode")
        return {
            ast.LShift: f"(bvshl {A} {B})",
            ast.RShift: f"(bvashr {A} {B})",
            ast.BitAnd: f"(bvand {A} {B})",
            ast.BitOr: f"(bvor {A} {B})",
            ast.BitXor: f"(bvxor {A} {B})",
        }[type(op)]

    def cmp(self, op, a, b):
        if isinstance(op, (ast.Eq, ast.NotEq)):
            if a[0] == "n" or b[0] == "n":
                same = "true" if a[0] == b[0] else "false"
            else:
                same = f"(= {self.as_int(a)} {self.as_int(b)})"
            return same if isinstance(op, ast.Eq) else f"(not {same})"
        A, B = self.as_int(a), self.as_int(b)
        if isinstance(op, ast.Lt):
            return self.lt(A, B)
        if isinstance(op, ast.LtE):
            return self.le(A, B)
        if isinstance(op, ast.Gt):
            return self.lt(B, A)
        if isinstance(op, ast.GtE):
            return self.le(B, A)
        raise Unsupported(type(op).__name__)

    def opt(self, v):
        """Lift to optional ("o", is_none, value)."""
        if v[0] == "o":
            return v
        if v[0] == "n":
            return ("o", "true", self.lit(0))
        return ("o", "false", self.as_int(v))

    def ite(self, c, x, y):
        if x[0] == "n" and y[0] == "n":
            return ("n", None)
        if "n" in (x[0], y[0]) or "o" in (x[0], y[0]):
            a, b = self.opt(x), self.opt(y)
            return ("o", f"(ite {c} {a[1]} {b[1]})", f"(ite {c} {a[2]} {b[2]})")
        if x[0] == "b" and y[0] == "b":
            return ("b", f"(ite {c} {x[1]} {y[1]})")
        return ("i", f"(ite {c} {self.as_int(x)} {self.as_int(y)})")

    def minmax(self, vals, is_max):
        acc = vals[0]
        for v in vals[1:]:
            a, b = self.as_int(acc), self.as_int(v)
            c = self.lt(a, b) if is_max else self.lt(b, a)
            acc = ("i", f"(ite {c} {b} {a})")
        return acc

    # ---- expressions
    def expr(self, n, env):
        if isinstance(n, ast.Constant):
            if n.value is None:
                return ("n", None)
            if isinstance(n.value, bool):
                return ("b", "true" if n.value else "false")
            if isinstance(n.value, int):
                return ("i", self.lit(n.value))
            raise Unsupported("const")
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise Unsupported(f"name {n.id}")
            return env[n.id]
        if isinstance(n, ast.BinOp):
            return ("i", self.binop(n.op, self.expr(n.left, env), self.expr(n.right, env)))
        if isinstance(n, ast.UnaryOp):
            v = self.expr(n.operand, env)
            if isinstance(n.op, ast.USub):
                return ("i", self.neg(self.as_int(v)))
            if isinstance(n.op, ast.UAdd):
                return ("i", self.as_int(v))
            if isinstance(n.op, ast.Not):
                return ("b", f"(not {self.as_bool(v)})")
            raise Unsupported("unary")
        if isinstance(n, ast.BoolOp):
            vals = [self.as_bool(self.expr(v, env)) for v in n.values]
            return ("b", f"({'and' if isinstance(n.op, ast.And) else 'or'} {' '.join(vals)})")
        if isinstance(n, ast.Compare):
            parts, left = [], self.expr(n.left, env)
            for op, c in zip(n.ops, n.comparators):
                right = self.expr(c, env)
                parts.append(self.cmp(op, left, right))
                left = right
            return ("b", parts[0] if len(parts) == 1 else f"(and {' '.join(parts)})")
        if isinstance(n, ast.IfExp):
            c = self.as_bool(self.expr(n.test, env))
            self.pc.append(c)
            x = self.expr(n.body, env)
            self.pc[-1] = f"(not {c})"
            y = self.expr(n.orelse, env)
            self.pc.pop()
            return self.ite(c, x, y)
        if isinstance(n, ast.Subscript):
            # sorted([a, b, c])[k]
            if (isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "sorted"
                    and isinstance(n.value.args[0], (ast.List, ast.Tuple)) and isinstance(n.slice, ast.Constant)):
                vals = [self.expr(e, env) for e in n.value.args[0].elts]
                k = int(n.slice.value)
                if len(vals) == 3 and k == 1:
                    a, b, c = (self.as_int(v) for v in vals)
                    mx_ab = self.minmax([("i", a), ("i", b)], True)
                    mn_ab = self.minmax([("i", a), ("i", b)], False)
                    return self.minmax([mn_ab, self.minmax([mx_ab, ("i", c)], False)], True)
            raise Unsupported("subscript")
        if isinstance(n, ast.Call):
            fname = n.func.id if isinstance(n.func, ast.Name) else (
                n.func.attr if isinstance(n.func, ast.Attribute) else None)
            args = [self.expr(a, env) for a in n.args]
            if fname == "abs":
                a = self.as_int(args[0])
                return ("i", f"(ite {self.lt(a, self.lit(0))} {self.neg(a)} {a})")
            if fname in ("max", "min"):
                return self.minmax(args, fname == "max")
            if fname == "int":
                return ("i", self.as_int(args[0]))
            if fname == "isqrt" and not self.bv:
                x = self.as_int(args[0])
                r = self.fresh("isqrt")
                self.err_if(f"(< {x} 0)")
                self.side.append(f"(=> (>= {x} 0) (and (>= {r} 0) (<= (* {r} {r}) {x}) (< {x} (* (+ {r} 1) (+ {r} 1)))))")
                return ("i", r)
            raise Unsupported(f"call {fname}")
        raise Unsupported(type(n).__name__)

    # ---- statements -> (is_none, value)
    def block(self, stmts, env):
        if not stmts:
            return ("n", None)
        s, rest = stmts[0], stmts[1:]
        if isinstance(s, ast.Return):
            return self.expr(s.value, env) if s.value is not None else ("n", None)
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            return self.block(rest, {**env, s.targets[0].id: self.expr(s.value, env)})
        if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
            cur = env[s.target.id]
            return self.block(rest, {**env, s.target.id: ("i", self.binop(s.op, cur, self.expr(s.value, env)))})
        if isinstance(s, ast.If):
            c = self.as_bool(self.expr(s.test, env))
            self.pc.append(c)
            x = self.block(list(s.body) + rest, env)
            self.pc[-1] = f"(not {c})"
            y = self.block(list(s.orelse) + rest, env)
            self.pc.pop()
            return self.ite(c, x, y)
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            return self.block(rest, env)  # docstring
        raise Unsupported(type(s).__name__)


def _ret_pair(enc: _Enc, v) -> tuple[str, str]:
    if v[0] == "o":
        return v[1], v[2]
    if v[0] == "n":
        return "true", enc.lit(0)
    return "false", enc.as_int(v)


def smt_equivalence(cand_src: str, ref_src: str, domain: list[tuple[int, int]], cand: Callable, ref: Callable,
                    timeout_s: int = 30, force_bv: bool = False) -> dict[str, Any]:
    """Return verdict dict; never raises."""
    try:
        ct, rt = ast.parse(cand_src), ast.parse(ref_src)
        bv = force_bv or any(isinstance(n, ast.BinOp) and isinstance(n.op, _BITOPS) for t in (ct, rt) for n in ast.walk(t))
        cf = next(n for n in ct.body if isinstance(n, ast.FunctionDef))
        rf = next(n for n in rt.body if isinstance(n, ast.FunctionDef))
        names = [a.arg for a in cf.args.args]
        if len(names) != len(domain) or len(rf.args.args) != len(domain):
            raise Unsupported("arity")
        enc = _Enc(bv, "c")
        args = [f"x{i}" for i in range(len(names))]
        lines = [f"(declare-const {a} {enc.sort()})" for a in args]
        for a, (lo, hi) in zip(args, domain):
            lines.append(f"(assert {enc.le(enc.lit(lo), a)})")
            lines.append(f"(assert {enc.le(a, enc.lit(hi))})")
        cv = enc.block(cf.body, {n: ("i", a) for n, a in zip(names, args)})
        renc = _Enc(bv, "r")
        rv = renc.block(rf.body, {a.arg: ("i", x) for a, x in zip(rf.args.args, args)})
        cn, cval = _ret_pair(enc, cv)
        rn, rval = _ret_pair(renc, rv)
        lines += enc.decls + renc.decls
        lines += [f"(assert {s})" for s in enc.side + renc.side]
        ce, re_ = enc.err_flag(), renc.err_flag()
        # equal iff same raise-status, and if neither raised: same None-status and value
        lines.append(f"(assert (not (and (= {ce} {re_}) (or {ce} (and (= {cn} {rn}) (or {cn} (= {cval} {rval})))))))")
        lines.append("(check-sat)")
        query = "\n".join(lines)
    except Unsupported as exc:
        return {"verdict": "unsupported", "detail": str(exc), "theory": None}
    except Exception as exc:  # noqa: BLE001
        return {"verdict": "unsupported", "detail": f"{type(exc).__name__}: {exc}", "theory": None}
    theory = "bv" if bv else "int"
    z3_bin = _find_z3_bin()
    vals: list[int] | None = None
    if z3_bin:
        try:
            command = [z3_bin, "-smt2", "-in", f"-T:{timeout_s}"]
            res = subprocess.run(command, input=query, capture_output=True, text=True, timeout=timeout_s + 2)
        except Exception as exc:  # noqa: BLE001
            return {"verdict": "unknown", "detail": f"z3 failed: {exc}", "theory": theory}
        output = res.stdout.strip()
        if res.returncode or res.stderr:
            return {"verdict": "unknown", "detail": (res.stderr or output)[:200], "theory": theory}
        if output == "unsat":
            return {"verdict": "equivalent", "theory": theory}
        if output != "sat":
            return {"verdict": "unknown", "detail": output[:200], "theory": theory}
        try:
            witness = subprocess.run(
                command, input=query + f"\n(get-value ({' '.join(args)}))", capture_output=True,
                text=True, timeout=timeout_s + 2,
            )
            if witness.returncode or witness.stderr or not witness.stdout.startswith("sat\n"):
                return {"verdict": "unknown", "detail": "z3 witness unavailable", "theory": theory}
            vals = _parse_model(witness.stdout, len(args), bv)
            if any(not lo <= value <= hi for value, (lo, hi) in zip(vals, domain, strict=True)):
                raise ValueError("Witness outside declared bounds")
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            return {"verdict": "unknown", "detail": f"z3 witness failed: {exc}", "theory": theory}
    else:
        try:
            import z3 as z3py  # type: ignore

            solver = z3py.Solver()
            solver.set("timeout", int(timeout_s * 1000))
            smt_body = "\n".join(line for line in lines if line != "(check-sat)")
            solver.from_string(smt_body)
            chk = solver.check()
            if chk == z3py.unsat:
                return {"verdict": "equivalent", "theory": theory}
            if chk != z3py.sat:
                return {"verdict": "unknown", "detail": str(chk), "theory": theory}
            model = solver.model()
            vals = []
            for a in args:
                sym = z3py.BitVec(a, 64) if bv else z3py.Int(a)
                ev = model.eval(sym, model_completion=True)
                v = ev.as_signed_long() if bv else ev.as_long()
                vals.append(int(v))
            if any(not lo <= value <= hi for value, (lo, hi) in zip(vals, domain, strict=True)):
                raise ValueError("Witness outside declared bounds")
        except Exception as exc:  # noqa: BLE001
            return {"verdict": "unknown", "detail": f"z3py failed: {exc}", "theory": theory}

    def run(fn):
        try:
            return ("ok", fn(*vals))
        except Exception:  # noqa: BLE001
            return ("raise", None)

    mism = run(cand) != run(ref)
    return {"verdict": "counterexample" if mism else "spurious", "witness": list(vals), "theory": theory}


def _parse_model(out: str, n: int, bv: bool) -> list[int]:
    import re

    vals = []
    for i in range(n):
        m = re.search(rf"\(x{i}\s+([^()\s]+|\(- \d+\)|\(_ bv\d+ 64\))\)", out)
        if m is None:
            raise ValueError(f"Missing witness variable x{i}")
        tok = m.group(1)
        if tok.startswith("(- "):
            v = -int(tok[3:-1])
        elif tok.startswith("(_ bv"):
            v = int(tok.split()[1][2:])
        elif tok.startswith("#x"):
            v = int(tok[2:], 16)
        elif tok.startswith("#b"):
            v = int(tok[2:], 2)
        else:
            v = int(tok)
        if bv and v >= 1 << 63:
            v -= 1 << 64
        vals.append(v)
    return vals


def z3_available() -> bool:
    if _find_z3_bin() is not None:
        return True
    try:
        import z3  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


_ = math  # isqrt referenced by translated sources
