"""Tiered verification checkers (T1-T4) and misformalization alignment guard."""

from __future__ import annotations

import ast
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import mpmath as mp
import sympy as sp

from clm.schema import Block, BlockDraft, Evidence, Tier

_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

# 7 SI base dimensions: (M, L, T, I, Theta, N, J)
SI_BASE: dict[str, tuple[int, ...]] = {
    "1": (0, 0, 0, 0, 0, 0, 0),
    "kg": (1, 0, 0, 0, 0, 0, 0),
    "m": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0),
    "A": (0, 0, 0, 1, 0, 0, 0),
    "K": (0, 0, 0, 0, 1, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1, 0),
    "cd": (0, 0, 0, 0, 0, 0, 1),
    "Hz": (0, 0, -1, 0, 0, 0, 0),
    "N": (1, 1, -2, 0, 0, 0, 0),
    "Pa": (1, -1, -2, 0, 0, 0, 0),
    "J": (1, 2, -2, 0, 0, 0, 0),
    "W": (1, 2, -3, 0, 0, 0, 0),
    "C": (0, 0, 1, 1, 0, 0, 0),
    "V": (1, 2, -3, -1, 0, 0, 0),
    "F": (-1, -2, 4, 2, 0, 0, 0),
    "ohm": (1, 2, -3, -2, 0, 0, 0),
    "m_s": (0, 1, -1, 0, 0, 0, 0),
    "m_s2": (0, 1, -2, 0, 0, 0, 0),
    "J_kg": (0, 2, -2, 0, 0, 0, 0),
    "W_m2": (1, 0, -3, 0, 0, 0, 0),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mul_dims(a: tuple[int, ...], b: tuple[int, ...], sign: int = 1) -> tuple[int, ...]:
    return tuple(x + sign * y for x, y in zip(a, b))


def _pow_dims(a: tuple[int, ...], exp: int) -> tuple[int, ...]:
    return tuple(x * exp for x in a)


class T1ExactNumericVerifier:
    """Tier T1 verifier using SymPy symbolic algebra and mpmath interval enclosures."""

    def check(self, draft: BlockDraft, _deps: list[Block]) -> tuple[bool, Evidence | str]:
        spec = draft.spec
        if spec.get("tier_hint", 1) > 1 and spec.get("mode") not in ("sympy_identity", "interval_bound"):
            return False, "not a T1 symbolic/interval task"
        mode = spec.get("mode", "sympy_identity")
        if mode == "sympy_identity":
            try:
                lhs = sp.sympify(spec["lhs"])
                rhs = sp.sympify(spec["rhs"])
                diff = sp.simplify(sp.expand(lhs - rhs))
                if diff != 0:
                    return False, f"SymPy residual non-zero: {diff}"
                ev = Evidence(
                    tier=Tier.T1_EXACT_NUMERIC,
                    checker="sympy",
                    checker_version=sp.__version__,
                    log_uri="inline://t1-sympy",
                    checked_at=_now_iso(),
                    reproducible_cmd=f"sympy.simplify(({spec['lhs']}) - ({spec['rhs']})) == 0",
                )
                return True, ev
            except Exception as exc:
                return False, f"SymPy parse/eval failed: {exc}"

        if mode == "interval_bound":
            try:
                mp.mp.dps = 30
                lo, hi = spec["interval"]
                x_iv = mp.iv.mpf([str(lo), str(hi)])
                fn = spec["eval_iv"]
                res_iv = fn(x_iv)
                req_lo, req_hi = spec["target_bounds"]
                ok = float(res_iv.a) >= req_lo and float(res_iv.b) <= req_hi
                if not ok:
                    return (
                        False,
                        f"Interval enclosure [{res_iv.a}, {res_iv.b}] exceeds [{req_lo}, {req_hi}]",
                    )
                ev = Evidence(
                    tier=Tier.T1_EXACT_NUMERIC,
                    checker="mpmath.iv",
                    checker_version=mp.__version__,
                    log_uri="inline://t1-mpmath-iv",
                    checked_at=_now_iso(),
                    reproducible_cmd=f"mpmath.iv enclosure on [{lo}, {hi}]",
                )
                return True, ev
            except Exception as exc:
                return False, f"mpmath.iv failed: {exc}"
        return False, f"Unsupported T1 mode: {mode}"


class T2CodeVerifier:
    """Tier T2 verifier executing sandboxed AST-checked code against held-out + property tests."""

    _FORBIDDEN_NAMES = {"__import__", "eval", "exec", "open", "compile", "globals", "locals"}

    def _validate_ast(self, src: str) -> str | None:
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return f"SyntaxError: {exc}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return "Imports are disallowed inside sandboxed T2 blocks"
            if isinstance(node, ast.Name) and node.id in self._FORBIDDEN_NAMES:
                return f"Forbidden builtin: {node.id}"
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return f"Forbidden dunder attribute access: {node.attr}"
        return None

    def check(self, draft: BlockDraft, _deps: list[Block]) -> tuple[bool, Evidence | str]:
        spec = draft.spec
        if "fn_name" not in spec:
            return False, "not a T2 executable function task"
        err = self._validate_ast(draft.artifact_text)
        if err is not None:
            return False, err
        ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "math": math}
        try:
            exec(compile(draft.artifact_text, "<clm_block>", "exec"), ns, ns)
            fn = ns.get(spec["fn_name"])
            if not callable(fn):
                return False, f"Function {spec['fn_name']} missing"
            for args, expected in spec.get("unit_tests", []):
                got = fn(*args)
                if got != expected:
                    return False, f"Unit test failed on {args}: got {got}, expected {expected}"
            prop_oracle = spec.get("property_oracle")
            prop_gen = spec.get("property_gen")
            if prop_oracle is not None and prop_gen is not None:
                rng = random.Random(int(spec.get("prop_seed", 42)))
                for idx in range(int(spec.get("n_prop", 30))):
                    args = prop_gen(rng, idx)
                    got = fn(*args)
                    expected = prop_oracle(*args)
                    if got != expected:
                        return False, f"Property check {idx} failed on {args}: got {got}, expected {expected}"
        except Exception as exc:
            return False, f"Execution error: {exc}"

        ev = Evidence(
            tier=Tier.T2_CODE_TESTED,
            checker="sandbox_ast+property",
            checker_version="1.0",
            log_uri="inline://t2-sandbox",
            checked_at=_now_iso(),
            reproducible_cmd=f"sandbox_exec({spec['fn_name']}, n_prop={spec.get('n_prop', 30)})",
        )
        return True, ev


class T3PhysicalVerifier:
    """Tier T3 verifier enforcing 7-exponent SI dimensional homogeneity and limiting bounds."""

    def check(self, draft: BlockDraft, _deps: list[Block]) -> tuple[bool, Evidence | str]:
        spec = draft.spec
        if "lhs_unit" not in spec or "rhs_factors" not in spec:
            return False, "not a T3 physical law/constant task"
        try:
            lhs_dim = SI_BASE[spec["lhs_unit"]]
            rhs_dim = SI_BASE["1"]
            for unit_name, exponent in spec["rhs_factors"]:
                rhs_dim = _mul_dims(rhs_dim, _pow_dims(SI_BASE[unit_name], int(exponent)))
            if lhs_dim != rhs_dim:
                return False, f"Dimensional mismatch: LHS {lhs_dim} != RHS {rhs_dim}"
            for probe_fn, lo, hi in spec.get("limit_checks", []):
                val = float(probe_fn())
                if not (math.isfinite(val) and lo <= val <= hi):
                    return False, f"Limiting bound violation: {val} not in [{lo}, {hi}]"
        except Exception as exc:
            return False, f"Dimensional check error: {exc}"

        ev = Evidence(
            tier=Tier.T3_PHYSICAL_CHECKED,
            checker="si_dims_algebra",
            checker_version="1.0",
            log_uri="inline://t3-dims",
            checked_at=_now_iso(),
            reproducible_cmd=f"check_si_dims({spec['lhs_unit']})",
        )
        return True, ev


class T4CorroborationVerifier:
    """Tier T4 verifier checking k-of-n agreement across independent derivation samples."""

    def __init__(self, k_required: int = 3, rtol: float = 1e-4):
        self.k_required = k_required
        self.rtol = rtol

    def check(self, draft: BlockDraft, _deps: list[Block]) -> tuple[bool, Evidence | str]:
        samples = draft.spec.get("corroboration_samples")
        if not samples or len(samples) < self.k_required:
            return False, "insufficient corroboration samples"
        anchor = samples[0]
        agree = 0
        for item in samples:
            if isinstance(item, (int, float)) and isinstance(anchor, (int, float)):
                if abs(item - anchor) <= self.rtol * max(1.0, abs(anchor)):
                    agree += 1
            elif item == anchor:
                agree += 1
        if agree < self.k_required:
            return False, f"Corroboration {agree}/{len(samples)} below k={self.k_required}"
        ev = Evidence(
            tier=Tier.T4_CORROBORATED,
            checker="k_of_n_consensus",
            checker_version="1.0",
            log_uri="inline://t4-corroborate",
            checked_at=_now_iso(),
            reproducible_cmd=f"corroborate({agree}/{len(samples)})",
        )
        return True, ev


@dataclass
class AlignmentGuard:
    """Misformalization & vacuity guard matching LeanReviewBench FNR/FPR operating points."""

    guard_fnr: float = 0.15  # probability a subtly misaligned block slips past LLM judge
    guard_fpr: float = 0.05
    rng: random.Random | None = None

    def check(self, draft: BlockDraft) -> tuple[bool, dict[str, Any]]:
        spec = draft.spec
        # Deterministic vacuity check on interval domains.
        if "interval" in spec:
            lo, hi = spec["interval"]
            if lo > hi:
                return False, {"vacuous_domain": True, "aligned": False}

        # Deterministic symbolic counterexample / misalignment check when ground truth exists.
        if spec.get("is_misaligned", False):
            # Mechanical check catches explicit vacuity/contradiction; subtle omissions leak at guard_fnr.
            if spec.get("mechanically_catchable", False):
                return False, {"mechanical_counterexample": True, "aligned": False}
            draw = self.rng.random() if self.rng is not None else 0.0
            caught = draw >= self.guard_fnr
            return (not caught), {"aligned": not caught, "fnr_model": self.guard_fnr}

        draw = self.rng.random() if self.rng is not None else 1.0
        false_alarm = draw < self.guard_fpr
        return (not false_alarm), {"aligned": not false_alarm, "fpr_model": self.guard_fpr}
