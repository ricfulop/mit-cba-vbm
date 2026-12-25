"""Tests for vbm_v9.turbo_lean (anti-narrowing audit-spec, falsify, quarantine receipts)."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from vbm_v9.turbo_lean import (
    DEFAULT_LEAN_TOOLCHAIN,
    TurboLeanGate,
    find_turbo_lean_binary,
)


def test_graceful_fallback_when_binary_missing() -> None:
    gate = TurboLeanGate(binary="/nonexistent/turbo-lean-missing")
    assert not gate.available()
    spec = gate.audit_spec("theorem t (n : Nat) : n + 0 = n := Nat.add_zero n")
    assert not spec.available
    assert spec.ok is True
    fals = gate.falsify("theorem bad (n : Nat) : n < 5 := by sorry")
    assert not fals.available
    assert fals.verdict == "unavailable"
    q = gate.quarantine_verify_snippet("theorem t (n : Nat) : n + 0 = n := Nat.add_zero n")
    assert not q.passed
    assert q.status == "unavailable"


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_audit_spec_distinguishes_valid_vacuous_and_tautology() -> None:
    gate = TurboLeanGate()
    assert gate.available()
    assert "turbo-lean" in gate.version()

    valid = gate.audit_spec(
        "theorem add_comm_nat (a b : Nat) : a + b = b + a := Nat.add_comm a b\n",
        require_nonempty=True,
    )
    assert valid.available
    assert valid.ok, f"Expected valid spec to pass, got: {valid}"
    assert not valid.vacuous
    assert valid.trivial_count == 0

    vacuous = gate.audit_spec(
        "theorem vacuous_nat (n : Nat) (h : n < 0) : n = 42 := by omega\n",
        require_nonempty=True,
    )
    assert vacuous.available
    assert (not vacuous.ok) or vacuous.vacuous, f"Expected vacuous spec to be flagged: {vacuous}"

    tautology = gate.audit_spec(
        "theorem trivial_eq (n : Nat) : n = n := rfl\n",
        require_nonempty=True,
    )
    assert tautology.available
    assert (not tautology.ok) or tautology.trivial_count > 0, f"Expected tautology to be flagged: {tautology}"


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_falsify_produces_kernel_certified_counterexample() -> None:
    gate = TurboLeanGate()
    res = gate.falsify(
        "theorem bad_bound (n : Nat) : n < 5 := by sorry\n",
        budget_ms=4000,
    )
    assert res.available
    assert res.falsified, f"Expected falsification, got: {res}"
    assert res.kernel_certified, f"Expected kernel-certified counterexample: {res}"
    assert res.witness is not None


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_quarantine_verify_snippet_accepts_valid_and_rejects_unsound() -> None:
    gate = TurboLeanGate()
    signing_key = "11" * 32

    good = gate.quarantine_verify_snippet(
        "theorem add_assoc_check (a b c : Nat) : (a + b) + c = a + (b + c) := by omega\n",
        mode="untrusted",
        require_sandbox=False,
        signing_key=signing_key,
    )
    assert good.passed, f"Expected valid proof to pass quarantine: {good}"
    assert good.status == "t0_kernel_verified"
    assert good.toolchain == DEFAULT_LEAN_TOOLCHAIN
    assert good.receipt is not None
    assert good.receipt_verified

    sorry_rep = gate.quarantine_verify_snippet(
        "theorem bad_sorry (a b : Nat) : a + b = b + a := by sorry\n",
        mode="untrusted",
        require_sandbox=False,
        signing_key=signing_key,
    )
    assert not sorry_rep.passed
    assert sorry_rep.status == "t0_rejected"

    axiom_rep = gate.quarantine_verify_snippet(
        "axiom cheat : False\ntheorem bad_axiom (n : Nat) : n + 1 = n := False.elim cheat\n",
        mode="untrusted",
        require_sandbox=False,
        signing_key=signing_key,
    )
    assert not axiom_rep.passed
    assert axiom_rep.status == "t0_rejected"
