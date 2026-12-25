"""Tests for vbm_v9.turbo_lean (anti-narrowing audit-spec, falsify, quarantine receipts)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest

from vbm_v9 import (
    DEFAULT_LEAN_TOOLCHAIN,
    LEAN_COMMIT,
    AuditResult,
    IncrementalVbmStore,
    ProbeResult,
    RecheckItemResult,
    RecheckResult,
    TieredPublicCatalog,
    TurboLeanGate,
    VbmV9Controller,
    execute_trial_local_path,
    find_turbo_lean_binary,
    statement_to_theorem_snippet,
    validate_telemetry,
)
from vbm_v9.cli import main as cli_main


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


def test_statement_to_theorem_snippet_hoists_forall_binders() -> None:
    s1 = statement_to_theorem_snippet("∀ (n : Nat), n < 5", ident="Stored.badBound")
    assert s1.strip() == "theorem Stored_badBound (n : Nat) : n < 5 := by sorry"

    s2 = statement_to_theorem_snippet(
        "∀ {n m : Nat}, n < m → n + 1 < m + 1",
        ident="Stored.strictSucc",
    )
    assert s2.strip() == "theorem Stored_strictSucc {n m : Nat} : n < m → n + 1 < m + 1 := by sorry"

    s3 = statement_to_theorem_snippet("∀ n : Nat, n + 0 = n", ident="Stored.addZero")
    assert s3.strip() == "theorem Stored_addZero (n : Nat) : n + 0 = n := by sorry"

    s4 = statement_to_theorem_snippet(
        "∀ (a : Nat), ∀ (b : Nat), a + b = b + a",
        ident="Stored.addComm",
        proof="Nat.add_comm a b",
    )
    assert s4.strip() == "theorem Stored_addComm (a : Nat) (b : Nat) : a + b = b + a := Nat.add_comm a b"

    already = "theorem keep_me (n : Nat) : n + 0 = n := Nat.add_zero n"
    assert statement_to_theorem_snippet(already, ident="Ignored").strip() == already


class _StubTrialPool:
    """Minimal mock pool recording probe/audit calls for deterministic gate tests."""

    def __init__(self, *, probe_ok: bool = True) -> None:
        self.probe_ok = probe_ok
        self.probe_calls = 0
        self.audit_calls = 0
        self.lean_commit = LEAN_COMMIT
        self.probe_daemon = SimpleNamespace(is_running=True)
        self.audit_daemon = SimpleNamespace(is_running=True)

    def probe_batch(self, items, authorized_stored=(), **kwargs):
        self.probe_calls += 1
        out = []
        for it in items:
            if self.probe_ok:
                out.append(
                    ProbeResult(
                        ok=True,
                        feedback="ok",
                        type_hash="t" * 64,
                        body_hash="b" * 64,
                        deps=(),
                        axioms=(),
                    )
                )
                if kwargs.get("stop_on_first_ok"):
                    break
            else:
                out.append(ProbeResult(ok=False, feedback="tactic failed"))
        return out, {}

    def audit_and_emit(self, req, **kwargs):
        self.audit_calls += 1
        p = Path(req.out_olean)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = f"stub-olean-{req.block_id}".encode("utf-8")
        p.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        verdict = {
            "ok": True,
            "key": req.ident,
            "deps": list(req.expected_deps),
            "transitive": list(req.expected_deps),
            "axioms": [],
        }
        return AuditResult(
            ok=True,
            verdict=verdict,
            olean_sha256=sha,
            overlay_size=1,
            elab_ns=1000,
            kernel_ns=1000,
            emit_ns=1000,
            elapsed_ns=3000,
        )

    def recheck_batch(self, refs, keys, **kwargs):
        return RecheckResult(
            ok=True,
            results=tuple(
                RecheckItemResult(
                    ok=True,
                    key=k,
                    verdict={"ok": True, "key": k, "deps": [], "transitive": [], "axioms": []},
                )
                for k in keys
            ),
        )


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_wired_trial_gate_rejects_vacuous_and_falsifies_false_conjectures(tmp_path: Path) -> None:
    gate = TurboLeanGate()
    key = os.urandom(32)
    catalog = TieredPublicCatalog((), mode="sealed_offline")

    with IncrementalVbmStore(tmp_path / "bank.db", tmp_path / "stored", receipt_key=key) as store:
        # 1. Vacuous statement is rejected BEFORE probe_batch is ever called
        pool_vac = _StubTrialPool(probe_ok=True)
        ctrl_vac = VbmV9Controller(
            pool=pool_vac,  # type: ignore[arg-type]
            store=store,
            catalog=catalog,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
        )
        st = ctrl_vac.status(family_id="fam_tl")
        assert st.turbo_lean_available is True
        assert st.turbo_lean_wired is True
        assert "turbo-lean" in st.turbo_lean_version

        vac_out = ctrl_vac.prove_and_admit(
            raw="Demo.vacuous",
            ident="Stored.vacuous",
            family_id="fam_tl",
            slot=0,
            statement="∀ (n : Nat), n < 0 → n = 42",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["(intro n h; omega)"],
            include_quick_tactics=False,
        )
        assert not vac_out.ok
        assert pool_vac.probe_calls == 0
        assert pool_vac.audit_calls == 0
        assert vac_out.spec_audit is not None and vac_out.spec_audit.vacuous
        assert vac_out.error is not None and "vacuous" in vac_out.error
        assert validate_telemetry(vac_out.telemetry) == []

        # 2. Pre-probe falsification catches false conjecture BEFORE probe_batch
        pool_pre = _StubTrialPool(probe_ok=True)
        pre_out = execute_trial_local_path(
            pool_pre,  # type: ignore[arg-type]
            store,
            raw="Demo.false_pre",
            ident="Stored.falsePre",
            family_id="fam_tl",
            slot=0,
            statement="∀ (n : Nat), n < 5",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["(intro n; omega)"],
            include_quick_tactics=False,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
            turbo_falsify_pre_probe=True,
        )
        assert not pre_out.ok
        assert pool_pre.probe_calls == 0
        assert pre_out.falsify_result is not None
        assert pre_out.falsify_result.falsified is True
        assert pre_out.falsify_result.kernel_certified is True
        assert pre_out.falsify_result.witness is not None
        assert validate_telemetry(pre_out.telemetry) == []

        # 3. Post-probe failure automatically invokes falsify_on_fail and returns counterexample
        pool_fail = _StubTrialPool(probe_ok=False)
        ctrl_fail = VbmV9Controller(
            pool=pool_fail,  # type: ignore[arg-type]
            store=store,
            catalog=catalog,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
            turbo_falsify_on_fail=True,
        )
        fail_out = ctrl_fail.prove_and_admit_v10(
            raw="Demo.false_post",
            ident="Stored.falsePost",
            family_id="fam_tl",
            slot=0,
            statement="∀ (n : Nat), n < 5",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["(intro n; omega)"],
            include_quick_tactics=False,
            amplify=False,
        )
        assert not fail_out.ok
        assert pool_fail.probe_calls == 1
        assert fail_out.falsify_result is not None
        assert fail_out.falsify_result.falsified is True
        assert fail_out.falsify_result.kernel_certified is True
        assert fail_out.error is not None and "falsified" in fail_out.error
        assert validate_telemetry(fail_out.telemetry) == []

        # 4. Valid non-vacuous statement passes Stage 0, probes, audits, and admits cleanly
        pool_ok = _StubTrialPool(probe_ok=True)
        ctrl_ok = VbmV9Controller(
            pool=pool_ok,  # type: ignore[arg-type]
            store=store,
            catalog=catalog,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
        )
        ok_out = ctrl_ok.prove_and_admit(
            raw="Demo.add_comm",
            ident="Stored.addComm",
            family_id="fam_tl",
            slot=0,
            statement="∀ (a b : Nat), a + b = b + a",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["(exact Nat.add_comm a b)"],
            include_quick_tactics=False,
        )
        assert ok_out.ok is True
        assert pool_ok.probe_calls == 1
        assert pool_ok.audit_calls == 1
        assert ok_out.spec_audit is not None and ok_out.spec_audit.ok and not ok_out.spec_audit.vacuous
        assert validate_telemetry(ok_out.telemetry) == []


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_controller_env_autowiring_and_cli_commands(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    monkeypatch.setenv("VBM_TURBO_LEAN_GATE", "1")
    catalog = TieredPublicCatalog((), mode="sealed_offline")
    with IncrementalVbmStore(tmp_path / "bank2.db", tmp_path / "stored2", receipt_key=os.urandom(32)) as store:
        ctrl = VbmV9Controller(
            pool=_StubTrialPool(),  # type: ignore[arg-type]
            store=store,
            catalog=catalog,
        )
        assert ctrl.turbo_lean_gate is not None
        assert ctrl.status().turbo_lean_wired is True
        assert ctrl.audit_spec("∀ (n : Nat), n < 0 → n = 42").vacuous is True
        assert ctrl.falsify_conjecture("∀ (n : Nat), n < 5").falsified is True

    # CLI subcommands
    assert cli_main(["status"]) == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["turbo_lean"]["available"] is True

    assert cli_main(["audit-spec", "∀ (a b : Nat), a + b = b + a"]) == 0
    audit_ok = json.loads(capsys.readouterr().out)
    assert audit_ok["ok"] is True and audit_ok["vacuous"] is False

    assert cli_main(["audit-spec", "∀ (n : Nat), n < 0 → n = 42"]) == 1
    audit_vac = json.loads(capsys.readouterr().out)
    assert audit_vac["vacuous"] is True

    assert cli_main(["falsify", "∀ (n : Nat), n < 5"]) == 1
    fals_out = json.loads(capsys.readouterr().out)
    assert fals_out["falsified"] is True and fals_out["kernel_certified"] is True


@pytest.mark.skipif(not find_turbo_lean_binary(), reason="turbo-lean not installed")
def test_wired_trial_quarantine_attaches_receipt_and_rejects_sorry(tmp_path: Path) -> None:
    gate = TurboLeanGate()
    key = os.urandom(32)
    with IncrementalVbmStore(tmp_path / "bank3.db", tmp_path / "stored3", receipt_key=key) as store:
        # 1. Valid self-contained Init proof gets independent quarantine VerificationReceipt
        pool_good = _StubTrialPool(probe_ok=True)
        out_good = execute_trial_local_path(
            pool_good,  # type: ignore[arg-type]
            store,
            raw="Demo.q_good",
            ident="Stored.qGood",
            family_id="fam_q",
            slot=0,
            statement="∀ (a b : Nat), a + b = b + a",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["exact Nat.add_comm a b"],
            include_quick_tactics=False,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
            turbo_quarantine=True,
        )
        assert out_good.ok is True
        assert out_good.quarantine_report is not None
        assert out_good.quarantine_report.passed is True
        assert out_good.quarantine_report.status == "t0_kernel_verified"
        assert out_good.quarantine_report.receipt_verified is True
        assert validate_telemetry(out_good.telemetry) == []

        # 2. Unsound proof (sorry) is rejected by quarantine even if stub audit passed, and .olean is unlinked
        pool_bad = _StubTrialPool(probe_ok=True)
        out_bad = execute_trial_local_path(
            pool_bad,  # type: ignore[arg-type]
            store,
            raw="Demo.q_bad",
            ident="Stored.qBad",
            family_id="fam_q",
            slot=1,
            statement="∀ (a b : Nat), a + b = b + a",
            base_import="Init",
            visible_names=[],
            held=[],
            candidate_scripts=["sorry"],
            include_quick_tactics=False,
            turbo_lean_gate=gate,
            turbo_spec_audit=True,
            turbo_quarantine=True,
        )
        assert out_bad.ok is False
        assert out_bad.block is None
        assert out_bad.quarantine_report is not None
        assert out_bad.quarantine_report.passed is False
        assert out_bad.error is not None and "quarantine rejected" in out_bad.error
        assert validate_telemetry(out_bad.telemetry) == []
