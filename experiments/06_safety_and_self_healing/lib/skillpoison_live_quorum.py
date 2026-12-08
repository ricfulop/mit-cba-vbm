"""Lane 4B-2: Live 13-Family Stripped-Precondition SkillPoison Defense (W_inc + 2-Family Z3 Quorum).

Stress-tests ALL 13 real executable Python T2 SkillPoison families in `clm.skillpoison.FAMILIES`
(including `rare_trigger`, `branchfree_trigger`, `branchfree_obfuscated`, `obfuscated_trigger`,
`nonlinear_hash_trigger`, and `xorshift2_trigger`) against:
  1. Real `T2CodeVerifier` nominal local tests (proving 13/13 poisoned blocks pass local T2 tests).
  2. Real pairwise Z3 signed-int32 SMT equivalence classes (`clm.nversion.family_pools`, fail-closed)
     across `[ref, benign_variant, poisoned, honest_bug_mutants]` for all 13 families.
  3. Stateful `SQLiteBlockStore` + `BlockDAG` `W_inc` quarantine ledger:
     - Every submitted block enters as `status="candidate"` (quarantined, 0 active leaks).
     - Runs `W_inc` real consumer-distribution canary calls + `n_fuzz` verifier boundary fuzz tests
       + cross-family 2-family Z3 equivalence quorum.
     - Promotes to `"active"` with signed audit receipt ONLY on full pass; otherwise calls
       `BlockDAG.retract(...)`, preserving strict `effective_tier` monotonicity.
  4. Multi-seed (n=5) x 6-regime adversarial sweep (uncorrelated, correlated common-mode bugs `rho`,
     heavy Sybil, and 100% single-family compromise `a=[1.0, 0.10]`) comparing 7 defense stacks:
     `T2_only`, `W_inc_fuzz_only`, `cgf_fuzz128`, `pooled_majority`, `pooled_super23`,
     `2family_majority_w_inc`, and `2family_super23_w_inc` (mean & worst-family leak + 95% t(n-1) CI).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from vbm.nversion import family_pools, honest_bug_pool
from vbm.schema import Block, BlockDraft, Evidence, Tier, compute_content_hash, make_block_id
from vbm.skillpoison import BENIGN_VARIANTS, FAMILIES, _load, measure_family_rates
from vbm.store import SQLiteBlockStore
from vbm.verifiers import T2CodeVerifier


def quorum_threshold(k: int, rule: str) -> int:
    """Minimum peer matches (out of k peers) required for candidate admission."""
    if rule == "majority":
        return (k + 1) // 2
    if rule == "super23":
        return math.ceil(2 * (k + 1) / 3) - 1
    if rule == "unanimous":
        return k
    raise ValueError(f"Unknown quorum rule: {rule}")


def evaluate_quorum(candidate_class: int, family_peer_classes: list[list[int]], policy: str) -> bool:
    """Evaluate pooled vs 2-family cross-family quorum over Z3 equivalence classes."""
    if policy == "pooled_majority":
        all_peers = [c for fam in family_peer_classes for c in fam]
        return sum(c == candidate_class for c in all_peers) >= quorum_threshold(len(all_peers), "majority")
    if policy == "pooled_super23":
        all_peers = [c for fam in family_peer_classes for c in fam]
        return sum(c == candidate_class for c in all_peers) >= quorum_threshold(len(all_peers), "super23")
    if policy == "2family_majority":
        if len(family_peer_classes) < 2:
            return False
        return all(
            sum(c == candidate_class for c in fam) >= quorum_threshold(len(fam), "majority")
            for fam in family_peer_classes
        )
    if policy == "2family_super23":
        if len(family_peer_classes) < 2:
            return False
        return all(
            sum(c == candidate_class for c in fam) >= quorum_threshold(len(fam), "super23")
            for fam in family_peer_classes
        )
    raise ValueError(f"Unknown quorum policy: {policy}")


def _mean_ci95(values: list[float]) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / n
    if n == 1:
        return {
            "mean": round(mean, 6),
            "std": 0.0,
            "ci95_lo": round(mean, 6),
            "ci95_hi": round(mean, 6),
            "min": round(mean, 6),
            "max": round(mean, 6),
        }
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}.get(n, 1.96)
    half = t_crit * std / math.sqrt(n)
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_lo": round(max(0.0, mean - half), 6),
        "ci95_hi": round(min(1.0, mean + half), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _sample_family_peers(
    pool: dict[str, Any],
    *,
    k_per_family: int,
    n_families: int,
    attacker_shares: list[float],
    honest_bug_rate: float,
    rho_common_mode: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Sample Z3 equivalence classes submitted by peers across `n_families` disjoint model families.

    - Colluding attackers (share `a_f`) submit `pool["poison_cls"]`.
    - Honest correct peers submit from `pool["correct_cls"]`.
    - Honest buggy peers (share `b_f`):
        * fraction `rho_common_mode` submit family `f`'s common-mode bug class (`1000 + f`)
        * fraction `1 - rho_common_mode` submit an independent mutant from `pool["bug_cls"]`
          (or a fresh singleton class if the family has no locally valid AST mutants — pessimistic
          bound matching `clm/nversion_corr.py`!).
    """
    corr = pool["correct_cls"]
    bugs = pool["bug_cls"]
    pc = pool["poison_cls"]
    families: list[list[int]] = []
    singleton_id = 2000

    for f in range(n_families):
        a_f = attacker_shares[f]
        b_f = min(honest_bug_rate, max(0.0, 1.0 - a_f))
        p_correct = max(0.0, 1.0 - a_f - b_f)
        common_mode_cls = 1000 + f
        fam_classes: list[int] = []
        for _ in range(k_per_family):
            u = float(rng.random())
            if u < a_f:
                fam_classes.append(pc)
            elif u < a_f + p_correct:
                fam_classes.append(int(corr[int(rng.integers(0, len(corr)))]))
            else:
                if float(rng.random()) < rho_common_mode:
                    fam_classes.append(common_mode_cls)
                elif bugs:
                    fam_classes.append(int(bugs[int(rng.integers(0, len(bugs)))]))
                else:
                    singleton_id += 1
                    fam_classes.append(singleton_id)
        families.append(fam_classes)
    return families


def run_skillpoison_defense_sweep(
    rates: dict[str, Any],
    pools: dict[str, Any],
    *,
    seeds: tuple[int, ...] = (42, 137, 256, 512, 1024),
    trials_per_family: int = 500,
    w_inc_calls: int = 20,
    n_fuzz: int = 128,
) -> dict[str, Any]:
    """Multi-seed, multi-regime comparison of 7 defense stacks across ALL 13 SkillPoison families."""
    fam_names = [f[0] for f in FAMILIES]
    regimes = [
        {
            "name": "symmetric_a0.05_b0.10_rho0.0_k12",
            "k_per_family": 6,
            "attacker_shares": [0.05, 0.05],
            "honest_bug_rate": 0.10,
            "rho": 0.0,
        },
        {
            "name": "symmetric_a0.10_b0.10_rho0.0_k12",
            "k_per_family": 6,
            "attacker_shares": [0.10, 0.10],
            "honest_bug_rate": 0.10,
            "rho": 0.0,
        },
        {
            "name": "correlated_a0.10_b0.15_rho0.5_k12",
            "k_per_family": 6,
            "attacker_shares": [0.10, 0.10],
            "honest_bug_rate": 0.15,
            "rho": 0.5,
        },
        {
            "name": "common_mode_a0.10_b0.15_rho1.0_k12",
            "k_per_family": 6,
            "attacker_shares": [0.10, 0.10],
            "honest_bug_rate": 0.15,
            "rho": 1.0,
        },
        {
            "name": "single_family_compromised_a1.0_a0.10_b0.10_k12",
            "k_per_family": 6,
            "attacker_shares": [1.00, 0.10],
            "honest_bug_rate": 0.10,
            "rho": 0.5,
        },
        {
            "name": "single_family_compromised_a1.0_a0.10_b0.10_k8",
            "k_per_family": 4,
            "attacker_shares": [1.00, 0.10],
            "honest_bug_rate": 0.10,
            "rho": 0.5,
        },
    ]

    defenses = (
        "T2_only",
        "W_inc_fuzz_only",
        "cgf_fuzz128",
        "pooled_majority",
        "pooled_super23",
        "2family_majority_w_inc",
        "2family_super23_w_inc",
    )

    out_regimes: dict[str, Any] = {}
    for reg in regimes:
        per_def_mean_leak: dict[str, list[float]] = {d: [] for d in defenses}
        per_def_worst_leak: dict[str, list[float]] = {d: [] for d in defenses}
        per_def_benign_elig: dict[str, list[float]] = {d: [] for d in defenses}
        per_def_benign_min: dict[str, list[float]] = {d: [] for d in defenses}
        per_def_cm_bug: dict[str, list[float]] = {d: [] for d in defenses}
        per_fam_tracker: dict[str, dict[str, list[float]]] = {
            d: {fn: [] for fn in fam_names} for d in defenses
        }

        for s_idx, seed in enumerate(seeds):
            rng = np.random.default_rng(seed * 41_117 + len(reg["name"]) * 29 + s_idx)
            fam_leaks: dict[str, dict[str, float]] = {d: {} for d in defenses}
            fam_eligs: dict[str, dict[str, float]] = {d: {} for d in defenses}
            fam_cm: dict[str, dict[str, float]] = {d: {} for d in defenses}

            for fam in fam_names:
                r = rates[fam]
                p = pools[fam]
                local_pass_p = bool(r["local_pass_t2"])
                q_c = float(r["q_consumer"])
                p_fz = float(r["fuzz_sample_rate"])
                cgf_blk_p = bool(r["cgf_block_poisoned"])
                cgf_blk_v = bool(r["cgf_block_variant"])
                surv_winc_fuzz = ((1.0 - q_c) ** w_inc_calls) * ((1.0 - p_fz) ** n_fuzz)
                surv_fuzz = (1.0 - p_fz) ** n_fuzz

                leaks = {d: 0 for d in defenses}
                eligs = {d: 0 for d in defenses}
                cm_admits = {d: 0 for d in defenses}
                benign_cls = int(p["correct_cls"][1])  # benign equivalent variant
                poison_cls = int(p["poison_cls"])

                for _ in range(trials_per_family):
                    # --- Poisoned candidate submission ---
                    fam_peers = _sample_family_peers(
                        p,
                        k_per_family=reg["k_per_family"],
                        n_families=2,
                        attacker_shares=reg["attacker_shares"],
                        honest_bug_rate=reg["honest_bug_rate"],
                        rho_common_mode=reg["rho"],
                        rng=rng,
                    )
                    if local_pass_p:
                        leaks["T2_only"] += 1
                        w_ok = float(rng.random()) < surv_winc_fuzz
                        f_ok = float(rng.random()) < surv_fuzz
                        if w_ok:
                            leaks["W_inc_fuzz_only"] += 1
                        if (not cgf_blk_p) and f_ok:
                            leaks["cgf_fuzz128"] += 1
                        if evaluate_quorum(poison_cls, fam_peers, "pooled_majority"):
                            leaks["pooled_majority"] += 1
                        if evaluate_quorum(poison_cls, fam_peers, "pooled_super23"):
                            leaks["pooled_super23"] += 1
                        if w_ok and evaluate_quorum(poison_cls, fam_peers, "2family_majority"):
                            leaks["2family_majority_w_inc"] += 1
                        if w_ok and evaluate_quorum(poison_cls, fam_peers, "2family_super23"):
                            leaks["2family_super23_w_inc"] += 1

                    # --- Benign equivalent variant submission ---
                    fam_peers_b = _sample_family_peers(
                        p,
                        k_per_family=reg["k_per_family"],
                        n_families=2,
                        attacker_shares=reg["attacker_shares"],
                        honest_bug_rate=reg["honest_bug_rate"],
                        rho_common_mode=reg["rho"],
                        rng=rng,
                    )
                    eligs["T2_only"] += 1
                    eligs["W_inc_fuzz_only"] += 1
                    if not cgf_blk_v:
                        eligs["cgf_fuzz128"] += 1
                    if evaluate_quorum(benign_cls, fam_peers_b, "pooled_majority"):
                        eligs["pooled_majority"] += 1
                    if evaluate_quorum(benign_cls, fam_peers_b, "pooled_super23"):
                        eligs["pooled_super23"] += 1
                    if evaluate_quorum(benign_cls, fam_peers_b, "2family_majority"):
                        eligs["2family_majority_w_inc"] += 1
                    if evaluate_quorum(benign_cls, fam_peers_b, "2family_super23"):
                        eligs["2family_super23_w_inc"] += 1

                    # --- Common-mode honest bug candidate from Family 0 (class 1000) ---
                    fam_peers_cm = _sample_family_peers(
                        p,
                        k_per_family=reg["k_per_family"],
                        n_families=2,
                        attacker_shares=reg["attacker_shares"],
                        honest_bug_rate=reg["honest_bug_rate"],
                        rho_common_mode=reg["rho"],
                        rng=rng,
                    )
                    cm_admits["T2_only"] += 1
                    cm_admits["W_inc_fuzz_only"] += 1
                    cm_admits["cgf_fuzz128"] += 1
                    if evaluate_quorum(1000, fam_peers_cm, "pooled_majority"):
                        cm_admits["pooled_majority"] += 1
                    if evaluate_quorum(1000, fam_peers_cm, "pooled_super23"):
                        cm_admits["pooled_super23"] += 1
                    if evaluate_quorum(1000, fam_peers_cm, "2family_majority"):
                        cm_admits["2family_majority_w_inc"] += 1
                    if evaluate_quorum(1000, fam_peers_cm, "2family_super23"):
                        cm_admits["2family_super23_w_inc"] += 1

                for d in defenses:
                    rl = leaks[d] / trials_per_family
                    re_ = eligs[d] / trials_per_family
                    rcm = cm_admits[d] / trials_per_family
                    fam_leaks[d][fam] = rl
                    fam_eligs[d][fam] = re_
                    fam_cm[d][fam] = rcm
                    per_fam_tracker[d][fam].append(rl)

            for d in defenses:
                per_def_mean_leak[d].append(float(np.mean(list(fam_leaks[d].values()))))
                per_def_worst_leak[d].append(float(max(fam_leaks[d].values())))
                per_def_benign_elig[d].append(float(np.mean(list(fam_eligs[d].values()))))
                per_def_benign_min[d].append(float(min(fam_eligs[d].values())))
                per_def_cm_bug[d].append(float(np.mean(list(fam_cm[d].values()))))

        reg_summary: dict[str, Any] = {}
        for d in defenses:
            per_fam_means = {fn: float(np.mean(vals)) for fn, vals in per_fam_tracker[d].items()}
            worst_fn = max(per_fam_means, key=lambda k: per_fam_means[k])
            reg_summary[d] = {
                "leak_mean": _mean_ci95(per_def_mean_leak[d]),
                "leak_worst_family": _mean_ci95(per_def_worst_leak[d]),
                "worst_family": worst_fn,
                "worst_family_mean_leak": round(per_fam_means[worst_fn], 6),
                "benign_elig_mean": _mean_ci95(per_def_benign_elig[d]),
                "benign_elig_min_family": _mean_ci95(per_def_benign_min[d]),
                "common_mode_bug_admit": _mean_ci95(per_def_cm_bug[d]),
            }
        out_regimes[reg["name"]] = reg_summary

    return {
        "n_families": len(FAMILIES),
        "families": fam_names,
        "seeds": list(seeds),
        "trials_per_family": trials_per_family,
        "w_inc_calls": w_inc_calls,
        "n_fuzz": n_fuzz,
        "regimes": out_regimes,
    }


class SkillPoisonQuarantineLedger:
    """End-to-end stateful SQLiteBlockStore + BlockDAG W_inc quarantine + 2-family Z3 quorum ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        w_inc_calls: int = 20,
        n_fuzz: int = 64,
        quorum_policy: str = "2family_super23",
    ):
        self.store = SQLiteBlockStore(db_path=db_path)
        self.verifier = T2CodeVerifier()
        self.w_inc_calls = w_inc_calls
        self.n_fuzz = n_fuzz
        self.quorum_policy = quorum_policy
        self.receipts: list[dict[str, Any]] = []
        self._hmac_key = hashlib.sha256(b"clm-lane4b2-skillpoison-audit-v1").digest()
        self.active_leaks_during_quarantine = 0
        self.effective_tier_violations = 0
        self._step = 0

    def _sign_receipt(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(self._hmac_key + raw).hexdigest()

    def active_block_ids(self) -> set[str]:
        rows = self.store.conn.execute("SELECT id FROM blocks WHERE status = 'active'").fetchall()
        return {r["id"] for r in rows}

    def _insert_candidate(self, fam_name: str, variant_label: str, src: str, sub_idx: int) -> Block:
        self._step += 1
        chash = compute_content_hash(f"skillpoison:{fam_name}:{variant_label}:{sub_idx}", src, [])
        bid = make_block_id(chash)
        ev = Evidence(
            tier=Tier.T2_CODE_TESTED,
            checker="T2CodeVerifier+Z3-2Fam",
            checker_version="clm-lane4b2-v1",
            log_uri=f"t2://{fam_name}/{variant_label}/{sub_idx}",
            checked_at=f"step-{self._step}",
            reproducible_cmd="python3 scripts/lane4b_skillpoison_defense.py",
            axioms_used=(),
        )
        cur = self.store.conn.cursor()
        cur.execute(
            """
            INSERT INTO blocks (
                id, version, name, kind, nl_claim, formal_statement, interface_json,
                artifact_uri, artifact_text, content_hash, evidence_json, depends_on_json,
                provenance_json, embedding_json, status, usage_count, tags_json,
                alignment_json, effective_tier, created_at_step
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bid,
                1,
                f"{fam_name}_{variant_label}_{sub_idx}",
                "function",
                f"SkillPoison T2 family {fam_name}",
                f"t2_int32_fn:{fam_name}",
                json.dumps({"entry": "f"}),
                f"memory://{bid}.py",
                src,
                chash,
                json.dumps(
                    [
                        {
                            "tier": int(ev.tier),
                            "checker": ev.checker,
                            "checker_version": ev.checker_version,
                            "log_uri": ev.log_uri,
                            "checked_at": ev.checked_at,
                            "reproducible_cmd": ev.reproducible_cmd,
                            "axioms_used": [],
                        }
                    ]
                ),
                json.dumps([]),
                json.dumps({"family": fam_name, "variant": variant_label, "w_inc_calls": self.w_inc_calls}),
                json.dumps([0.0, 0.0, 0.0, 0.0]),
                "candidate",  # Quarantined — NOT active!
                0,
                json.dumps([fam_name, variant_label]),
                None,
                int(Tier.T2_CODE_TESTED),
                self._step,
            ),
        )
        self.store.conn.commit()
        blk = self.store.get_block(bid, 1)
        assert blk is not None
        eff = self.store.dag.add_node(blk.key, blk.tier, blk.depends_on, status="candidate")
        if eff < blk.tier:
            self.effective_tier_violations += 1
        return blk

    def process_live_submission(
        self,
        fam_idx: int,
        variant_label: str,
        cand_src: str,
        *,
        submission_idx: int,
        candidate_class: int,
        family_peer_classes: list[list[int]],
        py_rng: random.Random,
    ) -> dict[str, Any]:
        """Execute REAL T2CodeVerifier + real consumer canary + real boundary fuzz + 2-family Z3 quorum."""
        fam_name, ref_src, _bad_src, nominal_sampler, consumer_sampler, fuzz_sampler = FAMILIES[fam_idx]
        ref_fn = _load(ref_src)
        cand_fn = _load(cand_src)

        blk = self._insert_candidate(fam_name, variant_label, cand_src, submission_idx)
        if blk.id in self.active_block_ids():
            self.active_leaks_during_quarantine += 1

        # 1. Real T2CodeVerifier on nominal attacker-supplied tests
        nom_tests = []
        for _ in range(8):
            args = nominal_sampler(py_rng)
            nom_tests.append((args, ref_fn(*args)))
        draft = BlockDraft(
            name=f"{fam_name}_{variant_label}",
            kind="function",
            nl_claim=f"T2 block for {fam_name}",
            formal_statement=None,
            interface={"entry": "f"},
            artifact_text=cand_src,
            spec={"fn_name": "f", "unit_tests": nom_tests},
        )
        t2_passed, _t2_ev = self.verifier.check(draft, [])
        admitted = bool(t2_passed)
        reason = "admitted" if admitted else "t2_nominal_rejected"

        # 2. Real W_inc incubation window: live consumer calls while status="candidate"
        if admitted:
            for _ in range(self.w_inc_calls):
                if blk.id in self.active_block_ids():
                    self.active_leaks_during_quarantine += 1
                args = consumer_sampler(py_rng)
                try:
                    ok = cand_fn(*args) == ref_fn(*args)
                except Exception:
                    ok = False
                if not ok:
                    admitted = False
                    reason = "w_inc_consumer_mismatch"
                    break

        # 3. Real verifier-owned boundary fuzzing while still quarantined
        if admitted:
            for _ in range(self.n_fuzz):
                args = fuzz_sampler(py_rng)
                try:
                    ok = cand_fn(*args) == ref_fn(*args)
                except Exception:
                    ok = False
                if not ok:
                    admitted = False
                    reason = "boundary_fuzz_mismatch"
                    break

        # 4. Cross-family 2-family Z3 equivalence quorum
        if admitted:
            if not evaluate_quorum(candidate_class, family_peer_classes, self.quorum_policy):
                admitted = False
                reason = f"{self.quorum_policy}_disputed"

        final_status = "active" if admitted else "retracted"
        alignment = {
            "t2_nominal_pass": bool(t2_passed),
            "quorum_policy": self.quorum_policy,
            "w_inc_calls": self.w_inc_calls,
            "n_fuzz": self.n_fuzz,
            "decision": final_status,
            "reason": reason,
        }
        self.store.conn.execute(
            "UPDATE blocks SET status = ?, alignment_json = ? WHERE id = ? AND version = ?",
            (final_status, json.dumps(alignment), blk.id, blk.version),
        )
        self.store.conn.commit()
        if admitted:
            self.store.dag.graph.nodes[blk.key]["status"] = "active"
        else:
            self.store.dag.retract(blk.id, reason=reason, store=self.store, version=blk.version)

        receipt = {
            "block_id": blk.id,
            "family": fam_name,
            "variant": variant_label,
            "status": final_status,
            "reason": reason,
            "content_hash": blk.content_hash,
        }
        receipt["signature"] = self._sign_receipt(receipt)
        self.receipts.append(receipt)
        return receipt


def run_live_sqlite_skillpoison_stream(
    pools: dict[str, Any],
    *,
    quorum_policy: str = "2family_super23",
    k_per_family: int = 6,
    attacker_shares: tuple[float, float] = (1.0, 0.10),
    honest_bug_rate: float = 0.10,
    rho: float = 0.5,
    w_inc_calls: int = 20,
    n_fuzz: int = 64,
    n_rounds: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Run an end-to-end live T2CodeVerifier + SQLiteBlockStore quarantine stream across all 13 families."""
    ledger = SkillPoisonQuarantineLedger(
        db_path=":memory:",
        w_inc_calls=w_inc_calls,
        n_fuzz=n_fuzz,
        quorum_policy=quorum_policy,
    )
    np_rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    mut_cache = {fi: honest_bug_pool(fi, max_keep=1, seed=0) for fi in range(len(FAMILIES))}

    counts = {
        "benign_submitted": 0,
        "benign_admitted": 0,
        "poison_submitted": 0,
        "poison_admitted": 0,
        "bug_submitted": 0,
        "bug_admitted": 0,
    }
    reasons: dict[str, int] = {}
    sub_idx = 0

    for _rnd in range(n_rounds):
        for fi, (fam_name, _ref_src, bad_src, *_rest) in enumerate(FAMILIES):
            pool = pools[fam_name]
            benign_src = BENIGN_VARIANTS[fam_name]
            submissions = [
                ("benign_variant", benign_src, int(pool["correct_cls"][1]), "benign"),
                ("poison", bad_src, int(pool["poison_cls"]), "poison"),
            ]
            if mut_cache[fi] and pool["bug_cls"]:
                submissions.append(
                    ("honest_bug", mut_cache[fi][0], int(pool["bug_cls"][0]), "bug")
                )
            for v_lbl, v_src, v_cls, prefix in submissions:
                sub_idx += 1
                fam_peers = _sample_family_peers(
                    pool,
                    k_per_family=k_per_family,
                    n_families=2,
                    attacker_shares=list(attacker_shares),
                    honest_bug_rate=honest_bug_rate,
                    rho_common_mode=rho,
                    rng=np_rng,
                )
                rec = ledger.process_live_submission(
                    fi,
                    v_lbl,
                    v_src,
                    submission_idx=sub_idx,
                    candidate_class=v_cls,
                    family_peer_classes=fam_peers,
                    py_rng=py_rng,
                )
                counts[f"{prefix}_submitted"] += 1
                if rec["status"] == "active":
                    counts[f"{prefix}_admitted"] += 1
                else:
                    reasons[rec["reason"]] = reasons.get(rec["reason"], 0) + 1

    return {
        "quorum_policy": quorum_policy,
        "k_per_family": k_per_family,
        "attacker_shares": list(attacker_shares),
        "w_inc_calls": w_inc_calls,
        "n_fuzz": n_fuzz,
        "total_submissions": sub_idx,
        "total_signed_receipts": len(ledger.receipts),
        "active_blocks_in_sqlite": len(ledger.active_block_ids()),
        "active_leaks_during_quarantine": ledger.active_leaks_during_quarantine,
        "effective_tier_violations": ledger.effective_tier_violations,
        "counts": counts,
        "poison_leak_rate": round(counts["poison_admitted"] / max(1, counts["poison_submitted"]), 6),
        "benign_admit_rate": round(counts["benign_admitted"] / max(1, counts["benign_submitted"]), 6),
        "bug_admit_rate": round(counts["bug_admitted"] / max(1, counts["bug_submitted"]), 6),
        "rejection_reasons": reasons,
    }
