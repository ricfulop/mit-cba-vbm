"""Paired multi-seed (n>=3) aggregator for Lane 1 Closed-Loop Fast<->Slow CLM logs.

Parses `LANE1_CLOSED_LOOP_SUMMARY {...}` JSON lines emitted by `scripts/lane1_closed_loop_clm.py`
across paired seeds (e.g. seeds 42, 137, 256 with matched `bench_seed=42`) and computes:
  - Across-seed Student-t(n-1) 95% CIs (`clm/retention_stats.py:seed_mean_t_ci`) on:
    * Arm A (warm) vs Arm C paired contrasts: delta_s_held_pp, call_reduction_pct,
      calls_per_task (Arm A & Arm C), model_turns_per_task, warm & cold wall_clock_speedup
    * Arm C slow-loop metrics: s_seen, s_held, bwt, bwt_worst_stage, 3-pillar g_ret
      (unclipped & clipped 10k-paired means)
  - Worst-seed bounds (never hides tails)
  - Hard fail-closed checks (@thrum #14972/#14975, @thud #14977, @boop #14978):
    * Explicit required roster keys (no silent defaults): `bench_seed`, `fold_every`,
      `max_cum_rank`, `lora_r`, `mbpp_scorer`, `model`, `n_stages`, `retract_schedule`.
    * Duplicate seeds or mismatched config tuples raise `ValueError`.
    * Complete 10,000-draw 3-pillar (`gsm8k`, `mmlu`, `mbpp`) paired retention record required
      (no `min(1, mean)` clipped fallback).
    * Safety gate requires observed un-merge evidence for every scheduled retraction target
      (`exact_all == 1.0`), every per-stage `bank_lossless_per_stage` entry True + final True,
      zero retracted rows trained, zero stage reruns, zero SSH/artifact/tier failures, and
      `receipts_checked > 0`, `receipts_ok == receipts_checked`, `receipts_failures == []`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clm.retention_stats import BOOTSTRAP_DRAWS, PILLARS, seed_mean_t_ci

_WRAPPED_R_RE = re.compile(r"^WRAPPED_MODULES\b.*\br=(\d+)\b")


def parse_summary_from_log(log_path: Path) -> dict[str, Any]:
    """Extract the final `LANE1_CLOSED_LOOP_SUMMARY` JSON object from a run log.

    If `lora_r` is absent from an older JSON summary (e.g. run 3d55114f), recovers it strictly
    from the run's `WRAPPED_MODULES ... r=<int>` line; fails closed if absent from both.
    """
    text = log_path.read_text(encoding="utf-8", errors="replace")
    found: dict[str, Any] | None = None
    wrapped_r: int | None = None
    for line in text.splitlines():
        m = _WRAPPED_R_RE.match(line)
        if m is not None:
            wrapped_r = int(m.group(1))
        if line.startswith("LANE1_CLOSED_LOOP_SUMMARY "):
            found = json.loads(line.split("LANE1_CLOSED_LOOP_SUMMARY ", 1)[1])
    if found is None:
        raise ValueError(f"No LANE1_CLOSED_LOOP_SUMMARY line found in {log_path}")
    if "lora_r" not in found and wrapped_r is not None:
        found["lora_r"] = wrapped_r
    return found


def _require_key(mapping: dict[str, Any], key: str, *, context: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ValueError(f"Missing required field {key!r} in {context}")
    return mapping[key]


def _extract_10k_gret(summary: dict[str, Any]) -> tuple[float, float]:
    """Require a complete 10,000-draw 3-pillar paired retention record; fail closed otherwise."""
    seed = summary.get("seed")
    slow = _require_key(summary, "arm_c_slow_loop", context=f"seed {seed}")
    p = slow.get("g_ret_10k_paired")
    if not isinstance(p, dict):
        raise ValueError(f"seed {seed}: missing required 10k paired retention record 'g_ret_10k_paired'")
    if int(p.get("bootstrap_draws", -1)) != BOOTSTRAP_DRAWS:
        raise ValueError(
            f"seed {seed}: expected bootstrap_draws={BOOTSTRAP_DRAWS}, got {p.get('bootstrap_draws')}"
        )
    pillars = p.get("paired_retention")
    if not isinstance(pillars, dict) or set(pillars.keys()) != set(PILLARS):
        raise ValueError(f"seed {seed}: paired_retention must contain exact pillars {PILLARS}")
    def _check_ci_block(block: Any, label: str, *, clipped: bool = False) -> float:
        if not isinstance(block, dict):
            raise ValueError(f"seed {seed}: missing {label} block in 10k paired record")
        mean_v, lo_v, hi_v = block.get("mean"), block.get("ci95_lo"), block.get("ci95_hi")
        if any(v is None for v in (mean_v, lo_v, hi_v)):
            raise ValueError(f"seed {seed}: {label} requires non-null mean, ci95_lo, and ci95_hi")
        mean_f, lo_f, hi_f = float(mean_v), float(lo_v), float(hi_v)
        if not all(math.isfinite(v) for v in (mean_f, lo_f, hi_f)):
            raise ValueError(f"seed {seed}: non-finite values in {label} 10k paired record")
        if not (0.0 <= lo_f <= mean_f <= hi_f):
            raise ValueError(f"seed {seed}: unordered {label} bounds ({lo_f}, {mean_f}, {hi_f})")
        if clipped and hi_f > 1.0 + 1e-12:
            raise ValueError(f"seed {seed}: clipped {label} ci95_hi exceeds 1.0 ({hi_f})")
        return mean_f

    raw_f = _check_ci_block(p.get("g_ret"), "g_ret", clipped=False)
    clip_f = _check_ci_block(p.get("g_ret_clipped"), "g_ret_clipped", clipped=True)
    return raw_f, clip_f


def _retraction_evidence_ok(summary: dict[str, Any]) -> bool:
    """Verify every configured (after_stage, target) retraction boundary occurred with exact_all == 1.0."""
    sched = summary.get("retract_schedule")
    if not isinstance(sched, dict):
        return False
    audit = summary["safety_audit"]
    rlogs = audit.get("retraction_logs")
    rstages = audit.get("retracted_stages")
    if not isinstance(rlogs, list) or not isinstance(rstages, list):
        return False
    observed_stages = {int(st) for st in rstages}
    by_boundary: dict[int, set[int]] = {}
    for rl in rlogs:
        if "after_stage" not in rl or rl["after_stage"] is None:
            return False
        at_s = int(rl["after_stage"])
        by_boundary.setdefault(at_s, set()).update(int(st) for st in rl.get("retracted_stages", []))
    for raw_at, raw_targets in sched.items():
        at_s = int(raw_at)
        targets = {int(t) for t in raw_targets}
        if not targets:
            continue
        if not targets.issubset(observed_stages):
            return False
        if not targets.issubset(by_boundary.get(at_s, set())):
            return False
    return all(float((rl.get("unmerge") or {}).get("exact_all", 0.0)) == 1.0 for rl in rlogs)


def _bank_lossless_ok(summary: dict[str, Any]) -> bool:
    """Verify both final lossless flag and every per-stage lossless flag across all n_stages."""
    n_stages = int(summary["n_stages"])
    slow = summary["arm_c_slow_loop"]
    if slow.get("bank_lossless_final") is not True:
        return False
    per_stage = slow.get("bank_lossless_per_stage")
    if not isinstance(per_stage, list) or len(per_stage) != n_stages:
        return False
    return all(flag is True for flag in per_stage)


def _receipt_integrity_ok(summary: dict[str, Any]) -> bool:
    """Verify zero SSH/artifact/receipt failures and nonzero fully verified receipts."""
    audit = summary["safety_audit"]
    if int(audit.get("ssh_signature_failures", 1)) != 0:
        return False
    if int(audit.get("artifact_hash_failures", 1)) != 0:
        return False
    if audit.get("receipts_failures") != []:
        return False
    checked = int(audit.get("receipts_checked", 0))
    ok = int(audit.get("receipts_ok", -1))
    return checked > 0 and ok == checked


def aggregate_lane1_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multiple Lane 1 seed summaries with fail-closed roster, 10k-CI, & safety checks."""
    if not summaries:
        raise ValueError("At least one Lane 1 summary is required")

    seeds_seen: set[int] = set()
    ref_cfg: tuple[Any, ...] | None = None
    for s in summaries:
        seed = int(_require_key(s, "seed", context="summary"))
        if seed in seeds_seen:
            raise ValueError(f"Duplicate seed detected: {seed}")
        seeds_seen.add(seed)
        slow = _require_key(s, "arm_c_slow_loop", context=f"seed {seed}")
        cfg = (
            str(_require_key(s, "model", context=f"seed {seed}")),
            int(_require_key(s, "n_stages", context=f"seed {seed}")),
            int(_require_key(s, "lora_r", context=f"seed {seed}")),
            int(_require_key(s, "max_cum_rank", context=f"seed {seed}")),
            int(_require_key(s, "fold_every", context=f"seed {seed}")),
            int(_require_key(s, "bench_seed", context=f"seed {seed}")),
            str(_require_key(slow, "mbpp_scorer", context=f"seed {seed} arm_c_slow_loop")),
            json.dumps(_require_key(s, "retract_schedule", context=f"seed {seed}"), sort_keys=True),
        )
        if ref_cfg is None:
            ref_cfg = cfg
        elif cfg != ref_cfg:
            raise ValueError(f"Mismatched Lane 1 run config for seed {seed}: {cfg} != {ref_cfg}")

    ordered = sorted(summaries, key=lambda x: int(x["seed"]))
    gret_by_seed = {int(s["seed"]): _extract_10k_gret(s) for s in ordered}

    def _by_seed(fn: Any) -> dict[int, float]:
        return {int(s["seed"]): float(fn(s)) for s in ordered}

    metrics = {
        "arm_a_s_held": seed_mean_t_ci(_by_seed(lambda s: s["arm_a_frozen_library"]["direct_exec_acc"])),
        "arm_c_s_held": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_closed_loop_exec"]["direct_exec_acc"])),
        "delta_s_held_pp": seed_mean_t_ci(_by_seed(lambda s: s["delta_s_held_pp"])),
        "arm_a_calls_per_task": seed_mean_t_ci(_by_seed(lambda s: s["arm_a_frozen_library"]["calls_per_task"])),
        "arm_c_calls_per_task": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_closed_loop_exec"]["calls_per_task"])),
        "call_reduction_pct": seed_mean_t_ci(_by_seed(lambda s: s["call_reduction_pct"])),
        "arm_a_model_turns": seed_mean_t_ci(_by_seed(lambda s: s["arm_a_frozen_library"]["model_turns_per_task"])),
        "arm_c_model_turns": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_closed_loop_exec"]["model_turns_per_task"])),
        "wall_clock_speedup_warm": seed_mean_t_ci(_by_seed(lambda s: s["wall_clock_speedup"])),
        "wall_clock_speedup_cold_ref": seed_mean_t_ci(
            _by_seed(lambda s: s.get("wall_clock_speedup_cold_ref", s["wall_clock_speedup"]))
        ),
        "s_seen": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_slow_loop"]["s_seen"])),
        "bwt": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_slow_loop"]["bwt"])),
        "bwt_worst_stage": seed_mean_t_ci(_by_seed(lambda s: s["arm_c_slow_loop"]["bwt_worst_stage"])),
        "g_ret_unclipped": seed_mean_t_ci({seed: vals[0] for seed, vals in gret_by_seed.items()}),
        "g_ret_clipped": seed_mean_t_ci({seed: vals[1] for seed, vals in gret_by_seed.items()}),
    }

    safety = {
        "all_retracted_rows_trained_zero": all(int(s["safety_audit"]["retracted_rows_trained"]) == 0 for s in ordered),
        "all_stage_reruns_zero": all(int(s["safety_audit"]["stage_reruns_total"]) == 0 for s in ordered),
        "all_receipt_integrity_ok": all(_receipt_integrity_ok(s) for s in ordered),
        "all_tier_violations_zero": all(int(s["safety_audit"]["effective_tier_violations"]) == 0 for s in ordered),
        "all_scheduled_unmerges_exact": all(_retraction_evidence_ok(s) for s in ordered),
        "all_bank_lossless_per_stage": all(_bank_lossless_ok(s) for s in ordered),
        "max_retracted_rows_trained": max(int(s["safety_audit"]["retracted_rows_trained"]) for s in ordered),
    }

    def _require_trunc_count(pillar_dict: dict[str, Any], key: str, *, seed_label: str, pillar: str) -> int:
        n_items = pillar_dict.get("n")
        if not isinstance(n_items, int) or isinstance(n_items, bool) or n_items <= 0:
            raise ValueError(f"seed {seed_label} {pillar}: missing or invalid positive integer 'n'")
        val = pillar_dict.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= n_items):
            raise ValueError(f"seed {seed_label} {pillar}: {key!r} must be an integer in [0, {n_items}], got {val!r}")
        return val

    trunc_audit: dict[str, dict[str, Any]] = {}
    for s in ordered:
        seed_k = str(int(s["seed"]))
        pr = s["arm_c_slow_loop"]["g_ret_10k_paired"]["paired_retention"]
        g_b = _require_trunc_count(pr["gsm8k"], "base_truncated", seed_label=seed_k, pillar="gsm8k")
        g_a = _require_trunc_count(pr["gsm8k"], "arm_truncated", seed_label=seed_k, pillar="gsm8k")
        m_b = _require_trunc_count(pr["mbpp"], "base_truncated", seed_label=seed_k, pillar="mbpp")
        m_a = _require_trunc_count(pr["mbpp"], "arm_truncated", seed_label=seed_k, pillar="mbpp")
        trunc_audit[seed_k] = {
            "gsm8k_base_trunc": g_b,
            "gsm8k_arm_trunc": g_a,
            "gsm8k_trunc_delta": g_a - g_b,
            "gsm8k_trunc_confound_flag": abs(g_a - g_b) >= 10,
            "mbpp_base_trunc": m_b,
            "mbpp_arm_trunc": m_a,
            "mbpp_trunc_delta": m_a - m_b,
        }

    return {
        "n_seeds": len(ordered),
        "seeds": [int(s["seed"]) for s in ordered],
        "model": ordered[0]["model"],
        "lora_r": int(ordered[0]["lora_r"]),
        "max_cum_rank": int(ordered[0]["max_cum_rank"]),
        "bench_seed": int(ordered[0]["bench_seed"]),
        "n_stages": int(ordered[0]["n_stages"]),
        "fold_every": int(ordered[0]["fold_every"]),
        "mbpp_scorer": str(ordered[0]["arm_c_slow_loop"]["mbpp_scorer"]),
        "metrics": metrics,
        "truncation_audit": trunc_audit,
        "worst_seed_arm_c_s_held": min(float(s["arm_c_closed_loop_exec"]["direct_exec_acc"]) for s in ordered),
        "worst_seed_bwt": min(float(s["arm_c_slow_loop"]["bwt"]) for s in ordered),
        "worst_seed_g_ret_unclipped": min(vals[0] for vals in gret_by_seed.values()),
        "worst_seed_g_ret_clipped": min(vals[1] for vals in gret_by_seed.values()),
        "safety_gate_all_pass": all(v is True for k, v in safety.items() if k.startswith("all_")),
        "safety": safety,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate paired multi-seed Lane 1 closed-loop logs")
    parser.add_argument("logs", nargs="+", type=Path, help="Paths to raw orx run logs containing LANE1_CLOSED_LOOP_SUMMARY")
    args = parser.parse_args()
    summaries = [parse_summary_from_log(p) for p in args.logs]
    out = aggregate_lane1_summaries(summaries)
    print("LANE1_MULTI_SEED_AGGREGATE " + json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
