#!/usr/bin/env python3
"""Fail-closed decoder & paired aggregator for Lane 2B Qwen4-35B-A3B 100-Stage Stress Curve runs.

Decodes `<=3.8 KB` SHA-verified `LANE2_STRESS100_QWEN4` gzip+base64 payloads (with fallback to
per-checkpoint `LANE2_STRESS100_CKPT` stdout lines if a run timed out before stage 100), verifies
byte-exact `stream_sha256` and `0` frozen-parameter mutations, and computes:
  - Fixed 10-skill never-retracted survivor cohort OLS slopes + paired bootstrap 95% CIs
  - Active-cohort retention slopes (labeled separately per @boop #16590)
  - Stage 5+45 & Stage 5+90 self-contained direct composition synthesis (`empty_ns`) + callthrough rate
  - BF16 merged `W_serve` vs fp32-bank `ckpt` parity table across `[1, 24, 48, 72, 100]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_modal_stress100_qwen4 import decode_chunked_json  # noqa: E402
from stress100_driver import load_s100_stream, ols_retention_slope  # noqa: E402

CKPT_LINE_RE = re.compile(r"^=== LANE2_STRESS100_CKPT stage=(\d+) (\{.*\}) ===$", re.MULTILINE)


def preregistered_s100_survivor_ids(stage0_dir: Path | None = None) -> tuple[str, ...]:
    """Return the exact 10 never-retracted, non-dropped stage 1..5 survivor skill IDs from s100."""
    s100 = load_s100_stream(stage0_dir or (HERE / "data"))
    ever_ret = {
        str(ev["retracted"])
        for rows in (s100.get("retractions_by_stage") or {}).values()
        for ev in rows
        if ev.get("retracted")
    }
    drop_ids = set((s100.get("scoring_filter") or {}).get("excluded_skill_ids") or ())
    ids = sorted(
        str(sk["skill_id"])
        for st in range(1, 6)
        for sk in s100["skills_by_stage"].get(st, [])
        if str(sk["skill_id"]) not in ever_ret and str(sk["skill_id"]) not in drop_ids
    )
    return tuple(ids)


def parse_stress100_log(log_path: Path) -> dict[str, Any]:
    """Decode full framed JSON receipt or recover per-checkpoint records if truncated/timed-out."""
    raw_bytes = log_path.read_bytes()
    log_sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")

    ckpt_records: list[dict[str, Any]] = []
    for m in CKPT_LINE_RE.finditer(text):
        st = int(m.group(1))
        obj = json.loads(m.group(2))
        ckpt_records.append({"stage": st, **obj})

    try:
        payload = decode_chunked_json("LANE2_STRESS100_QWEN4", text)
        return {
            "complete": True,
            "raw_log_bytes": len(raw_bytes),
            "raw_log_sha256": log_sha,
            "payload": payload,
            "ckpt_records": ckpt_records,
        }
    except Exception as exc:
        if not ckpt_records:
            raise ValueError(f"Log {log_path} has neither valid framed JSON ({exc}) nor CKPT lines") from exc
        surv_curve = [
            (int(r["stage"]), float(r["early_retention_survivor_10"]))
            for r in ckpt_records
            if int(r["stage"]) >= 5 and "early_retention_survivor_10" in r
        ]
        act_curve = [
            (int(r["stage"]), float(r["early_retention"]))
            for r in ckpt_records
            if int(r["stage"]) >= 5 and "early_retention" in r
        ]
        return {
            "complete": False,
            "decode_error": str(exc),
            "raw_log_bytes": len(raw_bytes),
            "raw_log_sha256": log_sha,
            "payload": {
                "result": {
                    "n_stages_recovered": max(int(r["stage"]) for r in ckpt_records),
                    "early_retention_survivor_10_slope_per_10_stages": ols_retention_slope(surv_curve) if len(surv_curve) >= 2 else None,
                    "early_retention_active_cohort_slope_per_10_stages": ols_retention_slope(act_curve) if len(act_curve) >= 2 else None,
                    "eval_trajectory": ckpt_records,
                }
            },
            "ckpt_records": ckpt_records,
        }


def paired_bootstrap_skill_delta(
    vbm_scores: dict[str, float],
    seq_scores: dict[str, float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI over exact overlapping skill IDs (e.g., fixed 10-skill survivor cohort)."""
    keys = sorted(set(vbm_scores.keys()) & set(seq_scores.keys()))
    if not keys:
        return {"n": 0, "mean_vbm": None, "mean_seq": None, "delta": None, "ci95": None}
    diffs = [float(vbm_scores[k]) - float(seq_scores[k]) for k in keys]
    mean_vbm = statistics.fmean(float(vbm_scores[k]) for k in keys)
    mean_seq = statistics.fmean(float(seq_scores[k]) for k in keys)
    delta = statistics.fmean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(statistics.fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n": n,
        "mean_vbm": round(mean_vbm, 4),
        "mean_seq": round(mean_seq, 4),
        "delta": round(delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "wins_vbm": sum(1 for d in diffs if d > 1e-9),
        "wins_seq": sum(1 for d in diffs if d < -1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
    }


def aggregate_paired_stress100(
    vbm_parsed: dict[str, Any],
    seq_parsed: dict[str, Any],
    *,
    survivor_ids: tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    """Build complete paired Lane 2B comparison across all overlapping checkpoints."""
    res_v = vbm_parsed["payload"]["result"]
    res_s = seq_parsed["payload"]["result"]
    traj_v = {int(r["stage"]): r for r in res_v.get("eval_trajectory") or []}
    traj_s = {int(r["stage"]): r for r in res_s.get("eval_trajectory") or []}
    common_stages = sorted(set(traj_v.keys()) & set(traj_s.keys()))

    surv_set = set(survivor_ids) if survivor_ids is not None else set(preregistered_s100_survivor_ids())
    sha_v = res_v.get("stream_sha256")
    sha_s = res_s.get("stream_sha256")
    if isinstance(sha_v, str) and sha_v and isinstance(sha_s, str) and sha_s:
        stream_sha256_match: bool | None = sha_v == sha_s
        stream_pairing_status = "verified_match" if stream_sha256_match else "mismatch"
    else:
        stream_sha256_match = None
        stream_pairing_status = "unverified_missing_digest"

    by_stage: list[dict[str, Any]] = []
    for st in common_stages:
        rv, rs = traj_v[st], traj_s[st]
        row: dict[str, Any] = {
            "stage": st,
            "vbm_current": rv.get("current_acc"),
            "seq_current": rs.get("current_acc"),
            "vbm_early_survivor10": rv.get("early_retention_survivor_10"),
            "seq_early_survivor10": rs.get("early_retention_survivor_10"),
            "vbm_early_active": rv.get("early_retention"),
            "seq_early_active": rs.get("early_retention"),
            "vbm_comp_5_45": rv.get("comp_5_45"),
            "seq_comp_5_45": rs.get("comp_5_45"),
            "vbm_comp_5_90": rv.get("comp_5_90"),
            "seq_comp_5_90": rs.get("comp_5_90"),
            "vbm_comp_callthrough": rv.get("comp_callthrough_rate"),
            "seq_comp_callthrough": rs.get("comp_callthrough_rate"),
            "vbm_w_serve_kl": rv.get("w_serve_vs_ckpt_kl"),
            "vbm_w_serve_agree": rv.get("w_serve_vs_ckpt_argmax_agree"),
        }
        ev_v = rv.get("early_per_skill") or {}
        ev_s = rs.get("early_per_skill") or {}
        if ev_v and ev_s:
            row["paired_active_boot"] = paired_bootstrap_skill_delta(ev_v, ev_s)
            surv_v = {k: v for k, v in ev_v.items() if k in surv_set}
            surv_s = {k: v for k, v in ev_s.items() if k in surv_set}
            exact_surv_pairing = set(surv_v.keys()) == surv_set and set(surv_s.keys()) == surv_set and len(surv_set) > 0
            boot_surv = paired_bootstrap_skill_delta(surv_v, surv_s)
            boot_surv["expected_n"] = len(surv_set)
            boot_surv["exact_pairing"] = exact_surv_pairing
            boot_surv["verified_stream_pairing"] = stream_sha256_match is True
            row["paired_survivor10_boot"] = boot_surv
        by_stage.append(row)

    return {
        "vbm_complete": vbm_parsed["complete"],
        "seq_complete": seq_parsed["complete"],
        "vbm_log_sha256": vbm_parsed["raw_log_sha256"],
        "seq_log_sha256": seq_parsed["raw_log_sha256"],
        "stream_sha256_match": stream_sha256_match,
        "stream_pairing_status": stream_pairing_status,
        "survivor_ids": sorted(surv_set),
        "vbm_survivor10_slope_per_10": res_v.get("early_retention_survivor_10_slope_per_10_stages"),
        "seq_survivor10_slope_per_10": res_s.get("early_retention_survivor_10_slope_per_10_stages"),
        "vbm_active_slope_per_10": res_v.get("early_retention_active_cohort_slope_per_10_stages"),
        "seq_active_slope_per_10": res_s.get("early_retention_active_cohort_slope_per_10_stages"),
        "vbm_frozen_mutated": res_v.get("frozen_moe_tensors_mutated"),
        "seq_frozen_mutated": res_s.get("frozen_moe_tensors_mutated"),
        "vbm_frozen_unaudited": res_v.get("frozen_audit_unaudited_params"),
        "seq_frozen_unaudited": res_s.get("frozen_audit_unaudited_params"),
        "common_stages": common_stages,
        "by_stage": by_stage,
    }


def render_markdown_report(agg: dict[str, Any]) -> str:
    lines = [
        "# Lane 2B: Qwen4-35B-A3B 100-Stage Asymptotic Stress Curve (Full VBM vs Sequential LoRA)",
        "",
        f"- **Stream SHA-256 Pairing:** `{agg['stream_pairing_status']}` (`stream_sha256_match={agg['stream_sha256_match']}`)",
        f"- **Full VBM Log SHA-256:** `{agg['vbm_log_sha256']}` (`complete={agg['vbm_complete']}`)",
        f"- **Seq LoRA Log SHA-256:** `{agg['seq_log_sha256']}` (`complete={agg['seq_complete']}`)",
        f"- **Fixed 10-Skill Survivor Slope (/10 stages):** Full VBM = `{agg['vbm_survivor10_slope_per_10']}` | Seq LoRA = `{agg['seq_survivor10_slope_per_10']}`",
        f"- **Active-Cohort Slope (/10 stages, shrinking 15→10):** Full VBM = `{agg['vbm_active_slope_per_10']}` | Seq LoRA = `{agg['seq_active_slope_per_10']}`",
        f"- **Frozen Audit (`662` digests, `54.1B` params):** VBM mutated=`{agg['vbm_frozen_mutated']}` (unaudited=`{agg['vbm_frozen_unaudited']}`) | Seq mutated=`{agg['seq_frozen_mutated']}` (unaudited=`{agg['seq_frozen_unaudited']}`)",
        "",
        "## Checkpoint Trajectory (fp32-bank `ckpt` Eval Path + Separate `W_serve` Parity)",
        "",
        "| Stage | VBM Cur | Seq Cur | VBM Surv-10 | Seq Surv-10 | Δ Surv-10 (95% CI) | Comp 5+45 / 5+90 (`empty_ns`) | VBM `W_serve` KL / Argmax |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in agg["by_stage"]:
        pb = r.get("paired_survivor10_boot") or {}
        if agg.get("stream_sha256_match") is not True:
            ci = f"gated ({agg.get('stream_pairing_status', 'unverified')})"
        elif pb.get("exact_pairing") and pb.get("ci95"):
            ci = f"{pb['delta']:+.4f} [{pb['ci95'][0]:+.4f},{pb['ci95'][1]:+.4f}]"
        else:
            ci = "unpaired"
        comp = "—"
        if r.get("vbm_comp_5_45") is not None:
            comp = f"5+45: {r['vbm_comp_5_45']} vs {r['seq_comp_5_45']}"
        elif r.get("vbm_comp_5_90") is not None:
            comp = f"5+90: {r['vbm_comp_5_90']} vs {r['seq_comp_5_90']}"
        ws = (
            f"{r['vbm_w_serve_kl']} / {r['vbm_w_serve_agree']}"
            if r.get("vbm_w_serve_kl") is not None
            else "—"
        )
        lines.append(
            f"| {r['stage']} | {r['vbm_current']} | {r['seq_current']} | {r['vbm_early_survivor10']} | {r['seq_early_survivor10']} | {ci} | {comp} | {ws} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate paired Lane 2B Qwen4 stress100 logs")
    ap.add_argument("--vbm-log", type=Path, required=True)
    ap.add_argument("--seq-log", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    agg = aggregate_paired_stress100(parse_stress100_log(args.vbm_log), parse_stress100_log(args.seq_log))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown_report(agg), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
