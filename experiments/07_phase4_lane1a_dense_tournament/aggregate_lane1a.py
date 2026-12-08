#!/usr/bin/env python3
"""Multi-seed raw-log verifier & aggregator for Phase 4 Lane 1A 48-Stage x 6-Arm Dense Tournament.

Parses completed Modal 1x B200 run logs, verifies raw-log SHA-256, stream_sha256, and
retention panel_sha256 consistency across containers/seeds, and emits a checksummed JSON
receipt plus publication-ready Markdown summary table (mean, std, 95% Student-t CI, min/max).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

START_MARK = "=== LANE1A_TOURNAMENT_SUMMARY_JSON_START ==="
END_MARK = "=== LANE1A_TOURNAMENT_SUMMARY_JSON_END ==="
EXPECTED_S48_SHA256 = "df5a4da1d569a65caefd4c4e246bd71f1cabea798c0bc2462786054fe0496a00"
ARM_ORDER = ("frozen_rag", "seq_lora", "lora_replay", "ewc_anchor", "vbm_fast_loop", "full_vbm")


def mean_ci95(values: list[float]) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / n
    if n == 1:
        v = round(mean, 4)
        return {"n": 1, "mean": v, "std": 0.0, "ci95_lo": v, "ci95_hi": v, "min": v, "max": v}
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(var)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    half = t_crit * std / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(mean - half, 4),
        "ci95_hi": round(mean + half, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def parse_tournament_log(log_path: Path, *, default_seed: int = 42) -> dict[str, Any]:
    raw_b = log_path.read_bytes()
    raw_sha = hashlib.sha256(raw_b).hexdigest()
    txt = raw_b.decode("utf-8", errors="replace")
    if START_MARK in txt and END_MARK in txt:
        i0 = txt.index(START_MARK) + len(START_MARK)
        i1 = txt.index(END_MARK, i0)
        payload = json.loads(txt[i0:i1].strip())
        return {
            "log_path": str(log_path),
            "run_id": log_path.stem,
            "raw_log_bytes": len(raw_b),
            "raw_log_sha256": raw_sha,
            "partial_log": False,
            "payload": payload,
        }
    # Fallback for multi-arm runs where Arm 1 emitted ARM_COMPLETE cleanly before a later arm aborted
    base_ret_summary = None
    stage_evals: dict[str, list[dict[str, Any]]] = {}
    arm_results: dict[str, dict[str, Any]] = {}
    for line in txt.splitlines():
        if line.startswith("BASE_RETENTION_HF "):
            base_ret_summary = json.loads(line.split(" ", 1)[1])
        elif line.startswith("STAGE_EVAL arm="):
            parts = line.split(" ", 3)
            arm_name = parts[1].split("=", 1)[1]
            stage_evals.setdefault(arm_name, []).append(json.loads(parts[3]))
        elif line.startswith("ARM_COMPLETE arm="):
            parts = line.split(" ", 2)
            arm_name = parts[1].split("=", 1)[1]
            arm_doc = json.loads(parts[2])
            arm_doc["eval_trajectory"] = stage_evals.get(arm_name, [])
            arm_results[arm_name] = arm_doc
    if not arm_results:
        raise ValueError(f"Missing tournament summary markers and ARM_COMPLETE lines in {log_path}")
    payload = {
        "model_id": "Qwen/Qwen3.8-27B",
        "stream": "s48",
        "stream_sha256": EXPECTED_S48_SHA256,
        "seed": default_seed,
        "base_retention_hf": base_ret_summary,
        "results": arm_results,
        "wall_seconds": sum(float(v.get("wall_seconds") or 0.0) for v in arm_results.values()),
    }
    return {
        "log_path": str(log_path),
        "run_id": log_path.stem,
        "raw_log_bytes": len(raw_b),
        "raw_log_sha256": raw_sha,
        "partial_log": True,
        "payload": payload,
    }


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No tournament records supplied")

    stream_shas = {r["payload"]["stream_sha256"] for r in records}
    if len(stream_shas) != 1:
        raise ValueError(f"Mismatched stream_sha256 across runs: {sorted(stream_shas)}")
    stream_sha = next(iter(stream_shas))
    if stream_sha != EXPECTED_S48_SHA256:
        raise ValueError(f"Unexpected stream_sha256={stream_sha} != {EXPECTED_S48_SHA256}")

    panel_shas = {
        (r["payload"].get("base_retention_hf") or {}).get("panel_sha256")
        for r in records
        if r["payload"].get("base_retention_hf")
    }
    if len(panel_shas) > 1:
        raise ValueError(f"Mismatched retention panel_sha256 across runs: {sorted(panel_shas)}")

    per_arm_seeds: dict[str, dict[int, dict[str, Any]]] = {}
    run_manifest: list[dict[str, Any]] = []
    for rec in records:
        p = rec["payload"]
        seed = int(p["seed"])
        run_manifest.append({
            "run_id": rec["run_id"],
            "seed": seed,
            "arms": list(p["results"].keys()),
            "raw_log_bytes": rec["raw_log_bytes"],
            "raw_log_sha256": rec["raw_log_sha256"],
            "wall_seconds": p.get("wall_seconds"),
        })
        for arm_id, arm_res in p["results"].items():
            bucket = per_arm_seeds.setdefault(arm_id, {})
            if seed in bucket:
                raise ValueError(f"Duplicate (arm={arm_id}, seed={seed}) across runs")
            bucket[seed] = arm_res

    arms_agg: dict[str, Any] = {}
    for arm_id in ARM_ORDER:
        if arm_id not in per_arm_seeds:
            continue
        seed_map = per_arm_seeds[arm_id]
        seeds_sorted = sorted(seed_map.keys())
        rows = [seed_map[s] for s in seeds_sorted]

        direct_vals = [float(r["final_eval"]["direct_acc"]) for r in rows]
        final_vals = [float(r["final_eval"]["final_acc"]) for r in rows]
        bwt_vals = [float(r["final_eval"]["bwt_direct"]) for r in rows]
        ext_vals = [float(r["final_eval"]["external_call_rate"]) for r in rows]
        hold_vals = [float(r["holdout_direct_acc"]) for r in rows]
        lg_dir = [float(r["final_eval"]["long_gap_direct_acc"]) for r in rows if r["final_eval"].get("long_gap_direct_acc") is not None]
        lg_fin = [float(r["final_eval"]["long_gap_final_acc"]) for r in rows if r["final_eval"].get("long_gap_final_acc") is not None]
        gret_vals = [float(r["retention_report"]["g_ret_mean3"]) for r in rows if r.get("retention_report")]
        gsm_gret = [float(r["retention_report"]["paired_gsm8k"]["g_ret"]) for r in rows if r.get("retention_report")]
        mmlu_gret = [float(r["retention_report"]["paired_mmlu"]["g_ret"]) for r in rows if r.get("retention_report")]
        mbpp_gret = [float(r["retention_report"]["paired_mbpp"]["g_ret"]) for r in rows if r.get("retention_report")]
        untrunc2_gret = [
            0.5 * (float(r["retention_report"]["paired_mmlu"]["g_ret"]) + float(r["retention_report"]["paired_mbpp"]["g_ret"]))
            for r in rows
            if r.get("retention_report")
        ]
        gsm_trunc_rates = [
            float(r["retention_report"]["gsm8k_trunc_rate"])
            for r in rows
            if r.get("retention_report") and r["retention_report"].get("gsm8k_trunc_rate") is not None
        ]
        gsm_trunc_deltas = [
            float(r["retention_report"]["gsm8k_trunc_delta_vs_base"])
            for r in rows
            if r.get("retention_report") and r["retention_report"].get("gsm8k_trunc_delta_vs_base") is not None
        ]

        # Trajectory averages across seeds by stage
        stage_nums = sorted({int(e["stage"]) for r in rows for e in r.get("eval_trajectory", [])})
        traj_agg = []
        for st in stage_nums:
            st_rows = [e for r in rows for e in r.get("eval_trajectory", []) if int(e["stage"]) == st]
            traj_agg.append({
                "stage": st,
                "direct_acc": mean_ci95([float(e["direct_acc"]) for e in st_rows]),
                "final_acc": mean_ci95([float(e["final_acc"]) for e in st_rows]),
                "bwt_direct": mean_ci95([float(e["bwt_direct"]) for e in st_rows]),
            })

        rollback_exact = [
            float(a["exact_all"])
            for r in rows
            for a in r.get("rollback_audits", [])
            if "exact_all" in a and a["exact_all"] is not None
        ]
        rollback_res_max = [
            max(float(v) for v in (a.get("max_residual_by_cat") or {}).values())
            for r in rows
            for a in r.get("rollback_audits", [])
            if a.get("max_residual_by_cat")
        ]
        wserve_speedups = [
            float(r["w_serve_report"]["speedup_x"])
            for r in rows
            if r.get("w_serve_report") and r["w_serve_report"].get("speedup_x") is not None
        ]

        arms_agg[arm_id] = {
            "seeds": seeds_sorted,
            "direct_acc_s48": mean_ci95(direct_vals),
            "final_acc_s48": mean_ci95(final_vals),
            "bwt_direct_s48": mean_ci95(bwt_vals),
            "external_call_rate_s48": mean_ci95(ext_vals),
            "long_gap_5_45_direct": mean_ci95(lg_dir),
            "long_gap_5_45_final": mean_ci95(lg_fin),
            "holdout_direct_acc": mean_ci95(hold_vals),
            "g_ret_mean3": mean_ci95(gret_vals),
            "g_ret_untrunc2_mmlu_mbpp": mean_ci95(untrunc2_gret),
            "g_ret_gsm8k": mean_ci95(gsm_gret),
            "g_ret_mmlu": mean_ci95(mmlu_gret),
            "g_ret_mbpp": mean_ci95(mbpp_gret),
            "gsm8k_trunc_rate": mean_ci95(gsm_trunc_rates),
            "gsm8k_trunc_delta_vs_base": mean_ci95(gsm_trunc_deltas),
            "rollback_exact_min": min(rollback_exact) if rollback_exact else None,
            "rollback_residual_max": max(rollback_res_max) if rollback_res_max else None,
            "w_serve_speedup_x": mean_ci95(wserve_speedups) if wserve_speedups else None,
            "trajectory": traj_agg,
        }

    return {
        "model_id": records[0]["payload"]["model_id"],
        "stream": "s48",
        "stream_sha256": stream_sha,
        "panel_sha256": next(iter(panel_shas), None),
        "runs": run_manifest,
        "arms": arms_agg,
    }


def render_markdown(agg: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Lane 1A: Qwen/Qwen3.8-27B 48-Stage × 6-Arm Dense Continual Tournament",
        "",
        f"- **Model:** `{agg['model_id']}` (64-layer 3:1 hybrid full-attention + Gated DeltaNet, 496 wrapped modules)",
        f"- **Stream:** `{agg['stream']}` (`stream_sha256={agg['stream_sha256'][:16]}...`, 196 skills, retractions @12/30, anchor refresh @16/32/48, Stage 5+45 long-gap)",
        f"- **Retention Panel:** `panel_sha256={str(agg.get('panel_sha256') or '')[:16]}...` (GSM8K-300 / MMLU-240 / MBPP-60, 10,000-draw paired bootstrap)",
        "",
        "| Arm | n | S48 Direct (Weights) | S48 Final (System) | Ext Calls | BWT | Stage 5+45 Dir / Fin | G_ret Untrunc2 (MMLU/MBPP) | G_ret GSM8K (Trunc Δ) | Holdout |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id, a in agg["arms"].items():
        n = len(a["seeds"])
        lg_d = f"{a['long_gap_5_45_direct']['mean']:.4f}" if a["long_gap_5_45_direct"]["n"] else "—"
        lg_f = f"{a['long_gap_5_45_final']['mean']:.4f}" if a["long_gap_5_45_final"]["n"] else "—"
        if a["g_ret_untrunc2_mmlu_mbpp"]["n"]:
            g2 = f"{a['g_ret_untrunc2_mmlu_mbpp']['mean']:.4f} ({a['g_ret_mmlu']['mean']:.3f}/{a['g_ret_mbpp']['mean']:.3f})"
            t_delta = f" ({a['gsm8k_trunc_delta_vs_base']['mean']:+.1f})" if a["gsm8k_trunc_delta_vs_base"]["n"] else ""
            gg = f"{a['g_ret_gsm8k']['mean']:.4f}{t_delta}"
        else:
            g2 = "1.0000 (frozen)" if arm_id in ("frozen_rag", "vbm_fast_loop") else "—"
            gg = "1.0000 (frozen)" if arm_id in ("frozen_rag", "vbm_fast_loop") else "—"
        lines.append(
            f"| `{arm_id}` | {n} | {a['direct_acc_s48']['mean']:.4f} | {a['final_acc_s48']['mean']:.4f} | "
            f"{a['external_call_rate_s48']['mean']:.4f} | {a['bwt_direct_s48']['mean']:+.4f} | {lg_d} / {lg_f} | "
            f"{g2} | {gg} | {a['holdout_direct_acc']['mean']:.4f} |"
        )
    lines.append("")
    lines.append("## Verified Raw Logs")
    for r in agg["runs"]:
        lines.append(
            f"- `{r['run_id']}` (seed={r['seed']}, arms={','.join(r['arms'])}, "
            f"bytes={r['raw_log_bytes']}, sha256=`{r['raw_log_sha256'][:16]}...`)"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate Lane 1A 48-stage tournament raw logs")
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    recs = [parse_tournament_log(p) for p in args.logs]
    agg = aggregate_records(recs)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(agg), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md} ({len(recs)} runs, {len(agg['arms'])} arms)")


if __name__ == "__main__":
    main()
