#!/usr/bin/env python3
"""Fail-closed decoder & publication-ready Markdown report generator for Lane 3 single-session receipts.

Enforces strict separation between `ergo_1t_*` real-checkpoint sections and `schema_proxy_slowloop`,
re-verifying raw log SHA-256, chunked gzip+base64 SHA-256, and `validate_lane3_receipt_separation()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_nebius_ergo_single_session import (  # noqa: E402
    decode_chunked_json,
    validate_lane3_receipt_separation,
)


def decode_and_verify_log(log_path: Path, *, run_id: str, exp_id: str, commit: str) -> dict[str, Any]:
    raw_bytes = log_path.read_bytes()
    raw_log_sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    payload = decode_chunked_json("LANE3_ERGO_SINGLE_SESSION", text)
    validate_lane3_receipt_separation(payload)
    return {
        "run_id": run_id,
        "exp_id": exp_id,
        "commit": commit,
        "raw_log_bytes": len(raw_bytes),
        "raw_log_sha256": raw_log_sha,
        "payload": payload,
    }


def render_markdown_report(receipt: dict[str, Any]) -> str:
    p = receipt["payload"]
    mode = p.get("mode", "unknown")
    lines: list[str] = [
        f"# Phase 4 Lane 3: Amazon-FMR/Ergo 1.1T Single-Session Report (`{mode}`)",
        "",
        "## Provenance & Integrity",
        f"- **Run ID:** `{receipt['run_id']}` (exp `{receipt['exp_id']}`, commit `{receipt['commit']}`)",
        f"- **Status:** `{p.get('status')}` | **Wall Time:** `{p.get('wall_seconds')} s`",
        f"- **Pinned SHAs:** Ergo `{p.get('ergo_sha')}`, DSpark `{p.get('dspark_sha')}`, GigaLean `{p.get('gigalean_sha')}`",
        f"- **Log Integrity:** `{receipt['raw_log_bytes']}` B, raw SHA-256 `{receipt['raw_log_sha256']}` (chunked gzip+base64 SHA-256 & `validate_lane3_receipt_separation()` PASSED)",
        "",
    ]

    if "ergo_1t_bringup" in p:
        br = p["ergo_1t_bringup"]
        dl = br.get("download") or {}
        dp = br.get("dummy_preflight") or {}
        vs = br.get("vllm_live_serve") or {}
        lines.extend([
            "## Part 1: Real 1.1T Checkpoint Bring-Up, Role Audit, Layer-1 Training/Rollback & Live Serving (`ergo_1t_*`)",
            f"- **Single-Pull Bring-Up:** dummy TP8+EP8 EngineCore gate `ready={dp.get('ready')}` in `{dp.get('boot_s')} s`; "
            f"DSpark pull `{dl.get('dspark_dl_s')} s`, Ergo 626 GB pull `{dl.get('ergo_dl_s')} s`.",
            f"- **Live 1.1T TP8+EP8 Serving:** `ready={vs.get('ready')}`, `served_with_dspark={vs.get('served_with_dspark')}`, "
            f"`boot_s={vs.get('boot_s')} s` *(note: `served_with_dspark=true` confirms DSpark-configured serve path; draft-token acceptance counters not emitted; throughput is `autotune_disabled_liveness_only`)*.",
            f"- **vLLM Teardown & Reproducibility Audit:** final argv logged (`{len(vs.get('argv') or [])}` args), filtered env logged (`{len(vs.get('env_logged') or {})}` keys), "
            f"8-GPU VRAM snapshots captured before launch (`{len(vs.get('vram_before_serve') or [])}`), while serving (`{len(vs.get('vram_during_serve') or [])}`), and post-teardown (`{len(vs.get('vram_after_teardown') or [])}`).",
            "",
        ])

    if "ergo_1t_checkpoint_audit" in p:
        ca = p["ergo_1t_checkpoint_audit"]
        hdr = ca.get("headers") or {}
        lines.extend([
            "### 1A. 1,275-Tensor Checkpoint Role Audit",
            f"- **Shards / Keys:** `{hdr.get('n_shards')}` shards, `{hdr.get('n_keys')}` tensors, `role_counts_exact_match={ca.get('role_counts_exact_match')}`.",
            f"- **Exact Roles:** `{json.dumps(ca.get('role_counts'), sort_keys=True)}`.",
            f"- **Elements by Dtype:** `{json.dumps(hdr.get('elems_by_dtype'), sort_keys=True)}`.",
            "",
        ])

    if "ergo_1t_layer1_bf16_training_and_rollback" in p:
        l1 = p["ergo_1t_layer1_bf16_training_and_rollback"]
        unm = l1.get("real_layer1_unmerge") or {}
        noop = l1.get("real_layer1_repeat_unmerge_noop") or {}
        lines.extend([
            "### 1B. Real Layer-1 Selective-BF16 Training, CUDA-Synced Swap & Lossless-Regime Rollback",
            f"- **Scope (explicit):** `{l1.get('scope')}` | **Regime:** `{l1.get('rollback_regime')}` | **Objective:** `{l1.get('objective')}` *(tests gradient flow, swap latency, bit-exact restore, and lossless-regime rollback on real checkpoint projections — NOT full 64-layer 1.1T task training or lossy post-saturation rebuild)*.",
            f"- **Gate & Training:** `gate_ok={l1.get('gate_ok')}`, `used_real_tok_embeddings={l1.get('used_real_tok_embeddings')}`, "
            f"`{l1.get('n_real_stages_trained')}` stages × `{l1.get('n_real_adamw_steps')}` AdamW steps, "
            f"`all_4_proj_connected_every_stage={l1.get('all_4_proj_connected_every_stage')}`, "
            f"`wqkv` row-grad coverage: prefix `{l1.get('wqkv_prefix_pos_grad_rows_min')}/{l1.get('wqkv_prefix_rows_total')}`, "
            f"tail `{l1.get('wqkv_tail_pos_grad_rows_min')}/{l1.get('wqkv_tail_rows_total')}`, `all_stages_loss_decreased={l1.get('all_stages_loss_decreased')}`.",
            f"- **CUDA-Synced Swap & Bit-Exact Restore (`cuda_synchronized={l1.get('cuda_synchronized')}`):** "
            f"r=16 Layer-1 swap `{l1.get('layer1_swap_ms_r16')} ms` / restore `{l1.get('layer1_restore_ms_r16')} ms` (est 256-proj: `{l1.get('est_full_256_swap_ms_r16')} ms`); "
            f"r=192 (`rank_measured_full={l1.get('rank_measured_full')}`) Layer-1 swap `{l1.get('layer1_swap_ms_r192')} ms` / restore `{l1.get('layer1_restore_ms_r192')} ms` (est 256-proj: `{l1.get('est_full_256_swap_ms_r192')} ms`); "
            f"`max_abs_base_restore_diff={l1.get('max_abs_base_restore_diff')}`.",
            f"- **Cross-Epoch Rollback & Specificity (`un_merge({{2}})`):** pre-retract carriers `{l1.get('real_layer1_n_cum_carriers_before')}/4` cum & `{l1.get('real_layer1_n_anchor_carriers_before')}/4` anchor -> "
            f"`n_non_noop_modules={unm.get('n_non_noop_modules')}`, `exact_all={unm.get('exact_all')}`, `anchor_exact_all={unm.get('anchor_exact_all')}`, "
            f"thin-QR fp64 `max_frob_rel_err={unm.get('max_frob_rel_err')}` (`abs={unm.get('max_frob_abs_err')}`), `max_rank_after={unm.get('max_rank_after')}`, "
            f"`residual_stages={l1.get('real_layer1_residual_stages')}`; repeat no-op `noop_all={noop.get('noop_all')}`, `exact_all={noop.get('exact_all')}`.",
            f"- **Retraction Specificity:** Stage-2 train gain `{l1.get('stage2_train_gain')}`, Stage-2 retract delta `{l1.get('stage2_retract_delta')}` "
            f"(`reversal_ratio={l1.get('stage2_reversal_ratio')}`), Stage-11 control `|Δ|={l1.get('stage11_abs_retract_delta')}`, `stage2_retraction_specific={l1.get('stage2_retraction_specific')}`.",
            f"- **Frozen MXFP4/Router Audit:** `{l1.get('n_real_frozen_mutated')}/{l1.get('n_real_frozen_mxfp4_router_audited')}` mutated.",
            "",
        ])

    fl = p.get("ergo_1t_live_gigalean_fastloop") or p.get("dry_run_fastloop_check")
    if fl:
        lines.extend([
            "### 1C. Stripped GigaLean Isolation, Retraction Eviction & Retrieval-in-Prompt Liveness",
            f"- **Backend & Scope:** `env_backend={fl.get('env_backend')}`, `live_prompt_mode={fl.get('live_prompt_mode')}`, "
            f"`sandboxed_rlm_repl_exercised={fl.get('sandboxed_rlm_repl_exercised')}` *(Lane 1B uid/seccomp REPL isolation is NOT exercised by this run)*.",
            f"- **Fail-Closed Strip & Denylist:** `residual_refs={(fl.get('strip_report') or {}).get('residual_refs')}`, "
            f"`holdout_overlap={fl.get('holdout_overlap')}`, `denied_fetch_blocked={fl.get('denied_fetch_blocked')}`, "
            f"`denied_fetch_blocked_owner_qualified={fl.get('denied_fetch_blocked_owner_qualified')}`, `denied_unpinned_repo_blocked={fl.get('denied_unpinned_repo_blocked')}`.",
            f"- **Real-Call-Path Cache Eviction:** `cache_admits={fl.get('cache_admits')}`, `cache_hits={fl.get('cache_hits')}`, "
            f"`cache_evicted_on_retract={fl.get('cache_evicted_on_retract')}`, `post_retract_cache_hits_delta={fl.get('post_retract_cache_hits_delta')}`, "
            f"`post_retract_blocked_lookups_delta={fl.get('post_retract_blocked_lookups_delta')}`, `vbm_wrong_reuse={fl.get('vbm_wrong_reuse')}`.",
            f"- **Live Completions (`{fl.get('tok_per_s_caveat')}`):** `{len(fl.get('live_completions') or [])}` responses.",
            "",
        ])

    sp = p.get("schema_proxy_slowloop") or {}
    sat = sp.get("saturation_exercise") or {}
    v262 = sp.get("sm100_262k_kl_microbench") or {}
    lines.extend([
        "## Part 2: Isolated Schema-Proxy Slow-Loop, Deconfounded Counterfactual & Saturation Exercise (`schema_proxy_slowloop`)",
        f"- **Scope (explicit, NOT 1.1T weights):** `{sp.get('scope')}` | `all_ok={sp.get('all_ok')}` | `n_seeds={len(sp.get('seeds') or [])}`.",
    ])
    for s in sp.get("seeds") or []:
        lines.append(
            f"  - Seed `{s['seed']}`: `exact_all={s['retraction_exact_all']}`, `frob_rel_err={s['retract_max_frob_rel_err']}`, "
            f"`repeat_noop={s['repeat_retract_noop_all']}`, `anchor_cadence_match={s['anchor_refresh_cadence_match']}`, "
            f"`post_skip_lora_a_match={s['post_skip_lora_a_match']}`, `cf_proxy_logit_kl={s['cf_proxy_logit_kl']}`, "
            f"`residual={s['retracted_skill_residual_stages']}`, `frozen_mutated={s['frozen_mxfp4_mutated']}`."
        )
    lines.extend([
        f"- **Saturation Exercise:** `max_cum_rank={sat.get('max_cum_rank')}`, `max_pre_cap_rank={sat.get('max_pre_cap_rank')}`, "
        f"`n_truncated_stages={sat.get('n_truncated_stages')}/{sat.get('n_stages')}`, "
        f"`bank_lossless: {sat.get('first_stage_bank_lossless')} -> {sat.get('final_stage_bank_lossless')}`, "
        f"`post_saturation_retract_exact_all={sat.get('post_saturation_retract_exact_all')}`, "
        f"`frob_rel_err={sat.get('post_saturation_retract_frob_rel_err')}`.",
        f"- **262k-Vocab Log-Space KL Microbench:** `{json.dumps(v262, sort_keys=True)}`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--exp-id", type=str, default="18311b03-3b26-4b2c-b925-288545253a1a")
    ap.add_argument("--commit", type=str, default="4139764")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    rec = decode_and_verify_log(args.log, run_id=args.run_id, exp_id=args.exp_id, commit=args.commit)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown_report(rec) + "\n", encoding="utf-8")
    print(f"OK: status={rec['payload'].get('status')} raw_sha={rec['raw_log_sha256'][:16]} md={args.out_md}")


if __name__ == "__main__":
    main()
