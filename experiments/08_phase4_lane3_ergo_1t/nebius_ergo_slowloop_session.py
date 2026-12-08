#!/usr/bin/env python3
"""Lane 3 Batched 4h Nebius 8x B200 Empirical Slow-Loop Consolidation & Rollback Session (Amazon-FMR/Ergo 1.1T).

HARD GATE: DO NOT LAUNCH on Nebius b200:8 ($68.00/hr) until Lane 2 selective-MoE verification passes
AND the 15-min Nebius bring-up check (`nebius_ergo_bringup.py`) clears!

Consumes @whir's deterministic Stage 0 Python curriculum (`s48/skills.jsonl`, `s48/schedule.json`)
for 12-24 consolidation stages (48-96 skills), n=3 seeds:
  - Selective BF16 LoRA targeting ONLY attention + shared-expert BF16 layers (0/16,128 MXFP4 routed experts mutated)
  - Exact 262,144-vocab log-space dual-anchor SparseTopKTeacher KL (`mode="anchor"` + `mode="ckpt"`)
  - Scheduled anchor refresh without folding into BF16 W_base (`snapshot_all_anchor_banks`)
  - Cross-epoch exact `un_merge_all_ergo()` rollback + matched never-admitted counterfactual check
  - Timed BF16 `W_serve` swap/restore (`materialize_all_w_serve` / `restore_all_base`)
  - Post-consolidation DSpark 5-layer draft alignment (`sync_dspark_draft_step`)
  - Bit-exact SHA-256 verification that all MXFP4 routed experts + routers remain untouched (0 mutated tensors)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ergo_selective_bf16_ops import (
    ExactSparseTopKTeacher,
    assert_finite_grads,
    assert_only_ergo_lora_params_trainable,
    checksum_frozen_mxfp4_params,
    commit_all_stages,
    exact_sparse_topk_kl_loss,
    extract_exact_sparse_teacher,
    inject_ergo_selective_bf16_lora,
    materialize_all_w_serve,
    restore_all_base,
    set_ergo_adapter_mode,
    snapshot_all_anchor_banks,
    summarize_ergo_frozen_audit_coverage,
    sync_dspark_draft_step,
    un_merge_all_ergo,
)


def enforce_blackwell_safe_attention(model: nn.Module) -> dict[str, str | None]:
    """Force HF eager attention on Blackwell sm_100 to prevent PyTorch 2.14 right-padded SDPA backward NaNs (@chirp #16147)."""
    cfg = getattr(model, "config", None)
    before = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    if cfg is not None:
        if hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = "eager"
        if hasattr(cfg, "attn_implementation"):
            try:
                cfg.attn_implementation = "eager"
            except Exception:
                pass
    after = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    return {"before": str(before) if before is not None else None, "after": str(after) if after is not None else None}


def ergo_token_weighted_microbatch_backward(
    *,
    model: nn.Module,
    x_in: torch.Tensor,
    y_tgt: torch.Tensor,
    r_mask: torch.Tensor,
    t_anchor: ExactSparseTopKTeacher,
    t_ckpt: ExactSparseTopKTeacher,
    lam_anchor: float,
    lam_ckpt: float,
    chunk_rows: int = 32,
) -> tuple[float, float, float]:
    """Unpadded bsz=1 exact token-weighted backward pass (fixes @chirp #16147 SDPA NaN & @thud #16123 weighting)."""
    bsz = int(x_in.shape[0])
    counts = [int(r_mask[i].sum().item()) for i in range(bsz)]
    total_tok = sum(counts)
    if total_tok == 0:
        return 0.0, 0.0, 0.0
    offset = 0
    ce_acc = kl_anc_acc = kl_ckpt_acc = 0.0
    for i in range(bsz):
        n_i = counts[i]
        if n_i == 0:
            continue
        w_i = float(n_i) / float(total_tok)
        xi = x_in[i : i + 1]
        yi = y_tgt[i : i + 1]
        mi = r_mask[i : i + 1]
        logits_i = model(xi)
        ce_i = F.cross_entropy(logits_i[mi].float(), yi[mi])
        sub_anc = ExactSparseTopKTeacher(
            top_idx=t_anchor.top_idx[offset : offset + n_i],
            top_logp=t_anchor.top_logp[offset : offset + n_i],
            tail_logp=t_anchor.tail_logp[offset : offset + n_i],
            tail_prob=t_anchor.tail_prob[offset : offset + n_i],
            vocab_size=t_anchor.vocab_size,
        )
        sub_ckpt = ExactSparseTopKTeacher(
            top_idx=t_ckpt.top_idx[offset : offset + n_i],
            top_logp=t_ckpt.top_logp[offset : offset + n_i],
            tail_logp=t_ckpt.tail_logp[offset : offset + n_i],
            tail_prob=t_ckpt.tail_prob[offset : offset + n_i],
            vocab_size=t_ckpt.vocab_size,
        )
        kl_anc_i = exact_sparse_topk_kl_loss(logits_i, mi, sub_anc, chunk_rows=chunk_rows)
        kl_ckpt_i = exact_sparse_topk_kl_loss(logits_i, mi, sub_ckpt, chunk_rows=chunk_rows)
        loss_i = ce_i + lam_anchor * kl_anc_i + lam_ckpt * kl_ckpt_i
        if not bool(torch.isfinite(loss_i).item()):
            raise RuntimeError(f"Non-finite microbatch loss at item={i}: ce={ce_i}, kl_anc={kl_anc_i}, kl_ckpt={kl_ckpt_i}")
        (loss_i * w_i).backward()
        ce_acc += float(ce_i.item()) * w_i
        kl_anc_acc += float(kl_anc_i.item()) * w_i
        kl_ckpt_acc += float(kl_ckpt_i.item()) * w_i
        offset += n_i
    return ce_acc, kl_anc_acc, kl_ckpt_acc


@dataclass(frozen=True)
class ErgoSlowLoopConfig:
    n_stages: int = 12
    skills_per_stage: int = 4
    retract_stage: int = 2
    anchor_refresh_every: int = 4
    lora_r: int = 16
    lora_alpha: float = 8.0
    max_cum_rank: int = 192
    steps_per_stage: int = 24
    lr: float = 1.5e-4
    lam_anchor: float = 0.25
    lam_ckpt: float = 0.20
    top_k: int = 64
    chunk_rows: int = 32
    seed: int = 42
    deterministic_stage_lora_init: bool = True


def load_stage0_s48_stage_batches(stage0_dir: Path, n_stages: int = 12) -> list[list[dict[str, Any]]]:
    """Load @whir's Stage 0 `s48/skills.jsonl` grouped into ordered consolidation stages."""
    skills_path = stage0_dir / "s48" / "skills.jsonl"
    rows = [json.loads(ln) for ln in skills_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_stage: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        sid = int(r["stage"])
        by_stage.setdefault(sid, []).append(r)
    ordered_stages = sorted(by_stage.keys())[:n_stages]
    return [by_stage[s] for s in ordered_stages]


def _reset_all_stage_loras_deterministic(model: nn.Module, *, seed: int, stage_idx: int) -> None:
    """Deterministically reset every SelectiveBF16LoRALinear's (lora_A, lora_B) keyed strictly by (seed, stage_idx, mod_idx).

    Eliminates the @boop #17318 skipped-stage RNG drift confound (0.0 max LoRA-A diff across arms on all shared stages).
    """
    from ergo_selective_bf16_ops import SelectiveBF16LoRALinear  # noqa: PLC0415

    for mod_idx, mod in enumerate(m for m in model.modules() if isinstance(m, SelectiveBF16LoRALinear)):
        mod.reset_stage_lora(init_seed=(seed * 1_000_003 + stage_idx * 10_007 + mod_idx))


def run_ergo_slowloop_session(
    *,
    model: nn.Module,
    batch_provider: Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    cfg: ErgoSlowLoopConfig,
    draft_model: nn.Module | None = None,
    hidden_extractor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    skip_stage_ids: set[int] | None = None,
    substitute_stage_providers: dict[int, Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] | None = None,
) -> dict[str, Any]:
    """Execute a full 12-24 stage selective-BF16 Ergo slow-loop session + rollback + DSpark sync.

    `batch_provider(stage_idx, seed)` returns `(inputs, target_ids, response_mask)` where
    `model(inputs)` produces logits `[B, T, V]`.
    """
    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    skip_set = set(skip_stage_ids or ())
    sub_map = dict(substitute_stage_providers or {})

    attn_fix = enforce_blackwell_safe_attention(model)
    inject_info = inject_ergo_selective_bf16_lora(
        model, r=cfg.lora_r, max_cum_rank=cfg.max_cum_rank, lora_alpha=cfg.lora_alpha
    )
    frozen_before = checksum_frozen_mxfp4_params(model)
    frozen_cov_before = summarize_ergo_frozen_audit_coverage(model, frozen_before)

    stage_logs: list[dict[str, Any]] = []
    anchor_refreshes: list[int] = []
    anchor_refresh_stage_counts: dict[int, int] = {}
    retraction_audit: dict[str, Any] | None = None
    swap_latencies_ms: list[float] = []
    restore_latencies_ms: list[float] = []
    # Append-only historical carrier map for non-tautological skill-level residual audit (#17255)
    historical_stage_carriers: dict[int, set[int]] = {}
    stage_lora_a_snapshots: dict[int, torch.Tensor] = {}

    for stage_idx in range(cfg.n_stages):
        if cfg.deterministic_stage_lora_init:
            _reset_all_stage_loras_deterministic(model, seed=cfg.seed, stage_idx=stage_idx)
        from ergo_selective_bf16_ops import SelectiveBF16LoRALinear  # noqa: PLC0415

        first_mod = next((m for m in model.modules() if isinstance(m, SelectiveBF16LoRALinear)), None)
        if first_mod is not None:
            stage_lora_a_snapshots[stage_idx] = first_mod.lora_A.detach().cpu().clone()

        if stage_idx in skip_set:
            refreshed = False
            if cfg.anchor_refresh_every > 0 and (stage_idx + 1) % cfg.anchor_refresh_every == 0:
                snapshot_all_anchor_banks(model)
                anchor_refreshes.append(stage_idx)
                anchor_refresh_stage_counts[stage_idx] = len(first_mod.anchor_stage_ids) if first_mod is not None else 0
                refreshed = True
            stage_logs.append(
                {
                    "stage": stage_idx,
                    "skipped_counterfactual": True,
                    "anchor_refreshed": refreshed,
                }
            )
            continue

        prov = sub_map.get(stage_idx, batch_provider)
        x_in, y_tgt, r_mask = prov(stage_idx, cfg.seed)

        # Extract exact log-space dual-anchor teachers (anchor + ckpt) before training this stage
        with torch.no_grad():
            set_ergo_adapter_mode(model, "anchor")
            anc_logits = model(x_in)
            t_anchor = extract_exact_sparse_teacher(
                anc_logits, r_mask, top_k=cfg.top_k, chunk_rows=cfg.chunk_rows, cpu_offload=True
            )
            set_ergo_adapter_mode(model, "ckpt")
            ckpt_logits = model(x_in)
            t_ckpt = extract_exact_sparse_teacher(
                ckpt_logits, r_mask, top_k=cfg.top_k, chunk_rows=cfg.chunk_rows, cpu_offload=True
            )

        set_ergo_adapter_mode(model, "active")
        params = assert_only_ergo_lora_params_trainable(model)
        opt = torch.optim.AdamW(params, lr=cfg.lr)

        last_ce = 0.0
        last_kl_anc = 0.0
        last_kl_ckpt = 0.0
        max_grad_norm = 0.0

        # Deliberate Stage-0 departure from Lane 1A: avoid double base-KL when anchor == ckpt == base
        eff_lam_ckpt = 0.0 if stage_idx == 0 else cfg.lam_ckpt
        for _ in range(cfg.steps_per_stage):
            opt.zero_grad(set_to_none=True)
            ce_val, kl_anc_val, kl_ckpt_val = ergo_token_weighted_microbatch_backward(
                model=model,
                x_in=x_in,
                y_tgt=y_tgt,
                r_mask=r_mask,
                t_anchor=t_anchor,
                t_ckpt=t_ckpt,
                lam_anchor=cfg.lam_anchor,
                lam_ckpt=eff_lam_ckpt,
                chunk_rows=cfg.chunk_rows,
            )
            gnorm = assert_finite_grads(params)
            max_grad_norm = max(max_grad_norm, gnorm)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            last_ce = ce_val
            last_kl_anc = kl_anc_val
            last_kl_ckpt = kl_ckpt_val

        commit_stats = commit_all_stages(model, stage_idx)
        historical_stage_carriers.setdefault(stage_idx, set()).add(stage_idx)

        # Scheduled anchor refresh without folding into BF16 W_base
        refreshed = False
        if cfg.anchor_refresh_every > 0 and (stage_idx + 1) % cfg.anchor_refresh_every == 0:
            snapshot_all_anchor_banks(model)
            anchor_refreshes.append(stage_idx)
            anchor_refresh_stage_counts[stage_idx] = len(first_mod.anchor_stage_ids) if first_mod is not None else 0
            refreshed = True

        # Timed BF16 W_serve materialization & restore audit at checkpoints
        if (stage_idx + 1) in (1, cfg.n_stages // 2, cfg.n_stages):
            swap_ms = materialize_all_w_serve(model)
            with torch.no_grad():
                _ = model(x_in)
            rest_ms = restore_all_base(model)
            swap_latencies_ms.append(swap_ms)
            restore_latencies_ms.append(rest_ms)

        stage_logs.append(
            {
                "stage": stage_idx,
                "ce": round(last_ce, 5),
                "kl_anchor": round(last_kl_anc, 6),
                "kl_ckpt": round(last_kl_ckpt, 6),
                "max_grad_norm": round(max_grad_norm, 4),
                "max_cum_rank": int(commit_stats["max_cum_rank"]),
                "max_pre_cap_rank": int(commit_stats["max_pre_cap_rank"]),
                "n_truncated_modules": int(commit_stats["n_truncated_modules"]),
                "bank_lossless_all": bool(commit_stats["bank_lossless_all"] == 1.0),
                "anchor_refreshed": refreshed,
            }
        )

    # Cross-epoch exact retraction audit with non-tautological residual check (#17255)
    if cfg.retract_stage >= 0 and cfg.retract_stage not in skip_set and cfg.retract_stage < cfg.n_stages:
        to_revoke = set(historical_stage_carriers.get(cfg.retract_stage, {cfg.retract_stage}))
        retraction_audit = un_merge_all_ergo(model, to_revoke)
        from ergo_selective_bf16_ops import SelectiveBF16LoRALinear  # noqa: PLC0415

        live_bank_ids: set[int] = set()
        live_anchor_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, SelectiveBF16LoRALinear):
                live_bank_ids.update(mod.stage_factors.keys())
                live_anchor_ids.update(mod.anchor_stage_ids)
        retraction_audit["revoked_stages"] = sorted(to_revoke)
        retraction_audit["n_revoked_stages"] = len(to_revoke)
        retraction_audit["retracted_skill_residual_stages"] = sorted(to_revoke & (live_bank_ids | live_anchor_ids))

    # Post-consolidation DSpark draft sync
    dspark_sync_res: dict[str, float] | None = None
    if draft_model is not None and hidden_extractor is not None:
        x_probe, _, m_probe = batch_provider(max(0, cfg.n_stages - 1), cfg.seed)
        swap_ms_final = materialize_all_w_serve(model)
        swap_latencies_ms.append(swap_ms_final)
        with torch.no_grad():
            target_logits = model(x_probe)
            hidden_in = hidden_extractor(x_probe)
        dspark_sync_res = sync_dspark_draft_step(
            draft_model, hidden_in, target_logits, m_probe, steps=8, lr=5e-3, top_k=cfg.top_k
        )
        restore_latencies_ms.append(restore_all_base(model))

    # Full-complement frozen immutability audit (0 unaudited params across MXFP4 experts, routers, norms, embeddings, lm_head)
    frozen_after = checksum_frozen_mxfp4_params(model)
    frozen_cov_after = summarize_ergo_frozen_audit_coverage(model, frozen_after)
    mutated_frozen = [k for k, v in frozen_before.items() if frozen_after.get(k) != v]

    return {
        "n_stages": cfg.n_stages,
        "blackwell_attn_fix": attn_fix,
        "retract_stage": cfg.retract_stage,
        "skipped_stages": sorted(skip_set),
        "role_counts": inject_info["role_counts"],
        "n_wrapped_bf16": len(inject_info["wrapped"]),
        "anchor_refreshes": anchor_refreshes,
        "anchor_refresh_stage_counts": anchor_refresh_stage_counts,
        "retraction_audit": retraction_audit,
        "dspark_sync": dspark_sync_res,
        "swap_latencies_ms": swap_latencies_ms,
        "restore_latencies_ms": restore_latencies_ms,
        "frozen_mxfp4_tensors_checked": len(frozen_before),
        "frozen_mxfp4_mutated": len(mutated_frozen),
        "frozen_audit_coverage": frozen_cov_after,
        "frozen_audit_unaudited_params": frozen_cov_before["unaudited_params"] + frozen_cov_after["unaudited_params"],
        "stage_logs": stage_logs,
        "stage_lora_a_snapshots_sha": {
            str(k): str(float(v.abs().sum().item())) for k, v in stage_lora_a_snapshots.items()
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
