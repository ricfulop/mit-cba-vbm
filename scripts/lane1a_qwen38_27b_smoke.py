#!/usr/bin/env python3
"""Phase 4 Lane 1A t=0 Smoke Probe: Qwen/Qwen3.8-27B on Modal 1x B200.

Validates every building block of the 48-stage x 6-arm dense continual tournament before
spending full tournament budget:
  1. Runtime / GPU / disk / transformers+torch versions in vllm/vllm-openai:amazon-fmr-ergo.
  2. Live Qwen/Qwen3.8-27B BF16 load in 178.4 GB VRAM + full named_modules() audit.
  3. Exact 496-module DualAnchorLoRALinear injection across 16 full_attn + 48 Gated DeltaNet
     (linear_attn) + 64 dense MLP layers (0 mtp.*, 0 visual.*).
  4. 248,320-vocab SparseTopKTeacher (top_k=64) extraction VRAM, latency, and CPU offload size.
  5. 3-stage dual-anchor slow-loop consolidation with gradient checkpointing: verifies non-zero
     finite gradients on 100% of full_attn + linear_attn + mlp modules, fp32 QR+SVD merge timing,
     and scheduled anchor refresh without bf16 weight fold-in.
  6. Materialized BF16 W_serve swap/restore timing & decode throughput vs unmerged mode='ckpt',
     plus exact linear un_merge_all({1}) retraction residual check across all 496 modules.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name: str) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

    orx = _Off()

import torch
import torch.nn.functional as F

from vbm.hybrid_slow_loop import (
    DualAnchorLoRALinear,
    MaterializedWServeContext,
    audit_linear_modules,
    classify_hybrid_linear,
    extract_sparse_teacher,
    inject_hybrid_dual_anchor_lora,
    load_qwen35_bf16,
    merge_all_stages,
    set_adapter_mode,
    set_stage_tracking,
    sparse_topk_kl_loss,
    summarize_merge_stats,
    un_merge_all,
)

MODEL_ID = "Qwen/Qwen3.8-27B"
LORA_RANK = 16
MAX_CUM_RANK = 192
TOP_K_KL = 64
STEPS_PER_STAGE = 4


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _nvidia_smi() -> list[dict[str, Any]]:
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        rows = []
        if p.returncode == 0:
            for line in p.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 5:
                    rows.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "mem_total_mb": int(float(parts[2])),
                        "mem_used_mb": int(float(parts[3])),
                        "mem_free_mb": int(float(parts[4])),
                        "driver": parts[5] if len(parts) > 5 else None,
                    })
        return rows
    except Exception as exc:
        return [{"error": str(exc)}]


def _disk_stats() -> dict[str, dict[str, float]]:
    out = {}
    for p in ("/", "/tmp", "/root"):
        if Path(p).exists():
            du = shutil.disk_usage(p)
            out[p] = {
                "free_gb": round(du.free / (1024**3), 2),
                "total_gb": round(du.total / (1024**3), 2),
            }
    return out


def _render_chat(tokenizer: Any, prompt: str, completion: str | None = None) -> tuple[str, str]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        prefix = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prefix = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if completion is None:
        return prefix, prefix
    eos = tokenizer.eos_token or ""
    return prefix, prefix + completion + eos


def _encode_supervised_batch(
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    device: torch.device,
    max_len: int = 384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    resp_mask_list: list[list[bool]] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    for prompt, completion in pairs:
        prefix, full_text = _render_chat(tokenizer, prompt, completion)
        p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_len]
        p_len = min(len(p_ids), len(f_ids))
        labels = [-100] * p_len + f_ids[p_len:]
        rmask = [False] * p_len + [True] * (len(f_ids) - p_len)
        input_ids_list.append(f_ids)
        labels_list.append(labels)
        resp_mask_list.append(rmask)

    max_b = max(len(x) for x in input_ids_list)
    ids_t = torch.full((len(pairs), max_b), pad_id, dtype=torch.long, device=device)
    attn_t = torch.zeros((len(pairs), max_b), dtype=torch.long, device=device)
    lbl_t = torch.full((len(pairs), max_b), -100, dtype=torch.long, device=device)
    msk_t = torch.zeros((len(pairs), max_b), dtype=torch.bool, device=device)
    for i, (f_ids, labels, rmask) in enumerate(zip(input_ids_list, labels_list, resp_mask_list, strict=True)):
        n = len(f_ids)
        ids_t[i, :n] = torch.tensor(f_ids, dtype=torch.long, device=device)
        attn_t[i, :n] = 1
        lbl_t[i, :n] = torch.tensor(labels, dtype=torch.long, device=device)
        msk_t[i, :n] = torch.tensor(rmask, dtype=torch.bool, device=device)
    return ids_t, attn_t, lbl_t, msk_t


def _causal_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def _timed_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    outputs: list[str] = []
    tot_new_tokens = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p_txt in prompts:
        prefix, _ = _render_chat(tokenizer, p_txt, None)
        batch = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(device)
        in_len = batch["input_ids"].shape[1]
        gen = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_ids = gen[0, in_len:]
        tot_new_tokens += int(new_ids.numel())
        outputs.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    return {
        "n_prompts": len(prompts),
        "total_new_tokens": tot_new_tokens,
        "wall_s": round(elapsed_s, 3),
        "tok_per_s": round(tot_new_tokens / elapsed_s, 2),
        "outputs": outputs,
    }


def main() -> None:
    t0 = time.perf_counter()
    orx.plan([
        {"phase": "env_audit", "of": 1, "unit": "checks"},
        {"phase": "model_load_and_audit", "of": 2, "unit": "steps"},
        {"phase": "teacher_and_3stage_slowloop", "of": 4, "unit": "stages"},
        {"phase": "wserve_and_unmerge", "of": 2, "unit": "checks"},
    ])

    device = torch.device("cuda:0")
    summary: dict[str, Any] = {
        "model_id": MODEL_ID,
        "lora_rank": LORA_RANK,
        "max_cum_rank": MAX_CUM_RANK,
        "top_k_kl": TOP_K_KL,
    }

    with orx.progress(total=1, unit="checks", phase="env_audit", interval=0.0) as p:
        summary["env"] = {
            "gpus_before": _nvidia_smi(),
            "disk_before": _disk_stats(),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "versions": {
                pkg: _pkg_version(pkg)
                for pkg in ("torch", "transformers", "vllm", "accelerate", "safetensors", "flash-attn", "causal-conv1d", "flash-linear-attention")
            },
        }
        p.advance(1)

    # Phase 2: Load Qwen/Qwen3.8-27B in bf16, audit named_modules, inject hybrid DualAnchorLoRALinear
    with orx.progress(total=2, unit="steps", phase="model_load_and_audit", interval=0.0) as p:
        t_load = time.perf_counter()
        model, tokenizer, loader_used = load_qwen35_bf16(MODEL_ID, device="cuda:0")
        load_s = round(time.perf_counter() - t_load, 2)
        vram_after_load_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
        linear_audit = audit_linear_modules(model)

        vocab_size = int(
            getattr(getattr(model.config, "text_config", model.config), "vocab_size", 0)
            or getattr(model.config, "vocab_size", 0)
        )
        p.advance(1)

        # 2 live base completions before wrapping
        base_prompts = [
            "Write a concise Lean 4 theorem proving `forall n : Nat, n + 0 = n` using `Nat.add_zero`.",
            "Write a Python function `compose_mod(x, a, b, m)` returning `(a * x + b) % m`.",
        ]
        base_gen = _timed_greedy_generate(model, tokenizer, base_prompts, device, max_new_tokens=64)

        wrapped, cat_counts = inject_hybrid_dual_anchor_lora(
            model,
            r=LORA_RANK,
            max_cum_rank=MAX_CUM_RANK,
            include_full_attn=True,
            include_linear_attn=True,
            include_mlp=True,
            include_linear_gates=True,
        )
        n_tracked = set_stage_tracking(model, enabled=True, factor_device="cpu")
        trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)

        # Enable gradient checkpointing for memory-safe 27.8B slow-loop training
        grad_ckpt_enabled = False
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                grad_ckpt_enabled = True
            except Exception:
                model.gradient_checkpointing_enable()
                grad_ckpt_enabled = True
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        summary["model_audit"] = {
            "loader_used": loader_used,
            "model_class": type(model).__name__,
            "vocab_size": vocab_size,
            "load_s": load_s,
            "vram_after_load_gb": vram_after_load_gb,
            "vram_after_lora_gb": round(torch.cuda.memory_allocated(0) / (1024**3), 2),
            "linear_audit_counts": linear_audit["counts"],
            "linear_audit_samples": linear_audit["samples"],
            "wrapped_counts": cat_counts,
            "wrapped_total": len(wrapped),
            "tracked_modules": n_tracked,
            "trainable_lora_params": trainable_params,
            "grad_ckpt_enabled": grad_ckpt_enabled,
            "base_gen_tok_s": base_gen["tok_per_s"],
            "base_gen_samples": [s[:140] for s in base_gen["outputs"]],
        }
        p.advance(1)

    # Phase 3: 248,320-vocab SparseTopKTeacher + 3-stage dual-anchor slow-loop consolidation
    stage_batches: list[list[tuple[str, str]]] = [
        [
            (
                "Skill S0 (API route_alpha): Given integer x, compute `alpha(x) = (3*x + 7) % 97`. Return Python code `def alpha(x):`.",
                "```python\ndef alpha(x: int) -> int:\n    return (3 * x + 7) % 97\n```",
            ),
            (
                "Skill S0 (Lean lemma): State and prove `lemma add_zero_rev (n : Nat) : 0 + n = n`.",
                "```lean\nlemma add_zero_rev (n : Nat) : 0 + n = n := Nat.zero_add n\n```",
            ),
        ],
        [
            (
                "Skill S1 (API route_beta): Given integer x, compute `beta(x) = (x * x + 5) % 97`. Return Python code `def beta(x):`.",
                "```python\ndef beta(x: int) -> int:\n    return (x * x + 5) % 97\n```",
            ),
            (
                "Skill S1 (Lean lemma): State and prove `lemma mul_one_rev (n : Nat) : 1 * n = n`.",
                "```lean\nlemma mul_one_rev (n : Nat) : 1 * n = n := Nat.one_mul n\n```",
            ),
        ],
        [
            (
                "Skill S2 (API compose_ab): Compose `alpha(beta(x))` mod 97. Return Python code `def compose_ab(x):`.",
                "```python\ndef compose_ab(x: int) -> int:\n    return (3 * ((x * x + 5) % 97) + 7) % 97\n```",
            ),
            (
                "Skill S2 (Lean lemma): State and prove `lemma add_comm_zero (n : Nat) : n + 0 = 0 + n`.",
                "```lean\nlemma add_comm_zero (n : Nat) : n + 0 = 0 + n := by simp\n```",
            ),
        ],
    ]

    stage_reports: list[dict[str, Any]] = []
    teacher_bench: dict[str, Any] = {}
    grad_coverage_final: dict[str, Any] = {}
    anchor_refresh_report: dict[str, Any] = {}

    with orx.progress(total=4, unit="stages", phase="teacher_and_3stage_slowloop", interval=0.0) as p:
        # Benchmark 248,320-vocab SparseTopKTeacher extraction on stage 0 batch
        ids0, attn0, lbl0, msk0 = _encode_supervised_batch(tokenizer, stage_batches[0], device)
        torch.cuda.reset_peak_memory_stats(0)
        set_adapter_mode(model, "base")
        model.eval()
        torch.cuda.synchronize()
        t_t0 = time.perf_counter()
        with torch.no_grad():
            out0 = model(input_ids=ids0, attention_mask=attn0, use_cache=False)
            shift_logits0 = out0.logits[:, :-1, :]
            shift_mask0 = msk0[:, 1:]
            base_teacher0 = extract_sparse_teacher(
                shift_logits0, shift_mask0, top_k=TOP_K_KL, chunk_rows=64, cpu_offload=True
            )
            del out0, shift_logits0
        torch.cuda.synchronize()
        teacher_bench = {
            "vocab_size": vocab_size,
            "top_k": base_teacher0.top_k,
            "num_response_tokens": base_teacher0.num_tokens,
            "extract_ms": round((time.perf_counter() - t_t0) * 1000.0, 2),
            "cpu_offload_kb": round(base_teacher0.nbytes() / 1024.0, 2),
            "mean_tail_mass": round(float(base_teacher0.tail_prob.mean().item()), 5),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
        }
        p.advance(1)

        # Run 3 slow-loop stages with dual-anchor SparseTopKTeacher KL + fp32 QR+SVD bank
        trainable_list = [param for param in model.parameters() if param.requires_grad]
        for st_idx, pairs in enumerate(stage_batches):
            ids, attn, lbl, msk = _encode_supervised_batch(tokenizer, pairs, device)
            shift_mask = msk[:, 1:]

            model.eval()
            with torch.no_grad():
                set_adapter_mode(model, "base")
                logits_b = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, :-1, :]
                t_base = extract_sparse_teacher(logits_b, shift_mask, top_k=TOP_K_KL, chunk_rows=64, cpu_offload=True)
                del logits_b

                set_adapter_mode(model, "ckpt")
                logits_c = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, :-1, :]
                t_ckpt = extract_sparse_teacher(logits_c, shift_mask, top_k=TOP_K_KL, chunk_rows=64, cpu_offload=True)
                del logits_c

            set_adapter_mode(model, "active")
            model.train()
            optimizer = torch.optim.AdamW(trainable_list, lr=1.5e-4, weight_decay=0.0)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize()
            t_st = time.perf_counter()

            step_losses: list[float] = []
            kl0_vals: list[float] = []
            klc_vals: list[float] = []
            nonzero_grad_by_cat = {"full_attn": 0, "linear_attn": 0, "mlp": 0}
            finite_grad_ok = True

            for step in range(STEPS_PER_STAGE):
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
                ce = _causal_ce_loss(logits, lbl)
                s_logits = logits[:, :-1, :]
                kl_base = sparse_topk_kl_loss(s_logits, shift_mask, t_base, chunk_rows=64)
                kl_ckpt = sparse_topk_kl_loss(s_logits, shift_mask, t_ckpt, chunk_rows=64)
                loss = ce + 0.50 * kl_base + 0.35 * kl_ckpt
                loss.backward()

                if step == 0:
                    for name, mod in wrapped.items():
                        cat = classify_hybrid_linear(name, include_linear_gates=True)
                        g_b = mod.lora_B.grad
                        g_a = mod.lora_A.grad
                        if g_b is None or g_a is None or not (torch.isfinite(g_b).all() and torch.isfinite(g_a).all()):
                            finite_grad_ok = False
                        elif cat is not None and (float(g_b.abs().max().item()) > 0.0 or float(g_a.abs().max().item()) > 0.0):
                            nonzero_grad_by_cat[cat] += 1

                torch.nn.utils.clip_grad_norm_(trainable_list, 1.0)
                optimizer.step()
                step_losses.append(round(float(ce.item()), 4))
                kl0_vals.append(round(float(kl_base.item()), 5))
                klc_vals.append(round(float(kl_ckpt.item()), 5))
                del logits, s_logits, ce, kl_base, kl_ckpt, loss

            torch.cuda.synchronize()
            train_s = time.perf_counter() - t_st
            peak_train_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)

            # Merge stage rsLoRA into fp32 cumulative bank (no bf16 base weight mutation)
            t_merge = time.perf_counter()
            ranks = merge_all_stages(model)
            torch.cuda.synchronize()
            merge_ms = round((time.perf_counter() - t_merge) * 1000.0, 2)
            mstats = summarize_merge_stats(model)

            stage_reports.append({
                "stage": st_idx,
                "ce_first_last": [step_losses[0], step_losses[-1]],
                "kl_base_last": kl0_vals[-1],
                "kl_ckpt_last": klc_vals[-1],
                "step_ms_avg": round((train_s / STEPS_PER_STAGE) * 1000.0, 2),
                "peak_train_vram_gb": peak_train_gb,
                "merge_ms": merge_ms,
                "cum_rank_max": max(ranks.values()) if ranks else 0,
                "dropped_frac_global": round(mstats["dropped_frac_global"], 6),
                "finite_grad_ok": finite_grad_ok,
                "nonzero_grad_by_cat": nonzero_grad_by_cat,
            })
            grad_coverage_final = {
                "finite_grad_ok": finite_grad_ok,
                "nonzero_grad_by_cat": nonzero_grad_by_cat,
                "expected_by_cat": cat_counts,
            }
            del optimizer, t_base, t_ckpt
            gc.collect()
            torch.cuda.empty_cache()
            p.advance(1)

        # Scheduled anchor refresh check (snapshot current consolidated ckpt teacher without fold-in)
        model.eval()
        set_adapter_mode(model, "ckpt")
        with torch.no_grad():
            t_ref = time.perf_counter()
            ref_logits = model(input_ids=ids0, attention_mask=attn0, use_cache=False).logits[:, :-1, :]
            ref_teacher = extract_sparse_teacher(ref_logits, msk0[:, 1:], top_k=TOP_K_KL, chunk_rows=64, cpu_offload=True)
            kl_drift_vs_base = float(sparse_topk_kl_loss(ref_logits, msk0[:, 1:], base_teacher0, chunk_rows=64).item())
            del ref_logits
            anchor_refresh_report = {
                "ok": True,
                "refresh_ms": round((time.perf_counter() - t_ref) * 1000.0, 2),
                "ref_teacher_kb": round(ref_teacher.nbytes() / 1024.0, 2),
                "kl_drift_vs_theta0": round(kl_drift_vs_base, 6),
                "n_folds_base_weights": max(m.n_folds for m in wrapped.values()),
            }

    # Phase 4: Materialized W_serve BF16 swap/restore latency & speedup + exact un_merge({1})
    with orx.progress(total=2, unit="checks", phase="wserve_and_unmerge", interval=0.0) as p:
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        eval_prompts = [
            "Skill S0 (API route_alpha): Given integer x, compute `alpha(x) = (3*x + 7) % 97`. Return Python code `def alpha(x):`.",
            "Skill S1 (API route_beta): Given integer x, compute `beta(x) = (x * x + 5) % 97`. Return Python code `def beta(x):`.",
            "Skill S2 (API compose_ab): Compose `alpha(beta(x))` mod 97. Return Python code `def compose_ab(x):`.",
            "State and prove in Lean 4: `lemma add_comm_zero (n : Nat) : n + 0 = 0 + n`.",
        ]

        # Warmup + Unmerged ckpt serving
        set_adapter_mode(model, "ckpt")
        _ = _timed_greedy_generate(model, tokenizer, eval_prompts[:1], device, max_new_tokens=16)
        unmerged_gen = _timed_greedy_generate(model, tokenizer, eval_prompts, device, max_new_tokens=96)

        # Materialized BF16 W_serve serving
        with MaterializedWServeContext(model, device=device) as wctx:
            _ = _timed_greedy_generate(model, tokenizer, eval_prompts[:1], device, max_new_tokens=16)
            wserve_gen = _timed_greedy_generate(model, tokenizer, eval_prompts, device, max_new_tokens=96)

        agree = sum(a == b for a, b in zip(unmerged_gen["outputs"], wserve_gen["outputs"], strict=True))
        decode_speedup = round(unmerged_gen["wall_s"] / max(wserve_gen["wall_s"], 1e-6), 3)
        wserve_report = {
            "n_merged_modules": wctx.n_merged,
            "prep_ms": wctx.prep_ms,
            "restore_ms": wctx.restore_ms,
            "unmerged_wall_s": unmerged_gen["wall_s"],
            "unmerged_tok_s": unmerged_gen["tok_per_s"],
            "wserve_wall_s": wserve_gen["wall_s"],
            "wserve_tok_s": wserve_gen["tok_per_s"],
            "decode_speedup_x": decode_speedup,
            "exact_text_parity": f"{agree}/{len(eval_prompts)}",
        }
        p.advance(1)

        # Exact linear un_merge_all({1}) retraction audit across all 496 modules
        t_unm = time.perf_counter()
        unm_stats = un_merge_all(model, {1}, mode="subtract")
        torch.cuda.synchronize()
        unm_ms = round((time.perf_counter() - t_unm) * 1000.0, 2)

        res_by_cat: dict[str, list[float]] = {"full_attn": [], "linear_attn": [], "mlp": []}
        for name, mod in wrapped.items():
            cat = classify_hybrid_linear(name, include_linear_gates=True)
            if cat is not None:
                res_by_cat[cat].append(mod.retained_delta_residual())

        unmerge_report = {
            "retracted_stage": 1,
            "unmerge_ms": unm_ms,
            "exact_all": unm_stats.get("exact_all"),
            "bank_rank_after_max": unm_stats.get("bank_rank_after_max"),
            "removed_energy": round(float(unm_stats.get("removed_energy", 0.0)), 6),
            "max_residual_by_cat": {k: round(max(v) if v else 0.0, 9) for k, v in res_by_cat.items()},
        }
        p.advance(1)

    summary["teacher_248k_bench"] = teacher_bench
    summary["stages"] = stage_reports
    summary["grad_coverage"] = grad_coverage_final
    summary["anchor_refresh"] = anchor_refresh_report
    summary["w_serve_bench"] = wserve_report
    summary["un_merge_audit"] = unmerge_report
    summary["disk_after"] = _disk_stats()
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)

    all_ok = (
        len(wrapped) == 496
        and grad_coverage_final.get("finite_grad_ok", False)
        and grad_coverage_final["nonzero_grad_by_cat"] == cat_counts
        and unmerge_report["exact_all"] == 1.0
        and max(unmerge_report["max_residual_by_cat"].values()) < 1e-4
    )
    summary["status"] = "ok" if all_ok else "warn_check_details"

    orx.log({
        "wrapped_modules": float(len(wrapped)),
        "load_s": float(load_s),
        "peak_train_vram_gb": float(max(r["peak_train_vram_gb"] for r in stage_reports)),
        "teacher_248k_extract_ms": float(teacher_bench["extract_ms"]),
        "wserve_prep_ms": float(wserve_report["prep_ms"]),
        "wserve_decode_speedup_x": float(wserve_report["decode_speedup_x"]),
        "unmerge_exact_all": float(unmerge_report["exact_all"] or 0.0),
        "wall_seconds": float(summary["wall_seconds"]),
    })

    print("=== LANE1A_QWEN38_27B_SMOKE_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== LANE1A_QWEN38_27B_SMOKE_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
