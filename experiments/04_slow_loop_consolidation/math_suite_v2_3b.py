"""Lane B general-Instruct runner: Qwen2.5-3B HERD + SPECTRUM dual-anchor LoRA.

Uses the shared, leakage-audited 12-stage compositional code/math suite
(`clm/pretrained_slowloop_tasks.py`) and bf16-safe cumulative rsLoRA/sparse-KL
(`clm/qwen_slow_loop_ops.py`, 3e60b53). The default run executes a paired
vanilla sequential-LoRA baseline and the full HERD + SPECTRUM dual-anchor arm.

Default (HF l4x1/a10g-class GPU):
    python3 scripts/lane_b_qwen_lora.py

Fast CPU plumbing check with a tiny randomly initialized Qwen2 config:
    python3 scripts/lane_b_qwen_lora.py --smoke --tiny-model
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def ensure_dependencies() -> list[str]:
    """Install only missing/undersized runtime deps; disable Hub kernels without gcc."""
    os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
    os.environ["USE_KERNELS"] = "0"
    missing: list[str] = []
    for mod, spec in (
        ("transformers", "transformers>=4.46.0"),
        ("datasets", "datasets>=2.20.0"),
        ("accelerate", "accelerate>=0.34.0"),
        ("pytest", "pytest>=8.0"),
        ("z3", "z3-solver>=4.12.0"),
        ("sympy", "sympy>=1.12"),
        ("networkx", "networkx>=3.0"),
        ("mpmath", "mpmath>=1.3.0"),
        ("scipy", "scipy>=1.11"),
    ):
        if importlib.util.find_spec(mod) is None:
            missing.append(spec)
    try:
        jinja = tuple(int(p) for p in importlib.metadata.version("jinja2").split(".")[:3])
        if jinja < (3, 1, 6):
            missing.append("jinja2>=3.1.6")
    except Exception:
        missing.append("jinja2>=3.1.6")
    if missing:
        print(f"Installing/upgrading: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-U", *missing]
        )
    if shutil.which("gcc") is None and shutil.which("cc") is None:
        if importlib.util.find_spec("kernels") is not None:
            print("No C compiler found; uninstalling `kernels` to avoid Triton JIT.", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "kernels"], check=False)
    return missing


ensure_dependencies()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import orx_run as orx
except Exception:  # pragma: no cover
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from clm.pretrained_slowloop_tasks import (
    HELD_PAIRS,
    HELD_TRIPLES,
    build_compositional_suite,
    collate_supervised_chats,
    compute_continual_metrics,
    encode_supervised_chat,
    episode_to_chat_turns,
    evaluate_compositional_episodes,
    evaluate_retention_harness,
    load_retention_harness,
    make_hf_batch_generator,
    stage_training_turns,
    verify_zero_contamination,
)
from clm.qwen_slow_loop_ops import (
    DualAnchorLoRALinear,
    apply_all_spectrum_proximal,
    calibrate_kv_spectrum,
    extract_sparse_teacher,
    inject_dual_anchor_lora,
    merge_all_stages,
    set_adapter_mode,
    sparse_topk_kl_loss,
    total_spectrum_penalty,
    update_lagrange_multiplier,
)
from clm.lane_b_subcall_filter import filter_subcall_leakage


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--suite-seed", type=int, default=42)
    p.add_argument("--steps-per-stage", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--anchor-batch-size", type=int, default=2)
    p.add_argument("--replay-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--max-cum-rank", type=int, default=192)
    p.add_argument("--spectrum-tau", type=float, default=0.015)
    p.add_argument("--spectrum-penalty-weight", type=float, default=0.03)
    p.add_argument(
        "--augment-clean-train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-draw all non-eval root states through the exact sub-call filter.",
    )
    p.add_argument("--eps-0", type=float, default=0.05)
    p.add_argument("--eps-c", type=float, default=0.05)
    p.add_argument("--lam-0", type=float, default=1.0)
    p.add_argument("--lam-c", type=float, default=1.0)
    p.add_argument("--replay-ce-weight", type=float, default=1.0)
    p.add_argument("--gsm8k-eval", type=int, default=200)
    p.add_argument("--mmlu-eval", type=int, default=200)
    p.add_argument("--code-eval", type=int, default=50)
    p.add_argument("--anchor-per-pillar", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--max-length-task", type=int, default=256)
    p.add_argument("--max-length-anchor", type=int, default=384)
    p.add_argument("--max-new-tokens-gsm8k", type=int, default=384)
    p.add_argument("--max-new-tokens-code", type=int, default=320)
    p.add_argument("--arms", nargs="+", default=["vanilla_seq", "dual_spectrum"])
    p.add_argument("--stage-limit", type=int, default=12)
    p.add_argument("--skip-guardrails", action="store_true")
    p.add_argument("--skip-base-retention", action="store_true")
    p.add_argument("--tiny-model", action="store_true", help="CPU plumbing with a random 2-layer Qwen2.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", default="results/lane_b_qwen_lora_metrics.json")
    args = p.parse_args()
    if args.smoke:
        args.steps_per_stage = 2
        args.batch_size = 4
        args.anchor_batch_size = 2
        args.replay_batch_size = 4
        args.stage_limit = 2
        args.eval_batch_size = 4
        args.gsm8k_eval = 8
        args.mmlu_eval = 8
        args.code_eval = 4
        args.anchor_per_pillar = 4
        args.max_length_task = 128
        args.max_length_anchor = 192
        args.max_new_tokens_gsm8k = 64
        args.max_new_tokens_code = 64
    return args


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return os.environ.get("ORX_COMMIT", "unknown")


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def selected_lm_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """LM logits only at next-token response-masked positions: [n_response, vocab]."""
    hidden = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=False,
    ).last_hidden_state[:, :-1, :]
    selected = hidden[response_mask]
    return model.lm_head(selected)


def forward_selected(model: torch.nn.Module, batch: dict[str, Any], device: torch.device):
    b = move_batch(batch, device)
    labels = b["labels"]
    response_mask = labels[:, 1:] != -100
    logits = selected_lm_logits(model, b["input_ids"], b["attention_mask"], response_mask)
    targets = labels[:, 1:][response_mask]
    return logits, targets, response_mask


def encode_turns(turns: Sequence[Any], tokenizer: Any, max_length: int) -> list[dict[str, list[int]]]:
    return [encode_supervised_chat(tokenizer, turn, max_length=max_length) for turn in turns]


def chunks(seq: Sequence[Any], n: int) -> list[list[Any]]:
    return [list(seq[i : i + n]) for i in range(0, len(seq), n)]


@torch.no_grad()
def build_teacher_batches(
    model: torch.nn.Module,
    encoded: Sequence[dict[str, list[int]]],
    batch_size: int,
    tokenizer: Any,
    device: torch.device,
    top_k: int = 64,
) -> list[dict[str, Any]]:
    """Collate fixed batches and extract sparse top-K teacher distributions on responses."""
    entries: list[dict[str, Any]] = []
    for chunk in chunks(list(encoded), batch_size):
        batch = collate_supervised_chats(chunk, pad_token_id=int(tokenizer.pad_token_id))
        logits, _targets, _mask = forward_selected(model, batch, device)
        ones = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
        teacher = extract_sparse_teacher(logits, ones, top_k=top_k, cpu_offload=True)
        entries.append({"chunk": chunk, "batch": batch, "teacher": teacher})
    return entries


def reset_cumulative(model: torch.nn.Module) -> None:
    """Exact reset between arms: frozen bf16 base is never mutated; clear fp32 cumulative bank."""
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            with torch.no_grad():
                mod.cum_A = torch.empty(
                    (0, mod.in_features), device=mod.lora_A.device, dtype=torch.float32
                )
                mod.cum_B = torch.empty(
                    (mod.out_features, 0), device=mod.lora_A.device, dtype=torch.float32
                )
                mod.lora_A.normal_(0.0, 1.0 / np.sqrt(mod.in_features))
                mod.lora_B.zero_()
                mod.spectral_mu = None
                mod.spectral_evecs = None
                mod.spectral_t_tau = None
                mod.capture_kv_grad = False
                mod.last_out = None
                mod.mode = "active"
    model.zero_grad(set_to_none=True)


def evaluate_comp_suite(
    model: torch.nn.Module,
    tokenizer: Any,
    suite: Any,
    stages: Sequence[Any],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
    gen_fn = make_hf_batch_generator(model, tokenizer, batch_size=batch_size)
    per_stage: list[float] = []
    per_stage_groups: dict[str, float] = {}
    for stg in stages:
        ev = evaluate_compositional_episodes(gen_fn, stg.eval_episodes, mode="scope_isolated", max_new_tokens=192)
        per_stage.append(float(ev["exact_acc"]))
        per_stage_groups[f"{stg.pair[0]}->{stg.pair[1]}"] = float(ev["exact_acc"])
    held2 = evaluate_compositional_episodes(
        gen_fn, suite.held_out_2hop, mode="scope_isolated", max_new_tokens=192
    )
    held3 = evaluate_compositional_episodes(
        gen_fn, suite.held_out_3hop, mode="scope_isolated", max_new_tokens=192
    )
    return {"per_stage_seen": per_stage, "per_stage_groups": per_stage_groups}, per_stage, {
        "held_2hop": held2,
        "held_3hop": held3,
    }


def run_arm(
    arm: str,
    model: torch.nn.Module,
    tokenizer: Any,
    suite: Any,
    stages: Sequence[Any],
    harness: Any,
    anchor_encoded: Sequence[dict[str, list[int]]],
    base_retention: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    run_reporter: Any,
) -> dict[str, Any]:
    if arm not in ("vanilla_seq", "dual_spectrum"):
        raise ValueError(f"unknown arm {arm}")
    use_dual = arm == "dual_spectrum"
    # Paired arms: identical initialization and data order; only the anchoring
    # mechanism differs. Do not offset seeds by arm index.
    # Paired streams: current-task batches share one RNG across arms, while
    # replay/anchor sampling gets a separate stream so dual-only auxiliary
    # draws cannot shift the current-task batch order.
    rng = random.Random(args.seed)
    rng_aux = random.Random(args.seed + 1009)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    reset_cumulative(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    anchor_entries: list[dict[str, Any]] = []
    if use_dual:
        set_adapter_mode(model, "base")
        model.gradient_checkpointing_disable()
        anchor_entries = build_teacher_batches(
            model,
            anchor_encoded,
            args.anchor_batch_size,
            tokenizer,
            device,
            top_k=64,
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        set_adapter_mode(model, "active")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    replay_encoded: list[dict[str, list[int]]] = []
    replay_entries: list[dict[str, Any]] = []
    stage_logs: list[dict[str, Any]] = []
    diag_seen: list[float] = []
    lam_0, lam_c = float(args.lam_0), float(args.lam_c)
    lora_params = [
        p for mod in model.modules() if isinstance(mod, DualAnchorLoRALinear) for p in (mod.lora_A, mod.lora_B)
    ]

    run_reporter.phase(arm, total=len(stages), unit="stages")
    for stage_idx, stage in enumerate(stages):
        stage_t0 = time.perf_counter()
        # Match @tilde's pairing protocol: per-stage torch RNG reset makes
        # LoRA re-initialization after each merge identical across arms.
        torch.manual_seed(args.seed + 10007 + stage_idx)
        stage_encoded = encode_turns(
            stage_training_turns(stage, mode="scope_isolated"),
            tokenizer,
            args.max_length_task,
        )

        if use_dual and args.spectrum_tau > 0 and (stage_idx % 3 == 0 or not stage_logs):
            model.config.use_cache = False
            set_adapter_mode(model, "ckpt")
            model.gradient_checkpointing_disable()
            calib_turns = list(stage_encoded[: min(8, len(stage_encoded))])
            if replay_encoded:
                calib_turns += list(replay_encoded[: min(4, len(replay_encoded))])
            calib_batch = collate_supervised_chats(calib_turns, pad_token_id=int(tokenizer.pad_token_id))
            calib_batch_gpu = move_batch(calib_batch, device)

            def _calib_loss() -> torch.Tensor:
                labels = calib_batch_gpu["labels"]
                mask = labels[:, 1:] != -100
                logits = selected_lm_logits(
                    model, calib_batch_gpu["input_ids"], calib_batch_gpu["attention_mask"], mask
                )
                targets = labels[:, 1:][mask]
                return F.cross_entropy(logits.float(), targets)

            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            calibrate_kv_spectrum(model, _calib_loss, tau=args.spectrum_tau)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            set_adapter_mode(model, "active")
            model.zero_grad(set_to_none=True)
            del calib_batch_gpu, calib_batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if use_dual and replay_encoded:
            set_adapter_mode(model, "ckpt")
            model.gradient_checkpointing_disable()
            replay_entries = build_teacher_batches(
                model,
                replay_encoded,
                args.replay_batch_size,
                tokenizer,
                device,
                top_k=64,
            )
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            set_adapter_mode(model, "active")
        else:
            replay_entries = []
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Vanilla has no replay/calibration block; force active LoRA mode for
        # every arm before each stage's optimizer/training loop.
        set_adapter_mode(model, "active")
        model.train()
        model.config.use_cache = False
        optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
        task_losses: list[float] = []
        base_kls: list[float] = []
        ckpt_kls: list[float] = []
        first_step_grad_norm = 0.0
        for step in range(args.steps_per_stage):
            if step < 5:
                cur_lr = args.lr * float(step + 1) / 5.0
            else:
                prog = float(step - 5) / max(1, args.steps_per_stage - 5)
                cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = float(cur_lr)
            optimizer.zero_grad(set_to_none=True)

            cur = rng.sample(stage_encoded, min(len(stage_encoded), args.batch_size))
            rep_entry = rng_aux.choice(replay_entries) if (use_dual and replay_entries) else None
            rep_chunk = rep_entry["chunk"] if rep_entry is not None else []
            combined = list(cur) + list(rep_chunk)
            batch = collate_supervised_chats(combined, pad_token_id=int(tokenizer.pad_token_id))
            logits, targets, response_mask = forward_selected(model, batch, device)
            token_ce = F.cross_entropy(logits.float(), targets, reduction="none")
            owner = torch.zeros_like(response_mask, dtype=torch.bool)
            if rep_chunk:
                owner[len(cur) :] = True
            owner_flat = owner[response_mask]
            cur_mask = ~owner_flat
            rep_mask = owner_flat
            ce_cur = token_ce[cur_mask].mean() if bool(cur_mask.any()) else token_ce.sum() * 0.0
            ce_rep = token_ce[rep_mask].mean() if bool(rep_mask.any()) else token_ce.sum() * 0.0
            loss_task = ce_cur + args.replay_ce_weight * ce_rep
            kl_c_val = 0.0
            if rep_entry is not None and bool(rep_mask.any()):
                rep_logits = logits[rep_mask]
                ones = torch.ones(rep_logits.shape[0], dtype=torch.bool, device=rep_logits.device)
                kl_c = sparse_topk_kl_loss(rep_logits, ones, rep_entry["teacher"])
                loss_task = loss_task + lam_c * kl_c
                kl_c_val = float(kl_c.detach().item())
                ckpt_kls.append(kl_c_val)
                lam_c = update_lagrange_multiplier(lam_c, kl_c_val, args.eps_c, step_lr=0.08)
            loss_task.backward()
            task_losses.append(float(ce_cur.detach().item()))

            if use_dual and anchor_entries:
                a_entry = rng_aux.choice(anchor_entries)
                a_logits, _a_targets, _a_mask = forward_selected(model, a_entry["batch"], device)
                ones = torch.ones(a_logits.shape[0], dtype=torch.bool, device=a_logits.device)
                kl_0 = sparse_topk_kl_loss(a_logits, ones, a_entry["teacher"])
                (lam_0 * kl_0).backward()
                kl_0_val = float(kl_0.detach().item())
                base_kls.append(kl_0_val)
                lam_0 = update_lagrange_multiplier(lam_0, kl_0_val, args.eps_0, step_lr=0.10)

            if use_dual and args.spectrum_tau > 0:
                spec_pen = total_spectrum_penalty(model)
                (args.spectrum_penalty_weight * spec_pen).backward()
            if step == 0:
                has_lora_grad = any(
                    p.grad is not None and bool(torch.count_nonzero(p.grad).item()) for p in lora_params
                )
                if not has_lora_grad:
                    raise RuntimeError(
                        f"No LoRA gradient at stage {stage_idx} arm={arm}: "
                        "adapter mode/optimizer wiring bug"
                    )
                first_step_grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
            else:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()
            if use_dual and args.spectrum_tau > 0:
                apply_all_spectrum_proximal(model)

            if run_reporter is not None and (step == 0 or (step + 1) % max(1, args.steps_per_stage // 3) == 0):
                run_reporter.row(
                    "train_steps",
                    arm=arm,
                    stage=stage_idx,
                    step=step,
                    ce=round(float(ce_cur.item()), 4),
                    kl_base=round(base_kls[-1] if base_kls else 0.0, 5),
                    kl_ckpt=round(kl_c_val, 5),
                )

        # HERD merge-and-reset into fp32 cumulative bank: bf16 base remains bit-exact.
        merge_all_stages(model)
        set_adapter_mode(model, "ckpt")
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        gen_fn = make_hf_batch_generator(model, tokenizer, batch_size=args.eval_batch_size)
        diag = evaluate_compositional_episodes(
            gen_fn, stage.eval_episodes, mode="scope_isolated", max_new_tokens=192
        )
        diag_seen.append(float(diag["exact_acc"]))
        stage_logs.append(
            {
                "stage": stage_idx,
                "pair": list(stage.pair),
                "diag_seen_exact": float(diag["exact_acc"]),
                "diag_seen_coord": float(diag["coord_acc"]),
                "mean_task_ce": float(np.mean(task_losses)) if task_losses else 0.0,
                "mean_base_kl": float(np.mean(base_kls)) if base_kls else 0.0,
                "mean_ckpt_kl": float(np.mean(ckpt_kls)) if ckpt_kls else 0.0,
                "lam_0_end": lam_0,
                "lam_c_end": lam_c,
                "first_step_grad_norm": first_step_grad_norm,
                "elapsed_s": round(time.perf_counter() - stage_t0, 2),
            }
        )
        run_reporter.step(
            stage_idx + 1,
            diag_seen=round(float(diag["exact_acc"]), 4),
            ce=round(stage_logs[-1]["mean_task_ce"], 4),
            kl_base=round(stage_logs[-1]["mean_base_kl"], 5),
            kl_ckpt=round(stage_logs[-1]["mean_ckpt_kl"], 5),
            grad_norm=round(first_step_grad_norm, 4),
        )
        print(
            f"[{arm}] stage {stage_idx:02d} pair={stage.pair} diag_seen={diag['exact_acc']:.4f} "
            f"coord={diag['coord_acc']:.4f} ce={stage_logs[-1]['mean_task_ce']:.4f} "
            f"kl0={stage_logs[-1]['mean_base_kl']:.4f} klc={stage_logs[-1]['mean_ckpt_kl']:.4f} "
            f"grad={first_step_grad_norm:.3f}",
            flush=True,
        )
        if use_dual:
            for ep in stage.replay_episodes:
                replay_encoded.extend(
                    encode_turns(episode_to_chat_turns(ep, mode="scope_isolated"), tokenizer, args.max_length_task)
                )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    set_adapter_mode(model, "ckpt")
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    _final_seen_all, final_seen, held = evaluate_comp_suite(
        model, tokenizer, suite, stages, device, args.eval_batch_size
    )
    final_retention = evaluate_retention_harness(
        model,
        tokenizer,
        harness,
        batch_size=max(4, args.eval_batch_size),
        max_new_tokens_gsm8k=args.max_new_tokens_gsm8k,
        max_new_tokens_code=args.max_new_tokens_code,
    )
    metrics = compute_continual_metrics(
        diag_seen_accs=diag_seen,
        final_seen_accs=final_seen,
        held_2hop_eval=held["held_2hop"],
        base_retention=base_retention,
        final_retention=final_retention,
        held_3hop_eval=held["held_3hop"],
    )
    return {
        "arm": arm,
        "metrics": metrics,
        "stage_logs": stage_logs,
        "diag_seen": diag_seen,
        "final_seen": final_seen,
        "held_2hop": held["held_2hop"],
        "held_3hop": held["held_3hop"],
        "retention": final_retention,
    }


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.tiny_model:
        print("WARNING: CUDA unavailable; full Qwen2.5-3B is impractical on CPU. Use --tiny-model.", flush=True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else 0.0

    orx.plan(
        [
            {"phase": "guardrails", "of": 1, "unit": "suites"},
            {"phase": "setup", "of": 1, "unit": "models"},
            {"phase": "base_eval", "of": 1, "unit": "evals"},
        ]
        + [{"phase": arm, "of": args.stage_limit, "unit": "stages"} for arm in args.arms]
        + [{"phase": "final_eval", "of": len(args.arms), "unit": "arms"}]
    )
    run = orx.progress(total=1, unit="suites", phase="guardrails", interval=0.0)
    if not args.skip_guardrails:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=ROOT, check=True)
    run.step(1, clm_tests_passed=1)

    run.phase("setup", total=1, unit="models")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if args.tiny_model:
        cfg = Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
        model = Qwen2ForCausalLM(cfg)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=dtype, use_kernels=False, low_cpu_mem_usage=True
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, low_cpu_mem_usage=True
            )
    model.to(device)
    model.config.use_cache = False
    wrapped = inject_dual_anchor_lora(
        model, r=args.lora_r, alpha=args.lora_alpha, max_cum_rank=args.max_cum_rank
    )
    print(
        f"HARDWARE gpu={gpu_name} vram_gb={vram_gb} model={args.model} tiny={args.tiny_model} "
        f"wrapped_projections={len(wrapped)}",
        flush=True,
    )

    suite = build_compositional_suite(seed=args.suite_seed)
    harness = load_retention_harness(
        seed=args.seed,
        n_gsm8k_eval=args.gsm8k_eval,
        n_mmlu_eval=args.mmlu_eval,
        n_code_eval=args.code_eval,
        n_anchor_per_pillar=args.anchor_per_pillar,
        source="bundled_tiny" if args.tiny_model else "hf",
    )
    contamination = verify_zero_contamination(suite, harness)
    if args.augment_clean_train:
        # Re-draw all non-eval root states through the exact sub-call filter
        # (Suite v2's native 64/stage are already clean; this adds coverage).
        stages, subcall_manifest = filter_subcall_leakage(
            suite, list(suite.stages[: args.stage_limit])
        )
        subcall_manifest["mode"] = "augmented_exact_subcall_filter"
        subcall_manifest["native_contamination"] = contamination
    elif "subcall_trajectory_overlap_count" in contamination:
        # Suite v2 (de31840) constructs zero-overlap train episodes natively.
        stages = list(suite.stages[: args.stage_limit])
        subcall_manifest = {
            "mode": "native_suite_v2",
            "post_filter_overlap_count": contamination["subcall_trajectory_overlap_count"],
            "per_stage": [
                {"stage": stg.stage_idx, "train_after": len(stg.train_episodes)}
                for stg in stages
            ],
        }
    else:
        stages, subcall_manifest = filter_subcall_leakage(
            suite, list(suite.stages[: args.stage_limit])
        )
    anchor_encoded = encode_turns(harness.anchor_turns, tokenizer, args.max_length_anchor)

    run.step(1, setup_ok=1, anchor_turns=len(anchor_encoded), stages=len(stages))
    run.phase("base_eval", total=1, unit="evals")
    set_adapter_mode(model, "base")
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    base_gen_fn = make_hf_batch_generator(model, tokenizer, batch_size=args.eval_batch_size)
    base_held2 = evaluate_compositional_episodes(
        base_gen_fn, suite.held_out_2hop, mode="scope_isolated", max_new_tokens=192
    )
    base_held3 = evaluate_compositional_episodes(
        base_gen_fn, suite.held_out_3hop, mode="scope_isolated", max_new_tokens=192
    )
    if args.skip_base_retention:
        base_retention = {
            "composite_score": 0.0,
            "gsm8k_acc": 0.0,
            "mmlu_acc": 0.0,
            "code_acc": 0.0,
            "mmlu_worst_subject_acc": 0.0,
            "mmlu_by_subject": {},
            "n_gsm8k": 0,
            "n_mmlu": 0,
            "n_code": 0,
            "gsm8k_failures": [],
            "code_failures": [],
        }
    else:
        base_retention = evaluate_retention_harness(
            model,
            tokenizer,
            harness,
            batch_size=max(4, args.eval_batch_size),
            max_new_tokens_gsm8k=args.max_new_tokens_gsm8k,
            max_new_tokens_code=args.max_new_tokens_code,
        )
    print(
        f"BASE_ZERO_SHOT held2={base_held2['exact_acc']:.4f} held3={base_held3['exact_acc']:.4f} "
        f"GSM8K={base_retention['gsm8k_acc']:.4f} MMLU={base_retention['mmlu_acc']:.4f} "
        f"code={base_retention['code_acc']:.4f}",
        flush=True,
    )
    run.step(1, base_s_held=round(base_held2["exact_acc"], 4))

    arm_results: dict[str, Any] = {}
    for arm in args.arms:
        arm_results[arm] = run_arm(
            arm=arm,
            model=model,
            tokenizer=tokenizer,
            suite=suite,
            stages=stages,
            harness=harness,
            anchor_encoded=anchor_encoded,
            base_retention=base_retention,
            args=args,
            device=device,
            run_reporter=run,
        )
        m = arm_results[arm]["metrics"]
        print(
            f"ARM_DONE {arm}: S_seen={m['s_seen']:.4f} S_held={m['s_held']:.4f} "
            f"S_3hop={m.get('s_held_3hop', 0.0):.4f} BWT={m['bwt']:+.4f} "
            f"G_ret={m['g_ret']:.4f} worst_pillar={m['g_ret_worst_pillar']:.4f} "
            f"[gsm={m['g_ret_gsm8k']:.3f} mmlu={m['g_ret_mmlu']:.3f} code={m['g_ret_code']:.3f}]",
            flush=True,
        )

    final_metrics: dict[str, Any] = {
        "base_s_held_2hop": base_held2["exact_acc"],
        "base_s_held_3hop": base_held3["exact_acc"],
        "base_gsm8k": base_retention["gsm8k_acc"],
        "base_mmlu": base_retention["mmlu_acc"],
        "base_code": base_retention["code_acc"],
    }
    for arm, res in arm_results.items():
        for key, val in res["metrics"].items():
            if isinstance(val, (int, float, bool)):
                final_metrics[f"{arm}_{key}"] = val
    elapsed = time.perf_counter() - t0
    payload = {
        "run": {
            "model": args.model,
            "commit": _git_commit(),
            "seed": args.seed,
            "suite_seed": args.suite_seed,
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "elapsed_seconds": round(elapsed, 2),
            "args": vars(args),
        },
        "suite": {
            "digest_sha256": suite.digest_sha256,
            "store_verified": suite.store_verified_count,
            "smt_verified": suite.smt_verified_count,
            "seen_pairs": [list(s.pair) for s in stages],
            "held_pairs": [list(p) for p in HELD_PAIRS],
            "held_triples": [list(t) for t in HELD_TRIPLES],
            "contamination": contamination,
            "subcall_filter": subcall_manifest,
            "retention_digest": harness.digest_sha256,
        },
        "metrics": final_metrics,
        "base": {
            "held_2hop": base_held2,
            "held_3hop": base_held3,
            "retention": base_retention,
        },
        "arms": arm_results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    run.phase("final_eval", total=len(args.arms), unit="arms")
    run.step(len(args.arms), elapsed_s=round(elapsed, 1))
    print("=== LANE_B_INSTRUCT_SUMMARY ===", flush=True)
    for arm, res in arm_results.items():
        m = res["metrics"]
        print(
            f"{arm}: S_held={m['s_held']:.4f} (bar>0.35 {m['passes_s_held_bar']}) "
            f"BWT={m['bwt']:+.4f} (bar>=-0.02 {m['passes_bwt_bar']}) "
            f"G_ret={m['g_ret']:.4f} (bar>=0.92 {m['passes_g_ret_bar']}) "
            f"worst_pillar={m['g_ret_worst_pillar']:.4f} all={m['passes_all_bars']}",
            flush=True,
        )
    print(f"elapsed={elapsed:.1f}s out={out_path}", flush=True)
    print("=== LANE_B_INSTRUCT_JSON_START ===", flush=True)
    print(
        json.dumps(
            {
                "metrics": final_metrics,
                "suite": payload["suite"],
                "stage_logs": {arm: res["stage_logs"] for arm, res in arm_results.items()},
                "paired_retention": {
                    arm: res["metrics"].get("paired_retention") for arm, res in arm_results.items()
                },
                "retention_counts": {
                    arm: {
                        key: res["retention"].get(key)
                        for key in (
                            "n_gsm8k",
                            "n_mmlu",
                            "n_code",
                            "gsm8k_truncated_count",
                            "code_truncated_count",
                        )
                    }
                    for arm, res in arm_results.items()
                },
            },
            separators=(",", ":"),
        ),
        flush=True,
    )
    print("=== LANE_B_INSTRUCT_JSON_END ===", flush=True)
    run.flush()


if __name__ == "__main__":
    main()