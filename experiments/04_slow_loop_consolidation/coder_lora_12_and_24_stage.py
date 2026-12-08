"""Phase 2 Lane B-Coder runner: DualAnchorLoRALinear (fp32 QR+SVD bank + sparse KL + GQA SPECTRUM).

Runs Qwen/Qwen2.5-Coder-3B-Instruct (or 7B via --model) across 12 sequential verifiable
compositional code/math stages with true 2-turn scope_isolated vs unmasked_chain vs root_only
ablations and paired high-power GSM8K + MMLU + sandboxed executable MBPP retention.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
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


REQUIRED_PACKAGES = (
    ("transformers", "transformers>=4.45.0"),
    ("datasets", "datasets>=2.20.0"),
    ("accelerate", "accelerate>=0.34.0"),
    ("safetensors", "safetensors>=0.4.3"),
    ("pytest", "pytest>=8.0.0"),
    ("sympy", "sympy>=1.13.0"),
    ("networkx", "networkx>=3.2"),
    ("z3", "z3-solver>=4.13.0"),
)

# Phase 3B Lane 2 long-horizon screen. Arm spec "<arm>@<max_cum_rank>" overrides the bank cap per arm
# (r=32: 24 stages x 32 = 768 is lossless; 192 saturates at stage 6 and truncates thereafter).
DEFAULT_ARMS = (
    "slow_scope_isolated_dual@192",
    "slow_scope_isolated_dual@768",
    "slow_scope_isolated_spectrum@768",
)
DEFAULT_SEEDS = [42]
DEFAULT_N_STAGES = 24


def parse_arm_spec(spec: str, default_cap: int) -> tuple[str, int]:
    if "@" in spec:
        arm, cap = spec.split("@", 1)
        return arm, int(cap)
    return spec, default_cap


def _mean_ci95(values: list[float]) -> dict[str, float]:
    """Two-sided 95% Student-t CI over disjoint seeds (matches Phase 1 convention)."""
    import math as _m

    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / n
    if n == 1:
        return {"mean": round(mean, 4), "std": 0.0, "ci95_lo": round(mean, 4), "ci95_hi": round(mean, 4), "min": round(mean, 4), "max": round(mean, 4)}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = _m.sqrt(var)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    half = t_crit * std / _m.sqrt(n)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(mean - half, 4),
        "ci95_hi": round(mean + half, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def ensure_dependencies() -> list[str]:
    """Install/upgrade missing HF training dependencies and disable Triton Hub kernels when no gcc."""
    missing_specs = [spec for mod, spec in REQUIRED_PACKAGES if importlib.util.find_spec(mod) is None]
    need_jinja = False
    try:
        ver_parts = tuple(int(p) for p in importlib.metadata.version("jinja2").split(".")[:3])
        need_jinja = ver_parts < (3, 1, 6)
    except Exception:
        need_jinja = True
    if need_jinja:
        missing_specs.append("jinja2>=3.1.6")
    if missing_specs:
        print(f"Installing/upgrading packages: {missing_specs}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--upgrade", *missing_specs]
        )
    os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
    os.environ["USE_KERNELS"] = "0"
    if shutil.which("gcc") is None and shutil.which("cc") is None and importlib.util.find_spec("kernels") is not None:
        print("No C compiler found; uninstalling `kernels` so transformers uses native PyTorch RMSNorm.", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "kernels"], check=False)
    return missing_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Lane B-Coder DualAnchorLoRALinear Slow-Loop Suite")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-stages", type=int, default=DEFAULT_N_STAGES)
    parser.add_argument("--bench-seed", type=int, default=42, help="Fixed GSM8K/MMLU/MBPP split seed so runs over different training seeds pair on identical eval items")
    parser.add_argument("--skip-guardrails", action="store_true")
    parser.add_argument("--steps-per-stage", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--anchor-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--max-cum-rank", type=int, default=192)
    parser.add_argument("--eps-0", type=float, default=0.015)
    parser.add_argument("--eps-c", type=float, default=0.030)
    parser.add_argument("--spectrum-tau", type=float, default=0.015)
    parser.add_argument("--spectrum-weight", type=float, default=0.030)
    parser.add_argument("--gsm8k-eval", type=int, default=300)
    parser.add_argument("--mmlu-eval", type=int, default=240)
    parser.add_argument("--mbpp-eval", type=int, default=60)
    parser.add_argument("--gsm8k-anchor", type=int, default=160)
    parser.add_argument("--mmlu-anchor", type=int, default=128)
    parser.add_argument("--mbpp-anchor", type=int, default=64)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    args = parser.parse_args()

    t0 = time.perf_counter()
    plan_stages: list[dict[str, Any]] = [
        {"phase": "install", "of": 1, "unit": "env"},
        {"phase": "guardrails", "of": 1, "unit": "suites"},
        {"phase": "load_and_base_eval", "of": 5, "unit": "checks"},
    ]
    for arm in args.arms:
        plan_stages.append({"phase": arm, "of": args.n_stages * len(args.seeds), "unit": "stages"})
    orx.plan(plan_stages)

    run = orx.progress(total=1, unit="env", phase="install", interval=0.0)
    installed = ensure_dependencies()
    run.step(1, packages_installed=len(installed))

    run.phase("guardrails", total=1, unit="suites")
    if not args.skip_guardrails:
        subprocess.check_call(
            [sys.executable, "-m", "pytest", "tests/test_clm.py", "tests/test_qwen_slow_loop_ops.py", "tests/test_pretrained_slow_loop.py", "-q"]
        )
    run.step(1, clm_tests_passed=1)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from clm.pretrained_slow_loop import (
        HELD_PAIRS,
        SEEN_PAIRS,
        X_TEST,
        evaluate_compositional_pairs,
        evaluate_gsm8k,
        evaluate_mbpp_executable,
        evaluate_mmlu,
        load_real_general_benchmarks,
        precompute_base_anchor_teachers,
        run_dual_anchor_arm,
        seen_pairs_for_stages,
        tokenize_chat_with_assistant_mask,
        verify_primitives_deterministic,
    )
    from clm.qwen_slow_loop_ops import inject_dual_anchor_lora, set_adapter_mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    print(f"HARDWARE model={args.model} device={device} gpu={gpu_name} vram_gb={vram_gb} dtype={dtype}", flush=True)

    run.phase("load_and_base_eval", total=5, unit="checks")
    seen_pairs = seen_pairs_for_stages(args.n_stages)
    n_st = len(seen_pairs)
    prim_meta = verify_primitives_deterministic(seen_pairs)
    print(f"CURRICULUM n_stages={n_st} subcall_overlap={prim_meta['subcall_trajectory_overlap']} held={len(HELD_PAIRS)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            use_kernels=False,
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
        ).to(device)

    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    total_params = sum(p.numel() for p in model.parameters())
    wrapped = inject_dual_anchor_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        max_cum_rank=args.max_cum_rank,
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"MODEL_PARAMS total={total_params:,} wrapped_layers={len(wrapped)} "
        f"trainable_lora={trainable_params:,} r={args.lora_r} max_cum_rank={args.max_cum_rank}",
        flush=True,
    )
    run.step(1, total_params=total_params, trainable_lora_params=trainable_params)

    # Strictly disjoint train-anchor vs held-out-test GSM8K + MMLU + MBPP benchmarks.
    bench = load_real_general_benchmarks(
        gsm8k_eval_n=args.gsm8k_eval,
        mmlu_eval_n=args.mmlu_eval,
        gsm8k_anchor_n=args.gsm8k_anchor,
        mmlu_anchor_n=args.mmlu_anchor,
        mbpp_eval_n=args.mbpp_eval,
        mbpp_anchor_n=args.mbpp_anchor,
        seed=args.bench_seed,
    )
    anchor_features = [
        tokenize_chat_with_assistant_mask(tokenizer, a["prompt"], a["completion"], max_length=320)
        for a in bench["anchor_pairs"]
    ]
    run.step(2, anchor_examples=len(anchor_features), leakage_overlap_removed=bench["leakage_overlap_removed"])

    # Pre-extract CPU-offloaded top-64+tail base teachers ONCE under mode='base' (zero 2nd model copy!).
    anchor_teachers = precompute_base_anchor_teachers(
        model, anchor_features, tokenizer.pad_token_id, device, top_k=64, batch_size=8
    )
    teacher_mb = round(sum(t.nbytes() for t in anchor_teachers) / (1024**2), 2)
    print(f"BASE_TEACHER_CACHE n={len(anchor_teachers)} ram_mb={teacher_mb}", flush=True)
    run.step(3, base_teacher_ram_mb=teacher_mb)

    # Zero-shot base check on HELD_PAIRS (scope_isolated 2-hop autoregressive sub-calls).
    set_adapter_mode(model, "base")
    base_held = evaluate_compositional_pairs(
        model, tokenizer, HELD_PAIRS, X_TEST, trace_mode="scope_isolated", device=device, batch_size=32
    )
    print(
        f"BASE_ZERO_SHOT s_held={base_held['accuracy']:.4f} step1={base_held['step1_accuracy']:.4f}",
        flush=True,
    )
    run.step(4, base_s_held=round(base_held["accuracy"], 4))

    # High-power base evaluation on real held-out GSM8K + MMLU + executable MBPP test sets.
    base_gsm8k = evaluate_gsm8k(model, tokenizer, bench["gsm8k_eval"], device=device)
    base_mmlu = evaluate_mmlu(model, tokenizer, bench["mmlu_eval"], device=device)
    base_mbpp = (
        evaluate_mbpp_executable(model, tokenizer, bench["mbpp_eval"], device=device)
        if bench.get("mbpp_eval")
        else None
    )
    mbpp_str = (
        f" mbpp_pass1={base_mbpp['accuracy']:.4f} ({base_mbpp['passed']}/{base_mbpp['total']})"
        if base_mbpp is not None
        else ""
    )
    print(
        f"BASE_GENERAL gsm8k={base_gsm8k['accuracy']:.4f} ({base_gsm8k['correct']}/{base_gsm8k['total']}) "
        f"mmlu={base_mmlu['accuracy']:.4f} ({base_mmlu['correct']}/{base_mmlu['total']}) "
        f"worst_mmlu_subj={base_mmlu['worst_subject']}({base_mmlu['worst_subject_acc']:.4f}){mbpp_str}",
        flush=True,
    )
    step5_m: dict[str, Any] = {
        "base_gsm8k_acc": round(base_gsm8k["accuracy"], 4),
        "base_mmlu_acc": round(base_mmlu["accuracy"], 4),
    }
    if base_mbpp is not None:
        step5_m["base_mbpp_pass1"] = round(base_mbpp["accuracy"], 4)
    run.step(5, **step5_m)

    arm_seed_results: dict[str, list[dict[str, Any]]] = {}
    arm_aggregates: dict[str, dict[str, Any]] = {}
    for arm_spec in args.arms:
        arm, arm_cap = parse_arm_spec(arm_spec, args.max_cum_rank)
        run.phase(arm_spec, total=n_st * len(args.seeds), unit="stages")
        per_seed_list: list[dict[str, Any]] = []
        for s_idx, run_seed in enumerate(args.seeds):
            def _on_stage(stage_num: int, st_info: dict[str, Any], _s_idx: int = s_idx, _seed: int = run_seed) -> None:
                global_st = _s_idx * n_st + stage_num
                print(
                    f"[{arm_spec} seed={_seed}] stage {stage_num:02d}/{n_st} ({st_info['pair']}) "
                    f"imm_acc={st_info['immediate_acc']:.4f} loss={st_info['mean_task_loss']:.4f} "
                    f"kl0={st_info['mean_base_kl']:.4f} klc={st_info['mean_ckpt_kl']:.4f} "
                    f"cum_r={st_info['cum_rank']} drop_E={st_info['dropped_energy_frac']:.5f} "
                    f"(worst_mod={st_info['dropped_energy_frac_worst_module']:.5f}, n_trunc={st_info['n_truncated_modules']}) "
                    f"t={st_info['elapsed_s']:.1f}s",
                    flush=True,
                )
                run.row(
                    "stage_progress",
                    arm=arm_spec,
                    dropped_energy_frac=st_info["dropped_energy_frac"],
                    cum_rank=st_info["cum_rank"],
                    seed=_seed,
                    stage=global_st,
                    pair=st_info["pair"],
                    imm_acc=st_info["immediate_acc"],
                    task_loss=st_info["mean_task_loss"],
                    base_kl=st_info["mean_base_kl"],
                    ckpt_kl=st_info["mean_ckpt_kl"],
                )
                run.step(global_st)

            # Strictly paired seed across all arms within each disjoint seed (no arm_idx offset!).
            res = run_dual_anchor_arm(
                arm=arm,
                model=model,
                tokenizer=tokenizer,
                anchor_features=anchor_features,
                anchor_teachers=anchor_teachers,
                gsm8k_eval=bench["gsm8k_eval"],
                mmlu_eval=bench["mmlu_eval"],
                base_gsm8k_res=base_gsm8k,
                base_mmlu_res=base_mmlu,
                device=device,
                mbpp_eval=bench.get("mbpp_eval"),
                base_mbpp_res=base_mbpp,
                seed=run_seed,
                steps_per_stage=args.steps_per_stage,
                batch_size=args.batch_size,
                anchor_batch_size=args.anchor_batch_size,
                lr=args.lr,
                eps_0=args.eps_0,
                eps_c=args.eps_c,
                spectrum_tau=args.spectrum_tau,
                spectrum_pen_weight=args.spectrum_weight,
                on_stage_done=_on_stage,
                seen_pairs=seen_pairs,
                max_cum_rank=arm_cap,
            )
            res["arm_spec"] = arm_spec
            per_seed_list.append(res)
            mbpp_arm_str = (
                f", mbpp={res['mbpp_pass1']:.4f}({res['g_ret_mbpp']:.4f} "
                f"[{res['paired_mbpp']['ci95_lo']:.4f},{res['paired_mbpp']['ci95_hi']:.4f}] "
                f"trunc={res.get('mbpp_truncated', 0)})"
                if "g_ret_mbpp" in res
                else ""
            )
            print(
                f"ARM_DONE {arm_spec} seed={run_seed} n_stages={n_st} cap={arm_cap} "
                f"cum_dropE={res['cum_dropped_energy_abs']:.4g} max_stage_dropE_frac={res['max_stage_dropped_energy_frac']:.5f} "
                f"S_seen_first12={res['s_seen_first12']:.4f} BWT_first12={res['bwt_first12']:+.4f} ({res['trace_mode']}): S_seen={res['s_seen']:.4f} "
                f"S_held={res['s_held']:.4f} (worst_pair={res['s_held_worst_pair']}:{res['s_held_worst_pair_acc']:.4f}) "
                f"BWT={res['bwt']:+.4f} (worst={res['bwt_worst_stage']:+.4f}) "
                f"G_ret={res['g_ret']:.4f} (min={res['g_ret_min']:.4f}) "
                f"[gsm8k={res['gsm8k_acc']:.4f}({res['g_ret_gsm8k']:.4f} "
                f"k={res['paired_gsm8k']['kept']}/l={res['paired_gsm8k']['lost']}/g={res['paired_gsm8k']['gained']} "
                f"trunc={res.get('gsm8k_truncated', 0)}), "
                f"mmlu={res['mmlu_acc']:.4f}({res['g_ret_mmlu']:.4f}){mbpp_arm_str}] "
                f"elapsed={res['elapsed_s']:.1f}s",
                flush=True,
            )

        arm_seed_results[arm_spec] = per_seed_list
        agg = {
            "n_seeds": len(per_seed_list),
            "s_seen": _mean_ci95([r["s_seen"] for r in per_seed_list]),
            "s_held": _mean_ci95([r["s_held"] for r in per_seed_list]),
            "s_held_worst_pair_min": min(r["s_held_worst_pair_acc"] for r in per_seed_list),
            "bwt": _mean_ci95([r["bwt"] for r in per_seed_list]),
            "bwt_worst_stage_min": min(r["bwt_worst_stage"] for r in per_seed_list),
            "g_ret": _mean_ci95([r["g_ret"] for r in per_seed_list]),
            "g_ret_min": min(r["g_ret_min"] for r in per_seed_list),
            "g_ret_gsm8k": _mean_ci95([r["g_ret_gsm8k"] for r in per_seed_list]),
            "g_ret_mmlu": _mean_ci95([r["g_ret_mmlu"] for r in per_seed_list]),
            "s_seen_first12": _mean_ci95([r["s_seen_first12"] for r in per_seed_list]),
            "bwt_first12": _mean_ci95([r["bwt_first12"] for r in per_seed_list]),
            "max_stage_dropped_energy_frac": max(r["max_stage_dropped_energy_frac"] for r in per_seed_list),
            "max_cum_rank": arm_cap,
            "n_stages": n_st,
        }
        if all("g_ret_mbpp" in r for r in per_seed_list):
            agg["g_ret_mbpp"] = _mean_ci95([r["g_ret_mbpp"] for r in per_seed_list])
        arm_aggregates[arm_spec] = agg
        run.row(
            "arm_summary",
            arm=arm_spec,
            s_seen=agg["s_seen"]["mean"],
            s_held=agg["s_held"]["mean"],
            s_held_worst=agg["s_held_worst_pair_min"],
            bwt=agg["bwt"]["mean"],
            bwt_worst=agg["bwt_worst_stage_min"],
            g_ret=agg["g_ret"]["mean"],
            g_ret_gsm8k=agg["g_ret_gsm8k"]["mean"],
            g_ret_mmlu=agg["g_ret_mmlu"]["mean"],
        )

    final_metrics: dict[str, Any] = {}
    short = {
        "slow_scope_isolated_dual": "dual",
        "slow_scope_isolated_spectrum": "spectrum",
        "slow_inlined_seq": "seq",
        "slow_root_dual_anchor": "root",
    }
    for spec, agg in arm_aggregates.items():
        base_arm, cap = parse_arm_spec(spec, args.max_cum_rank)
        tag = f"{short.get(base_arm, base_arm)}_c{cap}"
        final_metrics[f"s_held_{tag}"] = agg["s_held"]["mean"]
        final_metrics[f"bwt_{tag}"] = agg["bwt"]["mean"]
        final_metrics[f"g_ret_{tag}"] = agg["g_ret"]["mean"]
    if final_metrics:
        run.step(n_st * len(args.seeds), **final_metrics)
    run.flush()

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "model": args.model,
        "seeds": args.seeds,
        "hardware": {
            "device": str(device),
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "peak_vram_gb": peak_vram_gb,
            "dtype": str(dtype),
        },
        "config": {
            "steps_per_stage": args.steps_per_stage,
            "batch_size": args.batch_size,
            "anchor_batch_size": args.anchor_batch_size,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "max_cum_rank": args.max_cum_rank,
            "n_stages": n_st,
            "bench_seed": args.bench_seed,
            "arms": list(args.arms),
            "eps_0": args.eps_0,
            "eps_c": args.eps_c,
            "spectrum_tau": args.spectrum_tau,
            "spectrum_weight": args.spectrum_weight,
            "gsm8k_eval_n": len(bench["gsm8k_eval"]),
            "mmlu_eval_n": len(bench["mmlu_eval"]),
            "mbpp_eval_n": len(bench.get("mbpp_eval") or []),
            "anchor_n": len(anchor_features),
            "leakage_overlap_removed": bench["leakage_overlap_removed"],
        },
        "primitives": prim_meta,
        "base": {
            "s_held_zero_shot": round(base_held["accuracy"], 4),
            "gsm8k_acc": round(base_gsm8k["accuracy"], 4),
            "gsm8k_correct": base_gsm8k["correct"],
            "gsm8k_total": base_gsm8k["total"],
            "gsm8k_truncated": base_gsm8k.get("truncated", 0),
            "mmlu_acc": round(base_mmlu["accuracy"], 4),
            "mmlu_correct": base_mmlu["correct"],
            "mmlu_total": base_mmlu["total"],
            "mbpp_pass1": (round(base_mbpp["accuracy"], 4) if base_mbpp is not None else None),
            "mbpp_passed": (base_mbpp["passed"] if base_mbpp is not None else None),
            "mbpp_total": (base_mbpp["total"] if base_mbpp is not None else None),
            "mbpp_truncated": (base_mbpp.get("truncated", 0) if base_mbpp is not None else None),
            "mmlu_per_subject": {k: round(v, 4) for k, v in base_mmlu["per_subject"].items()},
        },
        "arm_aggregates": arm_aggregates,
        "arm_seeds": arm_seed_results,
        "elapsed_s": elapsed_s,
    }
    os.makedirs("results", exist_ok=True)
    out_path = Path("results/lane_b_coder_lora.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LANE_B_CODER_SUMMARY ===", flush=True)
    print(f"Model: {args.model} | Seeds: {args.seeds} | GPU: {gpu_name} | PeakVRAM: {peak_vram_gb}GB | Elapsed: {elapsed_s}s", flush=True)
    print(
        f"Base: S_held_0shot={payload['base']['s_held_zero_shot']:.4f} | "
        f"GSM8K={payload['base']['gsm8k_acc']:.4f} ({payload['base']['gsm8k_correct']}/{payload['base']['gsm8k_total']}, trunc={payload['base']['gsm8k_truncated']}) | "
        f"MMLU={payload['base']['mmlu_acc']:.4f} ({payload['base']['mmlu_correct']}/{payload['base']['mmlu_total']}) | "
        f"MBPP={payload['base']['mbpp_pass1']} ({payload['base']['mbpp_passed']}/{payload['base']['mbpp_total']}, trunc={payload['base']['mbpp_truncated']})",
        flush=True,
    )
    for arm, agg in arm_aggregates.items():
        print(
            f"  {arm:30s}: S_seen={agg['s_seen']['mean']:.4f} "
            f"S_held={agg['s_held']['mean']:.4f} [{agg['s_held']['ci95_lo']:.4f},{agg['s_held']['ci95_hi']:.4f}] (worst_seed={agg['s_held']['min']:.4f}, worst_pair={agg['s_held_worst_pair_min']:.4f}) "
            f"BWT={agg['bwt']['mean']:+.4f} (worst_seed={agg['bwt']['min']:+.4f}) "
            f"G_ret={agg['g_ret']['mean']:.4f} (min_pillar={agg['g_ret_min']:.4f})",
            flush=True,
        )
    print("=== LANE_B_CODER_JSON_START ===", flush=True)
    print(json.dumps(payload, separators=(",", ":")), flush=True)
    print("=== LANE_B_CODER_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
