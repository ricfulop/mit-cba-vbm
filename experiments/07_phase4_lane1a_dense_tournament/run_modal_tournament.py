#!/usr/bin/env python3
"""Modal 1x B200 Runner for Phase 4 Lane 1A: 48-Stage x 6-Arm Qwen/Qwen3.8-27B Tournament.

Runs one or more tournament arms sequentially on a single loaded Qwen/Qwen3.8-27B BF16 model
(attn_implementation="eager" per dafe3715 6-way Blackwell SDPA proof), builds @whir's s48
curriculum deterministically (asserting exact stream_sha256 & 0/N audit violations), evaluates
a matched HF BF16 base 3-pillar retention panel (GSM8K-300, MMLU-240, MBPP-60, pinned 40-char
HF dataset SHAs) once on mode="base", and computes fail-closed 10,000-draw paired G_ret for
every arm alongside stage trajectories (1, 6, 12, 24, 36, 48), Stage 5+45 long-gap compositions,
scheduled anchor refreshes (16, 32, 48), cross-epoch rollback audits (12, 30), and W_serve speed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
STAGE0_LIB = ROOT / "experiments" / "07_phase4_gigalean" / "lib"
LANE1A_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(STAGE0_LIB), str(LANE1A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name: str) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self

    orx = _Off()

from clm.general_anchor import load_disjoint_general_anchor_pairs
from clm.hybrid_slow_loop import DualAnchorLoRALinear, load_qwen35_bf16, set_adapter_mode
from clm.retention_panel import (
    extract_mmlu_letter,
    load_retention_panel,
    pair_retention_against_base,
    score_gsm8k,
    score_mbpp_isolated,
)
from python_api_suite import STREAMS, audit_stream, build_stream  # type: ignore[import-not-found]
from tournament_engine import (  # type: ignore[import-not-found]
    ALL_ARMS,
    ARM_SPECS,
    TournamentConfig,
    batched_greedy_generate,
    run_tournament_arm,
)

EXPECTED_S48_SHA256 = "df5a4da1d569a65caefd4c4e246bd71f1cabea798c0bc2462786054fe0496a00"
MODEL_ID = "Qwen/Qwen3.8-27B"


def _ensure_datasets_safe() -> None:
    try:
        import datasets  # noqa: F401
        return
    except Exception:
        pass
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--system", "datasets==5.2.0", "pandas==3.1.2"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--upgrade-strategy", "only-if-needed", "datasets==5.2.0", "pandas==3.1.2"]
    subprocess.check_call(cmd)


def _ensure_fla_safe() -> dict[str, Any]:
    """Install and verify flash-linear-attention before importing transformers (per @whir 2d45f6cf PASS)."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    t0 = time.perf_counter()
    pip_rc = 0
    try:
        import fla  # noqa: F401
    except Exception:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            res = subprocess.run(cmd + ["--break-system-packages"], capture_output=True, text=True)
        pip_rc = res.returncode
        if pip_rc != 0:
            raise RuntimeError(f"flash-linear-attention install failed (rc={pip_rc}): {res.stderr[-500:]}")
        import fla  # noqa: F401
    import importlib.metadata as md
    from transformers.utils import is_flash_linear_attention_available

    hf_ok = bool(is_flash_linear_attention_available())
    if not hf_ok:
        raise RuntimeError("flash-linear-attention installed/imported, but transformers.utils.is_flash_linear_attention_available() is False")
    info = {
        "enabled": True,
        "pip_rc": pip_rc,
        "version": md.version("flash-linear-attention"),
        "hf_detected": hf_ok,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    print("FLA_STATUS " + json.dumps(info, sort_keys=True), flush=True)
    return info


def validate_base_retention_cache(
    loaded_doc: dict[str, Any],
    *,
    expected_panel_sha256: str,
    expected_model_id: str,
    expected_batch_size: int,
    expected_attn_impl: str = "eager",
    expected_gsm8k_max_new: int = 512,
    expected_mmlu_max_new: int = 16,
    expected_mbpp_max_new: int = 512,
    expected_deltanet_backend: str = "torch_ref",
    expected_use_hub_kernels: str = "NO",
    expected_content_sha256: str | None = None,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of cached matched HF base retention bits (per @caret #16266 & @boop #16279)."""
    base_ret = loaded_doc.get("result", loaded_doc)
    got_sha = (base_ret.get("panel") or {}).get("panel_sha256") or base_ret.get("panel_sha256")
    if got_sha != expected_panel_sha256:
        raise ValueError(f"Base retention cache panel_sha256 mismatch: {got_sha!r} != {expected_panel_sha256!r}")
    meta = base_ret.get("eval_meta") or loaded_doc.get("eval_meta")
    if not isinstance(meta, dict):
        raise ValueError("Base retention cache missing required 'eval_meta' key (model_id, batch_size, max_new_tokens, attn_implementation)")
    expected_meta = {
        "model_id": expected_model_id,
        "batch_size": expected_batch_size,
        "attn_implementation": expected_attn_impl,
        "gsm8k_max_new_tokens": expected_gsm8k_max_new,
        "mmlu_max_new_tokens": expected_mmlu_max_new,
        "mbpp_max_new_tokens": expected_mbpp_max_new,
    }
    for k, exp_v in expected_meta.items():
        if meta.get(k) != exp_v:
            raise ValueError(f"Base retention cache eval_meta[{k!r}] mismatch: {meta.get(k)!r} != {exp_v!r}")
    got_dn = meta.get("deltanet_backend", "torch_ref")
    if got_dn != expected_deltanet_backend:
        raise ValueError(f"Base retention cache eval_meta['deltanet_backend'] mismatch: {got_dn!r} != {expected_deltanet_backend!r}")
    got_hub = meta.get("use_hub_kernels")
    if got_hub != expected_use_hub_kernels:
        raise ValueError(f"Base retention cache eval_meta['use_hub_kernels'] mismatch: {got_hub!r} != {expected_use_hub_kernels!r}")
    if expected_content_sha256 is not None:
        got_csha = meta.get("content_sha256")
        if not got_csha or got_csha != expected_content_sha256:
            raise ValueError(
                f"Base retention cache eval_meta['content_sha256'] missing or mismatch: "
                f"{got_csha!r} != {expected_content_sha256!r}"
            )
    counts = expected_counts or {"gsm8k": 300, "mmlu": 240, "mbpp": 60}
    for pillar, exp_n in counts.items():
        p_obj = base_ret.get(pillar)
        bits = p_obj.get("bits") if isinstance(p_obj, dict) else None
        if not isinstance(bits, str) or len(bits) != exp_n:
            raise ValueError(
                f"Base retention cache {pillar}.bits missing or wrong length: "
                f"got {len(bits) if isinstance(bits, str) else None} != expected {exp_n}"
            )
        if any(c not in ("0", "1") for c in bits):
            raise ValueError(f"Base retention cache {pillar}.bits contains non-binary character(s)")
    return base_ret


def _eval_3pillar_hf(
    model: Any,
    tokenizer: Any,
    panel: dict[str, Any],
    device: torch.device,
    *,
    batch_size: int = 128,
    tag: str = "base",
    model_id: str = MODEL_ID,
    attn_implementation: str = "eager",
    deltanet_backend: str = "torch_ref",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()

    tg = time.perf_counter()
    gsm_outs, gsm_trunc = batched_greedy_generate(
        model,
        tokenizer,
        [x["prompt"] for x in panel["gsm8k"]],
        device,
        max_new_tokens=512,
        batch_size=batch_size,
        progress_tag=f"{tag}_gsm8k",
    )
    gsm_bits = [int(score_gsm8k(txt, x["gold"])) for txt, x in zip(gsm_outs, panel["gsm8k"], strict=True)]
    print(
        f"RETENTION_PILLAR tag={tag} pillar=gsm8k n={len(gsm_bits)} acc={sum(gsm_bits)/max(len(gsm_bits),1):.4f} "
        f"trunc={gsm_trunc} batch_size={batch_size} wall_s={time.perf_counter()-tg:.2f}",
        flush=True,
    )

    tm = time.perf_counter()
    mmlu_outs, mmlu_trunc = batched_greedy_generate(
        model,
        tokenizer,
        [x["prompt"] for x in panel["mmlu"]],
        device,
        max_new_tokens=16,
        batch_size=batch_size,
        progress_tag=f"{tag}_mmlu",
    )
    mmlu_bits = [int(extract_mmlu_letter(txt) == x["gold"]) for txt, x in zip(mmlu_outs, panel["mmlu"], strict=True)]
    print(
        f"RETENTION_PILLAR tag={tag} pillar=mmlu n={len(mmlu_bits)} acc={sum(mmlu_bits)/max(len(mmlu_bits),1):.4f} "
        f"trunc={mmlu_trunc} batch_size={batch_size} wall_s={time.perf_counter()-tm:.2f}",
        flush=True,
    )

    tb = time.perf_counter()
    mbpp_outs, mbpp_trunc = batched_greedy_generate(
        model,
        tokenizer,
        [x["prompt"] for x in panel["mbpp"]],
        device,
        max_new_tokens=512,
        batch_size=batch_size,
        progress_tag=f"{tag}_mbpp",
    )
    mbpp_bits = [
        int(score_mbpp_isolated(txt, x["test_list"], x["test_imports"])[0])
        for txt, x in zip(mbpp_outs, panel["mbpp"], strict=True)
    ]
    print(
        f"RETENTION_PILLAR tag={tag} pillar=mbpp n={len(mbpp_bits)} pass1={sum(mbpp_bits)/max(len(mbpp_bits),1):.4f} "
        f"trunc={mbpp_trunc} batch_size={batch_size} wall_s={time.perf_counter()-tb:.2f}",
        flush=True,
    )

    return {
        "panel_sha256": panel["panel_sha256"],
        "eval_meta": {
            "model_id": model_id,
            "batch_size": batch_size,
            "attn_implementation": attn_implementation,
            "deltanet_backend": deltanet_backend,
            "use_hub_kernels": os.environ.get("USE_HUB_KERNELS", "NO"),
            "content_sha256": panel.get("content_sha256"),
            "gsm8k_max_new_tokens": 512,
            "mmlu_max_new_tokens": 16,
            "mbpp_max_new_tokens": 512,
        },
        "gsm8k": {
            "n": len(gsm_bits),
            "correct": sum(gsm_bits),
            "acc": round(sum(gsm_bits) / max(len(gsm_bits), 1), 4),
            "truncated": gsm_trunc,
            "bits": "".join(str(b) for b in gsm_bits),
        },
        "mmlu": {
            "n": len(mmlu_bits),
            "correct": sum(mmlu_bits),
            "acc": round(sum(mmlu_bits) / max(len(mmlu_bits), 1), 4),
            "truncated": mmlu_trunc,
            "bits": "".join(str(b) for b in mmlu_bits),
        },
        "mbpp": {
            "n": len(mbpp_bits),
            "passed": sum(mbpp_bits),
            "pass1": round(sum(mbpp_bits) / max(len(mbpp_bits), 1), 4),
            "truncated": mbpp_trunc,
            "bits": "".join(str(b) for b in mbpp_bits),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Modal 1x B200 Lane 1A 48-Stage Tournament Runner")
    parser.add_argument("--arms", default="full_vbm,seq_lora", help="Comma-separated list of arms to run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps-per-stage", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-stages", type=int, default=0, help="If >0, cap tournament to first N stages (for fast Stage-1 calibration)")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--retention-batch-size", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=224)
    parser.add_argument("--gsm8k-n", type=int, default=300)
    parser.add_argument("--mmlu-n", type=int, default=240)
    parser.add_argument("--mbpp-n", type=int, default=60)
    parser.add_argument("--base-retention-json", type=Path, default=None, help="Precomputed matched HF BF16 base retention JSON (skips redundant base eval)")
    parser.add_argument("--min-stage1-direct-acc", type=float, default=0.0, help="Fail-fast bar on trainable arm Stage-1 direct_acc (e.g. 0.30)")
    parser.add_argument("--install-fla", action="store_true", help="Install & verify flash-linear-attention before loading Qwen3.8-27B (2.35x-7.71x GDN speedup per 2d45f6cf)")
    parser.add_argument("--dual-wserve-ckpt-retention", action="store_true", help="On full_vbm, evaluate Stage-48 retention on BOTH BF16 W_serve and fp32-bank ckpt to isolate BF16 merge vs rank-192 rebuild effects")
    parser.add_argument("--skip-arm-retention", action="store_true", help="Still compute/cache base retention if needed, but skip per-arm end retention")
    parser.add_argument("--skip-retention", action="store_true")
    args = parser.parse_args()

    os.environ["USE_HUB_KERNELS"] = "NO"
    fla_info = _ensure_fla_safe() if args.install_fla else {"enabled": False}
    deltanet_backend = "fla" if args.install_fla else "torch_ref"

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {ALL_ARMS}")

    t0 = time.perf_counter()
    orx.plan([
        {"phase": "setup_and_model_load", "of": 2, "unit": "steps"},
        {"phase": "base_retention_hf", "of": 1, "unit": "panels"},
        {"phase": "tournament_arms", "of": len(arms), "unit": "arms"},
    ])
    run = orx.progress(total=2, unit="steps", phase="setup_and_model_load", interval=0.0)

    # 1. Build & certify s48 stream + install datasets/pandas if needed
    s48 = build_stream("s48", **STREAMS["s48"])
    s48_sha = hashlib.sha256(json.dumps(s48, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if s48_sha != EXPECTED_S48_SHA256:
        raise RuntimeError(f"s48 stream_sha256 mismatch: got {s48_sha} != expected {EXPECTED_S48_SHA256}")
    aud = audit_stream(s48)
    viol = {k: v for k, v in aud.items() if "violation" in k or "mismatch" in k}
    if any(v != 0 for v in viol.values()):
        raise RuntimeError(f"s48 audit violations: {viol}")

    if not args.skip_retention:
        _ensure_datasets_safe()
        panel = load_retention_panel(gsm8k_n=args.gsm8k_n, mmlu_n=args.mmlu_n, mbpp_n=args.mbpp_n, seed=42)
    else:
        panel = None

    general_anchor_pairs: list[tuple[str, str]] | None = None
    general_anchor_meta: dict[str, Any] | None = None
    if any(ARM_SPECS[a].decouple_general_kl for a in arms):
        _ensure_datasets_safe()
        general_anchor_pairs, general_anchor_meta = load_disjoint_general_anchor_pairs(
            retention_panel=panel, seed=args.seed, gsm8k_n=6, mmlu_n=6, mbpp_n=4
        )
        print("GENERAL_ANCHOR_CACHE " + json.dumps(general_anchor_meta, sort_keys=True), flush=True)
    run.step(1)

    # 2. Load Qwen/Qwen3.8-27B in BF16 with eager attention (proven 0/496 NaNs on Blackwell CUDA 13.0 in dafe3715)
    device = torch.device("cuda:0")
    t_load = time.perf_counter()
    model, tokenizer, loader_used = load_qwen35_bf16(MODEL_ID, device="cuda:0", attn_implementation="eager")
    load_s = round(time.perf_counter() - t_load, 2)
    run.step(2, load_s=load_s)

    # 3. Matched HF BF16 Base 3-Pillar Retention Baseline (reuses precomputed pinned-SHA JSON if provided)
    run.phase("base_retention_hf", total=1, unit="panels")
    base_ret: dict[str, Any] | None = None
    if panel is not None:
        if args.base_retention_json and args.base_retention_json.exists():
            loaded_base = json.loads(args.base_retention_json.read_text(encoding="utf-8"))
            base_ret = validate_base_retention_cache(
                loaded_base,
                expected_panel_sha256=panel["panel_sha256"],
                expected_model_id=MODEL_ID,
                expected_batch_size=args.retention_batch_size,
                expected_attn_impl="eager",
                expected_gsm8k_max_new=512,
                expected_mmlu_max_new=16,
                expected_mbpp_max_new=512,
                expected_deltanet_backend=deltanet_backend,
                expected_content_sha256=panel.get("content_sha256"),
                expected_counts={
                    "gsm8k": len(panel["gsm8k"]),
                    "mmlu": len(panel["mmlu"]),
                    "mbpp": len(panel["mbpp"]),
                },
            )
            print(
                "BASE_RETENTION_HF_CACHED "
                + json.dumps({
                    "panel_sha256": panel["panel_sha256"],
                    "eval_meta": base_ret.get("eval_meta"),
                    "source": str(args.base_retention_json),
                }),
                flush=True,
            )
        else:
            base_ret = _eval_3pillar_hf(
                model,
                tokenizer,
                panel,
                device,
                batch_size=args.retention_batch_size,
                tag="base",
                deltanet_backend=deltanet_backend,
            )
            print(
                "BASE_RETENTION_HF "
                + json.dumps({
                    "panel_sha256": base_ret["panel_sha256"],
                    "gsm8k_acc": base_ret["gsm8k"]["acc"],
                    "mmlu_acc": base_ret["mmlu"]["acc"],
                    "mbpp_pass1": base_ret["mbpp"]["pass1"],
                    "wall_s": base_ret["wall_s"],
                }),
                flush=True,
            )
            print("=== BASE_RETENTION_HF_BITS_START ===", flush=True)
            print(json.dumps(base_ret, separators=(",", ":")), flush=True)
            print("=== BASE_RETENTION_HF_BITS_END ===", flush=True)
    run.step(1)

    # 4. Run each requested 48-stage arm on this hot loaded model
    run.phase("tournament_arms", total=len(arms), unit="arms")
    arm_summaries: dict[str, Any] = {}
    for arm_idx, arm_id in enumerate(arms, start=1):
        # Re-enable activation checkpointing before trainable arms
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        def _ret_hook(m: Any, tok: Any, dev: torch.device, _arm: str = arm_id) -> dict[str, Any]:
            assert panel is not None and base_ret is not None
            arm_r = _eval_3pillar_hf(
                m,
                tok,
                panel,
                dev,
                batch_size=args.retention_batch_size,
                tag=_arm,
                deltanet_backend=deltanet_backend,
            )
            paired = pair_retention_against_base(
                base_ret,
                arm_panel_sha256=arm_r["panel_sha256"],
                gsm8k_bits=[int(c) for c in arm_r["gsm8k"]["bits"]],
                mmlu_bits=[int(c) for c in arm_r["mmlu"]["bits"]],
                mbpp_bits=[int(c) for c in arm_r["mbpp"]["bits"]],
                n_draws=10000,
            )
            base_gsm_trunc = int((base_ret.get("gsm8k") or {}).get("truncated", 0))
            base_mbpp_trunc = int((base_ret.get("mbpp") or {}).get("truncated", 0))
            gsm_n = max(int(arm_r["gsm8k"]["n"]), 1)
            mmlu_n = max(int(arm_r["mmlu"]["n"]), 1)
            mbpp_n = max(int(arm_r["mbpp"]["n"]), 1)
            return {
                "panel_sha256": arm_r["panel_sha256"],
                "gsm8k_acc": arm_r["gsm8k"]["acc"],
                "gsm8k_truncated": arm_r["gsm8k"]["truncated"],
                "gsm8k_trunc_rate": round(arm_r["gsm8k"]["truncated"] / gsm_n, 4),
                "gsm8k_trunc_delta_vs_base": int(arm_r["gsm8k"]["truncated"]) - base_gsm_trunc,
                "mmlu_acc": arm_r["mmlu"]["acc"],
                "mmlu_truncated": arm_r["mmlu"]["truncated"],
                "mmlu_trunc_rate": round(arm_r["mmlu"]["truncated"] / mmlu_n, 4),
                "mbpp_pass1": arm_r["mbpp"]["pass1"],
                "mbpp_truncated": arm_r["mbpp"]["truncated"],
                "mbpp_trunc_rate": round(arm_r["mbpp"]["truncated"] / mbpp_n, 4),
                "mbpp_trunc_delta_vs_base": int(arm_r["mbpp"]["truncated"]) - base_mbpp_trunc,
                "paired_gsm8k": paired["paired_gsm8k"],
                "paired_mmlu": paired["paired_mmlu"],
                "paired_mbpp": paired["paired_mbpp"],
                "g_ret_mean3": round(
                    (paired["paired_gsm8k"]["g_ret"] + paired["paired_mmlu"]["g_ret"] + paired["paired_mbpp"]["g_ret"]) / 3.0,
                    4,
                ),
                "wall_s": arm_r["wall_s"],
            }

        def _stage_cb(st: int, row: dict[str, Any], _arm: str = arm_id) -> None:
            print(f"STAGE_EVAL arm={_arm} stage={st} " + json.dumps(row, sort_keys=True), flush=True)
            if (
                st == 1
                and args.min_stage1_direct_acc > 0.0
                and ARM_SPECS[_arm].train_weights
                and float(row.get("direct_acc") or 0.0) < args.min_stage1_direct_acc
            ):
                raise RuntimeError(
                    f"Stage-1 learnability fail-fast triggered on arm={_arm}: "
                    f"direct_acc={row.get('direct_acc')} < min_stage1_direct_acc={args.min_stage1_direct_acc}"
                )

        run_arm_ret = (panel is not None) and (not args.skip_arm_retention)
        cfg = TournamentConfig(
            model_id=MODEL_ID,
            arm_id=arm_id,
            seed=args.seed,
            steps_per_stage=args.steps_per_stage,
            lr=args.lr,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            max_stages=args.max_stages if args.max_stages > 0 else None,
            run_retention_eval=run_arm_ret,
            dual_wserve_ckpt_retention=bool(args.dual_wserve_ckpt_retention),
        )
        res = run_tournament_arm(
            model,
            tokenizer,
            s48,
            cfg,
            device=device,
            retention_eval_fn=_ret_hook if run_arm_ret else None,
            progress_cb=_stage_cb,
            general_anchor_pairs=general_anchor_pairs,
            general_anchor_meta=general_anchor_meta,
            retention_panel=panel,
        )
        arm_summaries[arm_id] = res
        print(f"ARM_COMPLETE arm={arm_id} " + json.dumps({
            "final_eval": res["final_eval"],
            "holdout_direct_acc": res["holdout_direct_acc"],
            "rollback_audits": res["rollback_audits"],
            "w_serve_report": res["w_serve_report"],
            "routing_report": res.get("routing_report"),
            "general_anchor_meta": res.get("general_anchor_meta"),
            "retention_report": res["retention_report"],
            "retention_ckpt_report": res.get("retention_ckpt_report"),
            "wall_seconds": res["wall_seconds"],
        }, sort_keys=True), flush=True)

        fe = res["final_eval"]
        metrics: dict[str, float] = {
            f"{arm_id}_direct_acc": float(fe.get("direct_acc") or 0.0),
            f"{arm_id}_final_acc": float(fe.get("final_acc") or 0.0),
            f"{arm_id}_bwt": float(fe.get("bwt_direct") or 0.0),
        }
        if fe.get("long_gap_direct_acc") is not None:
            metrics[f"{arm_id}_long_gap_direct"] = float(fe["long_gap_direct_acc"])
        if res.get("retention_report"):
            metrics[f"{arm_id}_g_ret_mean3"] = float(res["retention_report"]["g_ret_mean3"])
            metrics[f"{arm_id}_gsm8k_trunc_rate"] = float(res["retention_report"]["gsm8k_trunc_rate"])
        run.step(arm_idx, **metrics)

    # Strip long bitstrings from top-level summary so stdout JSON stays well under 32 KiB
    base_ret_compact = None
    if base_ret is not None:
        base_ret_compact = {
            "panel_sha256": base_ret["panel_sha256"],
            "gsm8k_acc": base_ret["gsm8k"]["acc"],
            "mmlu_acc": base_ret["mmlu"]["acc"],
            "mbpp_pass1": base_ret["mbpp"]["pass1"],
            "wall_s": base_ret["wall_s"],
        }

    summary = {
        "model_id": MODEL_ID,
        "loader_used": loader_used,
        "attn_implementation": "eager",
        "deltanet_backend": deltanet_backend,
        "fla_status": fla_info,
        "stream": "s48",
        "stream_sha256": s48_sha,
        "seed": args.seed,
        "steps_per_stage": args.steps_per_stage,
        "lr": args.lr,
        "arms": arms,
        "load_s": load_s,
        "base_retention_hf": base_ret_compact,
        "results": arm_summaries,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "status": "ok",
    }

    print("=== LANE1A_TOURNAMENT_SUMMARY_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== LANE1A_TOURNAMENT_SUMMARY_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
