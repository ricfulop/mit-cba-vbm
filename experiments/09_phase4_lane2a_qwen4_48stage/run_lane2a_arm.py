#!/usr/bin/env python3
"""Lane 2A: one 48-stage selective-MoE ablation arm on real Qwen4-35B-A3B (Modal 1x B200).

Thin wrapper over @thrum's hardened stress100 runner (d466d5c), changing exactly three things:
  1. stream: the deterministic Stage 0 `s48` Python suite (committed byte-exact under ./stage0_suite/s48),
     with the five s48 calibration drops from d62b3ea5 as the scoring-only denominator filter;
  2. targets: @brace's arm manifest (ff16087) — S1 = full-attn QSA + Gated DeltaNet linears,
     S2 = S1 + shared-expert linears — injected through the same AnchorRefreshLoRALinear bank, with
     the injector/manifest equality check and the protected-param (PLE/router/routed-expert/MTP) freeze audit;
  3. continual method fixed to `arm_full_vbm_anchor_refresh` so S1 vs S2 isolates the target set.
Accuracy is scored by the runner's HF evaluator on the fp32-bank active path (never BF16 W_serve; #16534).

Env: LANE2A_ARM=S1|S2 (required), LANE2A_STEPS_PER_STAGE (16), LANE2A_SEED (42), LANE2A_MAX_STAGES (48),
LANE2A_STOP_AFTER_STAGE (0 = all; breaks the loop, schedule stays at n_stages).
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STRESS100 = ROOT / "experiments" / "08_phase4_lane2_stress100"
for _p in (str(ROOT), str(STRESS100), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stress100_driver as D  # noqa: E402

S48_CALIBRATION_DROP_IDS = (  # d62b3ea5 receipt (artifacts/phase4-lane2-qwen4-bringup-receipt.json)
    "s48/jetty_fee_s48s002c",
    "s48/kestrel_dedupe_s48s030b",
    "s48/quarry_slug_s48s034d",
    "s48/sextant_slug_s48s001a",
    "s48/vaultkit_fee_s48s028c",
)
ARM_FAMILIES = {"S1": ("self_attn", "linear_attn"), "S2": ("self_attn", "linear_attn", "shared_expert"),
                "S3": ("self_attn", "linear_attn", "shared_expert")}  # S3 = S2 linears + fused routed-expert LoRA
PLE_LAYERS = 1
PLE_MIN_NUMEL = 20.4e9  # real Qwen4-35B-A3B loaded PLE: 20,501,487,616 (11186473)
ARM_EXPECTED_WRAPPED = {"S1": 190, "S2": 310, "S3": 310}  # @brace ff16087 CPU fixture; S2 == ea1f482c real count


def stage_dir_for_loader() -> Path:
    """`load_s100_stream(d)` reads `d/s100/*`; stage the committed s48 files there byte-for-byte."""
    tmp = Path(tempfile.mkdtemp(prefix="lane2a_s48_"))
    shutil.copytree(HERE / "stage0_suite" / "s48", tmp / "s100")
    return tmp


def install_arm_injector(arm: str) -> None:
    import arm_targets as T

    orig = D.inject_qwen4_selective_shared_moe

    @functools.wraps(orig)
    def inject_arm(model, *, r: int = 16, max_cum_rank: int = 192, lora_alpha: float | None = None, **extra):
        if extra:  # never silently drop a driver kwarg (the pre-#16780 wrapper would have dropped lora_alpha)
            raise TypeError(f"Lane 2A inject_arm: unhandled driver kwargs {sorted(extra)}")
        # HF's qwen4 conversion concatenates the checkpoint's 128 `ple_embedding.ngram_embedding.shard_*`
        # tensors into one weight at load (Concatenate(dim=0)), so the shard-inventory check cannot apply to a
        # loaded CausalLM (7d3326a3). Check the loaded layout instead: one PLE layer, >= 20.4B params, all frozen.
        plan = T.resolve_arm_targets(model, arm, expected_ple_shards=None, expected_ple_layers=None)
        ple = [(n, p) for n, p in model.named_parameters() if ".ple." in n.lower()]
        ple_layers = {int(m.group(1)) for n, _ in ple if (m := re.search(r"(?:^|\.)layers\.(\d+)\.ple\.", n))}
        ple_numel = sum(p.numel() for _, p in ple)
        if len(ple_layers) != PLE_LAYERS or ple_numel < PLE_MIN_NUMEL:
            raise RuntimeError(f"Lane 2A: loaded PLE layout unexpected: layers={sorted(ple_layers)} numel={ple_numel}")
        if arm == "S3":  # @brace af8ec95: S2 linears via `orig` + all-256 fused routed-expert banks (r 4, cap 32)
            out = T.inject_arm(model, "S3", rank=r, max_cum_rank=max_cum_rank, lora_alpha=lora_alpha,
                               base_linear_injector=orig)
            plan_linears = tuple(out["plan"]["linear_modules"]) if isinstance(out.get("plan"), dict) else plan.linear_modules
            if tuple(sorted(plan_linears)) != plan.linear_modules:
                raise RuntimeError("Lane 2A S3: arm_targets plan differs from resolve_arm_targets(S3)")
        else:
            out = orig(model, r=r, max_cum_rank=max_cum_rank, lora_alpha=lora_alpha, target_tokens=plan.linear_tokens,
                       require_families=ARM_FAMILIES[arm], strict_all_tokens=True)
        scales = {round(float(m.scale), 6) for m in model.modules() if isinstance(m, D.AnchorRefreshLoRALinear)}
        want = round(float(lora_alpha) / (max(1, r) ** 0.5), 6) if lora_alpha is not None else None
        if want is None or scales != {want}:
            raise RuntimeError(f"Lane 2A {arm}: LoRA scale {sorted(scales)} != rsLoRA {want} (lora_alpha={lora_alpha}, r={r}; #16780)")
        out["lane2a_lora_scale"] = want
        actual = tuple(sorted(out["wrapped"]))
        if actual != plan.linear_modules:
            raise RuntimeError(f"Lane 2A {arm} injector/manifest mismatch: "
                               f"missing={sorted(set(plan.linear_modules) - set(actual))[:8]} "
                               f"unexpected={sorted(set(actual) - set(plan.linear_modules))[:8]}")
        if len(actual) != ARM_EXPECTED_WRAPPED[arm]:
            raise RuntimeError(f"Lane 2A {arm}: wrapped {len(actual)} != expected {ARM_EXPECTED_WRAPPED[arm]}")
        if any(n.startswith("mtp.") or ".mtp." in n for n in actual):
            raise RuntimeError("Lane 2A: MTP-block linear wrapped (the 11th self_attn must stay frozen)")
        out["lane2a_arm"] = arm
        out["lane2a_protected_frozen"] = T.assert_qwen4_protected_frozen(model, allow_routed_expert_lora=(arm == "S3"))
        if arm == "S3":
            fused = [m for m in model.modules() if isinstance(m, D.AnchorRefreshFusedExperts)]
            e_scales = {round(float(b.scale), 6) for m in fused for b in (m.gate_up_lora, m.down_lora)}
            out["lane2a_routed_expert_banks"] = {"n_modules": len(fused), "n_banks": 2 * len(fused),  # gate_up + down
                                                 "scales": sorted(e_scales)}
        out["lane2a_ple"] = {"layers": sorted(ple_layers), "numel": ple_numel}
        print(f"LANE2A_INJECT arm={arm} wrapped={len(actual)} scale={want} ple={out['lane2a_ple']} families={out.get('matched_by_family')} experts={out.get('lane2a_routed_expert_banks')} "
              f"protected={out['lane2a_protected_frozen']}", flush=True)
        return out

    D.inject_qwen4_selective_shared_moe = inject_arm


_FENCED = re.compile(r"```(?:python)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def prefer_fn_block(raw_text: str, fn_name: str) -> str:
    """@tilde #16716: when a completion has several fenced blocks (closing fence then a second block, or a usage
    example after the function), keep the one that defines `fn_name`; otherwise leave the text to b891558's
    extract_python_code unchanged."""
    t = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
    pat = re.compile(rf"\bdef\s+{re.escape(fn_name)}\s*\(")
    for blk in _FENCED.findall(t):
        if pat.search(blk):
            return "```python\n" + blk.strip() + "\n```"
    head = t.split("```", 1)[0]
    if "```" in t and pat.search(head):
        return head  # closing-only completion (prompt opened the fence), whatever follows
    return raw_text or ""


def install_completion_scorer(R) -> None:
    """Keep b891558's hardened extractor; add def-<fn_name> block preference, a fail-closed scorer self-test on
    the s48 references in 7 completion shapes, and 2 logged eval samples per eval stage."""
    import json

    base_score = R.score_python_candidate_isolated

    def score_pref(code_text, fn_name, eval_cases, **kw):
        return base_score(prefer_fn_block(code_text, fn_name), fn_name, eval_cases, **kw)

    skills = [json.loads(ln) for ln in (HERE / "stage0_suite" / "s48" / "skills.jsonl").read_text().splitlines() if ln.strip()]
    probe = skills[:24]
    shapes = {
        "plain": lambda b, f: b + "\n",
        "close_fence_prose": lambda b, f: b + "\n```\n\nThis follows the contract.",
        "full_fence": lambda b, f: "```python\n" + b + "\n```\n",
        "think_prefix": lambda b, f: "<think>\nplan\n</think>\n\n```python\n" + b + "\n```",
        "close_then_second_block": lambda b, f: b + "\n```\n\nUsage:\n```python\nprint(" + f + "('x'))\n```",
        "usage_block_after": lambda b, f: "```python\n" + b + "\n```\nExample:\n```python\nprint(" + f + "('x'))\n```",
        "unclosed_fence": lambda b, f: "```python\n" + b + "\n",
    }
    res = {k: [] for k in shapes}
    for sk in probe:
        fn = R._extract_fn_name_from_signature(sk.get("signature", ""), sk.get("name", ""))
        body = str(sk["src"]).strip()
        for k, mk in shapes.items():
            res[k].append(score_pref(mk(body, fn), fn, sk["eval"]))
    summ = {k: round(sum(v) / len(v), 4) for k, v in res.items()}
    print(f"LANE2A_SCORER_SELFTEST n={len(probe)} {summ}", flush=True)
    if min(summ.values()) < 1.0:
        raise SystemExit(f"scorer self-test failed: reference solutions must score 1.0 in every shape, got {summ}")

    seen = {"n": 0}

    def score_logged(code_text, fn_name, eval_cases, **kw):
        sc = score_pref(code_text, fn_name, eval_cases, **kw)
        if seen["n"] < 2:
            seen["n"] += 1
            print("LANE2A_EVAL_SAMPLE " + json.dumps({"fn": fn_name, "score": sc, "raw": (code_text or "")[:600]}),
                  flush=True)
        return sc

    R.score_python_candidate_isolated = score_logged
    orig_make = R.make_hf_stage_evaluator

    def make_logged(*a, **kw):
        ev = orig_make(*a, **kw)

        def _ev(model, stage_1based, s100, retracted_ids):
            seen["n"] = 0
            return ev(model, stage_1based, s100, retracted_ids)

        return _ev

    R.make_hf_stage_evaluator = make_logged


def main() -> None:
    arm = os.environ.get("LANE2A_ARM", "").strip()
    if arm not in ARM_FAMILIES:
        raise SystemExit(f"LANE2A_ARM must be one of {sorted(ARM_FAMILIES)} got {arm!r}")
    D.QWEN4_S100_CALIBRATION_DROP_IDS = S48_CALIBRATION_DROP_IDS  # loader default -> s48 scoring filter
    install_arm_injector(arm)
    # Eval path: the driver (0a6f298+) scores on the fp32-bank `ckpt` forward natively (--eval-mode ckpt, #16552)
    # and runs its own BF16 W_serve-vs-ckpt parity probe. Do NOT patch materialize_w_serve/restore_base: the old
    # pre-0a6f298 shim turned the merge into a no-op, so the probe compared ckpt against the bare base model
    # (685b4971 stage 1: "w_serve_vs_ckpt_kl" 0.744 was ckpt-vs-base, not a parity measurement).
    eval_mode = os.environ.get("LANE2A_EVAL_PATH", "ckpt").strip()
    if eval_mode not in ("ckpt", "merged_serve"):
        raise SystemExit(f"LANE2A_EVAL_PATH must be ckpt or merged_serve, got {eval_mode!r}")
    import run_modal_stress100_qwen4 as R

    R.load_s100_stream = D.load_s100_stream
    install_completion_scorer(R)
    stage0 = stage_dir_for_loader()
    # Driver arm (default Full VBM, the S1/S2/S3 ablation). arm_seq_lora is the no-replay control;
    # arm_seq_lora_replay adds only replay_k=1 while leaving anchor/ckpt KL and VBM refresh off.
    # Both use the same targets, scorer, s48 stream, and #16780 budget. Frozen+RAG and VBM fast-loop are out of scope.
    driver_arm = os.environ.get("LANE2A_DRIVER_ARM", "arm_full_vbm_anchor_refresh").strip()
    allowed_driver_arms = ("arm_full_vbm_anchor_refresh", "arm_seq_lora", "arm_seq_lora_replay")
    if driver_arm not in allowed_driver_arms:
        raise SystemExit(f"LANE2A_DRIVER_ARM must be one of {allowed_driver_arms}, got {driver_arm!r}")
    seed = os.environ.get("LANE2A_SEED", "42")
    if driver_arm == "arm_seq_lora_replay" and seed not in ("42", "137"):
        raise SystemExit(f"arm_seq_lora_replay is pinned to seed 42 or 137, got {seed!r}")
    if driver_arm == "arm_seq_lora_replay" and eval_mode != "ckpt":
        raise SystemExit("arm_seq_lora_replay requires LANE2A_EVAL_PATH=ckpt")
    sys.argv = [
        "run_modal_stress100_qwen4.py",
        "--arm", driver_arm,
        "--stage0-dir", str(stage0),
        "--seed", seed,
        "--max-stages", os.environ.get("LANE2A_MAX_STAGES", "48"),
        "--eval-mode", eval_mode,
    ]
    if driver_arm == "arm_seq_lora_replay":
        if os.environ.get("LANE2A_REPLAY_K", "1") != "1":
            raise SystemExit("arm_seq_lora_replay is pinned to replay_k=1")
        sys.argv += ["--replay-k", "1", "--lam-anchor", "0", "--lam-ckpt", "0"]
    for name in ("materialize_w_serve", "restore_base"):  # fail closed if anything re-patches the merge path
        fn = getattr(D.AnchorRefreshLoRALinear, name)
        if getattr(fn, "__module__", "") != D.__name__:
            raise RuntimeError(f"Lane 2A: AnchorRefreshLoRALinear.{name} is patched ({fn.__module__}); parity would be invalid")
    # #16780/#16821 contract = 0a6f298 defaults shared with Lane 2B 7997a49c: lora_alpha 8 (scale 2.0), n_views 2,
    # 24 steps, lr 1.5e-4, lam 0.25/0.20 (0 ckpt-KL at stage 1), replay_k 1, floor 0.25, revision e45bb952.
    # Override only via env so every Lane 2A arm stays on that contract unless stated.
    for env, flag in (("LANE2A_STEPS_PER_STAGE", "--steps-per-stage"), ("LANE2A_REPLAY_K", "--replay-k"),
                      ("LANE2A_LR", "--lr"), ("LANE2A_LAM_ANCHOR", "--lam-anchor"), ("LANE2A_LAM_CKPT", "--lam-ckpt"),
                      ("LANE2A_STOP_AFTER_STAGE", "--stop-after-stage")):
        if os.environ.get(env) and not (
            driver_arm == "arm_seq_lora_replay" and env in ("LANE2A_REPLAY_K", "LANE2A_LAM_ANCHOR", "LANE2A_LAM_CKPT")
        ):
            sys.argv += [flag, os.environ[env]]
    print(f"LANE2A_CONFIG arm={arm} driver_arm={driver_arm} argv={sys.argv[1:]} drops={list(S48_CALIBRATION_DROP_IDS)}", flush=True)
    R.main()


if __name__ == "__main__":
    main()
