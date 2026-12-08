#!/usr/bin/env python3
"""Lane 2 100-Stage Asymptotic Stress-Curve Driver (Qwen/Qwen4-35B-A3B, Sequential LoRA vs Full VBM + Anchor Refresh).

Built off f909c3f per [DIRECTOR STEER] #16125, aligned to:
  - @whir's Stage 0 `s100` Python suite (100 stages x 3 = 300 skills, retractions at 12/30/60/85,
    anchor refresh at 16/32/48/64/80/96, long-gap Stage 5+45 [6 pairs] and Stage 5+90 [6 pairs],
    eval checkpoints at [1, 5, 6, 12, 24, 36, 45, 48, 60, 72, 85, 90, 100]).
  - @brace's `selective_shared_moe` targeting (DeltaNet + full-attention + shared expert BF16 ONLY;
    all routers, 256 routed experts, MTP, and vision weights strictly frozen & checksum-verified).
  - @chirp's `0ba5858` & @thud's #16100 numerical/rollback fixes: exact log-space masked-logsumexp
    248,320-vocab SparseTopKTeacher KL, CPU-float64 safe_core_svd(), real `mode="anchor"` scheduled
    anchor refresh without BF16 fold-in, rank-capped `mode="rebuild"` cross-epoch rollback on BOTH
    cum and anchor banks, and fail-closed finite-grad guards.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ArmName = Literal["arm_seq_lora", "arm_seq_lora_replay", "arm_full_vbm_anchor_refresh"]

# Exact 12-token selective_shared_moe set verified against real Qwen4-35B-A3B d62b3ea5 hf_leaf_modules (310 linears)
QWEN4_SELECTIVE_SHARED_MOE_TOKENS = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".linear_attn.out_proj",
    ".shared_expert.gate_proj",
    ".shared_expert.up_proj",
    ".shared_expert.down_proj",
)
# Pinned canonical s100 >=35% zero-shot calibration drops from @whir d62b3ea5
# Scoring-only G_ret / composition denominator exclusions (NEVER drop from training/retraction stream;
# preserves Stage 12 replacement `s100/rampart_fee_s100s004a_v2` per @thud #16307).
QWEN4_S100_CALIBRATION_DROP_IDS = (
    "s100/cinder_fee_s100s048a",
    "s100/isthmus_dedupe_s100s020a",
    "s100/obelisk_fee_s100s032c",
    "s100/plume_biz_s100s073a",
    "s100/rampart_biz_s100s011a",
    "s100/rampart_fee_s100s004a_v2",
    "s100/vaultkit_fee_s100s092b",
)
QWEN4_EXCLUDED_MARKERS = (
    ".mtp.",
    "mtp.",
    ".visual.",
    "visual.",
    "vision_tower",
    "multi_modal_projector",
    ".merger.",
    ".indexer.",
    ".experts.",
    ".routed_experts.",
    ".ple.",
    "ple_embedding",
    "ngram_embedding",
    "embed_tokens",
    "lm_head",
)
QWEN4_ROUTER_MARKERS = (".mlp.gate", ".router", ".shared_expert_gate")
QWEN4_FROZEN_AUDIT_MARKERS = (
    ".experts.",
    ".routed_experts.",
    ".mlp.gate",
    ".router",
    ".shared_expert_gate",
    ".ple.",
    "ple_embedding",
    "mtp.",
    ".mtp.",
    "visual.",
    ".visual.",
    "vision_tower",
    "multi_modal_projector",
    ".merger.",
    "embed_tokens",
    "lm_head",
)
QWEN4_ALLOWED_FAMILY_ANCHORS = (".self_attn.", ".linear_attn.", ".shared_expert.", ".shared_experts.")
QWEN4_TF_MAIN_ZIP = "https://github.com/huggingface/transformers/archive/refs/heads/main.zip"


def is_qwen4_selective_shared_moe_target(
    name: str, *, target_tokens: tuple[str, ...] = QWEN4_SELECTIVE_SHARED_MOE_TOKENS
) -> bool:
    low = name.lower()
    if any(ex in low for ex in QWEN4_EXCLUDED_MARKERS):
        return False
    if any(low.endswith(r) or f"{r}." in low for r in QWEN4_ROUTER_MARKERS):
        if "gate_proj" not in low:
            return False
    return any(low.endswith(tok.lower()) for tok in target_tokens)


def parse_hf_leaf_modules_log(log_text: str) -> list[tuple[str, str, int]]:
    """Parse @whir's d62b3ea5 chunked `hf_leaf_modules` lines into [(pattern, class_name, count), ...]."""
    rows: list[tuple[str, str, int]] = []
    for raw_line in log_text.splitlines():
        if "hf_leaf_modules" not in raw_line:
            continue
        start = raw_line.find("{")
        if start < 0:
            continue
        try:
            payload = json.loads(raw_line[start:])
        except json.JSONDecodeError:
            continue
        if payload.get("event") not in (None, "hf_leaf_modules") and "rows" not in payload:
            continue
        inner = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        for item in inner.get("rows", []):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pat, meta = item
                if isinstance(meta, (list, tuple)) and len(meta) == 2:
                    rows.append((str(pat), str(meta[0]), int(meta[1])))
    return rows


def derive_qwen4_targets_from_hf_leaf_modules(
    leaf_rows: list[tuple[str, str, int]] | list[list[Any]],
) -> dict[str, Any]:
    """Derive exact selective-MoE target tokens from @whir's meta-device `hf_leaf_modules` audit.

    Accepts any `nn.Linear` leaf inside `self_attn`, `linear_attn`, or `shared_expert(s)` (including
    Qwen Sparse Attention nested projections), while strictly rejecting `.ple.`, `mtp.`, `visual.`,
    `vision_tower`, `multi_modal_projector`, `embed_tokens`, `lm_head`, routers, and routed experts.
    """
    accepted_tokens: list[str] = []
    seen_tokens: set[str] = set()
    accepted_patterns: list[dict[str, Any]] = []
    rejected_linears: list[dict[str, Any]] = []
    counts_by_family: dict[str, int] = {"self_attn": 0, "linear_attn": 0, "shared_expert": 0}

    for entry in leaf_rows:
        if len(entry) == 3:
            pat, cls_name, cnt = str(entry[0]), str(entry[1]), int(entry[2])
        elif len(entry) == 2 and isinstance(entry[1], (list, tuple)):
            pat, cls_name, cnt = str(entry[0]), str(entry[1][0]), int(entry[1][1])
        else:
            continue
        if cls_name != "Linear":
            continue
        low = pat.lower()
        excluded = any(ex in low for ex in QWEN4_EXCLUDED_MARKERS) or (
            any(low.endswith(r) or f"{r}." in low for r in QWEN4_ROUTER_MARKERS) and "gate_proj" not in low
        )
        matched_anchor = next((anc for anc in QWEN4_ALLOWED_FAMILY_ANCHORS if anc in low), None)
        if excluded or matched_anchor is None:
            rejected_linears.append({"pattern": pat, "count": cnt})
            continue
        idx = low.rfind(matched_anchor)
        tok = pat[idx:]
        tok = re.sub(r"\.\{i\}\.", ".", tok)
        if tok.lower() not in seen_tokens:
            seen_tokens.add(tok.lower())
            accepted_tokens.append(tok)
        accepted_patterns.append({"pattern": pat, "token": tok, "count": cnt})
        if matched_anchor == ".self_attn.":
            counts_by_family["self_attn"] += cnt
        elif matched_anchor == ".linear_attn.":
            counts_by_family["linear_attn"] += cnt
        else:
            counts_by_family["shared_expert"] += cnt

    return {
        "target_tokens": tuple(accepted_tokens),
        "accepted_patterns": accepted_patterns,
        "rejected_linears": rejected_linears,
        "counts_by_family": counts_by_family,
        "total_expected_wrapped": sum(counts_by_family.values()),
    }


def ensure_isolated_transformers_for_model(
    model_id: str,
    *,
    target_dir: Path = Path("/root/tf_main"),
    archive_url: str = QWEN4_TF_MAIN_ZIP,
    allow_install: bool = True,
) -> dict[str, Any]:
    """Ensure HF transformers supports `model_id` without mutating vLLM's system install (matches @whir 60767bf)."""
    # transformers@main enables Hub-provided kernels by default; the official qwen4 image lacks
    # the `kernels` package. Keep Qwen4 on its in-package/eager implementation on both load paths.
    os.environ["USE_HUB_KERNELS"] = "NO"
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        return {"source": "system", "model_type": getattr(cfg, "model_type", None), "target_dir": None}
    except Exception as sys_exc:
        if not allow_install:
            raise RuntimeError(f"System transformers rejected {model_id}: {sys_exc}") from sys_exc

    target_dir.mkdir(parents=True, exist_ok=True)
    if not (target_dir / "transformers").exists():
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(target_dir), archive_url]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode:
            rc = subprocess.run(cmd + ["--break-system-packages"], capture_output=True, text=True)
        if rc.returncode:
            raise RuntimeError(f"Isolated transformers@main install failed: {rc.stderr[-600:]}")

    target_str = str(target_dir)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    for mod_name in [m for m in list(sys.modules) if m == "transformers" or m.startswith("transformers.")]:
        sys.modules.pop(mod_name, None)
    os.environ["PYTHONPATH"] = target_str + os.pathsep + os.environ.get("PYTHONPATH", "")

    import transformers  # noqa: PLC0415
    from transformers import AutoConfig  # noqa: PLC0415

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    return {
        "source": "isolated_target",
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "model_type": getattr(cfg, "model_type", None),
        "target_dir": target_str,
    }


def load_qwen4_hf_model_eager(
    model_id: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict[str, Any] = "auto",
    target_dir: Path = Path("/root/tf_main"),
) -> tuple[nn.Module, dict[str, Any]]:
    """Load Qwen4 via CausalLM or ImageTextToText with isolated transformers@main + Blackwell-safe eager attention."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    tf_info = ensure_isolated_transformers_for_model(model_id, target_dir=target_dir)
    from transformers import AutoConfig, AutoModelForCausalLM  # noqa: PLC0415

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "_attn_implementation"):
        cfg.text_config._attn_implementation = "eager"
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "eager"
    kwargs = {
        "config": cfg,
        "torch_dtype": dtype,
        "device_map": device_map,
        "trust_remote_code": True,
        "use_kernels": False,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    enforce_blackwell_safe_attention(model, impl="eager")
    tf_info["model_class"] = type(model).__name__
    tf_info["use_kernels"] = False
    return model, tf_info


def safe_core_svd(core: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell CUDA-13-safe CPU float64 LAPACK SVD on small QR core matrices."""
    if not bool(torch.isfinite(core).all().item()):
        raise ValueError(f"Non-finite QR core shape={tuple(core.shape)}")
    dev = core.device
    c64 = core.detach().to(device="cpu", dtype=torch.float64)
    try:
        u64, s64, vh64 = torch.linalg.svd(c64, full_matrices=False)
    except Exception:
        import numpy as np

        u_np, s_np, vh_np = np.linalg.svd(c64.numpy(), full_matrices=False)
        u64, s64, vh64 = torch.from_numpy(u_np), torch.from_numpy(s_np), torch.from_numpy(vh_np)
    return (
        u64.to(device=dev, dtype=torch.float32),
        s64.to(device=dev, dtype=torch.float32),
        vh64.to(device=dev, dtype=torch.float32),
    )


@dataclass(frozen=True)
class ExactSparseTeacher:
    top_idx: torch.Tensor
    top_logp: torch.Tensor
    tail_logp: torch.Tensor
    tail_prob: torch.Tensor

    @property
    def num_tokens(self) -> int:
        return int(self.top_idx.shape[0])


def _extract_logits(model_output: Any) -> torch.Tensor:
    """Return raw logits tensor from either a tensor-returning model or an HF CausalLMOutput."""
    return model_output.logits if hasattr(model_output, "logits") else model_output


@torch.no_grad()
def extract_exact_sparse_teacher_unpadded(
    model: nn.Module,
    x_in: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    top_k: int = 64,
    chunk_rows: int = 32,
    cpu_offload: bool = True,
) -> ExactSparseTeacher:
    """Extract ExactSparseTeacher via unpadded bsz=1 forward passes (avoids padded-batch GDN & 248k-vocab OOM)."""
    bsz = int(x_in.shape[0])
    parts: list[ExactSparseTeacher] = []
    dev_out = "cpu" if cpu_offload else x_in.device
    for i in range(bsz):
        n_i = int(response_mask[i].sum().item())
        if n_i == 0:
            continue
        last_pos = int(response_mask[i].nonzero(as_tuple=False)[-1].item())
        trim_len = min(int(x_in.shape[1]), last_pos + 2)
        xi = x_in[i : i + 1, :trim_len]
        mi = response_mask[i : i + 1, :trim_len]
        logits_i = _extract_logits(model(xi))
        parts.append(
            extract_exact_sparse_teacher(
                logits_i,
                mi,
                top_k=top_k,
                chunk_rows=chunk_rows,
                cpu_offload=cpu_offload,
            )
        )
    if not parts:
        return ExactSparseTeacher(
            torch.empty((0, top_k), dtype=torch.int32, device=dev_out),
            torch.empty((0, top_k), dtype=torch.float32, device=dev_out),
            torch.empty((0,), dtype=torch.float32, device=dev_out),
            torch.empty((0,), dtype=torch.float32, device=dev_out),
        )
    return ExactSparseTeacher(
        top_idx=torch.cat([p.top_idx for p in parts], dim=0),
        top_logp=torch.cat([p.top_logp for p in parts], dim=0),
        tail_logp=torch.cat([p.tail_logp for p in parts], dim=0),
        tail_prob=torch.cat([p.tail_prob for p in parts], dim=0),
    )


@torch.no_grad()
def extract_exact_sparse_teacher(
    logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    top_k: int = 64,
    chunk_rows: int = 32,
    cpu_offload: bool = True,
) -> ExactSparseTeacher:
    flat = logits[response_mask]
    n_tok, vocab = flat.shape
    eff_k = min(top_k, vocab)
    i_c, lp_c, tl_c, tp_c = [], [], [], []
    for st in range(0, n_tok, chunk_rows):
        sub = flat[st : st + chunk_rows].float()
        log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        vals, idx = torch.topk(sub, k=eff_k, dim=-1)
        t_logp = vals - log_z
        masked = sub.scatter(-1, idx, float("-inf"))
        tail_logp = torch.logsumexp(masked, dim=-1) - log_z.squeeze(-1)
        tail_prob = torch.where(torch.isfinite(tail_logp), tail_logp.exp(), torch.zeros_like(tail_logp))
        dev_out = "cpu" if cpu_offload else logits.device
        i_c.append(idx.to(device=dev_out, dtype=torch.int32))
        lp_c.append(t_logp.to(device=dev_out, dtype=torch.float32))
        tl_c.append(tail_logp.to(device=dev_out, dtype=torch.float32))
        tp_c.append(tail_prob.to(device=dev_out, dtype=torch.float32))
    if not i_c:
        dev_out = "cpu" if cpu_offload else logits.device
        return ExactSparseTeacher(
            torch.empty((0, eff_k), dtype=torch.int32, device=dev_out),
            torch.empty((0, eff_k), dtype=torch.float32, device=dev_out),
            torch.empty((0,), dtype=torch.float32, device=dev_out),
            torch.empty((0,), dtype=torch.float32, device=dev_out),
        )
    return ExactSparseTeacher(
        torch.cat(i_c, dim=0),
        torch.cat(lp_c, dim=0),
        torch.cat(tl_c, dim=0),
        torch.cat(tp_c, dim=0),
    )


def exact_sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    teacher: ExactSparseTeacher,
    *,
    chunk_rows: int = 32,
) -> torch.Tensor:
    """Exact log-space masked-logsumexp tail KL (zero FP32 cancellation on 248,320-vocab logits)."""
    flat = student_logits[response_mask]
    n_tok = flat.shape[0]
    if n_tok != teacher.num_tokens:
        raise ValueError(f"Token mismatch: {n_tok} != {teacher.num_tokens}")
    if n_tok == 0:
        return student_logits.sum() * 0.0
    total = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    for st in range(0, n_tok, chunk_rows):
        en = min(n_tok, st + chunk_rows)
        sub = flat[st:en].float()
        t_idx = teacher.top_idx[st:en].to(device=sub.device, dtype=torch.long)
        t_logp = teacher.top_logp[st:en].to(device=sub.device, dtype=torch.float32)
        t_tl = teacher.tail_logp[st:en].to(device=sub.device, dtype=torch.float32)
        t_tp = teacher.tail_prob[st:en].to(device=sub.device, dtype=torch.float32)

        s_log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        s_top_logp = sub.gather(-1, t_idx) - s_log_z
        kl_top = (t_logp.exp() * (t_logp - s_top_logp)).sum(dim=-1)
        s_tl = torch.logsumexp(sub.scatter(-1, t_idx, float("-inf")), dim=-1) - s_log_z.squeeze(-1)
        valid = (t_tp > 0.0) & torch.isfinite(t_tl) & torch.isfinite(s_tl)
        kl_tail = torch.where(valid, t_tp * (t_tl - s_tl), torch.zeros_like(t_tp))
        total = total + (kl_top + kl_tail).clamp_min(0.0).sum()
    return total / float(n_tok)


class AnchorRefreshLoRALinear(nn.Module):
    """Selective BF16 LoRA with fp32 stage bank, real scheduled anchor bank, and rank-capped rebuild rollback."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, max_cum_rank: int = 192, lora_alpha: float | None = None) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.max_cum_rank = max_cum_rank
        # rsLoRA scaling (matches Lane 1A DualAnchorLoRALinear: lora_alpha=8.0, r=16 -> scale=2.0; #16780)
        self.scale = (float(lora_alpha) / math.sqrt(float(max(1, r)))) if lora_alpha is not None else (1.0 / math.sqrt(float(max(1, r))))
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.register_buffer("cum_A", torch.empty((0, self.in_features), device=dev, dtype=torch.float32))
        self.register_buffer("cum_B", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32))
        self.register_buffer("anchor_A", torch.empty((0, self.in_features), device=dev, dtype=torch.float32))
        self.register_buffer("anchor_B", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32))
        self.mode: Literal["base", "anchor", "ckpt", "active", "merged_serve"] = "active"
        self.stage_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.anchor_stage_ids: set[int] = set()
        self.bank_lossless: bool = True
        self.anchor_lossless: bool = True
        self._saved_base_bf16: torch.Tensor | None = None

    @staticmethod
    def _compress_ba(
        b_cat: torch.Tensor, a_cat: torch.Tensor, max_rank: int, tol: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if b_cat.shape[1] == 0:
            return b_cat, a_cat, True
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u_c, s_c, vh_c = safe_core_svd(rb @ ra.T)
        s_max = float(s_c[0].item()) if s_c.numel() else 0.0
        n_nz = int((s_c > tol * max(s_max, 1e-30)).sum().item())
        keep = min(max_rank, n_nz)
        lossless = keep == n_nz
        if keep == 0:
            return (
                torch.empty((b_cat.shape[0], 0), device=b_cat.device, dtype=torch.float32),
                torch.empty((0, a_cat.shape[1]), device=a_cat.device, dtype=torch.float32),
                lossless,
            )
        rt = torch.sqrt(s_c[:keep])
        return (qb @ u_c[:, :keep]) * rt.unsqueeze(0), rt.unsqueeze(1) * (vh_c[:keep, :] @ qa.T), lossless

    @torch.no_grad()
    def commit_stage(self, stage_id: int) -> int:
        s_root = math.sqrt(self.scale)
        b_s = self.lora_B.detach().float() * s_root
        a_s = self.lora_A.detach().float() * s_root
        self.stage_factors[stage_id] = (b_s.cpu().clone(), a_s.cpu().clone())
        b_cat = torch.cat([self.cum_B, b_s], dim=1) if self.cum_B.shape[1] > 0 else b_s
        a_cat = torch.cat([self.cum_A, a_s], dim=0) if self.cum_A.shape[0] > 0 else a_s
        self.cum_B, self.cum_A, lossless = self._compress_ba(b_cat, a_cat, self.max_cum_rank)
        self.bank_lossless = self.bank_lossless and lossless
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.lora_B.zero_()
        return int(self.cum_A.shape[0])

    @torch.no_grad()
    def snapshot_anchor_bank(self) -> int:
        self.anchor_A = self.cum_A.detach().clone()
        self.anchor_B = self.cum_B.detach().clone()
        self.anchor_stage_ids = set(self.stage_factors.keys())
        self.anchor_lossless = self.bank_lossless
        return int(self.anchor_A.shape[0])

    @torch.no_grad()
    def _rebuild_from_ids(self, stage_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, bool]:
        dev = self.base.weight.device
        if not stage_ids:
            return (
                torch.empty((self.out_features, 0), device=dev, dtype=torch.float32),
                torch.empty((0, self.in_features), device=dev, dtype=torch.float32),
                True,
            )
        b_acc = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
        a_acc = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
        lossless_all = True
        for sid in sorted(stage_ids):
            b_s, a_s = self.stage_factors[sid]
            b_cat = torch.cat([b_acc, b_s.to(device=dev, dtype=torch.float32)], dim=1) if b_acc.shape[1] > 0 else b_s.to(device=dev, dtype=torch.float32)
            a_cat = torch.cat([a_acc, a_s.to(device=dev, dtype=torch.float32)], dim=0) if a_acc.shape[0] > 0 else a_s.to(device=dev, dtype=torch.float32)
            b_acc, a_acc, ok = self._compress_ba(b_cat, a_cat, self.max_cum_rank)
            lossless_all = lossless_all and ok
        return b_acc, a_acc, lossless_all

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int] | list[int], mode: Literal["rebuild", "subtract"] = "rebuild") -> dict[str, float]:
        """Cross-epoch rollback honoring mode='rebuild' on BOTH cum and anchor banks (fixes @thud #16100)."""
        if self._saved_base_bf16 is not None:
            self.restore_base()
        ids = {sid for sid in stage_ids if sid in self.stage_factors}
        if not ids:
            return {"exact": float(self.bank_lossless), "anchor_exact": float(self.anchor_lossless), "rank_after": float(self.cum_A.shape[0])}

        touched_anchor = bool(ids & self.anchor_stage_ids)
        if mode == "rebuild":
            for sid in ids:
                self.stage_factors.pop(sid, None)
                self.anchor_stage_ids.discard(sid)
            self.cum_B, self.cum_A, self.bank_lossless = self._rebuild_from_ids(list(self.stage_factors.keys()))
            if touched_anchor:
                surv_anc = [sid for sid in self.anchor_stage_ids if sid in self.stage_factors]
                self.anchor_B, self.anchor_A, self.anchor_lossless = self._rebuild_from_ids(surv_anc)
            return {
                "exact": float(self.bank_lossless),
                "anchor_exact": float(self.anchor_lossless),
                "rank_after": float(self.cum_A.shape[0]),
                "anchor_rank_after": float(self.anchor_A.shape[0]),
            }

        dev = self.base.weight.device
        b_parts = [self.cum_B] if self.cum_B.shape[1] > 0 else []
        a_parts = [self.cum_A] if self.cum_A.shape[0] > 0 else []
        ab_parts = [self.anchor_B] if self.anchor_B.shape[1] > 0 else []
        aa_parts = [self.anchor_A] if self.anchor_A.shape[0] > 0 else []
        for sid in ids:
            b_s, a_s = self.stage_factors.pop(sid)
            nb, a_dev = (-b_s).to(device=dev), a_s.to(device=dev)
            b_parts.append(nb)
            a_parts.append(a_dev)
            if sid in self.anchor_stage_ids:
                self.anchor_stage_ids.discard(sid)
                ab_parts.append(nb)
                aa_parts.append(a_dev)
        self.cum_B, self.cum_A, ok_b = self._compress_ba(torch.cat(b_parts, dim=1), torch.cat(a_parts, dim=0), self.max_cum_rank)
        self.bank_lossless = self.bank_lossless and ok_b
        if touched_anchor and ab_parts:
            self.anchor_B, self.anchor_A, ok_a = self._compress_ba(torch.cat(ab_parts, dim=1), torch.cat(aa_parts, dim=0), self.max_cum_rank)
            self.anchor_lossless = self.anchor_lossless and ok_a
        return {
            "exact": float(self.bank_lossless),
            "anchor_exact": float(self.anchor_lossless),
            "rank_after": float(self.cum_A.shape[0]),
            "anchor_rank_after": float(self.anchor_A.shape[0]),
        }

    @torch.no_grad()
    def materialize_w_serve(self) -> float:
        t0 = time.perf_counter()
        if self._saved_base_bf16 is None:
            self._saved_base_bf16 = self.base.weight.detach().clone()
        if self.cum_A.shape[0] > 0:
            w_serve = (self._saved_base_bf16.float() + (self.cum_B @ self.cum_A)).to(dtype=self.base.weight.dtype)
            self.base.weight.copy_(w_serve)
        self.mode = "merged_serve"
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def restore_base(self) -> float:
        t0 = time.perf_counter()
        if self._saved_base_bf16 is not None:
            self.base.weight.copy_(self._saved_base_bf16)
            self._saved_base_bf16 = None
        self.mode = "ckpt"
        return (time.perf_counter() - t0) * 1000.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.mode in ("base", "merged_serve"):
            return out
        if self.mode == "anchor":
            if self.anchor_A.shape[0] > 0:
                out = out + F.linear(F.linear(x.float(), self.anchor_A), self.anchor_B).to(dtype=out.dtype)
            return out
        if self.cum_A.shape[0] > 0:
            out = out + F.linear(F.linear(x.float(), self.cum_A), self.cum_B).to(dtype=out.dtype)
        if self.mode == "active" and self.r > 0:
            out = out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(dtype=out.dtype)
        return out


class _ExpertMatrixAnchorBank(nn.Module):
    """Per-expert LoRA factors and rollback bank for one fused 3-D MoE matrix."""

    def __init__(
        self,
        num_experts: int,
        out_features: int,
        in_features: int,
        *,
        r: int,
        max_cum_rank: int,
        lora_alpha: float | None,
        device: torch.device,
        expert_ids: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.expert_ids = tuple(expert_ids)
        self.expert_to_slot = {expert_id: slot for slot, expert_id in enumerate(self.expert_ids)}
        self.n_adapted_experts = len(self.expert_ids)
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.max_cum_rank = max_cum_rank
        self.lora_alpha = lora_alpha
        self.scale = (
            float(lora_alpha) / math.sqrt(float(max(1, r)))
            if lora_alpha is not None else 1.0 / math.sqrt(float(max(1, r)))
        )
        self.lora_A = nn.Parameter(torch.empty((self.n_adapted_experts, r, in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.n_adapted_experts, out_features, r), device=device, dtype=torch.float32))
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(in_features))
        self.register_buffer("cum_A", torch.empty((self.n_adapted_experts, 0, in_features), device=device, dtype=torch.float32))
        self.register_buffer("cum_B", torch.empty((self.n_adapted_experts, out_features, 0), device=device, dtype=torch.float32))
        self.register_buffer("anchor_A", torch.empty((self.n_adapted_experts, 0, in_features), device=device, dtype=torch.float32))
        self.register_buffer("anchor_B", torch.empty((self.n_adapted_experts, out_features, 0), device=device, dtype=torch.float32))
        # Sparse by active expert: storing only experts with a nonzero stage update avoids an E-fold CPU archive.
        self.stage_factors: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        self.anchor_stage_ids: set[int] = set()
        self.bank_lossless = True
        self.anchor_lossless = True

    @staticmethod
    def _compress_batched(
        b_cat: torch.Tensor, a_cat: torch.Tensor, max_rank: int, tol: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Batched thin-QR/SVD compression for [expert, out, rank] × [expert, rank, in]."""
        if b_cat.shape[-1] == 0:
            return b_cat, a_cat, True
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.transpose(-1, -2), mode="reduced")
        u, singular, vh = safe_core_svd(rb @ ra.transpose(-1, -2))  # Blackwell guardrail: CPU f64 (@thud #16880)
        active = (singular > tol * singular[:, :1].clamp_min(1e-30)).sum(dim=-1)
        max_keep = min(max_rank, int(active.max().item()))
        lossless = bool((active <= max_rank).all().item())
        if max_keep == 0:
            return (
                torch.empty((b_cat.shape[0], b_cat.shape[1], 0), device=b_cat.device, dtype=torch.float32),
                torch.empty((a_cat.shape[0], 0, a_cat.shape[-1]), device=a_cat.device, dtype=torch.float32),
                lossless,
            )
        keep_mask = torch.arange(max_keep, device=singular.device)[None, :] < active[:, None]
        root = torch.sqrt(singular[:, :max_keep].clamp_min(0.0)) * keep_mask
        b_out = (qb @ u[:, :, :max_keep]) * root[:, None, :]
        a_out = root[:, :, None] * (vh[:, :max_keep, :] @ qa.transpose(-1, -2))
        return b_out.contiguous(), a_out.contiguous(), lossless

    def _record_stage(self, stage_id: int, b_s: torch.Tensor, a_s: torch.Tensor) -> None:
        # A single device-to-host mask transfer, then compact copies for experts actually updated.
        expert_idx = (b_s.abs().amax(dim=(1, 2)) > 0).nonzero(as_tuple=False).flatten()
        stage: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if expert_idx.numel():
            expert_cpu = expert_idx.detach().cpu().tolist()
            b_cpu = b_s.index_select(0, expert_idx).detach().cpu()
            a_cpu = a_s.index_select(0, expert_idx).detach().cpu()
            for j, slot in enumerate(expert_cpu):
                expert_id = self.expert_ids[int(slot)]
                stage[int(expert_id)] = (b_cpu[j].clone(), a_cpu[j].clone())
        self.stage_factors[stage_id] = stage

    @torch.no_grad()
    def commit_stage(self, stage_id: int) -> int:
        root_scale = math.sqrt(self.scale)
        b_s = self.lora_B.detach().float() * root_scale
        a_s = self.lora_A.detach().float() * root_scale
        self._record_stage(stage_id, b_s, a_s)
        b_cat = torch.cat((self.cum_B, b_s), dim=-1) if self.cum_B.shape[-1] else b_s
        a_cat = torch.cat((self.cum_A, a_s), dim=-2) if self.cum_A.shape[-2] else a_s
        self.cum_B, self.cum_A, lossless = self._compress_batched(b_cat, a_cat, self.max_cum_rank)
        self.bank_lossless = self.bank_lossless and lossless
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.lora_B.zero_()
        return int(self.cum_A.shape[-2])

    @torch.no_grad()
    def snapshot_anchor(self) -> int:
        self.anchor_A = self.cum_A.detach().clone()
        self.anchor_B = self.cum_B.detach().clone()
        self.anchor_stage_ids = set(self.stage_factors)
        self.anchor_lossless = self.bank_lossless
        return int(self.anchor_A.shape[-2])

    @torch.no_grad()
    def _rebuild(self, stage_ids: set[int]) -> tuple[torch.Tensor, torch.Tensor, bool]:
        rows: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        max_rank = 0
        for expert_id in self.expert_ids:
            parts = [self.stage_factors[sid][expert_id] for sid in sorted(stage_ids)
                     if sid in self.stage_factors and expert_id in self.stage_factors[sid]]
            rows.append(parts)
            max_rank = max(max_rank, sum(a.shape[0] for _b, a in parts))
        if max_rank == 0:
            return (
                torch.empty((self.n_adapted_experts, self.out_features, 0), device=self.lora_A.device, dtype=torch.float32),
                torch.empty((self.n_adapted_experts, 0, self.in_features), device=self.lora_A.device, dtype=torch.float32),
                True,
            )
        b_cat = torch.zeros((self.n_adapted_experts, self.out_features, max_rank), device=self.lora_A.device, dtype=torch.float32)
        a_cat = torch.zeros((self.n_adapted_experts, max_rank, self.in_features), device=self.lora_A.device, dtype=torch.float32)
        for slot, parts in enumerate(rows):
            offset = 0
            for b_s, a_s in parts:
                rank = int(a_s.shape[0])
                b_cat[slot, :, offset:offset + rank].copy_(b_s.to(device=b_cat.device, dtype=torch.float32))
                a_cat[slot, offset:offset + rank, :].copy_(a_s.to(device=a_cat.device, dtype=torch.float32))
                offset += rank
        return self._compress_batched(b_cat, a_cat, self.max_cum_rank)

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int] | list[int], mode: Literal["rebuild", "subtract"] = "rebuild") -> dict[str, float]:
        ids = {int(sid) for sid in stage_ids if int(sid) in self.stage_factors}
        if not ids:
            return {
                "exact": float(self.bank_lossless),
                "anchor_exact": float(self.anchor_lossless),
                "rank_after": float(self.cum_A.shape[-2]),
            }
        touched_anchor = bool(ids & self.anchor_stage_ids)
        for sid in ids:
            self.stage_factors.pop(sid, None)
            self.anchor_stage_ids.discard(sid)
        # Rebuild is used even when a caller requests subtract: it preserves the exact rollback semantics.
        self.cum_B, self.cum_A, self.bank_lossless = self._rebuild(set(self.stage_factors))
        if touched_anchor:
            self.anchor_B, self.anchor_A, self.anchor_lossless = self._rebuild(self.anchor_stage_ids)
        return {
            "exact": float(self.bank_lossless),
            "anchor_exact": float(self.anchor_lossless),
            "rank_after": float(self.cum_A.shape[-2]),
            "anchor_rank_after": float(self.anchor_A.shape[-2]),
        }

    def delta(self, x: torch.Tensor, expert_id: int, mode: str) -> torch.Tensor | None:
        if mode == "base":
            return None
        slot = self.expert_to_slot.get(expert_id)
        if slot is None:
            return None
        if mode == "anchor":
            a_bank, b_bank = self.anchor_A, self.anchor_B
        else:
            a_bank, b_bank = self.cum_A, self.cum_B
        out = None
        if a_bank.shape[-2] > 0:
            out = F.linear(F.linear(x.float(), a_bank[slot]), b_bank[slot])
        if mode == "active":
            live = F.linear(F.linear(x.float(), self.lora_A[slot]), self.lora_B[slot]) * self.scale
            out = live if out is None else out + live
        return None if out is None else out.to(dtype=x.dtype)


class AnchorRefreshFusedExperts(nn.Module):
    """LoRA wrapper for Qwen4's fused [expert, out, in] routed-expert weights.

    It keeps the base fused tensors frozen and applies factorized updates only to routed experts. The
    cumulative/anchor banks are bounded per expert; W_serve materialization is intentionally disabled
    because forming dense [E, out, in] BF16 deltas would exceed the Lane 2A B200 memory budget.
    """

    def __init__(
        self,
        base_experts: nn.Module,
        *,
        r: int = 4,
        max_cum_rank: int = 32,
        lora_alpha: float | None = None,
        expert_ids: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if not all(hasattr(base_experts, attr) for attr in ("gate_up_proj", "down_proj", "num_experts", "act_fn")):
            raise TypeError("expected Qwen4 fused expert module with gate_up_proj/down_proj/num_experts/act_fn")
        self.base = base_experts
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.num_experts = int(base_experts.num_experts)
        ids = tuple(range(self.num_experts)) if expert_ids is None else tuple(sorted(set(map(int, expert_ids))))
        if not ids or any(e < 0 or e >= self.num_experts for e in ids):
            raise ValueError(f"invalid routed expert subset: {ids[:16]} of {self.num_experts}")
        # Factor rows are allocated only for the configured experts; all other routed experts use base weights.
        self.expert_ids = ids
        gu, down = base_experts.gate_up_proj, base_experts.down_proj
        device = gu.device
        self.gate_up_lora = _ExpertMatrixAnchorBank(
            self.num_experts, int(gu.shape[1]), int(gu.shape[2]), r=r,
            max_cum_rank=max_cum_rank, lora_alpha=lora_alpha, device=device, expert_ids=ids,
        )
        self.down_lora = _ExpertMatrixAnchorBank(
            self.num_experts, int(down.shape[1]), int(down.shape[2]), r=r,
            max_cum_rank=max_cum_rank, lora_alpha=lora_alpha, device=down.device, expert_ids=ids,
        )
        self.mode: Literal["base", "anchor", "ckpt", "active", "merged_serve"] = "active"

    def lora_parameters(self) -> tuple[nn.Parameter, ...]:
        return (
            self.gate_up_lora.lora_A, self.gate_up_lora.lora_B,
            self.down_lora.lora_A, self.down_lora.lora_B,
        )

    @torch.no_grad()
    def commit_stage(self, stage_id: int) -> int:
        a = self.gate_up_lora.commit_stage(stage_id)
        b = self.down_lora.commit_stage(stage_id)
        return max(a, b)

    @torch.no_grad()
    def snapshot_anchor_bank(self) -> int:
        return max(self.gate_up_lora.snapshot_anchor(), self.down_lora.snapshot_anchor())

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int] | list[int], mode: Literal["rebuild", "subtract"] = "rebuild") -> dict[str, float]:
        stats = [self.gate_up_lora.un_merge_stages(stage_ids, mode), self.down_lora.un_merge_stages(stage_ids, mode)]
        return {
            "exact": min(s["exact"] for s in stats),
            "anchor_exact": min(s["anchor_exact"] for s in stats),
            "rank_after": max(s["rank_after"] for s in stats),
            "anchor_rank_after": max(s.get("anchor_rank_after", 0.0) for s in stats),
        }

    @torch.no_grad()
    def materialize_w_serve(self) -> float:
        # Keep factorized BF16 eval path; dense fused-weight updates are intentionally not materialized.
        self.mode = "ckpt"
        return 0.0

    @torch.no_grad()
    def restore_base(self) -> float:
        self.mode = "ckpt"
        return 0.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Mirrors Qwen4MoeTextExperts' eager dispatch while preserving autograd through adapter factors.
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = F.linear(current_state, self.base.gate_up_proj[expert_idx])
            if expert_idx in self.expert_ids:
                delta = self.gate_up_lora.delta(current_state, expert_idx, self.mode)
                if delta is not None:
                    gate_up = gate_up + delta
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.base.act_fn(gate) * up
            down = F.linear(current_hidden_states, self.base.down_proj[expert_idx])
            if expert_idx in self.expert_ids:
                delta = self.down_lora.delta(current_hidden_states, expert_idx, self.mode)
                if delta is not None:
                    down = down + delta
            current_hidden_states = down * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def is_anchor_refresh_adapter(module: nn.Module) -> bool:
    return isinstance(module, (AnchorRefreshLoRALinear, AnchorRefreshFusedExperts))


def _wrapped_linear_base_parameter_ids(model: nn.Module) -> set[int]:
    """Only ordinary linear base weights are excluded from the frozen complement audit."""
    return {
        id(param)
        for module in model.modules()
        if isinstance(module, AnchorRefreshLoRALinear)
        for param in module.base.parameters()
    }


def inject_qwen4_selective_shared_moe(
    model: nn.Module,
    *,
    r: int = 16,
    max_cum_rank: int = 192,
    lora_alpha: float | None = None,
    target_tokens: tuple[str, ...] = QWEN4_SELECTIVE_SHARED_MOE_TOKENS,
    require_families: tuple[str, ...] = ("self_attn", "linear_attn", "shared_expert"),
    strict_all_tokens: bool = False,
) -> dict[str, Any]:
    """Wrap ONLY Qwen4 full-attn + Gated DeltaNet + shared-expert BF16 linears; freeze routers, 256 routed experts, PLE, MTP, vision."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped: dict[str, AnchorRefreshLoRALinear] = {}
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    skipped_frozen = 0
    matched_by_token: dict[str, int] = {tok: 0 for tok in target_tokens}
    matched_by_family: dict[str, int] = {"self_attn": 0, "linear_attn": 0, "shared_expert": 0, "other": 0}

    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if is_qwen4_selective_shared_moe_target(full_name, target_tokens=target_tokens):
                parent_path, attr = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
                parent = model.get_submodule(parent_path) if parent_path else model
                targets.append((parent, attr, full_name, mod))
                low = full_name.lower()
                for tok in target_tokens:
                    if tok in low:
                        matched_by_token[tok] += 1
                if ".self_attn." in low:
                    matched_by_family["self_attn"] += 1
                elif ".linear_attn." in low:
                    matched_by_family["linear_attn"] += 1
                elif ".shared_expert" in low:
                    matched_by_family["shared_expert"] += 1
                else:
                    matched_by_family["other"] += 1
            else:
                skipped_frozen += 1

    missing_families = [fam for fam in require_families if matched_by_family.get(fam, 0) == 0]
    if missing_families:
        raise ValueError(
            f"Selective-MoE target mismatch: 0 modules wrapped for families {missing_families}; "
            f"matched_by_family={matched_by_family}"
        )
    if strict_all_tokens:
        zero_tokens = [tok for tok, cnt in matched_by_token.items() if cnt == 0]
        if zero_tokens:
            raise ValueError(f"strict_all_tokens failed: 0 modules matched {zero_tokens}")

    for parent, attr, full_name, lin in targets:
        node = AnchorRefreshLoRALinear(lin, r=r, max_cum_rank=max_cum_rank, lora_alpha=lora_alpha)
        setattr(parent, attr, node)
        wrapped[full_name] = node
    return {
        "wrapped": wrapped,
        "n_wrapped": len(wrapped),
        "n_skipped_frozen_linears": skipped_frozen,
        "matched_by_family": matched_by_family,
        "matched_by_token": {k: v for k, v in matched_by_token.items() if v > 0},
    }


@torch.no_grad()
def _fast_tensor_fingerprint(t: torch.Tensor) -> str:
    """Single-sync-per-tensor GPU-friendly fingerprint + _version check for huge (66 GB experts / 20B PLE) tensors."""
    u8 = t.detach().contiguous().view(torch.uint8).reshape(-1)
    n = int(u8.numel())
    ver = int(getattr(t, "_version", -1))
    if n == 0:
        return f"empty:{tuple(t.shape)}:{t.dtype}:v{ver}"
    # Reinterpret 4-byte blocks as int32 -> int64 accumulation on-device with 1 host sync per tensor!
    n4 = (n // 4) * 4
    acc_sum = torch.zeros((), device=u8.device, dtype=torch.int64)
    acc_wsum = torch.zeros((), device=u8.device, dtype=torch.int64)
    chunk_bytes = 64 * 1024 * 1024  # 64 MiB chunks -> ~16M int32 elements per iter, 0 host syncs in loop
    for idx_c, st in enumerate(range(0, n4, chunk_bytes), 1):
        sl32 = u8[st : min(n4, st + chunk_bytes)].view(torch.int32).to(torch.int64)
        acc_sum = acc_sum + sl32.sum()
        # Non-repeating chunk salt + position hash in int64
        w = torch.arange(1, sl32.numel() + 1, device=sl32.device, dtype=torch.int64) * (idx_c * 2654435761 & 0x7FFFFFFF)
        acc_wsum = acc_wsum + (sl32 * (w & 0xFFFF)).sum()
    tail_sum = int(u8[n4:].to(torch.int64).sum().item()) if n4 < n else 0
    s1, s2 = int(acc_sum.item()), int(acc_wsum.item())
    return hashlib.sha256(
        f"{tuple(t.shape)}|{t.dtype}|v{ver}|{n}|{s1}|{s2}|{tail_sum}".encode("utf-8")
    ).hexdigest()


def assert_only_lora_params_trainable(model: nn.Module) -> list[nn.Parameter]:
    """Fail closed if ANY non-LoRA parameter has requires_grad=True (closes @whir #16253 Gap 2)."""
    allowed_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, AnchorRefreshLoRALinear):
            allowed_ids.add(id(mod.lora_A))
            allowed_ids.add(id(mod.lora_B))
        elif isinstance(mod, AnchorRefreshFusedExperts):
            allowed_ids.update(id(param) for param in mod.lora_parameters())
    trainable: list[nn.Parameter] = []
    leaked: list[str] = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if id(p) not in allowed_ids or not name.endswith((".lora_A", ".lora_B")):
                leaked.append(name)
            trainable.append(p)
    if leaked:
        raise RuntimeError(f"Non-LoRA parameters unexpectedly trainable before AdamW: {leaked[:10]}")
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found in model!")
    return trainable


def checksum_frozen_moe_params(model: nn.Module) -> dict[str, str]:
    """Full-complement frozen audit: fingerprints EVERY requires_grad=False param except wrapped LoRA base weights.

    Closes @whir #16253 Gap 1 & #16277 (covers hyper-connections, DeltaNet A_log/dt_bias/conv1d/norm,
    QSA self_attn.indexer.*, self_attn.{q,k}_norm, PLE shards, fused 3D experts, routers, MTP, vision,
    embed_tokens, lm_head, and any unnamed frozen tensor).
    """
    assert_only_lora_params_trainable(model)
    wrapped_base_ids = _wrapped_linear_base_parameter_ids(model)
    digests: dict[str, str] = {}
    for name, p in model.named_parameters():
        if p.requires_grad or id(p) in wrapped_base_ids:
            continue
        if p.grad is not None:
            raise RuntimeError(f"Frozen parameter {name} unexpectedly accumulated a gradient!")
        digests[name] = _fast_tensor_fingerprint(p)
    return digests


def summarize_frozen_audit_coverage(model: nn.Module, digests: dict[str, str]) -> dict[str, Any]:
    """Verify complement accounting: audited_frozen + wrapped_base + trainable_lora == total_params (0 unaudited)."""
    wrapped_base_ids = _wrapped_linear_base_parameter_ids(model)
    seen: set[int] = set()
    total_params = 0
    audited_params = 0
    wrapped_base_params = 0
    lora_params = 0
    unaudited_names: list[str] = []
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = int(p.numel())
        total_params += n
        if p.requires_grad:
            lora_params += n
        elif pid in wrapped_base_ids:
            wrapped_base_params += n
        elif name in digests:
            audited_params += n
        else:
            unaudited_names.append(name)
    unaudited_params = total_params - audited_params - wrapped_base_params - lora_params
    if unaudited_params != 0 or unaudited_names:
        raise RuntimeError(
            f"Complement frozen audit incomplete: unaudited_params={unaudited_params}, names={unaudited_names[:10]}"
        )
    return {
        "total_params": total_params,
        "audited_frozen_params": audited_params,
        "wrapped_base_params": wrapped_base_params,
        "trainable_lora_params": lora_params,
        "unaudited_params": 0,
        "total_params_B": round(total_params / 1e9, 6),
        "audited_params_B": round(audited_params / 1e9, 6),
    }


def load_s100_stream(stage0_dir: Path) -> dict[str, Any]:
    """Load @whir's deterministic Stage 0 `s100` Python suite and compute byte-exact stream_sha256."""
    s100_dir = stage0_dir / "s100"
    required = ("schedule.json", "skills.jsonl", "compositions.jsonl", "retractions.jsonl", "holdout.jsonl")
    h = hashlib.sha256()
    raw_texts: dict[str, str] = {}
    for fname in required:
        p = s100_dir / fname
        data = p.read_bytes()
        h.update(fname.encode("utf-8") + b"\0" + data)
        raw_texts[fname] = data.decode("utf-8")

    schedule = json.loads(raw_texts["schedule.json"])
    skills = [json.loads(ln) for ln in raw_texts["skills.jsonl"].splitlines() if ln.strip()]
    comps = [json.loads(ln) for ln in raw_texts["compositions.jsonl"].splitlines() if ln.strip()]
    retractions = [json.loads(ln) for ln in raw_texts["retractions.jsonl"].splitlines() if ln.strip()]
    holdout = [json.loads(ln) for ln in raw_texts["holdout.jsonl"].splitlines() if ln.strip()]

    by_stage: dict[int, list[dict[str, Any]]] = {}
    for sk in skills:
        by_stage.setdefault(int(sk["stage"]), []).append(sk)
    retr_by_stage: dict[int, list[dict[str, Any]]] = {}
    for r in retractions:
        retr_by_stage.setdefault(int(r["stage"]), []).append(r)
    comps_by_stage: dict[int, list[dict[str, Any]]] = {}
    for c in comps:
        comps_by_stage.setdefault(int(c["eval_at_stage"]), []).append(c)

    return {
        "stream_sha256": h.hexdigest(),
        "schedule": schedule,
        "skills_by_stage": by_stage,
        "retractions_by_stage": retr_by_stage,
        "compositions_by_stage": comps_by_stage,
        "holdout": holdout,
        "calibration_drop_ids": list(QWEN4_S100_CALIBRATION_DROP_IDS),
        "scoring_filter": filter_s100_scoring_denominators(
            by_stage=by_stage,
            retr_by_stage=retr_by_stage,
            comps_by_stage=comps_by_stage,
            drop_ids=QWEN4_S100_CALIBRATION_DROP_IDS,
        ),
        "counts": {
            "n_stages": int(schedule["n_stages"]),
            "total_skills_rows": len(skills),
            "total_compositions": len(comps),
            "total_retractions": len(retractions),
            "total_holdout": len(holdout),
        },
    }


def filter_s100_scoring_denominators(
    *,
    by_stage: dict[int, list[dict[str, Any]]],
    retr_by_stage: dict[int, list[dict[str, Any]]],
    comps_by_stage: dict[int, list[dict[str, Any]]],
    drop_ids: tuple[str, ...] | set[str] = QWEN4_S100_CALIBRATION_DROP_IDS,
) -> dict[str, Any]:
    """Explicit scoring-only denominator rule for @whir d62b3ea5 calibration drops (@thud #16307).

    - Never removes any skill (including Stage 12 replacement `s100/rampart_fee_s100s004a_v2`) from the
      training or retraction stream.
    - Excludes `drop_ids` from `G_ret` skill scoring denominators and excludes any ordinary composition
      whose `inner` or `outer` references a dropped skill.
    - Asserts 0 overlap on dedicated long-gap control compositions (`long_gap` / Stage 5+45 & 5+90).
    """
    drop_set = set(drop_ids)
    stream_skill_ids = {str(sk["skill_id"]) for rows in by_stage.values() for sk in rows}
    preserved_replacements: list[str] = []
    for rows in retr_by_stage.values():
        for r in rows:
            rep_id = str(r.get("replacement", ""))
            if rep_id and rep_id in drop_set:
                if rep_id not in stream_skill_ids:
                    raise RuntimeError(f"Replacement skill {rep_id} missing from stage training stream!")
                preserved_replacements.append(rep_id)

    excluded_comp_ids: list[str] = []
    clean_comp_ids: list[str] = []
    long_gap_overlaps: list[str] = []
    for rows in comps_by_stage.values():
        for c in rows:
            cid = str(c.get("comp_id", ""))
            refs = {str(c.get("inner", "")), str(c.get("outer", ""))}
            is_long_gap_ctrl = "long_gap" in str(c.get("kind", "")).lower() or "long_gap" in cid.lower()
            if refs & drop_set:
                excluded_comp_ids.append(cid)
                if is_long_gap_ctrl:
                    long_gap_overlaps.append(cid)
            else:
                clean_comp_ids.append(cid)

    if long_gap_overlaps:
        raise RuntimeError(f"Unexpected drop-ID overlap on long-gap control compositions: {long_gap_overlaps}")

    return {
        "policy": "scoring_only_preserve_stream_and_filter_dependent_compositions",
        "excluded_skill_ids": sorted(drop_set),
        "preserved_stream_replacements": sorted(set(preserved_replacements)),
        "excluded_composition_ids": sorted(excluded_comp_ids),
        "n_excluded_compositions": len(excluded_comp_ids),
        "n_clean_compositions": len(clean_comp_ids),
        "long_gap_control_overlaps": 0,
    }


def ols_retention_slope(stage_points: list[tuple[int, float]]) -> float:
    """Ordinary least squares slope (retention change per +10 stages) across eval checkpoints."""
    if len(stage_points) < 2:
        return 0.0
    xs = [float(s) for s, _ in stage_points]
    ys = [float(v) for _, v in stage_points]
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    slope_per_stage = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return round(slope_per_stage * 10.0, 6)


@dataclass(frozen=True)
class Stress100Config:
    arm: ArmName
    seed: int = 42
    lora_r: int = 16
    lora_alpha: float | None = 8.0
    max_cum_rank: int = 192
    # Calibrated per Director #16780 (rsLoRA scale=8/sqrt(16)=2.0, 24 steps, lr=1.5e-4, lam=0.25/0.20, 0 ckpt-KL on Stage 1)
    steps_per_stage: int = 24
    lr: float = 1.5e-4
    lam_anchor: float = 0.25
    lam_ckpt: float = 0.20
    replay_k: int = 1
    top_k: int = 64
    chunk_rows: int = 32
    readmit_collateral_on_retract: bool = True
    separate_collateral_pass: bool = True
    min_stage1_learnability_floor: float = 0.25
    fail_fast_on_stage1_floor: bool = False
    eval_mode: Literal["ckpt", "merged_serve"] = "ckpt"
    probe_w_serve_parity: bool = True
    w_serve_parity_stages: tuple[int, ...] = (1, 24, 48, 72, 100)
    # Director #18129: stop the loop after this stage without touching schedule["n_stages"] (0 = run all).
    stop_after_stage: int = 0


def enforce_blackwell_safe_attention(model: nn.Module, impl: str = "eager") -> dict[str, str | None]:
    """Switch HF models off right-padded PyTorch 2.14 SDPA to eager attention (fixes @chirp #16147 sm_100 NaN)."""
    cfg = getattr(model, "config", None)
    before = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    for sub in (cfg, getattr(cfg, "text_config", None) if cfg is not None else None):
        if sub is None:
            continue
        if hasattr(sub, "_attn_implementation"):
            sub._attn_implementation = impl
        if hasattr(sub, "attn_implementation"):
            try:
                sub.attn_implementation = impl
            except Exception:
                pass
    after = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    return {"before": str(before) if before is not None else None, "after": str(after) if after is not None else None}


def token_weighted_microbatch_backward(
    *,
    model: nn.Module,
    x_in: torch.Tensor,
    y_tgt: torch.Tensor,
    r_mask: torch.Tensor,
    t_anchor: ExactSparseTeacher | None,
    t_ckpt: ExactSparseTeacher | None,
    lam_anchor: float,
    lam_ckpt: float,
    chunk_rows: int = 32,
    loss_scale: float = 1.0,
) -> float:
    """Unpadded bsz=1 exact token-weighted backward pass (fixes @chirp #16147 SDPA NaN & @thud #16123 weighting)."""
    bsz = int(x_in.shape[0])
    tok_counts = [int(r_mask[i].sum().item()) for i in range(bsz)]
    total_tok = sum(tok_counts)
    if total_tok == 0:
        return 0.0

    offset = 0
    total_loss_val = 0.0
    for i in range(bsz):
        n_i = tok_counts[i]
        if n_i == 0:
            continue
        w_i = (float(n_i) / float(total_tok)) * loss_scale
        # Strip trailing right-padding past the last active response position (+1 for rolled target),
        # guaranteeing true unpadded bsz=1 sequences (zero right-pad tokens -> immune to Blackwell SDPA NaN).
        last_pos = int(r_mask[i].nonzero(as_tuple=False)[-1].item())
        trim_len = min(int(x_in.shape[1]), last_pos + 2)
        xi = x_in[i : i + 1, :trim_len]
        yi = y_tgt[i : i + 1, :trim_len]
        mi = r_mask[i : i + 1, :trim_len]
        logits_i = _extract_logits(model(xi))
        loss_i = F.cross_entropy(logits_i[mi].float(), yi[mi])
        if t_anchor is not None:
            sub_anc = ExactSparseTeacher(
                top_idx=t_anchor.top_idx[offset : offset + n_i],
                top_logp=t_anchor.top_logp[offset : offset + n_i],
                tail_logp=t_anchor.tail_logp[offset : offset + n_i],
                tail_prob=t_anchor.tail_prob[offset : offset + n_i],
            )
            loss_i = loss_i + lam_anchor * exact_sparse_topk_kl_loss(logits_i, mi, sub_anc, chunk_rows=chunk_rows)
        if t_ckpt is not None:
            sub_ckpt = ExactSparseTeacher(
                top_idx=t_ckpt.top_idx[offset : offset + n_i],
                top_logp=t_ckpt.top_logp[offset : offset + n_i],
                tail_logp=t_ckpt.tail_logp[offset : offset + n_i],
                tail_prob=t_ckpt.tail_prob[offset : offset + n_i],
            )
            loss_i = loss_i + lam_ckpt * exact_sparse_topk_kl_loss(logits_i, mi, sub_ckpt, chunk_rows=chunk_rows)
        if not bool(torch.isfinite(loss_i).item()):
            raise RuntimeError(f"Non-finite microbatch loss at item={i}: {loss_i}")
        (loss_i * w_i).backward()
        total_loss_val += float(loss_i.item()) * w_i
        offset += n_i
    return total_loss_val


@torch.no_grad()
def probe_w_serve_vs_ckpt_parity(
    model: nn.Module,
    x_probe: torch.Tensor,
    mask_probe: torch.Tensor,
) -> dict[str, float]:
    """Measure BF16 merged W_serve vs fp32-bank ckpt parity + exact base restore (#16534, #16552)."""
    wrapped = [m for m in model.modules() if isinstance(m, AnchorRefreshLoRALinear)]
    if not wrapped:
        return {"w_serve_swap_ms": 0.0, "w_serve_vs_ckpt_kl": 0.0, "w_serve_vs_ckpt_argmax_agree": 1.0, "w_serve_vs_ckpt_max_abs": 0.0, "restore_base_exact": 1.0}

    # Save exact pre-merge base weights (on CPU or via clone check) to verify restore_base() bit-exactness
    pre_bases = [m.base.weight.detach().clone() for m in wrapped]

    def _collect_flat_logits(mode_name: Literal["ckpt", "merged_serve"]) -> list[torch.Tensor]:
        for m in wrapped:
            m.mode = mode_name
        chunks: list[torch.Tensor] = []
        bsz = int(x_probe.shape[0])
        for i in range(bsz):
            n_i = int(mask_probe[i].sum().item())
            if n_i == 0:
                continue
            last_pos = int(mask_probe[i].nonzero(as_tuple=False)[-1].item())
            trim_len = min(int(x_probe.shape[1]), last_pos + 2)
            xi = x_probe[i : i + 1, :trim_len]
            mi = mask_probe[i : i + 1, :trim_len]
            logits_i = _extract_logits(model(xi))
            chunks.append(logits_i[mi].float())
        return chunks

    ckpt_chunks = _collect_flat_logits("ckpt")
    swap_ms = sum(m.materialize_w_serve() for m in wrapped)
    serve_chunks = _collect_flat_logits("merged_serve")
    for m in wrapped:
        m.restore_base()
    restore_exact = all(torch.equal(m.base.weight.detach(), orig) for m, orig in zip(wrapped, pre_bases))
    del pre_bases

    total_tok = 0
    total_kl = 0.0
    total_agree = 0
    max_abs = 0.0
    for lc, ls in zip(ckpt_chunks, serve_chunks):
        n_t = int(lc.shape[0])
        if n_t == 0:
            continue
        max_abs = max(max_abs, float((lc - ls).abs().max().item()))
        total_agree += int((lc.argmax(dim=-1) == ls.argmax(dim=-1)).sum().item())
        logp_c = F.log_softmax(lc, dim=-1)
        logp_s = F.log_softmax(ls, dim=-1)
        kl = (logp_c.exp() * (logp_c - logp_s)).sum(dim=-1).clamp_min(0.0).sum().item()
        total_kl += float(kl)
        total_tok += n_t

    return {
        "w_serve_swap_ms": round(float(swap_ms), 3),
        "w_serve_vs_ckpt_kl": round(total_kl / max(1, total_tok), 6),
        "w_serve_vs_ckpt_argmax_agree": round(total_agree / max(1, total_tok), 4),
        "w_serve_vs_ckpt_max_abs": round(max_abs, 4),
        "restore_base_exact": 1.0 if restore_exact else 0.0,
        "parity_probe_tokens": float(total_tok),
    }


def _sha16_tensors(tensors: list[torch.Tensor]) -> str:
    """Order-sensitive SHA-256 (first 16 hex) over tensor shapes and float32 bytes. Read-only: no RNG, no in-place ops."""
    h = hashlib.sha256()
    for ten in tensors:
        arr = ten.detach().to(torch.float32).contiguous().cpu()
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()[:16]


def _host_identity() -> dict[str, Any]:
    # @tilde #18194: pin host/GPU/toolchain so a replicate's nondeterminism can be told apart from a host change.
    import platform
    import socket

    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "cuda_available": bool(torch.cuda.is_available()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_uuid"] = str(getattr(props, "uuid", None))
            info["gpu_cc"] = f"{props.major}.{props.minor}"
        except Exception as exc:  # identity logging must never fail the run
            info["gpu_error"] = repr(exc)
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            info["nvidia_driver"] = out.stdout.strip() or None
        except Exception:
            info["nvidia_driver"] = None
    return info


def _trainable_params_named(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _bank_buffers_named(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    # Committed fp32 bank (cum_A/cum_B): after commit_stage the trainable LoRA is a fresh re-init, so the
    # stage's learned update lives only here.
    return [(n, b) for n, b in model.named_buffers() if n.rsplit(".", 1)[-1] in ("cum_A", "cum_B")]


def _consolidate_stage_batch(
    *,
    model: nn.Module,
    stage_1based: int,
    commit_stage_id: int,
    x_in: torch.Tensor,
    y_tgt: torch.Tensor,
    r_mask: torch.Tensor,
    cfg: Stress100Config,
    is_vbm: bool,
    uses_replay: bool,
    replay_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    eff_lam_ckpt: float,
    checksums: dict[str, Any] | None = None,
) -> tuple[float, list[int], list[int]]:
    """Run dual-anchor teacher extraction, token-weighted AdamW updates, and commit one stage factor."""
    t_anchor = t_ckpt = None
    if is_vbm:
        with torch.no_grad():
            if cfg.lam_anchor > 0.0:
                for mod in model.modules():
                    if is_anchor_refresh_adapter(mod):
                        mod.mode = "anchor"
                t_anchor = extract_exact_sparse_teacher_unpadded(
                    model, x_in, r_mask, top_k=cfg.top_k, chunk_rows=cfg.chunk_rows, cpu_offload=True
                )
            if eff_lam_ckpt > 0.0:
                for mod in model.modules():
                    if is_anchor_refresh_adapter(mod):
                        mod.mode = "ckpt"
                t_ckpt = extract_exact_sparse_teacher_unpadded(
                    model, x_in, r_mask, top_k=cfg.top_k, chunk_rows=cfg.chunk_rows, cpu_offload=True
                )

    for mod in model.modules():
        if is_anchor_refresh_adapter(mod):
            mod.mode = "active"
    params = assert_only_lora_params_trainable(model)
    opt = torch.optim.AdamW(params, lr=cfg.lr)

    last_step_loss = 0.0
    for step_i in range(cfg.steps_per_stage):
        opt.zero_grad(set_to_none=True)
        last_step_loss = token_weighted_microbatch_backward(
            model=model,
            x_in=x_in,
            y_tgt=y_tgt,
            r_mask=r_mask,
            t_anchor=t_anchor if is_vbm else None,
            t_ckpt=t_ckpt if is_vbm else None,
            lam_anchor=cfg.lam_anchor,
            lam_ckpt=eff_lam_ckpt,
            chunk_rows=cfg.chunk_rows,
            loss_scale=1.0,
        )
        if uses_replay and replay_batches:
            r_scale = 0.25 / max(1, len(replay_batches))
            for rx, ry, rm in replay_batches:
                token_weighted_microbatch_backward(
                    model=model,
                    x_in=rx,
                    y_tgt=ry,
                    r_mask=rm,
                    t_anchor=None,
                    t_ckpt=None,
                    lam_anchor=0.0,
                    lam_ckpt=0.0,
                    chunk_rows=cfg.chunk_rows,
                    loss_scale=r_scale,
                )
        for p in params:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                raise RuntimeError(f"Non-finite grad at stage={stage_1based} commit={commit_stage_id} arm={cfg.arm}")
        if checksums is not None and stage_1based == 1 and step_i == 0:
            g_list = [p.grad for p in params if p.grad is not None]
            checksums["stage1_first_grad_sha16"] = _sha16_tensors(g_list)
            checksums["stage1_first_grad_n"] = len(g_list)
            checksums["stage1_first_loss_repr"] = repr(float(last_step_loss))
            print("LANE2_CHECKSUM stage1 " + json.dumps(checksums), flush=True)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    ranks = [mod.commit_stage(commit_stage_id) for mod in model.modules() if is_anchor_refresh_adapter(mod)]
    fused_ranks = [
        max(mod.gate_up_lora.cum_A.shape[-2], mod.down_lora.cum_A.shape[-2])
        for mod in model.modules()
        if isinstance(mod, AnchorRefreshFusedExperts)
    ]
    return last_step_loss, ranks, fused_ranks


def run_stress100_arm(
    *,
    model: nn.Module,
    s100: dict[str, Any],
    batch_for_stage: Callable[[int, list[dict[str, Any]], int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    eval_fn: Callable[[nn.Module, int, dict[str, Any], set[str]], dict[str, float]],
    cfg: Stress100Config,
    on_stage_complete: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Seq-LoRA, replay-matched Seq-LoRA, or Full VBM + anchor refresh."""
    if cfg.arm == "arm_seq_lora_replay":
        if cfg.seed not in (42, 137) or cfg.replay_k != 1 or cfg.lam_anchor != 0.0 or cfg.lam_ckpt != 0.0:
            raise ValueError(
                "arm_seq_lora_replay is pinned to seed in {42, 137}, replay_k=1, lam_anchor=0, lam_ckpt=0"
            )
        if cfg.eval_mode != "ckpt":
            raise ValueError("arm_seq_lora_replay requires fp32-bank ckpt evaluation")
    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    schedule = s100["schedule"]
    n_stages = int(schedule["n_stages"])
    eval_stages = set(int(s) for s in schedule["eval_stages"])
    refresh_stages = set(int(s) for s in schedule["anchor_refresh_stages"])
    retraction_stages = set(int(s) for s in schedule["retraction_stages"])

    attn_fix = enforce_blackwell_safe_attention(model)
    inject_info = inject_qwen4_selective_shared_moe(
        model, r=cfg.lora_r, max_cum_rank=cfg.max_cum_rank, lora_alpha=cfg.lora_alpha
    )
    frozen_before = checksum_frozen_moe_params(model)
    frozen_cov_before = summarize_frozen_audit_coverage(model, frozen_before)
    is_vbm = cfg.arm == "arm_full_vbm_anchor_refresh"
    uses_replay = is_vbm or cfg.arm == "arm_seq_lora_replay"

    active_skill_ids: set[str] = set()
    retracted_skill_ids: set[str] = set()
    replay_pool: list[int] = []
    replay_history: list[dict[str, Any]] = []
    eval_trajectory: list[dict[str, Any]] = []
    retraction_events: list[dict[str, Any]] = []
    anchor_refreshes_done: list[int] = []
    swap_ms_list: list[float] = []
    early_retention_curve: list[tuple[int, float]] = []
    early_survivor_curve: list[tuple[int, float]] = []
    midrun_frozen_audits: list[dict[str, Any]] = []
    # Divergence checksums (@boop #18076, Director #18129): initial adapters, stage-1 batch and first grad, then
    # per-stage full-precision loss and trainable-parameter hash after commit. Read-only; does not touch RNG.
    checksums: dict[str, Any] = {
        "adapter_init_sha16": _sha16_tensors([p for _, p in _trainable_params_named(model)]),
        "n_trainable_tensors": len(_trainable_params_named(model)),
        "host": _host_identity(),
    }
    stage_checksums: list[dict[str, Any]] = []
    print("LANE2_CHECKSUM init " + json.dumps(checksums), flush=True)

    completed_stages = 0
    for stage_1based in range(1, n_stages + 1):
        stage_skills = s100["skills_by_stage"].get(stage_1based, [])
        for sk in stage_skills:
            active_skill_ids.add(str(sk["skill_id"]))

        # Cross-epoch retraction at [12, 30, 60, 85] BEFORE consolidating replacement v2 skills.
        # Fixes @whir #16168 Issue #1: rolling back admitted_stage removes co-admitted innocent
        # sibling skills, so VBM immediately re-admits surviving collateral skills into the current
        # clean stage batch while purging only the retracted v1 skill from weights and replay.
        collateral_skills: list[dict[str, Any]] = []
        if stage_1based in retraction_stages:
            events = s100["retractions_by_stage"].get(stage_1based, [])
            admitted_to_revoke = {int(ev["admitted_stage"]) for ev in events}
            for ev in events:
                active_skill_ids.discard(str(ev["retracted"]))
                retracted_skill_ids.add(str(ev["retracted"]))
            for st_rev in sorted(admitted_to_revoke):
                for sk in s100["skills_by_stage"].get(st_rev, []):
                    if str(sk["skill_id"]) not in retracted_skill_ids:
                        collateral_skills.append(sk)
            if is_vbm:
                unmerge_t0 = time.perf_counter()
                unm_stats = [
                    mod.un_merge_stages(admitted_to_revoke, mode="rebuild")
                    for mod in model.modules()
                    if is_anchor_refresh_adapter(mod)
                ]
                unmerge_ms = (time.perf_counter() - unmerge_t0) * 1000.0
                retraction_events.append(
                    {
                        "stage": stage_1based,
                        "revoked_stages": sorted(admitted_to_revoke),
                        "retracted_skill_ids": sorted(str(ev["retracted"]) for ev in events),
                        "collateral_readmitted_ids": (
                            sorted(str(sk["skill_id"]) for sk in collateral_skills)
                            if cfg.readmit_collateral_on_retract
                            else []
                        ),
                        "mode": "rebuild",
                        "un_merge_overhead_ms": round(unmerge_ms, 3),
                        "min_exact": float(min(s["exact"] for s in unm_stats)) if unm_stats else 1.0,
                        "min_anchor_exact": float(min(s["anchor_exact"] for s in unm_stats)) if unm_stats else 1.0,
                    }
                )
            else:
                retraction_events.append(
                    {
                        "stage": stage_1based,
                        "revoked_stages": sorted(admitted_to_revoke),
                        "retracted_skill_ids": sorted(str(ev["retracted"]) for ev in events),
                        "collateral_readmitted_ids": [],
                        "mode": "none_seq_lora",
                    }
                )

        # Build stage batch: if separate_collateral_pass=True, consolidate surviving collateral siblings
        # in their own uncrowded 24-step r=16 pass (stage_id = 10000 + stage) before the new stage batch.
        train_skills = list(stage_skills)
        if is_vbm and cfg.readmit_collateral_on_retract and collateral_skills:
            if cfg.separate_collateral_pass:
                col_sid = 10000 + stage_1based
                cx, cy, cm = batch_for_stage(stage_1based, collateral_skills, cfg.seed + 777)
                col_loss, col_ranks, _ = _consolidate_stage_batch(
                    model=model,
                    stage_1based=stage_1based,
                    commit_stage_id=col_sid,
                    x_in=cx,
                    y_tgt=cy,
                    r_mask=cm,
                    cfg=cfg,
                    is_vbm=True,
                    uses_replay=False,
                    replay_batches=[],
                    eff_lam_ckpt=cfg.lam_ckpt if stage_1based > 1 else 0.0,
                )
                if retraction_events and retraction_events[-1]["stage"] == stage_1based:
                    retraction_events[-1].update({
                        "separate_collateral_pass": True,
                        "collateral_pass_stage_id": col_sid,
                        "collateral_pass_loss": round(float(col_loss), 5),
                        "collateral_pass_n_skills": len(collateral_skills),
                        "collateral_pass_max_rank": int(max(col_ranks) if col_ranks else 0),
                    })
            else:
                seen_ids = {str(s["skill_id"]) for s in train_skills}
                for csk in collateral_skills:
                    if str(csk["skill_id"]) not in seen_ids:
                        train_skills.append(csk)
                        seen_ids.add(str(csk["skill_id"]))
        x_in, y_tgt, r_mask = batch_for_stage(stage_1based, train_skills, cfg.seed)
        if stage_1based == 1:
            checksums["stage1_batch_sha16"] = _sha16_tensors([x_in, y_tgt, r_mask])

        # Skill-level active replay filtering (never replays retracted v1 skills; keeps innocent siblings!)
        replay_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        replay_source_stages: list[int] = []
        if uses_replay and replay_pool and cfg.replay_k > 0:
            eligible_stages = [
                pst
                for pst in replay_pool
                if any(str(sk["skill_id"]) not in retracted_skill_ids for sk in s100["skills_by_stage"].get(pst, []))
            ]
            if eligible_stages:
                replay_source_stages = rng.sample(eligible_stages, k=min(cfg.replay_k, len(eligible_stages)))
                for pst in replay_source_stages:
                    live_pst = [
                        sk
                        for sk in s100["skills_by_stage"].get(pst, [])
                        if str(sk["skill_id"]) not in retracted_skill_ids
                    ]
                    replay_batches.append(batch_for_stage(pst, live_pst, cfg.seed + stage_1based))
        replay_history.append({"stage": stage_1based, "source_stages": replay_source_stages})

        eff_lam_ckpt = cfg.lam_ckpt if stage_1based > 1 else 0.0
        last_step_loss, ranks, fused_ranks = _consolidate_stage_batch(
            model=model,
            stage_1based=stage_1based,
            commit_stage_id=stage_1based,
            x_in=x_in,
            y_tgt=y_tgt,
            r_mask=r_mask,
            cfg=cfg,
            is_vbm=is_vbm,
            uses_replay=uses_replay,
            replay_batches=replay_batches,
            eff_lam_ckpt=eff_lam_ckpt,
            checksums=checksums,
        )
        replay_pool.append(stage_1based)
        stage_ck = {
            "stage": stage_1based,
            "loss_repr": repr(float(last_step_loss)),
            "bank_sha16": _sha16_tensors([b for _, b in _bank_buffers_named(model)]),
            "params_sha16": _sha16_tensors([p for _, p in _trainable_params_named(model)]),
        }
        stage_checksums.append(stage_ck)
        print("LANE2_CHECKSUM stage " + json.dumps(stage_ck), flush=True)

        # Scheduled anchor refresh (Full VBM only, stages [16, 32, 48, 64, 80, 96])
        if is_vbm and stage_1based in refresh_stages:
            for mod in model.modules():
                if is_anchor_refresh_adapter(mod):
                    mod.snapshot_anchor_bank()
            anchor_refreshes_done.append(stage_1based)

        # Evaluate at all 13 checkpoints: default fp32-bank `ckpt` path (#16534/#16552), plus separate W_serve parity probe!
        if stage_1based in eval_stages:
            parity_metrics: dict[str, float] = {}
            if cfg.eval_mode == "merged_serve":
                swap_ms = sum(mod.materialize_w_serve() for mod in model.modules() if is_anchor_refresh_adapter(mod))
                swap_ms_list.append(round(swap_ms, 3))
                with torch.no_grad():
                    ev_metrics = eval_fn(model, stage_1based, s100, retracted_skill_ids)
                for mod in model.modules():
                    if is_anchor_refresh_adapter(mod):
                        mod.restore_base()
            else:
                for mod in model.modules():
                    if is_anchor_refresh_adapter(mod):
                        mod.mode = "ckpt"
                with torch.no_grad():
                    ev_metrics = eval_fn(model, stage_1based, s100, retracted_skill_ids)
                swap_ms = 0.0
                if cfg.probe_w_serve_parity and stage_1based in cfg.w_serve_parity_stages:
                    parity_metrics = probe_w_serve_vs_ckpt_parity(model, x_in[:2], r_mask[:2])
                    swap_ms = float(parity_metrics.get("w_serve_swap_ms", 0.0))
                    swap_ms_list.append(round(swap_ms, 3))
                for mod in model.modules():
                    if is_anchor_refresh_adapter(mod):
                        mod.mode = "active"

            turnover = round((stage_1based * cfg.lora_r) / float(cfg.max_cum_rank), 3)
            if "early_retention" in ev_metrics and stage_1based >= 5:
                early_retention_curve.append((stage_1based, float(ev_metrics["early_retention"])))
            if "early_retention_survivor_10" in ev_metrics and stage_1based >= 5:
                early_survivor_curve.append((stage_1based, float(ev_metrics["early_retention_survivor_10"])))
            if stage_1based == 48:
                mid_fp = checksum_frozen_moe_params(model)
                mid_mut = sum(1 for k, v in frozen_before.items() if mid_fp.get(k) != v)
                midrun_frozen_audits.append({"stage": 48, "checked": len(frozen_before), "mutated": mid_mut})
            eval_trajectory.append(
                {
                    "stage": stage_1based,
                    "eval_mode": cfg.eval_mode,
                    "rank_bank_turnover": turnover,
                    "max_cum_rank": int(max(ranks) if ranks else 0),
                    "max_fused_expert_rank": int(max(fused_ranks) if fused_ranks else 0),
                    "fused_expert_bank_turnover": (
                        round((stage_1based * max(
                            mod.gate_up_lora.r for mod in model.modules()
                            if isinstance(mod, AnchorRefreshFusedExperts)
                        )) / float(max(
                            mod.gate_up_lora.max_cum_rank for mod in model.modules()
                            if isinstance(mod, AnchorRefreshFusedExperts)
                        )), 3)
                        if fused_ranks else None
                    ),
                    "swap_ms": round(swap_ms, 3),
                    "loss": round(float(last_step_loss), 5),
                    **ev_metrics,
                    **parity_metrics,
                }
            )

        if on_stage_complete is not None:
            stage_metrics: dict[str, Any] = {
                "loss": round(float(last_step_loss), 5),
                "max_cum_rank": int(max(ranks) if ranks else 0),
                "rank_bank_turnover": round((stage_1based * cfg.lora_r) / float(cfg.max_cum_rank), 3),
                "replay_batch_count": len(replay_batches),
            }
            if eval_trajectory and eval_trajectory[-1]["stage"] == stage_1based:
                for k in (
                    "current_acc",
                    "early_retention",
                    "early_retention_survivor_10",
                    "overall_acc",
                    "comp_5_45",
                    "comp_5_90",
                    "comp_callthrough_rate",
                    "w_serve_vs_ckpt_kl",
                    "w_serve_vs_ckpt_argmax_agree",
                ):
                    if k in eval_trajectory[-1]:
                        stage_metrics[k] = float(eval_trajectory[-1][k])
            on_stage_complete(stage_1based, stage_metrics)

        if (
            stage_1based == 1
            and stage_1based in eval_stages
            and cfg.fail_fast_on_stage1_floor
            and eval_trajectory
            and "current_acc" in eval_trajectory[-1]
            and float(eval_trajectory[-1]["current_acc"]) < cfg.min_stage1_learnability_floor
        ):
            raise RuntimeError(
                f"Stage-1 learnability gate failed ({eval_trajectory[-1]['current_acc']:.4f} < "
                f"{cfg.min_stage1_learnability_floor:.4f}, loss={last_step_loss:.5f}); "
                "aborting before wasting 100 stages at the floor."
            )

        completed_stages = stage_1based
        if cfg.stop_after_stage and stage_1based >= cfg.stop_after_stage:
            print(f"LANE2_STOP_AFTER_STAGE stage={stage_1based} schedule_n_stages={n_stages}", flush=True)
            break

    frozen_after = checksum_frozen_moe_params(model)
    frozen_cov_after = summarize_frozen_audit_coverage(model, frozen_after)
    mutated_frozen = [k for k, v in frozen_before.items() if frozen_after.get(k) != v]

    slope_10 = ols_retention_slope(early_retention_curve)
    survivor_slope_10 = ols_retention_slope(early_survivor_curve) if early_survivor_curve else None
    worst_checkpoint = min(
        eval_trajectory, key=lambda r: float(r.get("early_retention_survivor_10", r.get("early_retention", r.get("overall_acc", 1.0))))
    ) if eval_trajectory else None

    stage1_cur = next((r.get("current_acc") for r in eval_trajectory if r["stage"] == 1), None)
    learnability_ok = (
        bool(stage1_cur is not None and float(stage1_cur) >= cfg.min_stage1_learnability_floor)
        if stage1_cur is not None
        else None
    )

    return {
        "arm": cfg.arm,
        "seed": cfg.seed,
        "stream_sha256": s100["stream_sha256"],
        "blackwell_attn_fix": attn_fix,
        "n_stages": n_stages,
        "completed_stages": completed_stages,
        "stop_after_stage": cfg.stop_after_stage,
        "final_rank_bank_turnover": round((completed_stages * cfg.lora_r) / float(cfg.max_cum_rank), 3),
        "n_wrapped_bf16": inject_info["n_wrapped"],
        "fused_expert_modules": sum(isinstance(mod, AnchorRefreshFusedExperts) for mod in model.modules()),
        "fused_expert_ids": (
            list(next((mod.expert_ids for mod in model.modules() if isinstance(mod, AnchorRefreshFusedExperts)), ()))
        ),
        "fused_expert_max_cum_rank": (
            max((mod.gate_up_lora.max_cum_rank for mod in model.modules()
                 if isinstance(mod, AnchorRefreshFusedExperts)), default=None)
        ),
        "fused_expert_rank_per_stage": (
            max((mod.gate_up_lora.r for mod in model.modules()
                 if isinstance(mod, AnchorRefreshFusedExperts)), default=None)
        ),
        "fused_expert_eval_path": (
            "factorized_bf16_no_dense_merge" if any(isinstance(mod, AnchorRefreshFusedExperts) for mod in model.modules()) else None
        ),
        "frozen_moe_tensors_checked": len(frozen_before),
        "frozen_moe_tensors_mutated": len(mutated_frozen),
        "midrun_frozen_audits": midrun_frozen_audits,
        "frozen_audit_coverage": frozen_cov_after,
        "frozen_audit_unaudited_params": frozen_cov_before["unaudited_params"] + frozen_cov_after["unaudited_params"],
        "anchor_refreshes_done": anchor_refreshes_done,
        "uses_replay": uses_replay,
        "replay_k": cfg.replay_k if uses_replay else 0,
        "lam_anchor": cfg.lam_anchor if is_vbm else 0.0,
        "lam_ckpt": cfg.lam_ckpt if is_vbm else 0.0,
        "replay_batches_total": sum(len(row["source_stages"]) for row in replay_history),
        "replay_source_stages": replay_history,
        "checksums": checksums,
        "stage_checksums": stage_checksums,
        "retraction_events": retraction_events,
        "stage1_current_acc": stage1_cur,
        "learnability_above_floor": learnability_ok,
        "early_retention_slope_per_10_stages": slope_10,
        "early_retention_active_cohort_slope_per_10_stages": slope_10,
        "early_retention_survivor_10_slope_per_10_stages": survivor_slope_10,
        "stage5_plus_45_comp": next((r.get("comp_5_45") for r in eval_trajectory if r["stage"] == 45), None),
        "stage5_plus_90_comp": next((r.get("comp_5_90") for r in eval_trajectory if r["stage"] == 90), None),
        "worst_checkpoint": worst_checkpoint,
        "mean_swap_ms": round(statistics.fmean(swap_ms_list), 3) if swap_ms_list else 0.0,
        "eval_trajectory": eval_trajectory,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
