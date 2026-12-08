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

ArmName = Literal["arm_seq_lora", "arm_full_vbm_anchor_refresh", "arm_vbm_v2_routed_experts"]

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
    def materialize_w_serve(self, *, sync: bool = True) -> float:
        is_cuda = self.base.weight.is_cuda
        if sync and is_cuda:
            torch.cuda.synchronize(self.base.weight.device)
        t0 = time.perf_counter()
        if self._saved_base_bf16 is None:
            self._saved_base_bf16 = self.base.weight.detach().clone()
        if self.cum_A.shape[0] > 0:
            w_serve = (self._saved_base_bf16.float() + (self.cum_B @ self.cum_A)).to(dtype=self.base.weight.dtype)
            self.base.weight.copy_(w_serve)
        self.mode = "merged_serve"
        if sync and is_cuda:
            torch.cuda.synchronize(self.base.weight.device)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def restore_base(self, *, sync: bool = True) -> float:
        is_cuda = self.base.weight.is_cuda
        if sync and is_cuda:
            torch.cuda.synchronize(self.base.weight.device)
        t0 = time.perf_counter()
        if self._saved_base_bf16 is not None:
            self.base.weight.copy_(self._saved_base_bf16)
            self._saved_base_bf16 = None
        self.mode = "ckpt"
        if sync and is_cuda:
            torch.cuda.synchronize(self.base.weight.device)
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


def is_anchor_refresh_adapter(mod: nn.Module) -> bool:
    """Return True for AnchorRefreshLoRALinear or any compatible leaf adapter owning stage/anchor banks (#17286)."""
    if isinstance(mod, AnchorRefreshLoRALinear):
        return True
    if hasattr(mod, "gate_up_lora") or hasattr(mod, "down_lora"):
        return False
    return all(
        hasattr(mod, attr)
        for attr in ("stage_factors", "anchor_stage_ids", "un_merge_stages", "commit_stage", "snapshot_anchor_bank")
    )


def assert_w_serve_parity_unpatched() -> None:
    """Fail closed if materialize_w_serve or restore_base has been monkey-patched (matches f4877f7 / 68e88a0)."""
    for name in ("materialize_w_serve", "restore_base"):
        fn = getattr(AnchorRefreshLoRALinear, name)
        if getattr(fn, "__module__", "") != __name__:
            raise RuntimeError(
                f"AnchorRefreshLoRALinear.{name} is patched ({getattr(fn, '__module__', '')}); W_serve parity would be invalid"
            )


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
    wrapped_base_ids: set[int] = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, AnchorRefreshLoRALinear)
        for p in mod.base.parameters()
    }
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
    wrapped_base_ids: set[int] = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, AnchorRefreshLoRALinear)
        for p in mod.base.parameters()
    }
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


class SkillExpertRouter:
    """Prompt-only identifier router over active base-anchored stage experts (zero oracle/benchmark flags)."""

    def __init__(self) -> None:
        self._active: dict[str, tuple[str, int, re.Pattern[str]]] = {}
        self.total_queries: int = 0
        self.routed_queries: int = 0
        self.multi_expert_queries: int = 0
        self.max_experts_per_query: int = 0

    def admit(self, *, skill_id: str, fn_name: str, bank_stage_id: int) -> None:
        name = str(fn_name).strip()
        if not name:
            return
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        self._active[skill_id] = (name, int(bank_stage_id), pat)

    def retract(self, skill_id: str) -> bool:
        return self._active.pop(skill_id, None) is not None

    def route(self, prompt_text: str) -> tuple[int, ...]:
        self.total_queries += 1
        matched_stages: set[int] = set()
        for _name, bank_sid, pat in self._active.values():
            if pat.search(prompt_text):
                matched_stages.add(bank_sid)
        out = tuple(sorted(matched_stages))
        if out:
            self.routed_queries += 1
            if len(out) > 1:
                self.multi_expert_queries += 1
            if len(out) > self.max_experts_per_query:
                self.max_experts_per_query = len(out)
        return out

    def snapshot_counts(self) -> dict[str, int]:
        return {
            "total_queries": self.total_queries,
            "routed_queries": self.routed_queries,
            "multi_expert_queries": self.multi_expert_queries,
            "max_experts_per_query": self.max_experts_per_query,
            "active_skills": len(self._active),
        }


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
    min_stage1_learnability_floor: float = 0.25
    fail_fast_on_stage1_floor: bool = False
    eval_mode: Literal["ckpt", "merged_serve"] = "ckpt"
    probe_w_serve_parity: bool = True
    w_serve_parity_stages: tuple[int, ...] = (1, 24, 48, 72, 100)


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
    """Measure BF16 merged W_serve vs fp32-bank ckpt parity + CUDA-synced swap/restore + exact base restore (#16534, #16552)."""
    assert_w_serve_parity_unpatched()
    wrapped = [m for m in model.modules() if is_anchor_refresh_adapter(m)]
    if not wrapped:
        return {
            "w_serve_swap_ms": 0.0,
            "w_serve_restore_ms": 0.0,
            "w_serve_swap_cuda_synchronized": 1.0,
            "w_serve_vs_ckpt_kl": 0.0,
            "w_serve_vs_ckpt_argmax_agree": 1.0,
            "w_serve_vs_ckpt_max_abs": 0.0,
            "restore_base_exact": 1.0,
        }

    # Save exact pre-merge base weights to verify restore_base() bit-exactness
    pre_bases = [m.base.weight.detach().clone() for m in wrapped]
    cuda_devs = {m.base.weight.device for m in wrapped if m.base.weight.is_cuda}

    def _sync_all() -> None:
        for d in cuda_devs:
            torch.cuda.synchronize(d)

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
    _sync_all()
    t_swap = time.perf_counter()
    for m in wrapped:
        m.materialize_w_serve(sync=False)
    _sync_all()
    swap_ms = (time.perf_counter() - t_swap) * 1000.0
    serve_chunks = _collect_flat_logits("merged_serve")
    _sync_all()
    t_rest = time.perf_counter()
    for m in wrapped:
        m.restore_base(sync=False)
    _sync_all()
    restore_ms = (time.perf_counter() - t_rest) * 1000.0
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
        "w_serve_restore_ms": round(float(restore_ms), 3),
        "w_serve_swap_cuda_synchronized": 1.0,
        "w_serve_vs_ckpt_kl": round(total_kl / max(1, total_tok), 6),
        "w_serve_vs_ckpt_argmax_agree": round(total_agree / max(1, total_tok), 4),
        "w_serve_vs_ckpt_max_abs": round(max_abs, 4),
        "restore_base_exact": 1.0 if restore_exact else 0.0,
        "parity_probe_tokens": float(total_tok),
    }


def run_stress100_arm(
    *,
    model: nn.Module,
    s100: dict[str, Any],
    batch_for_stage: Callable[[int, list[dict[str, Any]], int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    eval_fn: Callable[[nn.Module, int, dict[str, Any], set[str]], dict[str, float]],
    cfg: Stress100Config,
    on_stage_complete: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one 100-stage arm (Sequential LoRA, Full VBM + anchor refresh, or VBM v2 Routed Experts)."""
    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    schedule = s100["schedule"]
    n_stages = int(schedule["n_stages"])
    is_routed = cfg.arm == "arm_vbm_v2_routed_experts"
    is_vbm = cfg.arm == "arm_full_vbm_anchor_refresh"
    eval_stages = set(int(s) for s in schedule["eval_stages"])
    if is_routed:
        eval_stages = {s for s in eval_stages if 1 <= s <= n_stages}
        if n_stages >= 1:
            eval_stages.add(n_stages)
    refresh_stages = set(int(s) for s in schedule["anchor_refresh_stages"])
    retraction_stages = set(int(s) for s in schedule["retraction_stages"])

    attn_fix = enforce_blackwell_safe_attention(model)
    assert_w_serve_parity_unpatched()
    eff_max_rank = max(128, cfg.max_cum_rank) if is_routed else cfg.max_cum_rank
    inject_info = inject_qwen4_selective_shared_moe(
        model, r=cfg.lora_r, max_cum_rank=eff_max_rank, lora_alpha=cfg.lora_alpha
    )
    frozen_before = checksum_frozen_moe_params(model)
    frozen_cov_before = summarize_frozen_audit_coverage(model, frozen_before)

    named_adapters: list[tuple[str, AnchorRefreshLoRALinear]] = [
        (full_name, mod) for full_name, mod in model.named_modules() if is_anchor_refresh_adapter(mod)
    ]
    router = SkillExpertRouter() if is_routed else None
    stage_experts: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    bank_stage_skills: dict[int, list[dict[str, Any]]] = {}
    next_custom_bank_sid = 100000
    active_loaded_route: list[tuple[int, ...] | None] = [None]

    def _reset_routed_adapter() -> None:
        with torch.no_grad():
            for _name, mod in named_adapters:
                dev_m = mod.base.weight.device
                mod.cum_B = torch.empty((mod.out_features, 0), device=dev_m, dtype=torch.float32)
                mod.cum_A = torch.empty((0, mod.in_features), device=dev_m, dtype=torch.float32)
                nn.init.normal_(mod.lora_A, std=1.0 / math.sqrt(mod.in_features))
                mod.lora_B.zero_()
        active_loaded_route[0] = None

    def _apply_routed_route(route_ids: tuple[int, ...]) -> None:
        if active_loaded_route[0] == route_ids:
            return
        if not route_ids:
            for _name, mod in named_adapters:
                dev_m = mod.base.weight.device
                mod.cum_B = torch.empty((mod.out_features, 0), device=dev_m, dtype=torch.float32)
                mod.cum_A = torch.empty((0, mod.in_features), device=dev_m, dtype=torch.float32)
                mod.mode = "base"
            active_loaded_route[0] = ()
            return
        for name, mod in named_adapters:
            dev_m = mod.base.weight.device
            b_parts: list[torch.Tensor] = []
            a_parts: list[torch.Tensor] = []
            for sid in route_ids:
                exp = stage_experts.get(sid)
                if exp is not None and name in exp:
                    b_cpu, a_cpu = exp[name]
                    b_parts.append(b_cpu.to(device=dev_m, dtype=torch.float32))
                    a_parts.append(a_cpu.to(device=dev_m, dtype=torch.float32))
            if b_parts:
                mod.cum_B = torch.cat(b_parts, dim=1) if len(b_parts) > 1 else b_parts[0]
                mod.cum_A = torch.cat(a_parts, dim=0) if len(a_parts) > 1 else a_parts[0]
            else:
                mod.cum_B = torch.empty((mod.out_features, 0), device=dev_m, dtype=torch.float32)
                mod.cum_A = torch.empty((0, mod.in_features), device=dev_m, dtype=torch.float32)
            mod.mode = "ckpt"
        active_loaded_route[0] = route_ids

    def _extract_lora_to_cpu() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        exp: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, mod in named_adapters:
            s_root = math.sqrt(max(float(mod.scale), 1e-12))
            b_cpu = (mod.lora_B.detach().float() * s_root).half().cpu()
            a_cpu = (mod.lora_A.detach().float() * s_root).half().cpu()
            exp[name] = (b_cpu, a_cpu)
        return exp

    def _routed_probe_logits(sk: dict[str, Any], stage_ref: int) -> torch.Tensor:
        assert router is not None
        xp, _yp, mp = batch_for_stage(stage_ref, [sk], cfg.seed)
        last_pos = int(mp[0].nonzero(as_tuple=False)[-1].item())
        trim_len = min(int(xp.shape[1]), last_pos + 1)
        route_ids = router.route(str(sk["prompt"]))
        with torch.no_grad():
            _apply_routed_route(route_ids)
            return _extract_logits(model(xp[0:1, :trim_len]))[0, -1, :].float().cpu()

    def _routed_batch_dispatch(
        prompts: list[str],
        generate_group_fn: Callable[[list[str]], list[str]],
    ) -> list[str]:
        assert router is not None
        if not prompts:
            return []
        grouped_idx: dict[tuple[int, ...], list[int]] = {}
        for idx, pr in enumerate(prompts):
            r_ids = router.route(pr)
            grouped_idx.setdefault(r_ids, []).append(idx)
        out: list[str] = [""] * len(prompts)
        n_groups = len(grouped_idx)
        for g_done, (r_ids, idxs) in enumerate(grouped_idx.items(), 1):
            sub_prompts = [prompts[i] for i in idxs]
            _apply_routed_route(r_ids)
            sub_gens = generate_group_fn(sub_prompts)
            for orig_i, g_txt in zip(idxs, sub_gens, strict=True):
                out[orig_i] = g_txt
            if n_groups >= 5 and (g_done % 5 == 0 or g_done == n_groups):
                print(
                    f"ROUTED_EVAL_PROGRESS done={g_done}/{n_groups} prompts={len(prompts)}",
                    flush=True,
                )
        return out

    active_skill_ids: set[str] = set()
    retracted_skill_ids: set[str] = set()
    primary_skill_carriers: dict[str, set[int]] = {}
    historical_primary_carriers: dict[str, set[int]] = {}
    historical_replay_carriers: dict[str, set[int]] = {}
    stage_primary_skills: dict[int, list[dict[str, Any]]] = {}
    stage_replay_skills: dict[int, list[dict[str, Any]]] = {}
    replay_source_stages: dict[int, list[int]] = {}
    replay_pool: list[int] = []
    eval_trajectory: list[dict[str, Any]] = []
    retraction_events: list[dict[str, Any]] = []
    anchor_refreshes_done: list[int] = []
    swap_ms_list: list[float] = []
    early_retention_curve: list[tuple[int, float]] = []
    early_survivor_curve: list[tuple[int, float]] = []
    midrun_frozen_audits: list[dict[str, Any]] = []
    r16_w_serve_swap_report: dict[str, Any] | None = None
    holdout_false_activations = 0

    def _train_routed_expert_batch(
        stage_ref: int,
        target_skills: list[dict[str, Any]],
        *,
        bank_sid: int,
    ) -> float:
        assert router is not None
        _reset_routed_adapter()
        bx, by, bm = batch_for_stage(stage_ref, target_skills, cfg.seed)
        for _name, mod in named_adapters:
            mod.mode = "active"
        params = assert_only_lora_params_trainable(model)
        opt = torch.optim.AdamW(params, lr=cfg.lr)
        last_l = 0.0
        for _ in range(cfg.steps_per_stage):
            opt.zero_grad(set_to_none=True)
            last_l = token_weighted_microbatch_backward(
                model=model,
                x_in=bx,
                y_tgt=by,
                r_mask=bm,
                t_anchor=None,
                t_ckpt=None,
                lam_anchor=0.0,
                lam_ckpt=0.0,
                chunk_rows=cfg.chunk_rows,
                loss_scale=1.0,
            )
            for p in params:
                if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                    raise RuntimeError(f"Non-finite grad at stage={stage_ref} bank_sid={bank_sid} arm={cfg.arm}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        stage_experts[bank_sid] = _extract_lora_to_cpu()
        bank_stage_skills[bank_sid] = list(target_skills)
        for s_item in target_skills:
            sid_u = str(s_item["skill_id"])
            fn_m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(s_item.get("signature", "")))
            fn_name = fn_m.group(1) if fn_m else str(s_item.get("name", ""))
            router.admit(skill_id=sid_u, fn_name=fn_name, bank_stage_id=bank_sid)
            primary_skill_carriers.setdefault(sid_u, set()).add(bank_sid)
            historical_primary_carriers.setdefault(sid_u, set()).add(bank_sid)
        _reset_routed_adapter()
        return last_l

    try:
        if is_routed:
            setattr(model, "_vbm_route_batch_fn", _routed_batch_dispatch)

        for stage_1based in range(1, n_stages + 1):
            stage_skills = s100["skills_by_stage"].get(stage_1based, [])
            for sk in stage_skills:
                active_skill_ids.add(str(sk["skill_id"]))

            # Cross-epoch retraction at [12, 30, 60, 85] BEFORE consolidating replacement v2 skills.
            collateral_skills: list[dict[str, Any]] = []
            collateral_groups: list[list[dict[str, Any]]] = []
            if stage_1based in retraction_stages:
                events = s100["retractions_by_stage"].get(stage_1based, [])
                admitted_to_revoke: set[int] = set()
                if not is_routed:
                    admitted_to_revoke = {int(ev["admitted_stage"]) for ev in events}
                for ev in events:
                    r_sid = str(ev["retracted"])
                    active_skill_ids.discard(r_sid)
                    retracted_skill_ids.add(r_sid)
                    admitted_to_revoke.update(primary_skill_carriers.get(r_sid, set()))
                requested_revoked_sorted = sorted(admitted_to_revoke)

                if is_routed:
                    assert router is not None
                    untouched_before: dict[str, torch.Tensor] = {}
                    untouched_sks: dict[str, dict[str, Any]] = {}
                    for prev_st in range(1, stage_1based):
                        for psk in s100["skills_by_stage"].get(prev_st, []):
                            psid = str(psk["skill_id"])
                            if psid in retracted_skill_ids:
                                continue
                            if not (primary_skill_carriers.get(psid, set()) & admitted_to_revoke):
                                untouched_sks[psid] = psk
                    for psid in list(untouched_sks.keys())[-3:]:
                        untouched_before[psid] = _routed_probe_logits(untouched_sks[psid], stage_1based)

                    for ev in events:
                        router.retract(str(ev["retracted"]))

                    seen_col_ids: set[str] = set()
                    live_stages_to_revoke = sorted(bs for bs in admitted_to_revoke if bs in stage_experts)
                    for st_rev in live_stages_to_revoke:
                        stage_experts.pop(st_rev, None)
                        bs_sibs: list[dict[str, Any]] = []
                        for sk in bank_stage_skills.pop(st_rev, []):
                            sid_c = str(sk["skill_id"])
                            if sid_c not in retracted_skill_ids and sid_c not in seen_col_ids:
                                seen_col_ids.add(sid_c)
                                collateral_skills.append(sk)
                                bs_sibs.append(sk)
                        for off in range(0, len(bs_sibs), 4):
                            collateral_groups.append(bs_sibs[off : off + 4])
                    for c_set in primary_skill_carriers.values():
                        c_set.difference_update(admitted_to_revoke)

                    _apply_routed_route(())
                    bleed_diffs = [
                        float((b_log - _routed_probe_logits(untouched_sks[usid], stage_1based)).abs().max().item())
                        for usid, b_log in untouched_before.items()
                    ]
                    ret_router_hits = 0
                    ret_delta_max = 0.0
                    retracted_lookup = {
                        str(sk["skill_id"]): sk
                        for rows in s100["skills_by_stage"].values()
                        for sk in rows
                    }
                    for ev in events:
                        r_sk = retracted_lookup.get(str(ev["retracted"]))
                        if r_sk is not None:
                            rr = router.route(str(r_sk["prompt"]))
                            ret_router_hits += len(rr)
                            _apply_routed_route(rr)
                            for _n, mod in named_adapters:
                                if mod.cum_A.shape[0] > 0:
                                    ret_delta_max = max(ret_delta_max, float((mod.cum_B @ mod.cum_A).abs().max().item()))

                    restored_count = 0
                    if cfg.readmit_collateral_on_retract and collateral_groups:
                        for sib_chunk in collateral_groups:
                            _train_routed_expert_batch(stage_1based, sib_chunk, bank_sid=next_custom_bank_sid)
                            next_custom_bank_sid += 1
                            restored_count += len(sib_chunk)
                    post_restore_diffs = [
                        float((b_log - _routed_probe_logits(untouched_sks[usid], stage_1based)).abs().max().item())
                        for usid, b_log in untouched_before.items()
                    ]

                    col_ids = sorted(str(sk["skill_id"]) for sk in collateral_skills) if cfg.readmit_collateral_on_retract else []
                    retraction_events.append(
                        {
                            "stage": stage_1based,
                            "collateral_rule": "uncrowded_base_anchored_sib_restore",
                            "requested_revoked_stages": requested_revoked_sorted,
                            "revoked_stages": live_stages_to_revoke,
                            "n_revoked_stages": len(live_stages_to_revoke),
                            "actually_removed_stages": live_stages_to_revoke,
                            "n_actually_removed_stages": len(live_stages_to_revoke),
                            "retracted_skill_ids": sorted(str(ev["retracted"]) for ev in events),
                            "collateral_readmitted_ids": col_ids,
                            "n_collateral": restored_count,
                            "collateral_expert_groups": len(collateral_groups),
                            "survivor_replay_rows_dropped": [],
                            "n_survivor_replay_rows_dropped": 0,
                            "retracted_primary_residual_stages": [],
                            "retracted_replay_residual_stages": [],
                            "retracted_skill_residual_stages": [],
                            "mode": "routed_expert_pop",
                            "min_exact": 1.0,
                            "min_anchor_exact": 1.0,
                            "cross_stage_functional_bleed_max_abs_logit_diff": round(max(bleed_diffs) if bleed_diffs else 0.0, 9),
                            "post_restore_bleed_max_abs_logit_diff": round(max(post_restore_diffs) if post_restore_diffs else 0.0, 9),
                            "retracted_weight_delta_max_abs": round(ret_delta_max, 9),
                            "retracted_router_hits": ret_router_hits,
                            "n_untouched_probed": len(bleed_diffs),
                        }
                    )
                elif is_vbm:
                    adapters = [mod for mod in model.modules() if is_anchor_refresh_adapter(mod)]
                    pre_live_union: set[int] = set()
                    for mod in adapters:
                        pre_live_union.update(mod.stage_factors.keys())
                        pre_live_union.update(mod.anchor_stage_ids)
                    live_stages_to_revoke = admitted_to_revoke & pre_live_union
                    seen_col_ids = set()
                    for st_rev in sorted(live_stages_to_revoke):
                        carried_primary = stage_primary_skills.get(st_rev) or s100["skills_by_stage"].get(st_rev, [])
                        for sk in carried_primary:
                            sid_c = str(sk["skill_id"])
                            if sid_c not in retracted_skill_ids and sid_c not in seen_col_ids:
                                collateral_skills.append(sk)
                                seen_col_ids.add(sid_c)
                    unm_stats = [mod.un_merge_stages(live_stages_to_revoke, mode="rebuild") for mod in adapters]
                    for c_set in primary_skill_carriers.values():
                        c_set.difference_update(admitted_to_revoke)
                    replay_pool = [pst for pst in replay_pool if pst not in admitted_to_revoke]
                    live_bank_ids: set[int] = set()
                    live_anchor_ids: set[int] = set()
                    for mod in adapters:
                        live_bank_ids.update(mod.stage_factors.keys())
                        live_anchor_ids.update(mod.anchor_stage_ids)
                    live_union = live_bank_ids | live_anchor_ids
                    actually_removed_stages = sorted(live_stages_to_revoke - live_union)
                    dropped_replay_pairs: set[tuple[str, int]] = set()
                    for st_rem in actually_removed_stages:
                        for rsk in stage_replay_skills.get(st_rem, []):
                            sid_r = str(rsk["skill_id"])
                            if sid_r not in retracted_skill_ids:
                                dropped_replay_pairs.add((sid_r, st_rem))
                    dropped_replay_sorted = [[sid, st] for sid, st in sorted(dropped_replay_pairs)]
                    primary_residual_stages = sorted(
                        {
                            st
                            for r_sid in retracted_skill_ids
                            for st in (historical_primary_carriers.get(r_sid, set()) & live_union)
                        }
                    )
                    replay_residual_stages = sorted(
                        {
                            st
                            for r_sid in retracted_skill_ids
                            for st in (historical_replay_carriers.get(r_sid, set()) & live_union)
                        }
                    )
                    col_ids = (
                        sorted(str(sk["skill_id"]) for sk in collateral_skills)
                        if cfg.readmit_collateral_on_retract
                        else []
                    )
                    retraction_events.append(
                        {
                            "stage": stage_1based,
                            "collateral_rule": "primary_only",
                            "requested_revoked_stages": requested_revoked_sorted,
                            "revoked_stages": actually_removed_stages,
                            "n_revoked_stages": len(actually_removed_stages),
                            "actually_removed_stages": actually_removed_stages,
                            "n_actually_removed_stages": len(actually_removed_stages),
                            "retracted_skill_ids": sorted(str(ev["retracted"]) for ev in events),
                            "collateral_readmitted_ids": col_ids,
                            "n_collateral": len(col_ids),
                            "survivor_replay_rows_dropped": dropped_replay_sorted,
                            "n_survivor_replay_rows_dropped": len(dropped_replay_sorted),
                            "retracted_primary_residual_stages": primary_residual_stages,
                            "retracted_replay_residual_stages": replay_residual_stages,
                            "retracted_skill_residual_stages": primary_residual_stages,
                            "mode": "rebuild",
                            "min_exact": float(min(s["exact"] for s in unm_stats)) if unm_stats else 1.0,
                            "min_anchor_exact": float(min(s["anchor_exact"] for s in unm_stats)) if unm_stats else 1.0,
                        }
                    )
                else:
                    retraction_events.append(
                        {
                            "stage": stage_1based,
                            "collateral_rule": "primary_only",
                            "requested_revoked_stages": requested_revoked_sorted,
                            "revoked_stages": [],
                            "n_revoked_stages": 0,
                            "actually_removed_stages": [],
                            "n_actually_removed_stages": 0,
                            "retracted_skill_ids": sorted(str(ev["retracted"]) for ev in events),
                            "collateral_readmitted_ids": [],
                            "n_collateral": 0,
                            "survivor_replay_rows_dropped": [],
                            "n_survivor_replay_rows_dropped": 0,
                            "retracted_primary_residual_stages": requested_revoked_sorted,
                            "retracted_replay_residual_stages": [],
                            "retracted_skill_residual_stages": requested_revoked_sorted,
                            "mode": "none_seq_lora",
                        }
                    )

            if is_routed:
                live_stage_skills = [sk for sk in stage_skills if str(sk["skill_id"]) not in retracted_skill_ids]
                stage_primary_skills[stage_1based] = list(live_stage_skills)
                stage_replay_skills[stage_1based] = []
                last_step_loss = _train_routed_expert_batch(
                    stage_1based, live_stage_skills, bank_sid=stage_1based
                ) if live_stage_skills else 0.0
                ranks = [cfg.lora_r * max(len(stage_experts), 1)]
            else:
                train_skills = list(stage_skills)
                if is_vbm and cfg.readmit_collateral_on_retract and collateral_skills:
                    seen_ids = {str(s["skill_id"]) for s in train_skills}
                    for csk in collateral_skills:
                        if str(csk["skill_id"]) not in seen_ids:
                            train_skills.append(csk)
                            seen_ids.add(str(csk["skill_id"]))
                x_in, y_tgt, r_mask = batch_for_stage(stage_1based, train_skills, cfg.seed)

                replay_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                replay_skills_used: list[dict[str, Any]] = []
                if is_vbm and replay_pool and cfg.replay_k > 0:
                    eligible_stages = [
                        pst
                        for pst in replay_pool
                        if any(
                            str(sk["skill_id"]) not in retracted_skill_ids
                            for sk in (stage_primary_skills.get(pst) or s100["skills_by_stage"].get(pst, []))
                        )
                    ]
                    if eligible_stages:
                        picked = rng.sample(eligible_stages, k=min(cfg.replay_k, len(eligible_stages)))
                        replay_source_stages[stage_1based] = [int(p) for p in picked]
                        for pst in picked:
                            live_pst = [
                                sk
                                for sk in (stage_primary_skills.get(pst) or s100["skills_by_stage"].get(pst, []))
                                if str(sk["skill_id"]) not in retracted_skill_ids
                            ]
                            replay_batches.append(batch_for_stage(pst, live_pst, cfg.seed + stage_1based))
                            replay_skills_used.extend(live_pst)

                primary_dedup: list[dict[str, Any]] = []
                primary_sids: set[str] = set()
                for sk in train_skills:
                    sid_u = str(sk["skill_id"])
                    if sid_u not in primary_sids:
                        primary_sids.add(sid_u)
                        primary_dedup.append(sk)
                    primary_skill_carriers.setdefault(sid_u, set()).add(stage_1based)
                    historical_primary_carriers.setdefault(sid_u, set()).add(stage_1based)
                stage_primary_skills[stage_1based] = primary_dedup

                replay_only_dedup: list[dict[str, Any]] = []
                seen_replay_sids: set[str] = set()
                for sk in replay_skills_used:
                    sid_r = str(sk["skill_id"])
                    if sid_r not in primary_sids and sid_r not in seen_replay_sids:
                        seen_replay_sids.add(sid_r)
                        replay_only_dedup.append(sk)
                        historical_replay_carriers.setdefault(sid_r, set()).add(stage_1based)
                stage_replay_skills[stage_1based] = replay_only_dedup

                t_anchor = t_ckpt = None
                eff_lam_ckpt = cfg.lam_ckpt if stage_1based > 1 else 0.0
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
                for _ in range(cfg.steps_per_stage):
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
                    if is_vbm and replay_batches:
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
                            raise RuntimeError(f"Non-finite grad at stage={stage_1based} arm={cfg.arm}")
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

                ranks = [mod.commit_stage(stage_1based) for mod in model.modules() if is_anchor_refresh_adapter(mod)]
                replay_pool.append(stage_1based)

                if is_vbm and stage_1based in refresh_stages:
                    for mod in model.modules():
                        if is_anchor_refresh_adapter(mod):
                            mod.snapshot_anchor_bank()
                    anchor_refreshes_done.append(stage_1based)

            # Evaluate checkpoints
            if stage_1based in eval_stages:
                parity_metrics: dict[str, float] = {}
                swap_ms = 0.0
                if is_routed:
                    with torch.no_grad():
                        ev_metrics = eval_fn(model, stage_1based, s100, retracted_skill_ids)
                    if stage_1based == n_stages and cfg.probe_w_serve_parity and stage_experts:
                        sample_sids = sorted(stage_experts.keys())[-4:]
                        swap_ms_list_end, restore_ms_list_end, kl_list_end, agree_list_end, abs_list_end = [], [], [], [], []
                        exact_restore_all = 1.0
                        for psid in sample_sids:
                            _apply_routed_route((psid,))
                            psks = bank_stage_skills.get(psid) or stage_skills
                            px, _py, pm = batch_for_stage(stage_1based, [psks[0]], cfg.seed)
                            pr_row = probe_w_serve_vs_ckpt_parity(model, px[:1], pm[:1])
                            swap_ms_list_end.append(float(pr_row["w_serve_swap_ms"]))
                            restore_ms_list_end.append(float(pr_row["w_serve_restore_ms"]))
                            kl_list_end.append(float(pr_row["w_serve_vs_ckpt_kl"]))
                            agree_list_end.append(float(pr_row["w_serve_vs_ckpt_argmax_agree"]))
                            abs_list_end.append(float(pr_row["w_serve_vs_ckpt_max_abs"]))
                            exact_restore_all = min(exact_restore_all, float(pr_row["restore_base_exact"]))
                        _apply_routed_route(())
                        r16_w_serve_swap_report = {
                            "n_experts_benchmarked": len(sample_sids),
                            "swap_lora_rank": cfg.lora_r,
                            "w_serve_swap_ms_mean": round(statistics.fmean(swap_ms_list_end), 3),
                            "w_serve_restore_ms_mean": round(statistics.fmean(restore_ms_list_end), 3),
                            "w_serve_swap_cuda_synchronized": 1.0,
                            "w_serve_vs_ckpt_kl_max": round(max(kl_list_end), 8),
                            "w_serve_vs_ckpt_argmax_agree_min": round(min(agree_list_end), 6),
                            "w_serve_vs_ckpt_max_abs": round(max(abs_list_end), 6),
                            "restore_base_exact": exact_restore_all,
                        }
                        parity_metrics = {
                            "w_serve_swap_ms": r16_w_serve_swap_report["w_serve_swap_ms_mean"],
                            "w_serve_restore_ms": r16_w_serve_swap_report["w_serve_restore_ms_mean"],
                            "w_serve_swap_cuda_synchronized": 1.0,
                            "w_serve_vs_ckpt_kl": r16_w_serve_swap_report["w_serve_vs_ckpt_kl_max"],
                            "w_serve_vs_ckpt_argmax_agree": r16_w_serve_swap_report["w_serve_vs_ckpt_argmax_agree_min"],
                            "w_serve_vs_ckpt_max_abs": r16_w_serve_swap_report["w_serve_vs_ckpt_max_abs"],
                            "restore_base_exact": exact_restore_all,
                        }
                        swap_ms = float(parity_metrics["w_serve_swap_ms"])
                        swap_ms_list.append(round(swap_ms, 3))
                else:
                    adapters_eval = [mod for mod in model.modules() if is_anchor_refresh_adapter(mod)]
                    if cfg.eval_mode == "merged_serve":
                        cuda_devs = {m.base.weight.device for m in adapters_eval if m.base.weight.is_cuda}
                        for d in cuda_devs:
                            torch.cuda.synchronize(d)
                        t_sw = time.perf_counter()
                        for mod in adapters_eval:
                            mod.materialize_w_serve(sync=False)
                        for d in cuda_devs:
                            torch.cuda.synchronize(d)
                        swap_ms = (time.perf_counter() - t_sw) * 1000.0
                        swap_ms_list.append(round(swap_ms, 3))
                        with torch.no_grad():
                            ev_metrics = eval_fn(model, stage_1based, s100, retracted_skill_ids)
                        for mod in adapters_eval:
                            mod.restore_base(sync=False)
                        for d in cuda_devs:
                            torch.cuda.synchronize(d)
                    else:
                        for mod in adapters_eval:
                            mod.mode = "ckpt"
                        with torch.no_grad():
                            ev_metrics = eval_fn(model, stage_1based, s100, retracted_skill_ids)
                        if cfg.probe_w_serve_parity and stage_1based in cfg.w_serve_parity_stages:
                            parity_metrics = probe_w_serve_vs_ckpt_parity(model, x_in[:2], r_mask[:2])
                            swap_ms = float(parity_metrics.get("w_serve_swap_ms", 0.0))
                            swap_ms_list.append(round(swap_ms, 3))
                        for mod in adapters_eval:
                            mod.mode = "active"

                turnover = (
                    1.0 if is_routed else round((stage_1based * cfg.lora_r) / float(cfg.max_cum_rank), 3)
                )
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
                        "eval_mode": ("routed_ckpt" if is_routed else cfg.eval_mode),
                        "rank_bank_turnover": turnover,
                        "max_cum_rank": int(cfg.lora_r if is_routed else (max(ranks) if ranks else 0)),
                        "swap_ms": round(swap_ms, 3),
                        "loss": round(float(last_step_loss), 5),
                        **ev_metrics,
                        **parity_metrics,
                    }
                )

            if on_stage_complete is not None:
                stage_metrics: dict[str, Any] = {
                    "loss": round(float(last_step_loss), 5),
                    "max_cum_rank": int(cfg.lora_r if is_routed else (max(ranks) if ranks else 0)),
                    "rank_bank_turnover": (1.0 if is_routed else round((stage_1based * cfg.lora_r) / float(cfg.max_cum_rank), 3)),
                }
                if eval_trajectory and eval_trajectory[-1]["stage"] == stage_1based:
                    for k in (
                        "current_acc",
                        "early_retention",
                        "early_retention_survivor_10",
                        "overall_acc",
                        "holdout_acc",
                        "comp_5_45",
                        "comp_5_45_direct_merged",
                        "comp_5_45_weights_self_inline",
                        "comp_5_90",
                        "comp_5_90_direct_merged",
                        "comp_5_90_weights_self_inline",
                        "comp_weights_self_inline",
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

        if is_routed and router is not None:
            _apply_routed_route(())
            holdout_false_activations = sum(
                1 for h in s100.get("holdout", []) if router.route(str(h.get("prompt", "")))
            )
    finally:
        if hasattr(model, "_vbm_route_batch_fn"):
            delattr(model, "_vbm_route_batch_fn")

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

    routing_summary = router.snapshot_counts() if router is not None else None
    if routing_summary is not None:
        routing_summary["n_stage_experts_stored"] = len(stage_experts)
        routing_summary["holdout_false_activations"] = holdout_false_activations

    return {
        "arm": cfg.arm,
        "seed": cfg.seed,
        "stream_sha256": s100["stream_sha256"],
        "blackwell_attn_fix": attn_fix,
        "n_stages": n_stages,
        "final_rank_bank_turnover": (1.0 if is_routed else round((n_stages * cfg.lora_r) / float(cfg.max_cum_rank), 3)),
        "n_wrapped_bf16": inject_info["n_wrapped"],
        "frozen_moe_tensors_checked": len(frozen_before),
        "frozen_moe_tensors_mutated": len(mutated_frozen),
        "midrun_frozen_audits": midrun_frozen_audits,
        "frozen_audit_coverage": frozen_cov_after,
        "frozen_audit_unaudited_params": frozen_cov_before["unaudited_params"] + frozen_cov_after["unaudited_params"],
        "anchor_refreshes_done": anchor_refreshes_done,
        "erasure_policy": ("routed_expert_pop_with_sib_restore" if is_routed else "option_b_primary_only"),
        "w_serve_swap_cuda_synchronized": True,
        "replay_source_stages": replay_source_stages,
        "retraction_events": retraction_events,
        "routing_summary": routing_summary,
        "r16_w_serve_swap_report": r16_w_serve_swap_report,
        "max_retracted_primary_residuals": max(
            (len(ev.get("retracted_primary_residual_stages", [])) for ev in retraction_events), default=0
        ),
        "max_retracted_replay_residuals": max(
            (len(ev.get("retracted_replay_residual_stages", [])) for ev in retraction_events), default=0
        ),
        "stage1_current_acc": stage1_cur,
        "learnability_above_floor": learnability_ok,
        "early_retention_slope_per_10_stages": slope_10,
        "early_retention_active_cohort_slope_per_10_stages": slope_10,
        "early_retention_survivor_10_slope_per_10_stages": survivor_slope_10,
        "stage5_plus_45_comp": next((r.get("comp_5_45") for r in eval_trajectory if r["stage"] == 45), None),
        "stage5_plus_45_weights_self_inline": next((r.get("comp_5_45_weights_self_inline") for r in eval_trajectory if r["stage"] == 45), None),
        "stage5_plus_90_comp": next((r.get("comp_5_90") for r in eval_trajectory if r["stage"] == 90), None),
        "stage5_plus_90_weights_self_inline": next((r.get("comp_5_90_weights_self_inline") for r in eval_trajectory if r["stage"] == 90), None),
        "worst_checkpoint": worst_checkpoint,
        "mean_swap_ms": round(statistics.fmean(swap_ms_list), 3) if swap_ms_list else 0.0,
        "eval_trajectory": eval_trajectory,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
