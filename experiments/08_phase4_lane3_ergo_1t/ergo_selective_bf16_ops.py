"""Lane 3 (Amazon-FMR/Ergo 1.1T) Selective-BF16 VBM Slow-Loop, Exact 262k Log-Space KL, & DSpark Sync.

Pinned architecture specs (verified by @serif #16068):
  - Amazon-FMR/Ergo @ 6c3135eb42c8ef2ae46eb693e1a503f57432ff26:
      63 MoE layers x 256 routed experts = 16,128 MXFP4 routed experts (STRICTLY FROZEN)
      20,935,868,416 BF16 elements (attention + shared experts + embeddings/norms)
      vocab_size = 262,144
  - Amazon-FMR/Ergo-dspark @ dd6ea892381880c614a3b6167efb37ebd6dc781f:
      5 draft layers, target hidden IDs [1, 16, 31, 46, 61], block_size = 8, rank = 256

Incorporates mandatory Phase 4 numerical fixes (#16074):
  - Exact log-space masked logsumexp tail KL (aa7c48a) for sharp 262,144-vocab logits
  - CPU float64 LAPACK safe_core_svd() to prevent CUDA 13.0 sm_100 cuSOLVER error 64
  - Fail-closed finite gradient guard before optimizer steps
  - Timed BF16 W_serve materialization/swap + exact fp32 stage-bank un_merge() rollback
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ERGO_PINNED_SHA = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
DSPARK_PINNED_SHA = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
ERGO_VOCAB_SIZE = 262_144
ERGO_ROUTED_EXPERTS_TOTAL = 63 * 256  # 16,128 MXFP4 routed experts
ERGO_BF16_ELEMENTS_EXPECTED = 20_935_868_416
DSPARK_TARGET_LAYER_IDS = (1, 16, 31, 46, 61)
DSPARK_BLOCK_SIZE = 8
DSPARK_RANK = 256

ParamRole = Literal[
    "bf16_selective_trainable",
    "mxfp4_routed_expert_frozen",
    "router_frozen",
    "dspark_draft",
    "other_frozen",
]

# Selective BF16 linear projections eligible for VBM LoRA on Ergo 1.1T (routers & routed experts excluded).
# Verified directly against Amazon-FMR/Ergo@6c3135eb model.safetensors.index.json (1,275 tensors: 256 trainable):
#   - 64 layers x 2 attention projections: layers.{L}.attention.{wqkv,wo}
#   - Layer 0 dense FFN projections: layers.0.feed_forward.{up,down}
#   - 63 MoE layers x 2 shared-expert projections: layers.{L}.feed_forward.shared_{up,down}_proj
ERGO_BF16_SELECTIVE_TOKENS = (
    # Exact Amazon-FMR/Ergo@6c3135eb checkpoint names
    ".attention.wqkv",
    ".attention.wo",
    ".feed_forward.shared_up_proj",
    ".feed_forward.shared_down_proj",
    ".feed_forward.up.weight",
    ".feed_forward.down.weight",
    # Legacy/toy HF Llama-style aliases kept for unit tests
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".self_attn.q_a_proj",
    ".self_attn.q_b_proj",
    ".self_attn.kv_a_proj_with_mqa",
    ".self_attn.kv_b_proj",
    ".shared_experts.gate_proj",
    ".shared_experts.up_proj",
    ".shared_experts.down_proj",
    ".shared_expert.gate_proj",
    ".shared_expert.up_proj",
    ".shared_expert.down_proj",
)
ERGO_EXACT_DENSE_FFN_SUFFIXES = (".feed_forward.up", ".feed_forward.down")
ERGO_ROUTED_EXPERT_MARKERS = (
    ".feed_forward.up_proj",
    ".feed_forward.down_proj",
    ".experts.",
    ".routed_experts.",
    "_blocks",
    "_scales",
    "mxfp4",
)
ERGO_ROUTER_MARKERS = (
    ".feed_forward.gate_kernel",
    ".feed_forward.router_bias",
    ".mlp.gate.",
    ".mlp.gate",
    ".router.",
    ".e_score_correction_bias",
)


def classify_ergo_parameter(name: str, dtype: torch.dtype | str | None = None) -> ParamRole:
    """Classify an Ergo 1.1T module/parameter name into strict VBM selective-BF16 vs frozen roles."""
    low = name.lower()
    if "dspark" in low or "draft" in low:
        return "dspark_draft"
    dtype_str = str(dtype).lower() if dtype is not None else ""
    if "uint8" in dtype_str or "u8" in dtype_str or any(m in low for m in ERGO_ROUTED_EXPERT_MARKERS):
        return "mxfp4_routed_expert_frozen"
    if any(low.endswith(m) or m in low for m in ERGO_ROUTER_MARKERS):
        if "gate_proj" not in low:
            return "router_frozen"
    if any(tok in low for tok in ERGO_BF16_SELECTIVE_TOKENS) or any(
        low.endswith(sfx) for sfx in ERGO_EXACT_DENSE_FFN_SUFFIXES
    ):
        return "bf16_selective_trainable"
    return "other_frozen"


@dataclass(frozen=True)
class ExactSparseTopKTeacher:
    """CPU-offloadable top-K + exact log-space tail teacher for 262,144-vocab Ergo 1.1T."""

    top_idx: torch.Tensor
    top_logp: torch.Tensor
    tail_logp: torch.Tensor
    tail_prob: torch.Tensor
    vocab_size: int

    @property
    def num_tokens(self) -> int:
        return int(self.top_idx.shape[0])


@torch.no_grad()
def extract_exact_sparse_teacher(
    logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    top_k: int = 64,
    chunk_rows: int = 32,
    cpu_offload: bool = True,
) -> ExactSparseTopKTeacher:
    """Extract top-K + exact masked-logsumexp tail log-probs without FP32 cancellation."""
    flat = logits[response_mask]
    n_tok, vocab = flat.shape
    eff_k = min(top_k, vocab)
    idx_chunks: list[torch.Tensor] = []
    logp_chunks: list[torch.Tensor] = []
    tlogp_chunks: list[torch.Tensor] = []
    tprob_chunks: list[torch.Tensor] = []

    for st in range(0, n_tok, chunk_rows):
        sub = flat[st : st + chunk_rows].float()
        log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        vals, idx = torch.topk(sub, k=eff_k, dim=-1)
        t_logp = vals - log_z
        masked = sub.scatter(-1, idx, float("-inf"))
        tail_logp = torch.logsumexp(masked, dim=-1) - log_z.squeeze(-1)
        tail_prob = torch.where(torch.isfinite(tail_logp), tail_logp.exp(), torch.zeros_like(tail_logp))
        if cpu_offload:
            idx_chunks.append(idx.to(device="cpu", dtype=torch.int32))
            logp_chunks.append(t_logp.to(device="cpu", dtype=torch.float32))
            tlogp_chunks.append(tail_logp.to(device="cpu", dtype=torch.float32))
            tprob_chunks.append(tail_prob.to(device="cpu", dtype=torch.float32))
        else:
            idx_chunks.append(idx.to(dtype=torch.int32))
            logp_chunks.append(t_logp)
            tlogp_chunks.append(tail_logp)
            tprob_chunks.append(tail_prob)

    if not idx_chunks:
        dev = "cpu" if cpu_offload else logits.device
        return ExactSparseTopKTeacher(
            top_idx=torch.empty((0, eff_k), dtype=torch.int32, device=dev),
            top_logp=torch.empty((0, eff_k), dtype=torch.float32, device=dev),
            tail_logp=torch.empty((0,), dtype=torch.float32, device=dev),
            tail_prob=torch.empty((0,), dtype=torch.float32, device=dev),
            vocab_size=vocab,
        )

    return ExactSparseTopKTeacher(
        top_idx=torch.cat(idx_chunks, dim=0),
        top_logp=torch.cat(logp_chunks, dim=0),
        tail_logp=torch.cat(tlogp_chunks, dim=0),
        tail_prob=torch.cat(tprob_chunks, dim=0),
        vocab_size=vocab,
    )


def exact_sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    teacher: ExactSparseTopKTeacher,
    *,
    chunk_rows: int = 32,
) -> torch.Tensor:
    """Exact log-space partitioned KL(teacher || student) matching aa7c48a with zero 1-sum(p) cancellation."""
    flat = student_logits[response_mask]
    n_tok = flat.shape[0]
    if n_tok != teacher.num_tokens:
        raise ValueError(f"Token count mismatch: student={n_tok} vs teacher={teacher.num_tokens}")
    if n_tok == 0:
        return student_logits.sum() * 0.0

    total_kl = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    for st in range(0, n_tok, chunk_rows):
        en = min(n_tok, st + chunk_rows)
        sub = flat[st:en].float()
        t_idx = teacher.top_idx[st:en].to(device=sub.device, dtype=torch.long)
        t_logp = teacher.top_logp[st:en].to(device=sub.device, dtype=torch.float32)
        t_tail_logp = teacher.tail_logp[st:en].to(device=sub.device, dtype=torch.float32)
        t_tail_p = teacher.tail_prob[st:en].to(device=sub.device, dtype=torch.float32)

        s_log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        s_top_logp = sub.gather(-1, t_idx) - s_log_z
        t_p = t_logp.exp()
        kl_top = (t_p * (t_logp - s_top_logp)).sum(dim=-1)

        masked_s = sub.scatter(-1, t_idx, float("-inf"))
        s_tail_logp = torch.logsumexp(masked_s, dim=-1) - s_log_z.squeeze(-1)
        valid_tail = (t_tail_p > 0.0) & torch.isfinite(t_tail_logp) & torch.isfinite(s_tail_logp)
        kl_tail = torch.where(valid_tail, t_tail_p * (t_tail_logp - s_tail_logp), torch.zeros_like(t_tail_p))
        total_kl = total_kl + (kl_top + kl_tail).clamp_min(0.0).sum()

    return total_kl / float(n_tok)


def safe_core_svd(core: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU float64 LAPACK SVD for small QR cores (avoids CUDA 13.0 sm_100 cuSOLVER error 64)."""
    if not bool(torch.isfinite(core).all().item()):
        raise ValueError(f"Non-finite QR core of shape {tuple(core.shape)}")
    dev = core.device
    core64 = core.detach().to(device="cpu", dtype=torch.float64)
    try:
        u64, s64, vh64 = torch.linalg.svd(core64, full_matrices=False)
    except Exception:
        import numpy as np

        u_np, s_np, vh_np = np.linalg.svd(core64.numpy(), full_matrices=False)
        u64, s64, vh64 = torch.from_numpy(u_np), torch.from_numpy(s_np), torch.from_numpy(vh_np)
    return (
        u64.to(device=dev, dtype=torch.float32),
        s64.to(device=dev, dtype=torch.float32),
        vh64.to(device=dev, dtype=torch.float32),
    )


def assert_finite_grads(params: list[nn.Parameter], *, require_all_connected: bool = False) -> float:
    """Fail-closed check before optimizer.step(): raises on any NaN/Inf gradient (and on empty/None grads if require_all_connected)."""
    if require_all_connected and not params:
        raise RuntimeError("assert_finite_grads(require_all_connected=True) received empty parameter list")
    sq_sum = 0.0
    n_none = 0
    for p in params:
        if p.grad is None:
            n_none += 1
            if require_all_connected:
                raise RuntimeError(f"Disconnected parameter with grad=None shape={tuple(p.shape)}")
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            raise RuntimeError(f"Non-finite gradient detected on param shape={tuple(p.shape)}")
        sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    if require_all_connected and sq_sum <= 0.0:
        raise RuntimeError(f"All gradients were zero (n_none={n_none}, n_params={len(params)})")
    return math.sqrt(sq_sum)


def _cuda_sync_if_needed(device: torch.device | None = None) -> None:
    """Synchronize CUDA before/after perf_counter() so GPU swap/restore timers measure kernel execution, not launch."""
    if device is not None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def _qr_core_frob_norm_f64(b_mat: torch.Tensor, a_mat: torch.Tensor) -> float:
    """Compute ||B @ A||_F in float64 via thin QR without forming an (out x in) matrix (@boop #17326)."""
    if b_mat.shape[1] == 0 or a_mat.shape[0] == 0:
        return 0.0
    b64 = b_mat.detach().to(device="cpu", dtype=torch.float64)
    a64 = a_mat.detach().to(device="cpu", dtype=torch.float64)
    rb = torch.linalg.qr(b64, mode="r").R
    ra = torch.linalg.qr(a64.T, mode="r").R
    return float(torch.linalg.norm(rb @ ra.T).item())


def _qr_core_frob_error_f64(
    b_post: torch.Tensor,
    a_post: torch.Tensor,
    stage_factors: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ordered_ids: list[int],
    out_features: int,
    in_features: int,
) -> tuple[float, float]:
    """Measure (abs_err, rel_err) of ||B_post@A_post - Sigma_{s in ordered_ids} b_s@a_s||_F in float64 via thin QR (@boop #17326)."""
    if not ordered_ids:
        abs_err = _qr_core_frob_norm_f64(b_post, a_post)
        return abs_err, abs_err
    b_surv = torch.cat([stage_factors[sid][0].detach().to(device="cpu", dtype=torch.float64) for sid in ordered_ids], dim=1)
    a_surv = torch.cat([stage_factors[sid][1].detach().to(device="cpu", dtype=torch.float64) for sid in ordered_ids], dim=0)
    ref_norm = _qr_core_frob_norm_f64(b_surv, a_surv)
    if b_post.shape[1] == 0:
        abs_err = ref_norm
    else:
        b_delta = torch.cat([b_post.detach().to(device="cpu", dtype=torch.float64), b_surv], dim=1)
        a_delta = torch.cat([a_post.detach().to(device="cpu", dtype=torch.float64), -a_surv], dim=0)
        abs_err = _qr_core_frob_norm_f64(b_delta, a_delta)
    rel_err = abs_err if ref_norm < 1e-12 else (abs_err / ref_norm)
    return abs_err, rel_err


class SelectiveBF16LoRALinear(nn.Module):
    """Selective BF16 projection with fp32 per-stage bank, rebuild-from-survivors un_merge(), and CUDA-synced W_serve swap."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 16,
        max_cum_rank: int = 192,
        lora_alpha: float = 8.0,
    ) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.max_cum_rank = max_cum_rank
        self.lora_alpha = float(lora_alpha)
        # rsLoRA scaling matching proven Lane 1A DualAnchorLoRALinear & Lane 2B 7997a49c (2.0 at alpha=8, r=16)
        self.scale = self.lora_alpha / math.sqrt(max(1, r))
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
        self._saved_base_bf16: torch.Tensor | None = None
        # Pre-cap truncation telemetry (@boop #17248, #17345, 0 extra SVDs)
        self.last_pre_cap_rank: int = 0
        self.last_commit_truncated: bool = False
        self.bank_lossless: bool = True
        self.anchor_bank_lossless: bool = True

    @torch.no_grad()
    def snapshot_anchor_bank(self) -> int:
        """Scheduled anchor refresh without folding into BF16 W_base (preserves cross-epoch un_merge)."""
        self.anchor_A = self.cum_A.detach().clone()
        self.anchor_B = self.cum_B.detach().clone()
        self.anchor_stage_ids = set(self.stage_factors.keys())
        self.anchor_bank_lossless = bool(self.bank_lossless)
        return int(self.anchor_A.shape[0])

    @staticmethod
    def _compress_ba_with_stats(
        b_cat: torch.Tensor, a_cat: torch.Tensor, max_rank: int, tol: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor, int, bool]:
        if b_cat.shape[1] == 0:
            return b_cat, a_cat, 0, False
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u_c, s_c, vh_c = safe_core_svd(rb @ ra.T)
        s_max = float(s_c[0].item()) if s_c.numel() else 0.0
        n_nz = int((s_c > tol * max(s_max, 1e-30)).sum().item())
        keep = min(max_rank, n_nz)
        truncated = n_nz > max_rank
        if keep == 0:
            return (
                torch.empty((b_cat.shape[0], 0), device=b_cat.device, dtype=torch.float32),
                torch.empty((0, a_cat.shape[1]), device=a_cat.device, dtype=torch.float32),
                n_nz,
                truncated,
            )
        rt = torch.sqrt(s_c[:keep])
        b_new = (qb @ u_c[:, :keep]) * rt.unsqueeze(0)
        a_new = rt.unsqueeze(1) * (vh_c[:keep, :] @ qa.T)
        return b_new, a_new, n_nz, truncated

    @staticmethod
    def _compress_ba(b_cat: torch.Tensor, a_cat: torch.Tensor, max_rank: int, tol: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
        b_new, a_new, _, _ = SelectiveBF16LoRALinear._compress_ba_with_stats(b_cat, a_cat, max_rank, tol=tol)
        return b_new, a_new

    @torch.no_grad()
    def reset_stage_lora(self, init_seed: int | None = None) -> None:
        """Reset stage LoRA A/B; when init_seed is supplied, use an isolated Generator so skipped stages never shift RNG."""
        if init_seed is None:
            nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        else:
            gen = torch.Generator(device="cpu").manual_seed(int(init_seed) & 0x7FFFFFFF)
            a_cpu = torch.empty((self.r, self.in_features), dtype=torch.float32, device="cpu").normal_(
                mean=0.0, std=1.0 / math.sqrt(self.in_features), generator=gen
            )
            self.lora_A.copy_(a_cpu.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
        self.lora_B.zero_()

    @torch.no_grad()
    def _rebuild_from_ids(self, ordered_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Rebuild cumulative (B, A) strictly from surviving stage_factors (ports Lane 2 68e88a0 _rebuild_from_ids)."""
        dev = self.base.weight.device
        cur_b = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
        cur_a = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
        lossless = True
        for sid in ordered_ids:
            b_cpu, a_cpu = self.stage_factors[sid]
            b_s = b_cpu.to(device=dev, dtype=torch.float32)
            a_s = a_cpu.to(device=dev, dtype=torch.float32)
            b_cat = torch.cat([cur_b, b_s], dim=1) if cur_b.shape[1] > 0 else b_s
            a_cat = torch.cat([cur_a, a_s], dim=0) if cur_a.shape[0] > 0 else a_s
            cur_b, cur_a, _, truncated = self._compress_ba_with_stats(b_cat, a_cat, self.max_cum_rank)
            lossless = lossless and (not truncated)
        return cur_b, cur_a, lossless

    @torch.no_grad()
    def commit_stage(self, stage_id: int, *, next_init_seed: int | None = None) -> int:
        s_root = math.sqrt(self.scale)
        b_s = self.lora_B.detach().float() * s_root
        a_s = self.lora_A.detach().float() * s_root
        self.stage_factors[stage_id] = (b_s.cpu().clone(), a_s.cpu().clone())
        b_cat = torch.cat([self.cum_B, b_s], dim=1) if self.cum_B.shape[1] > 0 else b_s
        a_cat = torch.cat([self.cum_A, a_s], dim=0) if self.cum_A.shape[0] > 0 else a_s
        self.cum_B, self.cum_A, n_nz, truncated = self._compress_ba_with_stats(b_cat, a_cat, self.max_cum_rank)
        self.last_pre_cap_rank = n_nz
        self.last_commit_truncated = truncated
        self.bank_lossless = self.bank_lossless and (not truncated)
        self.reset_stage_lora(init_seed=next_init_seed)
        return int(self.cum_A.shape[0])

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int] | list[int], *, exact_frob_tol: float = 1e-4) -> dict[str, Any]:
        """Rebuild cum and refreshed anchor banks strictly from surviving stage_factors and measure fp64 Frobenius residual."""
        if self._saved_base_bf16 is not None:
            self.restore_base()
        ids = sorted({int(sid) for sid in stage_ids if int(sid) in self.stage_factors})
        if not ids:
            return {
                "noop_already_retracted": True,
                "exact": None,
                "anchor_exact": None,
                "frob_abs_err": 0.0,
                "frob_rel_err": 0.0,
                "anchor_frob_abs_err": 0.0,
                "anchor_frob_rel_err": 0.0,
                "cum_lossless": bool(self.bank_lossless),
                "anchor_lossless": bool(self.anchor_bank_lossless),
                "rank_after": float(self.cum_A.shape[0]),
                "anchor_rank_after": float(self.anchor_A.shape[0]),
            }
        touched_anchor = False
        for sid in ids:
            self.stage_factors.pop(sid)
            if sid in self.anchor_stage_ids:
                self.anchor_stage_ids.discard(sid)
                touched_anchor = True

        surviving_cum = sorted(self.stage_factors.keys())
        self.cum_B, self.cum_A, cum_lossless = self._rebuild_from_ids(surviving_cum)
        self.bank_lossless = cum_lossless
        frob_abs_err, frob_rel_err = _qr_core_frob_error_f64(
            self.cum_B, self.cum_A, self.stage_factors, surviving_cum, self.out_features, self.in_features
        )
        exact_val = 1.0 if (cum_lossless and frob_rel_err <= exact_frob_tol) else 0.0

        surviving_anc = sorted(sid for sid in self.anchor_stage_ids if sid in self.stage_factors)
        if touched_anchor:
            self.anchor_stage_ids = set(surviving_anc)
            self.anchor_B, self.anchor_A, anchor_lossless = self._rebuild_from_ids(surviving_anc)
            self.anchor_bank_lossless = bool(anchor_lossless)
        else:
            anchor_lossless = bool(self.anchor_bank_lossless)
        anchor_frob_abs_err, anchor_frob_rel_err = _qr_core_frob_error_f64(
            self.anchor_B, self.anchor_A, self.stage_factors, surviving_anc, self.out_features, self.in_features
        )
        anchor_exact = 1.0 if (anchor_lossless and anchor_frob_rel_err <= exact_frob_tol) else 0.0

        return {
            "noop_already_retracted": False,
            "exact": exact_val,
            "anchor_exact": anchor_exact,
            "frob_abs_err": round(float(frob_abs_err), 10),
            "frob_rel_err": round(float(frob_rel_err), 10),
            "anchor_frob_abs_err": round(float(anchor_frob_abs_err), 10),
            "anchor_frob_rel_err": round(float(anchor_frob_rel_err), 10),
            "cum_lossless": bool(cum_lossless),
            "anchor_lossless": bool(anchor_lossless),
            "rank_after": float(self.cum_A.shape[0]),
            "anchor_rank_after": float(self.anchor_A.shape[0]),
        }

    @torch.no_grad()
    def materialize_w_serve(self) -> float:
        """Materialize BF16 W_serve = bf16(W_base + cum_B @ cum_A) in-place with CUDA synchronization."""
        dev = self.base.weight.device
        _cuda_sync_if_needed(dev)
        t0 = time.perf_counter()
        if self._saved_base_bf16 is None:
            self._saved_base_bf16 = self.base.weight.detach().clone()
        if self.cum_A.shape[0] > 0:
            delta = self.cum_B @ self.cum_A
            w_serve = (self._saved_base_bf16.float() + delta).to(dtype=self.base.weight.dtype)
            self.base.weight.copy_(w_serve)
        else:
            # Explicit empty-bank W_serve = bit-exact W_base (#17267 item 3)
            self.base.weight.copy_(self._saved_base_bf16)
        self.mode = "merged_serve"
        _cuda_sync_if_needed(dev)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def restore_base(self) -> float:
        """Restore bit-exact frozen base weight after BF16 W_serve serving with CUDA synchronization."""
        dev = self.base.weight.device
        _cuda_sync_if_needed(dev)
        t0 = time.perf_counter()
        if self._saved_base_bf16 is not None:
            self.base.weight.copy_(self._saved_base_bf16)
            self._saved_base_bf16 = None
        self.mode = "ckpt"
        _cuda_sync_if_needed(dev)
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


def set_ergo_adapter_mode(model: nn.Module, mode: Literal["base", "anchor", "ckpt", "active", "merged_serve"]) -> int:
    n = 0
    for mod in model.modules():
        if isinstance(mod, SelectiveBF16LoRALinear):
            mod.mode = mode
            n += 1
    return n


def snapshot_all_anchor_banks(model: nn.Module) -> dict[str, float]:
    ranks = [mod.snapshot_anchor_bank() for mod in model.modules() if isinstance(mod, SelectiveBF16LoRALinear)]
    return {"n_modules": float(len(ranks)), "max_anchor_rank": float(max(ranks) if ranks else 0)}


def commit_all_stages(model: nn.Module, stage_id: int) -> dict[str, float]:
    mods = [mod for mod in model.modules() if isinstance(mod, SelectiveBF16LoRALinear)]
    ranks = [mod.commit_stage(stage_id) for mod in mods]
    pre_caps = [mod.last_pre_cap_rank for mod in mods]
    n_trunc = sum(1 for mod in mods if mod.last_commit_truncated)
    lossless_all = all(mod.bank_lossless for mod in mods) if mods else True
    return {
        "n_modules": float(len(ranks)),
        "max_cum_rank": float(max(ranks) if ranks else 0),
        "max_pre_cap_rank": float(max(pre_caps) if pre_caps else 0),
        "n_truncated_modules": float(n_trunc),
        "bank_lossless_all": 1.0 if lossless_all else 0.0,
    }


def un_merge_all_ergo(model: nn.Module, stage_ids: set[int] | list[int], *, exact_frob_tol: float = 1e-4) -> dict[str, Any]:
    stats = [
        mod.un_merge_stages(stage_ids, exact_frob_tol=exact_frob_tol)
        for mod in model.modules()
        if isinstance(mod, SelectiveBF16LoRALinear)
    ]
    if not stats:
        return {
            "n_modules": 0.0,
            "n_non_noop_modules": 0.0,
            "noop_all": True,
            "exact_all": None,
            "anchor_exact_all": None,
            "max_frob_abs_err": 0.0,
            "max_frob_rel_err": 0.0,
            "max_anchor_frob_abs_err": 0.0,
            "max_anchor_frob_rel_err": 0.0,
            "max_rank_after": 0.0,
            "max_anchor_rank_after": 0.0,
        }
    non_noop = [s for s in stats if not s["noop_already_retracted"]]
    noop_all = len(non_noop) == 0
    exact_vals = [float(s["exact"]) for s in non_noop if s["exact"] is not None]
    anc_exact_vals = [float(s["anchor_exact"]) for s in non_noop if s["anchor_exact"] is not None]
    return {
        "n_modules": float(len(stats)),
        "n_non_noop_modules": float(len(non_noop)),
        "noop_all": noop_all,
        "exact_all": float(min(exact_vals)) if exact_vals else None,
        "anchor_exact_all": float(min(anc_exact_vals)) if anc_exact_vals else None,
        "max_frob_abs_err": float(max(s.get("frob_abs_err", 0.0) for s in stats)),
        "max_frob_rel_err": float(max(s["frob_rel_err"] for s in stats)),
        "max_anchor_frob_abs_err": float(max(s.get("anchor_frob_abs_err", 0.0) for s in stats)),
        "max_anchor_frob_rel_err": float(max(s["anchor_frob_rel_err"] for s in stats)),
        "max_rank_after": float(max(s["rank_after"] for s in stats)),
        "max_anchor_rank_after": float(max(s["anchor_rank_after"] for s in stats)),
    }


@torch.no_grad()
def _fast_ergo_tensor_fingerprint(t: torch.Tensor) -> str:
    """Single-sync-per-tensor 64 MiB GPU fingerprint + _version check (avoids 600 GB CPU OOM on Ergo MXFP4)."""
    import hashlib

    u8 = t.detach().contiguous().view(torch.uint8).reshape(-1)
    n = int(u8.numel())
    ver = int(getattr(t, "_version", -1))
    if n == 0:
        return f"empty:{tuple(t.shape)}:{t.dtype}:v{ver}"
    n4 = (n // 4) * 4
    acc_sum = torch.zeros((), device=u8.device, dtype=torch.int64)
    acc_wsum = torch.zeros((), device=u8.device, dtype=torch.int64)
    chunk_bytes = 64 * 1024 * 1024
    for idx_c, st in enumerate(range(0, n4, chunk_bytes), 1):
        sl32 = u8[st : min(n4, st + chunk_bytes)].view(torch.int32).to(torch.int64)
        acc_sum = acc_sum + sl32.sum()
        w = torch.arange(1, sl32.numel() + 1, device=sl32.device, dtype=torch.int64) * (idx_c * 2654435761 & 0x7FFFFFFF)
        acc_wsum = acc_wsum + (sl32 * (w & 0xFFFF)).sum()
    tail_sum = int(u8[n4:].to(torch.int64).sum().item()) if n4 < n else 0
    s1, s2 = int(acc_sum.item()), int(acc_wsum.item())
    return hashlib.sha256(
        f"{tuple(t.shape)}|{t.dtype}|v{ver}|{n}|{s1}|{s2}|{tail_sum}".encode("utf-8")
    ).hexdigest()


def assert_only_ergo_lora_params_trainable(model: nn.Module) -> list[nn.Parameter]:
    """Fail closed if ANY non-LoRA Ergo parameter has requires_grad=True (closes @whir #16253 Gap 2)."""
    allowed_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, SelectiveBF16LoRALinear):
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
        raise RuntimeError(f"Non-LoRA Ergo parameters unexpectedly trainable before AdamW: {leaked[:10]}")
    if not trainable:
        raise RuntimeError("No trainable SelectiveBF16LoRALinear parameters found in Ergo model!")
    return trainable


def checksum_frozen_mxfp4_params(model: nn.Module) -> dict[str, str]:
    """Full-complement frozen audit: single-sync fingerprints for EVERY frozen param except wrapped LoRA base weights.

    Covers all 16,128 MXFP4 routed experts, routers, norms, embeddings, lm_head, and any unnamed frozen Ergo tensor,
    while asserting grad is None and trainable params are strictly LoRA A/B.
    """
    assert_only_ergo_lora_params_trainable(model)
    wrapped_base_ids: set[int] = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, SelectiveBF16LoRALinear)
        for p in mod.base.parameters()
    }
    digests: dict[str, str] = {}
    for name, p in model.named_parameters():
        if p.requires_grad or id(p) in wrapped_base_ids:
            continue
        if p.grad is not None:
            raise RuntimeError(f"Frozen Ergo parameter {name} unexpectedly accumulated a gradient!")
        digests[name] = _fast_ergo_tensor_fingerprint(p)
    return digests


def summarize_ergo_frozen_audit_coverage(model: nn.Module, digests: dict[str, str]) -> dict[str, Any]:
    """Verify complement accounting: audited_frozen + wrapped_base + trainable_lora == total_params (0 unaudited)."""
    wrapped_base_ids: set[int] = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, SelectiveBF16LoRALinear)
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
            f"Ergo complement frozen audit incomplete: unaudited_params={unaudited_params}, names={unaudited_names[:10]}"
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


def inject_ergo_selective_bf16_lora(
    model: nn.Module,
    *,
    r: int = 16,
    max_cum_rank: int = 192,
    lora_alpha: float = 8.0,
) -> dict[str, Any]:
    """Wrap ONLY selective BF16 projections; strictly freeze all MXFP4 routed experts & routers."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: dict[str, SelectiveBF16LoRALinear] = {}
    role_counts: dict[str, int] = {
        "bf16_selective_trainable": 0,
        "mxfp4_routed_expert_frozen": 0,
        "router_frozen": 0,
        "dspark_draft": 0,
        "other_frozen": 0,
    }
    to_wrap: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            role = classify_ergo_parameter(full_name, mod.weight.dtype)
            role_counts[role] += 1
            if role == "bf16_selective_trainable":
                parent_path, attr = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
                parent = model.get_submodule(parent_path) if parent_path else model
                to_wrap.append((parent, attr, full_name, mod))

    for parent, attr, full_name, lin in to_wrap:
        node = SelectiveBF16LoRALinear(lin, r=r, max_cum_rank=max_cum_rank, lora_alpha=lora_alpha)
        setattr(parent, attr, node)
        wrapped[full_name] = node

    return {"wrapped": wrapped, "role_counts": role_counts}


def materialize_all_w_serve(model: nn.Module) -> float:
    total_ms = 0.0
    for mod in model.modules():
        if isinstance(mod, SelectiveBF16LoRALinear):
            total_ms += mod.materialize_w_serve()
    return round(total_ms, 3)


def restore_all_base(model: nn.Module) -> float:
    total_ms = 0.0
    for mod in model.modules():
        if isinstance(mod, SelectiveBF16LoRALinear):
            total_ms += mod.restore_base()
    return round(total_ms, 3)


def sync_dspark_draft_step(
    draft_model: nn.Module,
    hidden_inputs: torch.Tensor,
    target_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    steps: int = 8,
    lr: float = 2e-3,
    top_k: int = 64,
) -> dict[str, float]:
    """Align DSpark 5-layer speculative draft head to consolidated BF16 W_serve logits via exact top-K KL."""
    teacher = extract_exact_sparse_teacher(target_logits.detach(), response_mask, top_k=top_k, cpu_offload=False)
    params = [p for p in draft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    kl_before = 0.0
    kl_after = 0.0
    for step_i in range(steps):
        opt.zero_grad(set_to_none=True)
        d_logits = draft_model(hidden_inputs)
        loss = exact_sparse_topk_kl_loss(d_logits, response_mask, teacher)
        if step_i == 0:
            kl_before = float(loss.item())
        loss.backward()
        assert_finite_grads(params)
        opt.step()
        kl_after = float(loss.item())
    return {"kl_before": round(kl_before, 6), "kl_after": round(kl_after, 6), "steps": float(steps)}
