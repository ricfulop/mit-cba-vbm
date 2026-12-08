"""Dimension-safe dual-anchor rsLoRA, sparse top-K KL, GQA SPECTRUM, and sweep specs for Qwen2.5 3B/7B."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

AdapterMode = Literal["base", "ckpt", "active"]

QWEN_TARGET_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
QWEN_KV_SUFFIXES: tuple[str, ...] = ("k_proj", "v_proj")


@dataclass(frozen=True)
class PretrainedModelSpec:
    model_id: str
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    d_ffn: int
    vocab_size: int
    qkv_bias: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_q_heads

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    def lora_param_count(self, r: int) -> int:
        q_o = 2 * r * (self.d_model + self.d_model)
        k_v = 2 * r * (self.d_model + self.d_kv)
        mlp = 3 * r * (self.d_model + self.d_ffn)
        return self.n_layers * (q_o + k_v + mlp)


QWEN_SPECS: dict[str, PretrainedModelSpec] = {
    "Qwen/Qwen2.5-3B-Instruct": PretrainedModelSpec(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        n_layers=36,
        d_model=2048,
        n_q_heads=16,
        n_kv_heads=2,
        d_ffn=11008,
        vocab_size=151936,
        qkv_bias=True,
    ),
    "Qwen/Qwen2.5-Coder-3B-Instruct": PretrainedModelSpec(
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        n_layers=36,
        d_model=2048,
        n_q_heads=16,
        n_kv_heads=2,
        d_ffn=11008,
        vocab_size=151936,
        qkv_bias=True,
    ),
    "Qwen/Qwen2.5-7B-Instruct": PretrainedModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        n_layers=28,
        d_model=3584,
        n_q_heads=28,
        n_kv_heads=4,
        d_ffn=18944,
        vocab_size=152064,
        qkv_bias=True,
    ),
    "Qwen/Qwen2.5-Coder-7B-Instruct": PretrainedModelSpec(
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        n_layers=28,
        d_model=3584,
        n_q_heads=28,
        n_kv_heads=4,
        d_ffn=18944,
        vocab_size=152064,
        qkv_bias=True,
    ),
}

HF_GPU_HOURLY_USD: dict[str, tuple[int, float]] = {
    "l4x1": (24, 0.80),
    "a10g-small": (24, 1.00),
    "l40sx1": (48, 1.80),
    "a100-large": (80, 2.50),
}


@dataclass(frozen=True)
class SlowLoopSweepConfig:
    arm_id: str
    stage_group: Literal["causal_ablation_3b", "hyperparam_sweep_3b", "scale_7b"]
    model_id: str
    trace_mode: Literal["scope_isolated", "unmasked_chain", "root_only"]
    lora_rank: int
    use_base_anchor: bool
    use_ckpt_anchor: bool
    lam_0_init: float = 1.00
    eps_0: float = 0.015
    lam_c_init: float = 0.35
    eps_c: float = 0.030
    spectrum_tau: float = 0.015
    spectrum_pen_weight: float = 0.030
    top_k_kl: int = 64
    max_cum_rank: int = 128
    hf_flavor: str = "l4x1"


LANE_B_SWEEP_MATRIX: tuple[SlowLoopSweepConfig, ...] = (
    # Group 1: Causal ablations on 3B (mirrors Phase 1 Target 5 factor isolation)
    SlowLoopSweepConfig(
        arm_id="full_herd_spectrum_r16",
        stage_group="causal_ablation_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="ablation_root_only_dual",
        stage_group="causal_ablation_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="root_only",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="ablation_unmasked_chain_dual",
        stage_group="causal_ablation_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="unmasked_chain",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="ablation_no_base_anchor",
        stage_group="causal_ablation_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=False,
        use_ckpt_anchor=True,
        lam_0_init=0.0,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="ablation_no_ckpt_anchor",
        stage_group="causal_ablation_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=False,
        lam_c_init=0.0,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    # Group 2: Fractional-factorial rank x KL budget x SPECTRUM strength on 3B
    SlowLoopSweepConfig(
        arm_id="sweep_herd_only_no_spectrum",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.0,
        spectrum_pen_weight=0.0,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_rank_r8",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=8,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_rank_r32",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=32,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        max_cum_rank=192,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_rank_r64",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=64,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        max_cum_rank=256,
        hf_flavor="l40sx1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_tight_base_kl_eps0005",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        eps_0=0.005,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_loose_base_kl_eps0045",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        eps_0=0.045,
        spectrum_tau=0.015,
        hf_flavor="l4x1",
    ),
    SlowLoopSweepConfig(
        arm_id="sweep_strong_spectrum_tau005",
        stage_group="hyperparam_sweep_3b",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.050,
        spectrum_pen_weight=0.060,
        hf_flavor="l4x1",
    ),
    # Group 3: 7B scaling runs (triggered after 3B clears S_held > 0.35, BWT >= -0.02, G_ret >= 0.92)
    SlowLoopSweepConfig(
        arm_id="scale_7b_coder_full_herd_spectrum",
        stage_group="scale_7b",
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        max_cum_rank=128,
        hf_flavor="l40sx1",
    ),
    SlowLoopSweepConfig(
        arm_id="scale_7b_instruct_full_herd_spectrum",
        stage_group="scale_7b",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        trace_mode="scope_isolated",
        lora_rank=16,
        use_base_anchor=True,
        use_ckpt_anchor=True,
        spectrum_tau=0.015,
        max_cum_rank=128,
        hf_flavor="l40sx1",
    ),
)


@dataclass(frozen=True)
class SparseTopKTeacher:
    """CPU-offloadable top-K + exact-tail teacher distribution for V=152k LLMs."""

    top_idx: torch.Tensor
    top_logp: torch.Tensor
    tail_prob: torch.Tensor

    @property
    def num_tokens(self) -> int:
        return int(self.top_idx.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.top_idx.shape[1])

    def nbytes(self) -> int:
        return (
            self.top_idx.numel() * self.top_idx.element_size()
            + self.top_logp.numel() * self.top_logp.element_size()
            + self.tail_prob.numel() * self.tail_prob.element_size()
        )


@torch.no_grad()
def extract_sparse_teacher(
    logits: torch.Tensor,
    response_mask: torch.Tensor,
    top_k: int = 64,
    chunk_rows: int = 256,
    cpu_offload: bool = True,
) -> SparseTopKTeacher:
    """Extract top-K token log-probs and tail mass on response-masked positions without full-V softmax."""
    flat = logits[response_mask]
    n_tok, vocab = flat.shape
    eff_k = min(top_k, vocab)
    idx_chunks: list[torch.Tensor] = []
    logp_chunks: list[torch.Tensor] = []
    tail_chunks: list[torch.Tensor] = []

    for st in range(0, n_tok, chunk_rows):
        sub = flat[st : st + chunk_rows].float()
        log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        vals, idx = torch.topk(sub, k=eff_k, dim=-1)
        t_logp = vals - log_z
        t_tail = (1.0 - t_logp.exp().sum(dim=-1)).clamp_min(0.0)
        if cpu_offload:
            idx_chunks.append(idx.to(device="cpu", dtype=torch.int32))
            logp_chunks.append(t_logp.to(device="cpu", dtype=torch.float32))
            tail_chunks.append(t_tail.to(device="cpu", dtype=torch.float32))
        else:
            idx_chunks.append(idx.to(dtype=torch.int32))
            logp_chunks.append(t_logp)
            tail_chunks.append(t_tail)

    if not idx_chunks:
        dev = "cpu" if cpu_offload else logits.device
        return SparseTopKTeacher(
            top_idx=torch.empty((0, eff_k), dtype=torch.int32, device=dev),
            top_logp=torch.empty((0, eff_k), dtype=torch.float32, device=dev),
            tail_prob=torch.empty((0,), dtype=torch.float32, device=dev),
        )

    return SparseTopKTeacher(
        top_idx=torch.cat(idx_chunks, dim=0),
        top_logp=torch.cat(logp_chunks, dim=0),
        tail_prob=torch.cat(tail_chunks, dim=0),
    )


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    teacher: SparseTopKTeacher,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Exact non-negative partitioned KL(teacher || student) over top-K + tail remainder."""
    flat = student_logits[response_mask]
    n_tok = flat.shape[0]
    if n_tok != teacher.num_tokens:
        raise ValueError(f"Masked token count mismatch: student={n_tok} vs teacher={teacher.num_tokens}")
    if n_tok == 0:
        return student_logits.sum() * 0.0

    total_kl = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    eps = 1e-12
    for st in range(0, n_tok, chunk_rows):
        en = min(n_tok, st + chunk_rows)
        sub = flat[st:en].float()
        t_idx = teacher.top_idx[st:en].to(device=sub.device, dtype=torch.long)
        t_logp = teacher.top_logp[st:en].to(device=sub.device, dtype=torch.float32)
        t_tail = teacher.tail_prob[st:en].to(device=sub.device, dtype=torch.float32)

        s_log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
        s_top_logp = sub.gather(-1, t_idx) - s_log_z
        t_p = t_logp.exp()
        kl_top = (t_p * (t_logp - s_top_logp)).sum(dim=-1)

        s_tail = (1.0 - s_top_logp.exp().sum(dim=-1)).clamp_min(eps)
        t_tail_log = torch.log(t_tail.clamp_min(eps))
        kl_tail = torch.where(t_tail > eps, t_tail * (t_tail_log - torch.log(s_tail)), torch.zeros_like(t_tail))
        total_kl = total_kl + (kl_top + kl_tail).clamp_min(0.0).sum()

    return total_kl / float(n_tok)


def update_lagrange_multiplier(
    lam: float,
    kl_val: float,
    eps_target: float,
    step_lr: float = 0.08,
    lam_min: float = 0.05,
    lam_max: float = 4.50,
) -> float:
    """Dual ascent update on KL constraint matching clm/slow_loop_lora.py."""
    ratio_err = min(1.0, kl_val / max(1e-8, eps_target) - 1.0)
    return max(lam_min, min(lam_max, lam + step_lr * ratio_err))


class DualAnchorLoRALinear(nn.Module):
    """Frozen linear projection (preserving Qwen QKV bias) + fp32 cumulative stage bank + rsLoRA + GQA SPECTRUM."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 16,
        alpha: float | None = None,
        max_cum_rank: int = 128,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.max_cum_rank = max_cum_rank
        self.scale = (alpha / math.sqrt(max(1, r))) if alpha is not None else (1.0 / math.sqrt(max(1, r)))

        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))

        self.register_buffer("cum_A", torch.empty((0, self.in_features), device=dev, dtype=torch.float32))
        self.register_buffer("cum_B", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32))
        self.mode: AdapterMode = "active"

        self.spectral_mu: torch.Tensor | None = None
        self.spectral_evecs: torch.Tensor | None = None
        self.spectral_t_tau: torch.Tensor | None = None
        self.capture_kv_grad: bool = False
        self.last_out: torch.Tensor | None = None
        # Per-merge spectral bookkeeping (Lane 2 long-horizon rank-saturation audit).
        self.last_merge_stats: dict[str, float] = {}
        # Periodic base-weight fold-in state: fp32 master of (theta_0 + all folded banks) and a CPU
        # bf16 snapshot of theta_0 so the frozen base can be restored bit-exactly between arms.
        self.fold_master: torch.Tensor | None = None
        self.theta0_cpu: torch.Tensor | None = None
        self.n_folds: int = 0
        self.last_fold_stats: dict[str, float] = {}
        # Lane 1 retraction: exact per-stage fp32 factors (B_s, A_s), each pre-scaled by sqrt(scale) so
        # Delta W_s = B_s @ A_s. `stage_location[s]` is "bank" or "folded"; `bank_lossless` stays True
        # only while the bank equals sum of in-bank stage factors exactly (no rank-cap truncation).
        self.track_stage_factors: bool = False
        self.stage_factor_device: str | None = None
        self.stage_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stage_location: dict[int, str] = {}
        self.retracted_stages: set[int] = set()
        self.bank_lossless: bool = True
        self.next_stage_id: int = 0
        self.last_unmerge_stats: dict[str, float] = {}

    @torch.no_grad()
    def fold_bank_into_base(self) -> dict[str, float]:
        """Fold the fp32 cumulative bank into the frozen base weight and empty the bank.

        The running weight theta_0 + sum(folded banks) is accumulated exactly in an fp32 master and
        rounded ONCE into the bf16 base each fold (no compounding rounding across folds). Returns the
        relative rounding error ||round(W32) - W_prev - dW|| / ||dW|| of this fold.
        """
        if self.cum_A.shape[0] == 0:
            self.last_fold_stats = {"fold_rel_err": 0.0, "fold_delta_fro": 0.0, "fold_rank": 0.0}
            return self.last_fold_stats
        w = self.base.weight
        if self.theta0_cpu is None:
            self.theta0_cpu = w.detach().to("cpu", copy=True)
        if self.fold_master is None:
            self.fold_master = w.detach().float().clone()
        d_w = self.cum_B @ self.cum_A  # fp32 [out, in]
        prev = w.detach().float().clone()  # .float() aliases an fp32 weight
        self.fold_master.add_(d_w)
        w.copy_(self.fold_master.to(dtype=w.dtype))
        realized = w.detach().float() - prev
        d_fro = float(torch.linalg.norm(d_w).item())
        err = float(torch.linalg.norm(realized - d_w).item()) / max(d_fro, 1e-30)
        rank_folded = int(self.cum_A.shape[0])
        for sid, loc in self.stage_location.items():
            if loc == "bank":
                self.stage_location[sid] = "folded"
        dev = w.device
        self.cum_A = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
        self.cum_B = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
        self.n_folds += 1
        self.last_fold_stats = {"fold_rel_err": err, "fold_delta_fro": d_fro, "fold_rank": float(rank_folded)}
        return self.last_fold_stats

    @torch.no_grad()
    def restore_theta0(self) -> None:
        """Undo every fold-in: copy the theta_0 snapshot back into the bf16 base and drop the master."""
        if self.theta0_cpu is not None:
            self.base.weight.copy_(self.theta0_cpu.to(self.base.weight.device))
        self.theta0_cpu = None
        self.fold_master = None
        self.n_folds = 0
        self.last_fold_stats = {}

    @torch.no_grad()
    def merge_stage_into_bank(self) -> int:
        """Fold stage rsLoRA into fp32 cumulative bank via thin QR+SVD without mutating bf16 base weights."""
        if self.r <= 0:
            return int(self.cum_A.shape[0])
        s_root = math.sqrt(self.scale)
        b_add = self.lora_B.detach().float() * s_root
        a_add = self.lora_A.detach().float() * s_root

        if not bool(torch.any(self.lora_B != 0)):
            # No optimizer step ran this stage (fully retracted window): merging would append r zero
            # columns. Keep the bank as is, but advance the stage counter so stage ids stay aligned.
            self.next_stage_id += 1
            rank_now = int(self.cum_A.shape[0])
            self.last_merge_stats = {
                "pre_rank": float(rank_now), "dropped_energy": 0.0, "total_energy": 0.0,
                "dropped_frac": 0.0, "stage_energy": 0.0,
            }
            nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
            return rank_now
        if self.track_stage_factors:
            sid = self.next_stage_id
            fdev = self.stage_factor_device or b_add.device
            self.stage_factors[sid] = (b_add.detach().clone().to(fdev), a_add.detach().clone().to(fdev))
            self.stage_location[sid] = "bank"
        self.next_stage_id += 1

        b_cat = b_add if self.cum_B.shape[1] == 0 else torch.cat([self.cum_B, b_add], dim=1)
        a_cat = a_add if self.cum_A.shape[0] == 0 else torch.cat([self.cum_A, a_add], dim=0)

        max_eff = min(self.max_cum_rank, self.in_features, self.out_features)
        pre_rank = int(b_cat.shape[1])
        stats: dict[str, float] = {
            "pre_rank": float(pre_rank),
            "dropped_energy": 0.0,
            "total_energy": 0.0,
            "dropped_frac": 0.0,
            "stage_energy": float(((b_add.T @ b_add) * (a_add @ a_add.T)).sum().item()),
        }
        if b_cat.shape[1] > max_eff:
            qb, rb = torch.linalg.qr(b_cat, mode="reduced")
            qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
            core = rb @ ra.T
            u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)
            keep = min(max_eff, len(s_c))
            e_all = s_c.double().pow(2)
            tot = float(e_all.sum().item())
            drop = float(e_all[keep:].sum().item())
            stats.update(dropped_energy=drop, total_energy=tot, dropped_frac=drop / max(tot, 1e-30))
            if drop > 0.0:
                self.bank_lossless = False
            s_half = torch.sqrt(s_c[:keep].clamp_min(0.0))
            b_cat = (qb @ u_c[:, :keep]) * s_half.unsqueeze(0)
            a_cat = s_half.unsqueeze(1) * (vh_c[:keep, :] @ qa.T)
        else:
            # ||B A||_F^2 = sum((B^T B) * (A A^T)) without materializing the dense update.
            stats["total_energy"] = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
        self.last_merge_stats = stats

        self.cum_B = b_cat.contiguous()
        self.cum_A = a_cat.contiguous()
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.lora_B.zero_()
        return int(self.cum_A.shape[0])

    @torch.no_grad()
    def reset_bank_and_rank(self, new_r: int | None = None, max_cum_rank: int | None = None, alpha: float | None = None) -> None:
        """Reset cumulative bank and stage LoRA to exact theta_0 (optionally changing LoRA rank r)."""
        dev = self.base.weight.device
        if max_cum_rank is not None:
            self.max_cum_rank = max_cum_rank
        if new_r is not None and new_r != self.r:
            self.r = new_r
            self.lora_A = nn.Parameter(torch.empty((new_r, self.in_features), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, new_r), device=dev, dtype=torch.float32))
        if alpha is not None or (new_r is not None and new_r != self.r):
            eff_r = max(1, self.r)
            self.scale = (alpha / math.sqrt(eff_r)) if alpha is not None else (1.0 / math.sqrt(eff_r))
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.lora_B.zero_()
        self.restore_theta0()
        self.cum_A = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
        self.cum_B = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
        self.clear_stage_tracking()
        self.mode = "active"
        self.spectral_mu = None
        self.spectral_evecs = None
        self.spectral_t_tau = None
        self.capture_kv_grad = False
        self.last_out = None

    def clear_stage_tracking(self) -> None:
        self.stage_factors = {}
        self.stage_location = {}
        self.retracted_stages = set()
        self.bank_lossless = True
        self.next_stage_id = 0
        self.last_unmerge_stats = {}

    @staticmethod
    def _lowrank_compress(
        b_cat: torch.Tensor, a_cat: torch.Tensor, max_rank: int, tol: float = 1e-5, ref_scale: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """Thin QR+SVD recompression of B_cat @ A_cat to <= max_rank; drops numerically-zero directions.

        Returns (B, A, dropped_energy, total_energy). Directions with s_i <= tol * s_max are treated as exact
        zeros (they arise when a retracted stage is subtracted from the bank) and do not count as dropped.
        """
        dev = b_cat.device
        if b_cat.shape[1] == 0:
            return b_cat, a_cat, 0.0, 0.0
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u_c, s_c, vh_c = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        e_all = s_c.double().pow(2)
        tot = float(e_all.sum().item())
        s_max = float(s_c[0].item()) if s_c.numel() else 0.0
        # ref_scale (Frobenius norm of the un-cancelled operands) keeps full cancellation from promoting fp32 noise.
        n_nonzero = int((s_c > tol * max(s_max, ref_scale, 1e-30)).sum().item())
        keep = min(max_rank, n_nonzero)
        drop = float(e_all[keep:n_nonzero].sum().item()) if n_nonzero > keep else 0.0
        if keep == 0:
            return (
                torch.empty((b_cat.shape[0], 0), device=dev, dtype=torch.float32),
                torch.empty((0, a_cat.shape[1]), device=dev, dtype=torch.float32),
                drop,
                tot,
            )
        s_half = torch.sqrt(s_c[:keep].clamp_min(0.0))
        b_new = (qb @ u_c[:, :keep]) * s_half.unsqueeze(0)
        a_new = s_half.unsqueeze(1) * (vh_c[:keep, :] @ qa.T)
        return b_new.contiguous(), a_new.contiguous(), drop, tot

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int] | list[int], mode: str = "subtract") -> dict[str, float]:
        """Remove the exact weight-space contribution Delta W_s = B_s A_s of retracted stages.

        - In-bank stages, mode="subtract": bank <- lowrank(bank - sum_s B_s A_s). Removes exactly what each
          stage added; equals sum of retained stages only if `bank_lossless` (no rank-cap truncation so far).
        - In-bank stages, mode="rebuild": bank <- lowrank(sum of retained in-bank stage factors). Always equals
          "never merged the retracted stages" when the retained rank fits the cap, but also undoes any
          earlier truncation loss of retained stages (changes their function if the bank was lossy).
        - Folded stages: fp32 master -= B_s A_s exactly, then a single bf16 re-round of the base weight.
        Returns stats incl. `exact` (1.0 when the post-retraction weights equal theta_0 + sum of retained
        Delta W up to fp32 / one bf16 rounding of the folded part).
        """
        if not self.track_stage_factors:
            raise RuntimeError("un_merge_stages requires track_stage_factors=True before the stages were merged")
        req = {int(s) for s in stage_ids}
        unknown = req - set(self.stage_factors)
        if unknown:
            raise KeyError(f"no tracked factors for stages {sorted(unknown)}")
        targets = req - self.retracted_stages
        dev = self.cum_A.device
        in_bank = sorted(s for s in targets if self.stage_location.get(s) == "bank")
        folded = sorted(s for s in targets if self.stage_location.get(s) == "folded")
        removed_energy = 0.0
        for s_id in targets:
            b_s, a_s = self.stage_factors[s_id]
            b_s, a_s = b_s.to(dev), a_s.to(dev)
            removed_energy += float(((b_s.T @ b_s) * (a_s @ a_s.T)).sum().item())
        was_lossless = self.bank_lossless
        max_eff = min(self.max_cum_rank, self.in_features, self.out_features)
        drop = 0.0
        if in_bank:
            if mode == "subtract":
                bs = [self.cum_B] + [-self.stage_factors[s][0].to(dev) for s in in_bank]
                as_ = [self.cum_A] + [self.stage_factors[s][1].to(dev) for s in in_bank]
            elif mode == "rebuild":
                keep_ids = sorted(
                    s for s, loc in self.stage_location.items()
                    if loc == "bank" and s not in self.retracted_stages and s not in targets
                )
                bs = [self.stage_factors[s][0].to(dev) for s in keep_ids]
                as_ = [self.stage_factors[s][1].to(dev) for s in keep_ids]
            else:
                raise ValueError(f"unknown un-merge mode {mode!r}")
            if bs:
                b_cat = torch.cat(bs, dim=1)
                a_cat = torch.cat(as_, dim=0)
            else:
                b_cat = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
                a_cat = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
            bank_energy = float(((self.cum_B.T @ self.cum_B) * (self.cum_A @ self.cum_A.T)).sum().item()) if self.cum_A.shape[0] else 0.0
            ref_scale = math.sqrt(max(bank_energy, 0.0) + removed_energy)
            self.cum_B, self.cum_A, drop, _ = self._lowrank_compress(b_cat, a_cat, max_eff, ref_scale=ref_scale)
            if mode == "rebuild":
                self.bank_lossless = drop == 0.0
            elif drop > 0.0:
                self.bank_lossless = False
        fold_rel_err = 0.0
        if folded:
            if self.fold_master is None:
                raise RuntimeError("folded stage without fp32 fold master")
            d_w = torch.zeros_like(self.fold_master)
            for s_id in folded:
                b_s, a_s = self.stage_factors[s_id]
                d_w.add_(b_s.to(dev) @ a_s.to(dev))
            w = self.base.weight
            prev = w.detach().float().clone()
            self.fold_master.sub_(d_w)
            w.copy_(self.fold_master.to(dtype=w.dtype))
            d_fro = float(torch.linalg.norm(d_w).item())
            fold_rel_err = float(torch.linalg.norm((w.detach().float() - prev) + d_w).item()) / max(d_fro, 1e-30)
        for s_id in targets:
            self.retracted_stages.add(s_id)
            self.stage_location[s_id] = "retracted"
        exact = 1.0 if (was_lossless and drop == 0.0) or (mode == "rebuild" and drop == 0.0) else 0.0
        self.last_unmerge_stats = {
            "n_retracted": float(len(targets)),
            "n_in_bank": float(len(in_bank)),
            "n_folded": float(len(folded)),
            "removed_energy": removed_energy,
            "recompress_dropped_energy": drop,
            "fold_unmerge_rel_err": fold_rel_err,
            "bank_rank_after": float(self.cum_A.shape[0]),
            "exact": exact,
        }
        return self.last_unmerge_stats

    @torch.no_grad()
    def retained_delta_residual(self) -> float:
        """||bank - sum of retained in-bank stage factors||_F / max(||sum retained||_F, eps), factored (no dense dW)."""
        dev = self.cum_A.device
        f64 = torch.float64  # Gram-product cancellation in fp32 leaves ~1e-4 noise (@thud #14924); diagnose in fp64
        keep_ids = sorted(s for s, loc in self.stage_location.items() if loc == "bank")
        bs = [self.cum_B.to(dev, f64)] + [-self.stage_factors[s][0].to(dev, f64) for s in keep_ids]
        as_ = [self.cum_A.to(dev, f64)] + [self.stage_factors[s][1].to(dev, f64) for s in keep_ids]
        b_cat, a_cat = torch.cat(bs, dim=1), torch.cat(as_, dim=0)
        num = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().clamp_min(0.0).sqrt().item())
        if not keep_ids:
            return num
        b_r = torch.cat([self.stage_factors[s][0].to(dev, f64) for s in keep_ids], dim=1)
        a_r = torch.cat([self.stage_factors[s][1].to(dev, f64) for s in keep_ids], dim=0)
        den = float(((b_r.T @ b_r) * (a_r @ a_r.T)).sum().clamp_min(0.0).sqrt().item())
        return num / max(den, 1e-30)

    def factored_spectrum_penalty(self) -> torch.Tensor:
        """Exact mean((dw.T @ evecs)^2 * (1 - mu)) in O(r * d_out^2 + r^2 * d_in) without materializing dw."""
        if self.spectral_mu is None or self.spectral_evecs is None or self.r <= 0:
            return self.lora_B.sum() * 0.0
        w_sqrt = torch.sqrt((1.0 - self.spectral_mu).clamp_min(0.0)).unsqueeze(1)
        m_mat = (self.spectral_evecs.T @ self.lora_B) * w_sqrt
        gram_b = m_mat.T @ m_mat
        gram_a = self.lora_A @ self.lora_A.T
        frob_sq = (self.scale * self.scale) * (gram_a * gram_b).sum()
        return frob_sq / float(self.in_features * self.out_features)

    @torch.no_grad()
    def apply_spectrum_proximal(self) -> None:
        if self.spectral_t_tau is not None:
            self.lora_B.copy_(self.spectral_t_tau @ self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "base" and self.n_folds > 0:
            raise RuntimeError("mode='base' after fold-in would not be theta_0; restore_theta0() first")
        out = self.base(x)
        if self.mode != "base" and self.cum_A.shape[0] > 0:
            x_f = x.float()
            cum_out = F.linear(F.linear(x_f, self.cum_A), self.cum_B)
            out = out + cum_out.to(dtype=out.dtype)
        if self.mode == "active" and self.r > 0:
            x_f = x.float()
            stg_out = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scale
            out = out + stg_out.to(dtype=out.dtype)
        if self.capture_kv_grad:
            if not out.requires_grad:
                out = out.requires_grad_(True)
            out.retain_grad()
            self.last_out = out
        return out


def inject_dual_anchor_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float | None = None,
    max_cum_rank: int = 128,
    target_suffixes: tuple[str, ...] = QWEN_TARGET_SUFFIXES,
) -> dict[str, DualAnchorLoRALinear]:
    """Replace matching nn.Linear projections in-place and freeze all non-LoRA parameters."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: dict[str, DualAnchorLoRALinear] = {}
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(full_name.endswith(sfx) for sfx in target_suffixes):
            if "." in full_name:
                parent_path, attr = full_name.rsplit(".", 1)
                parent = model.get_submodule(parent_path)
            else:
                parent, attr = model, full_name
            targets.append((parent, attr, full_name, mod))

    for parent, attr, full_name, lin in targets:
        node = DualAnchorLoRALinear(lin, r=r, alpha=alpha, max_cum_rank=max_cum_rank)
        setattr(parent, attr, node)
        wrapped[full_name] = node
    return wrapped


def set_adapter_mode(model: nn.Module, mode: AdapterMode) -> None:
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            mod.mode = mode


def set_stage_tracking(model: nn.Module, enabled: bool = True, factor_device: str | None = None) -> int:
    """Enable exact per-stage factor tracking (needed for retraction un-merge) on every wrapped module."""
    n = 0
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            mod.track_stage_factors = enabled
            mod.stage_factor_device = factor_device
            n += 1
    return n


@torch.no_grad()
def discard_stage_adapters(model: nn.Module) -> int:
    """Throw away the uncommitted stage rsLoRA (never merged): re-init A, zero B on every wrapped module."""
    n = 0
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            nn.init.normal_(mod.lora_A, std=1.0 / math.sqrt(mod.in_features))
            mod.lora_B.zero_()
            n += 1
    return n


def un_merge_all(model: nn.Module, stage_ids: set[int] | list[int], mode: str = "subtract") -> dict[str, float]:
    """Retract stages from every wrapped module; returns min/sum summary (exact = all modules exact)."""
    stats = [
        mod.un_merge_stages(stage_ids, mode=mode)
        for mod in model.modules()
        if isinstance(mod, DualAnchorLoRALinear)
    ]
    if not stats:
        return {}
    return {
        "n_modules": float(len(stats)),
        "exact_all": float(min(s["exact"] for s in stats)),
        "removed_energy": float(sum(s["removed_energy"] for s in stats)),
        "recompress_dropped_energy": float(sum(s["recompress_dropped_energy"] for s in stats)),
        "fold_unmerge_rel_err_max": float(max(s["fold_unmerge_rel_err"] for s in stats)),
        "bank_rank_after_max": float(max(s["bank_rank_after"] for s in stats)),
    }


def merge_all_stages(model: nn.Module) -> dict[str, int]:
    return {
        name: mod.merge_stage_into_bank()
        for name, mod in model.named_modules()
        if isinstance(mod, DualAnchorLoRALinear)
    }


def summarize_merge_stats(model: nn.Module) -> dict[str, float]:
    """Aggregate the last merge's singular-energy bookkeeping across every wrapped projection."""
    fracs: list[float] = []
    drop_sum = 0.0
    tot_sum = 0.0
    stage_sum = 0.0
    n_trunc = 0
    n = 0
    pre_rank_max = 0.0
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear) and mod.last_merge_stats:
            st = mod.last_merge_stats
            n += 1
            pre_rank_max = max(pre_rank_max, st["pre_rank"])
            fracs.append(st["dropped_frac"])
            drop_sum += st["dropped_energy"]
            tot_sum += st["total_energy"]
            stage_sum += st["stage_energy"]
            n_trunc += int(st["dropped_energy"] > 0.0)
    if n == 0:
        return {"dropped_frac_mean": 0.0, "dropped_frac_max": 0.0, "dropped_frac_global": 0.0,
                "dropped_over_stage_energy": 0.0, "n_truncated_modules": 0, "n_modules": 0, "pre_rank_max": 0.0}
    return {
        "dropped_frac_mean": float(sum(fracs) / n),
        "dropped_frac_max": float(max(fracs)),
        "dropped_frac_global": float(drop_sum / max(tot_sum, 1e-30)),
        "dropped_over_stage_energy": float(drop_sum / max(stage_sum, 1e-30)),
        "n_truncated_modules": n_trunc,
        "n_modules": n,
        "pre_rank_max": pre_rank_max,
    }


def fold_all_banks_into_base(model: nn.Module) -> dict[str, float]:
    """Periodic base-weight fold-in of every fp32 bank; returns rounding-error / rank summary."""
    errs: list[float] = []
    ranks: list[float] = []
    w_err = 0.0
    w_tot = 0.0
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            st = mod.fold_bank_into_base()
            if st["fold_delta_fro"] > 0.0:
                errs.append(st["fold_rel_err"])
                ranks.append(st["fold_rank"])
                w_err += (st["fold_rel_err"] * st["fold_delta_fro"]) ** 2
                w_tot += st["fold_delta_fro"] ** 2
    if not errs:
        return {"fold_rel_err_mean": 0.0, "fold_rel_err_max": 0.0, "fold_rel_err_global": 0.0,
                "fold_rank_max": 0.0, "n_folded_modules": 0}
    return {
        "fold_rel_err_mean": float(sum(errs) / len(errs)),
        "fold_rel_err_max": float(max(errs)),
        "fold_rel_err_global": float(math.sqrt(w_err / max(w_tot, 1e-30))),
        "fold_rank_max": float(max(ranks)),
        "n_folded_modules": len(errs),
    }


def reset_dual_anchor_model(
    model: nn.Module,
    new_r: int | None = None,
    max_cum_rank: int | None = None,
    alpha: float | None = None,
) -> list[nn.Parameter]:
    """Reset every DualAnchorLoRALinear to frozen theta_0 and return trainable stage LoRA parameters."""
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            mod.reset_bank_and_rank(new_r=new_r, max_cum_rank=max_cum_rank, alpha=alpha)
    return [p for p in model.parameters() if p.requires_grad]


def total_spectrum_penalty(model: nn.Module) -> torch.Tensor:
    pen: torch.Tensor | None = None
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear) and mod.spectral_mu is not None:
            term = mod.factored_spectrum_penalty()
            pen = term if pen is None else (pen + term)
    if pen is None:
        return torch.tensor(0.0)
    return pen


def apply_all_spectrum_proximal(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear) and mod.spectral_t_tau is not None:
            mod.apply_spectrum_proximal()


def calibrate_kv_spectrum(
    model: nn.Module,
    calibration_loss_fn,
    tau: float = 0.015,
    kv_suffixes: tuple[str, ...] = QWEN_KV_SUFFIXES,
) -> dict[str, tuple[float, float]]:
    """Compute SPECTRUM K/V sensitivity covariance and proximal T_tau across GQA projections."""
    if tau <= 0.0:
        for mod in model.modules():
            if isinstance(mod, DualAnchorLoRALinear):
                mod.spectral_mu = None
                mod.spectral_evecs = None
                mod.spectral_t_tau = None
        return {}

    kv_mods: list[tuple[str, DualAnchorLoRALinear]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, DualAnchorLoRALinear) and any(name.endswith(sfx) for sfx in kv_suffixes)
    ]
    prev_modes = {name: mod.mode for name, mod in kv_mods}
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if prev_use_cache is not None:
        model.config.use_cache = False
    for _, mod in kv_mods:
        mod.mode = "ckpt"
        mod.capture_kv_grad = True
        mod.last_out = None

    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats: dict[str, tuple[float, float]] = {}
    loss: torch.Tensor | None = None
    try:
        loss = calibration_loss_fn()
        loss.backward()

        with torch.no_grad():
            for name, mod in kv_mods:
                if mod.last_out is not None and mod.last_out.grad is not None:
                    g = mod.last_out.grad.detach().float().reshape(-1, mod.out_features)
                    cov = (g.T @ g) / float(max(1, g.shape[0]))
                    evals, evecs = torch.linalg.eigh(cov)
                    evals = evals.clamp_min(0.0)
                    lmax = float(evals.max().item())
                    mu = evals / lmax if lmax > 1e-12 else torch.ones_like(evals)
                    gains = 1.0 / (1.0 + tau * (1.0 - mu))
                    t_tau = (evecs * gains.unsqueeze(0)) @ evecs.T
                    mod.spectral_mu = mu
                    mod.spectral_evecs = evecs
                    mod.spectral_t_tau = t_tau
                    stats[name] = (float(mu.mean().item()), float(gains.min().item()))
    finally:
        for name, mod in kv_mods:
            mod.capture_kv_grad = False
            mod.last_out = None
            mod.mode = prev_modes[name]
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        del loss
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return stats


def estimate_vram_and_cost(
    config: SlowLoopSweepConfig,
    est_minutes: float,
    total_params_b: float | None = None,
    micro_batch: int = 4,
    seq_len: int = 384,
) -> dict[str, float | str]:
    """Estimate peak VRAM (GB) and HF dollar cost under bf16 base + fp32 CumulativeLoRABank + top-K KL."""
    spec = QWEN_SPECS[config.model_id]
    if total_params_b is None:
        total_params_b = 3.09 if "3B" in config.model_id else 7.62
    base_gb = total_params_b * 2.0
    lora_params = spec.lora_param_count(config.lora_rank)
    lora_opt_gb = (lora_params * 16.0) / 1e9
    cum_params = spec.lora_param_count(config.max_cum_rank)
    cum_bank_gb = (cum_params * 4.0) / 1e9
    act_gb = (micro_batch * seq_len * spec.d_model * spec.n_layers * 2.0 * 0.28) / 1e9 + 1.2
    peak_gb = base_gb + lora_opt_gb + cum_bank_gb + act_gb
    vram_cap_gb, hourly_usd = HF_GPU_HOURLY_USD[config.hf_flavor]
    cost_usd = hourly_usd * (est_minutes / 60.0)
    return {
        "arm_id": config.arm_id,
        "model_id": config.model_id,
        "hf_flavor": config.hf_flavor,
        "gpu_vram_gb": vram_cap_gb,
        "est_peak_vram_gb": round(peak_gb, 2),
        "fits_vram": float(peak_gb <= 0.90 * vram_cap_gb),
        "lora_params_m": round(lora_params / 1e6, 2),
        "cum_bank_gb": round(cum_bank_gb, 3),
        "est_minutes": est_minutes,
        "est_cost_usd": round(cost_usd, 3),
    }
