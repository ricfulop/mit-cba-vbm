"""Phase 4 Hybrid Slow-Loop Operations for 3:1 Full-Attention + Gated DeltaNet Models (Qwen3.8-27B / Qwen4-35B-A3B).

Extends experiments/03_closed_loop_and_rollback/lib/qwen_slow_loop_ops.py without modifying legacy
Qwen2.5 behavior:
  - Exact backbone-scoped DualAnchorLoRALinear injection across full_attention (`self_attn`),
    Gated DeltaNet (`linear_attn`), and dense MLP (`mlp`), strictly excluding `mtp.*` and `visual.*`.
  - Materialized BF16 `W_serve` context manager with bit-exact CPU backup & restore.
  - Safe BF16 loader for `Qwen3_5ForConditionalGeneration` / causal LM checkpoints.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_OPS_PATH = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "03_closed_loop_and_rollback"
    / "lib"
    / "qwen_slow_loop_ops.py"
)


def _load_base_ops():
    mod_name = "vbm_qwen_slow_loop_ops"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(_OPS_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate qwen_slow_loop_ops at {_OPS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


base_ops = _load_base_ops()
DualAnchorLoRALinear = base_ops.DualAnchorLoRALinear
SparseTopKTeacher = base_ops.SparseTopKTeacher
extract_sparse_teacher = base_ops.extract_sparse_teacher
set_adapter_mode = base_ops.set_adapter_mode


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    teacher: SparseTopKTeacher,
    chunk_rows: int = 64,
) -> torch.Tensor:
    """Exact log-space partitioned KL(teacher || student) over top-K + tail remainder.

    Computes log(s_tail) = logsumexp(logits_outside_topK) - log_Z directly in log-space
    instead of log(1 - sum(p_topK)), eliminating fp32 catastrophic cancellation and 1/eps
    tail gradient spikes on sharp 248k/262k-vocab 27B+ models.
    """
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

        masked_tail = sub.scatter(-1, t_idx, float("-inf"))
        s_tail_logp = torch.logsumexp(masked_tail, dim=-1) - s_log_z.squeeze(-1)
        t_tail_log = torch.log(t_tail.clamp_min(eps))
        kl_tail = torch.where(
            (t_tail > eps) & torch.isfinite(s_tail_logp),
            t_tail * (t_tail_log - s_tail_logp),
            torch.zeros_like(t_tail),
        )
        total_kl = total_kl + (kl_top + kl_tail).clamp_min(0.0).sum()

    return total_kl / float(n_tok)
set_stage_tracking = base_ops.set_stage_tracking
merge_all_stages = base_ops.merge_all_stages
un_merge_all = base_ops.un_merge_all
summarize_merge_stats = base_ops.summarize_merge_stats
discard_stage_adapters = base_ops.discard_stage_adapters
reset_dual_anchor_model = base_ops.reset_dual_anchor_model


def safe_core_svd(core: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell/CUDA-13-safe SVD for small QR core matrices (<= ~256x256).

    On CUDA 13.0 sm_100, cuSOLVER fails to converge (error code 64) on rank-deficient
    matrices with repeated zero singular values (e.g. exact stage subtraction `bank - B_s A_s`
    or skinny DeltaNet gate projections `in_proj_a`/`in_proj_b` with out_features=48).
    Computing SVD on CPU in float64 LAPACK takes <0.3 ms for small cores, avoids cuSOLVER
    error 64 completely, and preserves machine-precision cancellation.
    """
    if not bool(torch.isfinite(core).all().item()):
        raise ValueError(f"Non-finite entries in QR core matrix of shape {tuple(core.shape)}")
    dev = core.device
    core_cpu64 = core.detach().to(device="cpu", dtype=torch.float64)
    try:
        u64, s64, vh64 = torch.linalg.svd(core_cpu64, full_matrices=False)
    except Exception:
        # Rare fallback: use numpy/scipy gesvd if divide-and-conquer fails
        import numpy as np

        u_np, s_np, vh_np = np.linalg.svd(core_cpu64.numpy(), full_matrices=False)
        u64 = torch.from_numpy(u_np)
        s64 = torch.from_numpy(s_np)
        vh64 = torch.from_numpy(vh_np)
    return (
        u64.to(device=dev, dtype=torch.float32),
        s64.to(device=dev, dtype=torch.float32),
        vh64.to(device=dev, dtype=torch.float32),
    )


def _patch_blackwell_safe_svd() -> None:
    """Patch DualAnchorLoRALinear._lowrank_compress and merge_stage_into_bank to use safe_core_svd."""
    if getattr(DualAnchorLoRALinear, "_blackwell_safe_svd_patched", False):
        return

    @staticmethod
    def _safe_lowrank_compress(
        b_cat: torch.Tensor,
        a_cat: torch.Tensor,
        max_rank: int,
        tol: float = 1e-5,
        ref_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        dev = b_cat.device
        if b_cat.shape[1] == 0:
            return b_cat, a_cat, 0.0, 0.0
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        core = rb @ ra.T
        u_c, s_c, vh_c = safe_core_svd(core)
        e_all = s_c.double().pow(2)
        tot = float(e_all.sum().item())
        s_max = float(s_c[0].item()) if s_c.numel() else 0.0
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
    def _safe_merge_stage_into_bank(self: Any) -> int:
        if self.r <= 0:
            return int(self.cum_A.shape[0])
        s_root = math.sqrt(self.scale)
        b_add = self.lora_B.detach().float() * s_root
        a_add = self.lora_A.detach().float() * s_root

        if not bool(torch.any(self.lora_B != 0)):
            self.next_stage_id += 1
            rank_now = int(self.cum_A.shape[0])
            self.last_merge_stats = {
                "pre_rank": float(rank_now),
                "dropped_energy": 0.0,
                "total_energy": 0.0,
                "dropped_frac": 0.0,
                "stage_energy": 0.0,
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
            u_c, s_c, vh_c = safe_core_svd(rb @ ra.T)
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
            stats["total_energy"] = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
        self.last_merge_stats = stats
        self.cum_B = b_cat.contiguous()
        self.cum_A = a_cat.contiguous()
        nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(self.in_features))
        self.lora_B.zero_()
        return int(self.cum_A.shape[0])

    DualAnchorLoRALinear._lowrank_compress = _safe_lowrank_compress
    DualAnchorLoRALinear.merge_stage_into_bank = _safe_merge_stage_into_bank

    _orig_forward = DualAnchorLoRALinear.forward

    def _anchor_aware_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "anchor":
            out = self.base(x)
            anc_a = getattr(self, "anchor_A", None)
            anc_b = getattr(self, "anchor_B", None)
            if anc_a is not None and anc_b is not None and anc_a.shape[0] > 0:
                x_f = x.float()
                anc_out = torch.nn.functional.linear(torch.nn.functional.linear(x_f, anc_a), anc_b)
                out = out + anc_out.to(dtype=out.dtype)
            return out
        return _orig_forward(self, x)

    _orig_unmerge = DualAnchorLoRALinear.un_merge_stages

    @torch.no_grad()
    def _anchor_aware_unmerge(self: Any, stage_ids: set[int] | list[int], mode: str = "subtract") -> dict[str, float]:
        req = {int(s) for s in stage_ids}
        stats = _orig_unmerge(self, stage_ids, mode=mode)
        anc_ids: set[int] = set(getattr(self, "anchor_stage_ids", set()))
        hit_anc = sorted(req & anc_ids)
        anc_exact = 1.0 if getattr(self, "anchor_lossless", True) else 0.0
        if hit_anc:
            dev = self.cum_A.device
            anc_a = getattr(self, "anchor_A", None)
            anc_b = getattr(self, "anchor_B", None)
            was_anc_lossless = bool(getattr(self, "anchor_lossless", True))
            max_eff = min(self.max_cum_rank, self.in_features, self.out_features)
            keep_anc = sorted(anc_ids - set(hit_anc))
            anc_drop = 0.0
            if mode == "rebuild":
                bs = [self.stage_factors[s][0].to(dev) for s in keep_anc if s in self.stage_factors]
                as_ = [self.stage_factors[s][1].to(dev) for s in keep_anc if s in self.stage_factors]
                if bs:
                    new_b, new_a, anc_drop, _tot = self._lowrank_compress(
                        torch.cat(bs, dim=1), torch.cat(as_, dim=0), max_eff
                    )
                else:
                    new_b = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
                    new_a = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
                self.anchor_B = new_b.contiguous()
                self.anchor_A = new_a.contiguous()
                self.anchor_lossless = anc_drop == 0.0
                anc_exact = 1.0 if anc_drop == 0.0 else 0.0
            else:
                if anc_a is not None and anc_b is not None and anc_a.shape[0] > 0:
                    bs = [anc_b.to(dev)] + [-self.stage_factors[s][0].to(dev) for s in hit_anc if s in self.stage_factors]
                    as_ = [anc_a.to(dev)] + [self.stage_factors[s][1].to(dev) for s in hit_anc if s in self.stage_factors]
                    anc_energy = float(((anc_b.T @ anc_b) * (anc_a @ anc_a.T)).sum().item())
                    rem_energy = sum(
                        float(((self.stage_factors[s][0].T @ self.stage_factors[s][0]) * (self.stage_factors[s][1] @ self.stage_factors[s][1].T)).sum().item())
                        for s in hit_anc if s in self.stage_factors
                    )
                    ref_scale = math.sqrt(max(anc_energy, 0.0) + max(rem_energy, 0.0))
                    new_b, new_a, anc_drop, _tot = self._lowrank_compress(
                        torch.cat(bs, dim=1), torch.cat(as_, dim=0), max_eff, ref_scale=ref_scale
                    )
                    self.anchor_B = new_b.contiguous()
                    self.anchor_A = new_a.contiguous()
                if anc_drop > 0.0:
                    self.anchor_lossless = False
                anc_exact = 1.0 if (was_anc_lossless and anc_drop == 0.0) else 0.0
            self.anchor_stage_ids = set(keep_anc)
        stats["anchor_exact"] = anc_exact
        return stats

    @torch.no_grad()
    def _anchor_retained_delta_residual(self: Any) -> float:
        """||anchor_bank - sum of surviving anchor stage factors||_F / ||sum surviving||_F in fp64."""
        anc_ids = sorted(getattr(self, "anchor_stage_ids", set()))
        anc_a = getattr(self, "anchor_A", None)
        anc_b = getattr(self, "anchor_B", None)
        if anc_a is None or anc_b is None:
            return 0.0
        dev = self.cum_A.device
        f64 = torch.float64
        bs = [anc_b.to(dev, f64)] + [-self.stage_factors[s][0].to(dev, f64) for s in anc_ids if s in self.stage_factors]
        as_ = [anc_a.to(dev, f64)] + [self.stage_factors[s][1].to(dev, f64) for s in anc_ids if s in self.stage_factors]
        if not bs:
            return 0.0
        b_cat, a_cat = torch.cat(bs, dim=1), torch.cat(as_, dim=0)
        num = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().clamp_min(0.0).sqrt().item())
        if not anc_ids:
            return num
        b_r = torch.cat([self.stage_factors[s][0].to(dev, f64) for s in anc_ids if s in self.stage_factors], dim=1)
        a_r = torch.cat([self.stage_factors[s][1].to(dev, f64) for s in anc_ids if s in self.stage_factors], dim=0)
        den = float(((b_r.T @ b_r) * (a_r @ a_r.T)).sum().clamp_min(0.0).sqrt().item())
        return num / max(den, 1e-30)

    DualAnchorLoRALinear.forward = _anchor_aware_forward
    DualAnchorLoRALinear.un_merge_stages = _anchor_aware_unmerge
    DualAnchorLoRALinear.anchor_retained_delta_residual = _anchor_retained_delta_residual
    DualAnchorLoRALinear._blackwell_safe_svd_patched = True


_patch_blackwell_safe_svd()


@torch.no_grad()
def snapshot_anchor_bank(model: nn.Module) -> dict[str, int]:
    """Snapshot each module's fp32 cumulative bank into its anchor bank without touching base weights."""
    n_modules = 0
    max_rank = 0
    max_folds = 0
    for mod in model.modules():
        if isinstance(mod, DualAnchorLoRALinear):
            mod.anchor_A = mod.cum_A.detach().clone()
            mod.anchor_B = mod.cum_B.detach().clone()
            mod.anchor_stage_ids = {
                s for s, loc in mod.stage_location.items() if loc == "bank" and s not in mod.retracted_stages
            }
            mod.anchor_lossless = bool(mod.bank_lossless)
            n_modules += 1
            max_rank = max(max_rank, int(mod.anchor_A.shape[0]))
            max_folds = max(max_folds, int(mod.n_folds))
    return {"n_modules": n_modules, "anchor_rank_max": max_rank, "n_folds_base_weights": max_folds}

FULL_ATTN_SUFFIXES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
LINEAR_ATTN_CORE_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
)
LINEAR_ATTN_GATE_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
)
DENSE_MLP_SUFFIXES: tuple[str, ...] = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

EXCLUDED_PREFIX_TOKENS: tuple[str, ...] = (
    "mtp.",
    ".mtp.",
    "visual.",
    ".visual.",
    "vision_tower.",
    ".vision_tower.",
    "multi_modal_projector.",
)


def _is_excluded_module(full_name: str) -> str | None:
    if full_name.startswith("mtp.") or ".mtp." in full_name:
        return "mtp"
    if (
        full_name.startswith("visual.")
        or ".visual." in full_name
        or "vision_tower" in full_name
        or "multi_modal_projector" in full_name
    ):
        return "visual"
    return None


def _is_language_layer_module(full_name: str) -> bool:
    return (".layers." in full_name or full_name.startswith("layers.")) and _is_excluded_module(full_name) is None


def classify_hybrid_linear(full_name: str, *, include_linear_gates: bool = True) -> str | None:
    """Return target category ('full_attn', 'linear_attn', 'mlp') or None."""
    if not _is_language_layer_module(full_name):
        return None
    if any(full_name.endswith("." + s) or full_name == s for s in FULL_ATTN_SUFFIXES):
        return "full_attn"
    lin_sfxs = LINEAR_ATTN_CORE_SUFFIXES + (LINEAR_ATTN_GATE_SUFFIXES if include_linear_gates else ())
    if any(full_name.endswith("." + s) or full_name == s for s in lin_sfxs):
        return "linear_attn"
    if any(full_name.endswith("." + s) or full_name == s for s in DENSE_MLP_SUFFIXES):
        return "mlp"
    return None


def audit_linear_modules(model: nn.Module) -> dict[str, Any]:
    """Inventory all nn.Linear modules by structural group before LoRA injection."""
    counts = {
        "total_linear": 0,
        "full_attn": 0,
        "linear_attn": 0,
        "mlp": 0,
        "excluded_mtp": 0,
        "excluded_visual": 0,
        "other_linear": 0,
    }
    samples: dict[str, list[str]] = {k: [] for k in counts if k != "total_linear"}
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        counts["total_linear"] += 1
        excl = _is_excluded_module(full_name)
        if excl == "mtp":
            counts["excluded_mtp"] += 1
            if len(samples["excluded_mtp"]) < 5:
                samples["excluded_mtp"].append(full_name)
            continue
        if excl == "visual":
            counts["excluded_visual"] += 1
            if len(samples["excluded_visual"]) < 5:
                samples["excluded_visual"].append(full_name)
            continue
        cat = classify_hybrid_linear(full_name, include_linear_gates=True)
        if cat is not None:
            counts[cat] += 1
            if len(samples[cat]) < 6:
                samples[cat].append(f"{full_name} {tuple(mod.weight.shape)}")
        else:
            counts["other_linear"] += 1
            if len(samples["other_linear"]) < 8:
                samples["other_linear"].append(f"{full_name} {tuple(mod.weight.shape)}")
    return {"counts": counts, "samples": samples}


def inject_hybrid_dual_anchor_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float | None = None,
    max_cum_rank: int = 192,
    include_full_attn: bool = True,
    include_linear_attn: bool = True,
    include_mlp: bool = True,
    include_linear_gates: bool = True,
) -> tuple[dict[str, DualAnchorLoRALinear], dict[str, int]]:
    """Wrap backbone full_attn + Gated DeltaNet linear_attn + MLP nn.Linear modules in-place."""
    for p in model.parameters():
        p.requires_grad_(False)

    allowed = set()
    if include_full_attn:
        allowed.add("full_attn")
    if include_linear_attn:
        allowed.add("linear_attn")
    if include_mlp:
        allowed.add("mlp")

    targets: list[tuple[nn.Module, str, str, nn.Linear, str]] = []
    category_counts = {"full_attn": 0, "linear_attn": 0, "mlp": 0}
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        cat = classify_hybrid_linear(full_name, include_linear_gates=include_linear_gates)
        if cat is None or cat not in allowed:
            continue
        if "." in full_name:
            parent_path, attr = full_name.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
        else:
            parent, attr = model, full_name
        targets.append((parent, attr, full_name, mod, cat))

    wrapped: dict[str, DualAnchorLoRALinear] = {}
    for parent, attr, full_name, lin, cat in targets:
        node = DualAnchorLoRALinear(lin, r=r, alpha=alpha, max_cum_rank=max_cum_rank)
        setattr(parent, attr, node)
        wrapped[full_name] = node
        category_counts[cat] += 1

    return wrapped, category_counts


def load_qwen35_bf16(
    model_id: str,
    *,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, Any, str]:
    """Load Qwen3.8-27B / Qwen3_5ForConditionalGeneration cleanly in BF16 on a single B200."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cfg = AutoConfig.from_pretrained(model_id)
    archs = list(getattr(cfg, "architectures", []) or [])
    loader_used = ""
    model = None

    # Prefer AutoModelForImageTextToText when Qwen3_5ForConditionalGeneration is declared,
    # falling back to AutoModelForCausalLM cleanly.
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "device_map": {"": device},
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation

    errors: list[str] = []
    if any("ConditionalGeneration" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
            loader_used = "AutoModelForImageTextToText"
        except Exception as exc:
            errors.append(f"AutoModelForImageTextToText: {type(exc).__name__}: {exc}")

    if model is None:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            loader_used = "AutoModelForCausalLM"
        except Exception as exc:
            errors.append(f"AutoModelForCausalLM: {type(exc).__name__}: {exc}")
            # Final fallback without attn_implementation override
            load_kwargs.pop("attn_implementation", None)
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
            loader_used = "AutoModelForImageTextToText(default_attn)"

    model.eval()
    return model, tokenizer, loader_used


class MaterializedWServeContext:
    """Temporarily materialize W_serve = bf16(W_base + cum_B @ cum_A) under mode='base' with exact restore."""

    def __init__(self, model: nn.Module, *, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._saved: list[tuple[DualAnchorLoRALinear, torch.Tensor]] = []
        self.prep_ms: float = 0.0
        self.restore_ms: float = 0.0
        self.n_merged: int = 0

    def __enter__(self) -> "MaterializedWServeContext":
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for mod in self.model.modules():
                if isinstance(mod, DualAnchorLoRALinear):
                    orig_cpu = mod.base.weight.detach().to("cpu", copy=True)
                    self._saved.append((mod, orig_cpu))
                    if mod.cum_A.shape[0] > 0:
                        w_serve = mod.base.weight.detach().float() + (mod.cum_B @ mod.cum_A)
                        mod.base.weight.copy_(w_serve.to(dtype=mod.base.weight.dtype))
                        del w_serve
                        self.n_merged += 1
        set_adapter_mode(self.model, "base")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.prep_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for mod, orig_cpu in self._saved:
                mod.base.weight.copy_(orig_cpu.to(device=mod.base.weight.device))
        self._saved.clear()
        set_adapter_mode(self.model, "ckpt")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.restore_ms = round((time.perf_counter() - t0) * 1000.0, 3)
