"""Exact Qwen4-35B-A3B selective-MoE target manifests for Lane 2A.

The HF CausalLM uses ``model.layers.{i}``; checkpoint/vLLM audit rows use
``model.language_model.layers.{i}``. Matching is by exact projection suffix and
the resolved module names are recorded so a future model revision fails closed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Literal

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
STRESS100 = ROOT / "experiments" / "08_phase4_lane2_stress100"
if str(STRESS100) not in sys.path:
    sys.path.insert(0, str(STRESS100))

import stress100_driver as D  # noqa: E402

Arm = Literal["S1", "S2", "S3"]


def _rs_lora_scale(lora_alpha: float | None, rank: int) -> float:
    return (
        float(lora_alpha) / (max(1, rank) ** 0.5)
        if lora_alpha is not None else 1.0 / (max(1, rank) ** 0.5)
    )

QSA_TOKENS = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
)
DELTANET_TOKENS = (
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".linear_attn.out_proj",
)
SHARED_EXPERT_TOKENS = (
    ".shared_expert.gate_proj",
    ".shared_expert.up_proj",
    ".shared_expert.down_proj",
)
S1_TOKENS = QSA_TOKENS + DELTANET_TOKENS
S2_TOKENS = S1_TOKENS + SHARED_EXPERT_TOKENS
S3_TOKENS = S2_TOKENS
ARM_TOKENS: dict[Arm, tuple[str, ...]] = {"S1": S1_TOKENS, "S2": S2_TOKENS, "S3": S3_TOKENS}

_FUSED_EXPERT_SUFFIX = ".mlp.experts"
_FORBIDDEN_TARGET_MARKERS = (
    ".mtp.", "mtp.", ".visual.", "visual.", ".ple.", "ple_embedding",
    ".indexer.", "hyper_connection", ".routed_experts.", "embed_tokens", "lm_head",
)


@dataclass(frozen=True)
class ArmTargetPlan:
    arm: Arm
    linear_tokens: tuple[str, ...]
    linear_modules: tuple[str, ...]
    token_counts: dict[str, int]
    routed_expert_modules: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "arm": self.arm,
            "linear_tokens": list(self.linear_tokens),
            "linear_module_count": len(self.linear_modules),
            "linear_modules": list(self.linear_modules),
            "token_counts": dict(self.token_counts),
            "routed_expert_modules": list(self.routed_expert_modules),
            "routed_expert_module_count": len(self.routed_expert_modules),
        }


def resolve_arm_targets(
    model: nn.Module,
    arm: Arm,
    *,
    qsa_layers: int = 10,
    deltanet_layers: int = 30,
    shared_expert_layers: int = 40,
    routed_expert_layers: int = 40,
    experts_per_layer: int = 256,
    fused_gate_up_shape: tuple[int, int, int] | None = (256, 1024, 2048),
    fused_down_shape: tuple[int, int, int] | None = (256, 2048, 512),
    # HF's Qwen4 conversion concatenates the checkpoint's 128 PLE shards into
    # one ngram_embedding.weight. Keep this None for loaded CausalLM modules;
    # raw shard-preserving models can request the checkpoint audit explicitly.
    expected_ple_shards: int | None = None,
    expected_ple_layers: int | None = 1,
) -> ArmTargetPlan:
    """Resolve and verify exact named-module coverage before any adapter injection."""
    if arm not in ARM_TOKENS:
        raise ValueError(f"unknown Lane 2A arm {arm!r}")

    tokens = ARM_TOKENS[arm]
    targets_by_token: dict[str, list[str]] = {token: [] for token in tokens}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        low = name.lower()
        if any(marker in low for marker in _FORBIDDEN_TARGET_MARKERS):
            continue
        matches = [token for token in tokens if low.endswith(token)]
        if len(matches) > 1:
            raise ValueError(f"linear module matched multiple Lane 2A target tokens: {name} -> {matches}")
        if matches:
            targets_by_token[matches[0]].append(name)

    token_counts = {token: len(names) for token, names in targets_by_token.items()}
    missing = [token for token, count in token_counts.items() if count == 0]
    if missing:
        raise ValueError(f"Lane 2A {arm} has zero modules for target tokens: {missing}")

    expected_per_token = {
        token: (qsa_layers if token in QSA_TOKENS else
                deltanet_layers if token in DELTANET_TOKENS else
                shared_expert_layers)
        for token in tokens
    }
    wrong = {token: (token_counts[token], expected) for token, expected in expected_per_token.items()
             if token_counts[token] != expected}
    if wrong:
        raise ValueError(f"Lane 2A {arm} module-count mismatch (actual, expected): {wrong}")

    ple_params = [(name, param) for name, param in model.named_parameters() if ".ple." in name.lower()]
    ple_shards: set[tuple[int, int]] = set()
    ple_layer_ids: set[int] = set()
    for name, _param in ple_params:
        layer_match = re.search(r"(?:^|\.)layers\.(\d+)\.ple\.", name)
        shard_match = re.search(r"\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$", name)
        if layer_match:
            ple_layer_ids.add(int(layer_match.group(1)))
        if shard_match:
            if not layer_match:
                raise ValueError(f"cannot identify PLE layer in shard parameter {name}")
            ple_shards.add((int(layer_match.group(1)), int(shard_match.group(1))))
    if expected_ple_shards is not None:
        expected_ids = set(range(expected_ple_shards))
        by_layer: dict[int, set[int]] = {}
        for layer_id, shard_id in ple_shards:
            by_layer.setdefault(layer_id, set()).add(shard_id)
        if any(ids != expected_ids for ids in by_layer.values()) or sum(map(len, by_layer.values())) != expected_ple_shards:
            raise ValueError(
                f"Qwen4 PLE shard inventory mismatch: observed={sorted(ple_shards)[:8]}... "
                f"({len(ple_shards)} shard weights), expected {expected_ple_shards} shards on one layer"
            )
    if expected_ple_layers is not None and len(ple_layer_ids) != expected_ple_layers:
        raise ValueError(
            f"Qwen4 PLE shard layers mismatch: found={sorted(ple_layer_ids)}, expected {expected_ple_layers}"
        )
    if not ple_params:
        raise ValueError("Qwen4 PLE parameters are absent from this CausalLM; refuse a silent freeze audit")

    fused_names: list[str] = []
    if arm == "S3":
        for name, module in model.named_modules():
            if not name.lower().endswith(_FUSED_EXPERT_SUFFIX):
                continue
            if not all(hasattr(module, attr) for attr in ("gate_up_proj", "down_proj", "num_experts", "act_fn")):
                raise TypeError(f"unsupported fused expert module at {name}")
            gu, down = module.gate_up_proj, module.down_proj
            if gu.ndim != 3 or down.ndim != 3 or int(module.num_experts) != experts_per_layer:
                raise ValueError(f"fused expert count/rank mismatch at {name}")
            if gu.shape[0] != experts_per_layer or down.shape[0] != experts_per_layer:
                raise ValueError(f"fused expert tensor count mismatch at {name}")
            if fused_gate_up_shape is not None and tuple(gu.shape) != fused_gate_up_shape:
                raise ValueError(f"{name}.gate_up_proj shape {tuple(gu.shape)} != {fused_gate_up_shape}")
            if fused_down_shape is not None and tuple(down.shape) != fused_down_shape:
                raise ValueError(f"{name}.down_proj shape {tuple(down.shape)} != {fused_down_shape}")
            fused_names.append(name)
        if len(fused_names) != routed_expert_layers:
            raise ValueError(
                f"Lane 2A S3 expected {routed_expert_layers} fused expert modules, found {len(fused_names)}"
            )

    all_linears = tuple(sorted(name for names in targets_by_token.values() for name in names))
    return ArmTargetPlan(
        arm=arm,
        linear_tokens=tokens,
        linear_modules=all_linears,
        token_counts=token_counts,
        routed_expert_modules=tuple(sorted(fused_names)),
    )


def assert_qwen4_protected_frozen(
    model: nn.Module, *, allow_routed_expert_lora: bool | None = None
) -> dict[str, int]:
    """Count and fail closed on trainable/gradient-bearing PLE, router, or expert params."""
    components = {
        "ple": lambda name: ".ple." in name.lower(),
        "router": lambda name: ".mlp.gate." in name.lower() or ".router." in name.lower(),
        "shared_expert_gate": lambda name: ".shared_expert_gate." in name.lower(),
        "routed_experts": lambda name: ".mlp.experts." in name.lower(),
        "mtp": lambda name: "mtp." in name.lower(),
        "visual": lambda name: ".visual." in name.lower() or name.lower().startswith("visual."),
    }
    counts = {key: 0 for key in components}
    counts["routed_expert_lora"] = 0
    bad: list[str] = []
    if allow_routed_expert_lora is None:
        allow_routed_expert_lora = any(
            ".mlp.experts.gate_up_lora." in name.lower() or ".mlp.experts.down_lora." in name.lower()
            for name, _param in model.named_parameters()
        )
    for name, param in model.named_parameters():
        low = name.lower()
        is_expert_adapter = ".mlp.experts.gate_up_lora." in low or ".mlp.experts.down_lora." in low
        if is_expert_adapter:
            counts["routed_expert_lora"] += 1
            if not allow_routed_expert_lora or not param.requires_grad:
                bad.append(name)
            elif param.grad is not None:
                bad.append(name)
            continue
        for key, predicate in components.items():
            if predicate(name):
                counts[key] += 1
                if param.requires_grad or param.grad is not None:
                    bad.append(name)
                break
    if bad:
        raise AssertionError(f"protected Qwen4 parameters require grad or have grads: {bad[:16]}")
    if (counts["ple"] == 0 or counts["router"] == 0 or
            counts["shared_expert_gate"] == 0 or counts["routed_experts"] == 0):
        raise AssertionError(f"protected parameter inventory is incomplete: {counts}")
    if allow_routed_expert_lora and counts["routed_expert_lora"] == 0:
        raise AssertionError(f"S3 requested routed-expert LoRA but found none: {counts}")
    return counts


def inject_linear_arm(
    model: nn.Module,
    arm: Literal["S1", "S2"],
    *,
    rank: int = 16,
    max_cum_rank: int = 192,
    lora_alpha: float | None = 8.0,
    qsa_layers: int = 10,
    deltanet_layers: int = 30,
    shared_expert_layers: int = 40,
    base_linear_injector: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    """Inject S1 or S2 linears and return the inherited full-complement receipt."""
    plan = resolve_arm_targets(
        model,
        arm,
        qsa_layers=qsa_layers,
        deltanet_layers=deltanet_layers,
        shared_expert_layers=shared_expert_layers,
    )
    families = ("self_attn", "linear_attn") if arm == "S1" else ("self_attn", "linear_attn", "shared_expert")
    linear_injector = base_linear_injector or D.inject_qwen4_selective_shared_moe
    injected = linear_injector(
        model,
        r=rank,
        max_cum_rank=max_cum_rank,
        lora_alpha=lora_alpha,
        target_tokens=plan.linear_tokens,
        require_families=families,
        strict_all_tokens=True,
    )
    actual = tuple(sorted(injected["wrapped"]))
    if actual != plan.linear_modules:
        raise RuntimeError(
            f"injector/manifest mismatch for {arm}: missing={sorted(set(plan.linear_modules)-set(actual))[:8]}, "
            f"unexpected={sorted(set(actual)-set(plan.linear_modules))[:8]}"
        )
    expected_scale = _rs_lora_scale(lora_alpha, rank)
    bad_scale = {
        name: float(module.scale)
        for name, module in injected["wrapped"].items()
        if abs(float(module.scale) - expected_scale) > 1e-8
    }
    if bad_scale:
        raise RuntimeError(
            f"Lane 2A {arm} linear rsLoRA scale mismatch: expected={expected_scale}, observed={bad_scale}"
        )
    protected = assert_qwen4_protected_frozen(model)
    trainable = D.assert_only_lora_params_trainable(model)
    frozen = D.checksum_frozen_moe_params(model)
    coverage = D.summarize_frozen_audit_coverage(model, frozen)
    return {
        "plan": plan.as_dict(),
        "wrapped": injected["wrapped"],
        "n_wrapped": len(actual),
        "wrapped_linears": len(actual),
        "lora_alpha": lora_alpha,
        "lora_scale": expected_scale,
        "trainable_lora_tensors": len(trainable),
        "frozen_digest_count": len(frozen),
        "frozen_coverage": coverage,
        "protected_frozen_params": protected,
        "ple_frozen_params": protected["ple"],
        "injector_counts": injected["matched_by_token"],
        "matched_by_family": injected["matched_by_family"],
        "matched_by_token": injected["matched_by_token"],
    }


def inject_s3_arm(
    model: nn.Module,
    *,
    rank: int = 16,
    max_cum_rank: int = 192,
    lora_alpha: float | None = 8.0,
    expert_rank: int = 4,
    expert_max_cum_rank: int = 32,
    expert_ids: tuple[int, ...] | list[int] | None = None,
    qsa_layers: int = 10,
    deltanet_layers: int = 30,
    shared_expert_layers: int = 40,
    routed_expert_layers: int = 40,
    base_linear_injector: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    """Inject S3's S2 hybrid linears plus low-rank factors on fused 3-D routed experts."""
    full_expert_ids = tuple(range(256))
    if expert_ids is not None and tuple(sorted(set(map(int, expert_ids)))) != full_expert_ids:
        raise ValueError("Lane 2A S3 is preregistered for all 256 routed experts; expert subsets are not allowed")
    plan = resolve_arm_targets(
        model,
        "S3",
        qsa_layers=qsa_layers,
        deltanet_layers=deltanet_layers,
        shared_expert_layers=shared_expert_layers,
        routed_expert_layers=routed_expert_layers,
        expected_ple_shards=None,
        expected_ple_layers=None,
    )
    ple = [(name, param) for name, param in model.named_parameters() if ".ple." in name.lower()]
    ple_layer_ids = {
        int(match.group(1))
        for name, _param in ple
        if (match := re.search(r"(?:^|\.)layers\.(\d+)\.ple\.", name))
    }
    ple_numel = sum(param.numel() for _name, param in ple)
    if len(ple_layer_ids) != 1 or ple_numel < 20.4e9:
        raise RuntimeError(
            f"Lane 2A S3 loaded PLE layout unexpected: layers={sorted(ple_layer_ids)} numel={ple_numel}"
        )

    linear_injector = base_linear_injector or D.inject_qwen4_selective_shared_moe
    injected = linear_injector(
        model,
        r=rank,
        max_cum_rank=max_cum_rank,
        lora_alpha=lora_alpha,
        target_tokens=plan.linear_tokens,
        require_families=("self_attn", "linear_attn", "shared_expert"),
        strict_all_tokens=True,
    )
    actual_linears = tuple(sorted(injected["wrapped"]))
    if actual_linears != plan.linear_modules:
        raise RuntimeError(
            f"injector/manifest mismatch for S3 linears: missing={sorted(set(plan.linear_modules)-set(actual_linears))[:8]}, "
            f"unexpected={sorted(set(actual_linears)-set(plan.linear_modules))[:8]}"
        )
    expected_linear_scale = _rs_lora_scale(lora_alpha, rank)
    bad_linear_scale = {
        name: float(module.scale)
        for name, module in injected["wrapped"].items()
        if abs(float(module.scale) - expected_linear_scale) > 1e-8
    }
    if bad_linear_scale:
        raise RuntimeError(
            f"Lane 2A S3 linear rsLoRA scale mismatch: expected={expected_linear_scale}, "
            f"observed={bad_linear_scale}"
        )

    wrapped_experts: dict[str, nn.Module] = {}
    for full_name in plan.routed_expert_modules:
        parent_path, attr = full_name.rsplit(".", 1)
        parent = model.get_submodule(parent_path)
        base = getattr(parent, attr)
        if isinstance(base, D.AnchorRefreshFusedExperts):
            raise RuntimeError(f"S3 fused expert already wrapped: {full_name}")
        wrapper = D.AnchorRefreshFusedExperts(
            base,
            r=expert_rank,
            max_cum_rank=expert_max_cum_rank,
            lora_alpha=lora_alpha,
            expert_ids=expert_ids,
        )
        expected_expert_scale = _rs_lora_scale(lora_alpha, expert_rank)
        observed_expert_scales = (wrapper.gate_up_lora.scale, wrapper.down_lora.scale)
        if any(abs(float(scale) - expected_expert_scale) > 1e-8 for scale in observed_expert_scales):
            raise RuntimeError(
                f"Lane 2A S3 fused-expert rsLoRA scale mismatch: expected={expected_expert_scale}, "
                f"observed={observed_expert_scales} at {full_name}"
            )
        setattr(parent, attr, wrapper)
        wrapped_experts[full_name] = wrapper
    if tuple(sorted(wrapped_experts)) != plan.routed_expert_modules:
        raise RuntimeError("S3 fused-expert wrapper inventory differs from the resolved target manifest")

    protected = assert_qwen4_protected_frozen(model, allow_routed_expert_lora=True)
    trainable = D.assert_only_lora_params_trainable(model)
    frozen = D.checksum_frozen_moe_params(model)
    coverage = D.summarize_frozen_audit_coverage(model, frozen)
    selected_expert_ids = list(next(iter(wrapped_experts.values())).expert_ids)
    if tuple(selected_expert_ids) != full_expert_ids:
        raise RuntimeError(
            f"Lane 2A S3 expected all 256 experts per layer; selected={len(selected_expert_ids)}"
        )
    return {
        "plan": plan.as_dict(),
        "wrapped": injected["wrapped"],
        "n_wrapped": len(actual_linears),
        "wrapped_linears": len(actual_linears),
        "wrapped_fused_expert_modules": len(wrapped_experts),
        "selected_expert_ids": selected_expert_ids,
        "selected_experts_per_layer": len(selected_expert_ids),
        "linear_rank": rank,
        "linear_max_cum_rank": max_cum_rank,
        "linear_lora_alpha": lora_alpha,
        "linear_lora_scale": expected_linear_scale,
        "expert_rank": expert_rank,
        "expert_max_cum_rank": expert_max_cum_rank,
        "expert_lora_scale": _rs_lora_scale(lora_alpha, expert_rank),
        "trainable_lora_tensors": len(trainable),
        "fused_expert_lora_params": sum(
            int(param.numel()) for module in wrapped_experts.values() for param in module.lora_parameters()
        ),
        "frozen_digest_count": len(frozen),
        "frozen_coverage": coverage,
        "protected_frozen_params": protected,
        "ple_frozen_params": protected["ple"],
        "ple_layout": {"layers": sorted(ple_layer_ids), "numel": ple_numel},
        "injector_counts": injected["matched_by_token"],
        "matched_by_family": injected["matched_by_family"],
        "matched_by_token": injected["matched_by_token"],
    }


def inject_arm(
    model: nn.Module,
    arm: Arm,
    *,
    rank: int = 16,
    max_cum_rank: int = 192,
    lora_alpha: float | None = 8.0,
    expert_rank: int = 4,
    expert_max_cum_rank: int = 32,
    expert_ids: tuple[int, ...] | list[int] | None = None,
    qsa_layers: int = 10,
    deltanet_layers: int = 30,
    shared_expert_layers: int = 40,
    routed_expert_layers: int = 40,
    base_linear_injector: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    """Common injector entry point for Lane 2A S1/S2/S3 runner integration."""
    if arm == "S3":
        return inject_s3_arm(
            model,
            rank=rank,
            max_cum_rank=max_cum_rank,
            lora_alpha=lora_alpha,
            expert_rank=expert_rank,
            expert_max_cum_rank=expert_max_cum_rank,
            expert_ids=expert_ids,
            qsa_layers=qsa_layers,
            deltanet_layers=deltanet_layers,
            shared_expert_layers=shared_expert_layers,
            routed_expert_layers=routed_expert_layers,
            base_linear_injector=base_linear_injector,
        )
    if expert_ids is not None:
        raise ValueError("expert_ids are an S3-only option")
    return inject_linear_arm(
        model,
        arm,
        rank=rank,
        max_cum_rank=max_cum_rank,
        lora_alpha=lora_alpha,
        qsa_layers=qsa_layers,
        deltanet_layers=deltanet_layers,
        shared_expert_layers=shared_expert_layers,
        base_linear_injector=base_linear_injector,
    )
