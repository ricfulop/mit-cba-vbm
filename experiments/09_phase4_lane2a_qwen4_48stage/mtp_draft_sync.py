"""Raw-checkpoint MTP loading and compact, rollbackable Qwen4 draft synchronization.

The CausalLM intentionally drops the checkpoint's ``mtp.*`` keys.  This module first checks
the exact raw-byte manifest, then delegates the HF key conversion to Transformers' official
``MtpModel.from_pretrained(main_model)`` path.  Draft synchronization uses LoRA factors only
inside the one-layer MTP stack; the 0.859B MTP base weights, shared embedding/head, and main
backbone stay frozen.  The factors live in AnchorRefreshLoRALinear stage banks, so rollback
uses the same lossless ``un_merge_stages(..., mode="rebuild")`` path as the backbone.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
STRESS100 = ROOT / "experiments" / "08_phase4_lane2_stress100"
if str(STRESS100) not in sys.path:
    sys.path.insert(0, str(STRESS100))
import stress100_driver as D  # noqa: E402


@dataclass(frozen=True)
class SparseTeacher:
    top_idx: torch.Tensor
    top_logp: torch.Tensor
    tail_logp: torch.Tensor
    tail_prob: torch.Tensor

    @property
    def mean_tail_mass(self) -> float:
        return float(self.tail_prob.float().mean().item()) if self.tail_prob.numel() else float("nan")


def verify_raw_mtp_manifest(
    checkpoint_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Verify all 31 raw MTP tensors by shard header, offsets, dtype/shape and byte SHA-256."""
    root = Path(checkpoint_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing Qwen4 safetensors index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})
    rows = {str(row["name"]): row for row in manifest.get("rows", [])}
    raw_mtp_keys = {name for name in weight_map if name.startswith("mtp.")}
    if len(rows) != 31 or raw_mtp_keys != set(rows):
        raise RuntimeError(
            f"MTP raw key-set mismatch: manifest={len(rows)}, checkpoint={len(raw_mtp_keys)}, "
            f"missing={sorted(set(rows)-raw_mtp_keys)[:4]}, extra={sorted(raw_mtp_keys-set(rows))[:4]}"
        )

    headers: dict[str, tuple[int, dict[str, Any]]] = {}
    total_bytes = total_numel = 0
    checked = 0
    for name in sorted(rows):
        row = rows[name]
        shard = str(weight_map[name])
        if shard != row["shard"]:
            raise RuntimeError(f"MTP shard mismatch for {name}: index={shard}, manifest={row['shard']}")
        path = root / shard
        if shard not in headers:
            with path.open("rb") as f:
                raw_len = f.read(8)
                if len(raw_len) != 8:
                    raise RuntimeError(f"short safetensors header in {path}")
                (header_len,) = struct.unpack("<Q", raw_len)
                header = json.loads(f.read(header_len).decode("utf-8"))
            headers[shard] = (8 + header_len, header)
        data_start, header = headers[shard]
        entry = header.get(name)
        if not isinstance(entry, dict):
            raise RuntimeError(f"MTP tensor absent from shard header: {name}")
        begin, end = map(int, entry["data_offsets"])
        nbytes = end - begin
        if (entry.get("dtype") != row["dtype"] or list(entry.get("shape", [])) != row["shape"]
                or [begin, end] != row["data_offsets"] or nbytes != int(row["bytes"])):
            raise RuntimeError(f"MTP header metadata mismatch for {name}")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            f.seek(data_start + begin)
            remaining = nbytes
            while remaining:
                block = f.read(min(8 << 20, remaining))
                if not block:
                    raise RuntimeError(f"truncated raw MTP payload for {name}")
                digest.update(block)
                remaining -= len(block)
        if digest.hexdigest() != row["sha256"]:
            raise RuntimeError(f"raw-byte SHA-256 mismatch for {name}")
        checked += 1
        total_bytes += nbytes
        total_numel += int(row["numel"])

    if (checked != int(manifest["tensors"]) or total_bytes != int(manifest["total_raw_bytes"])
            or total_numel != int(manifest["total_numel"])):
        raise RuntimeError("MTP raw manifest aggregate mismatch")
    return {
        "repo": manifest["repo"], "commit": manifest["commit"], "tensors_checked": checked,
        "numel": total_numel, "raw_bytes": total_bytes, "all_bf16": manifest["dtypes"] == ["BF16"],
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
    }


def configure_mtp_hnorm_scope(
    mtp_model: nn.Module, group_size: int | None = 2048
) -> dict[str, int | str | None]:
    """Set the HF reference's Qwen4 HC norm scope, defaulting to per-stream 2048."""
    if group_size not in (None, 2048):
        raise ValueError(f"Qwen4 MTP hnorm group_size must be 2048 or None, got {group_size}")
    layers = getattr(mtp_model, "layers", None)
    if layers is None or len(layers) != 1:
        raise RuntimeError(f"expected one Qwen4 MTP layer for hnorm configuration, got {len(layers or [])}")
    layer = layers[0]
    hnorm = getattr(layer, "hnorm", None)
    if hnorm is None or not hasattr(hnorm, "group_size"):
        raise RuntimeError("HF Qwen4 MTP layer lacks the expected hnorm.group_size control")
    hnorm.group_size = group_size
    if hnorm.group_size != group_size:
        raise RuntimeError(f"Qwen4 MTP hnorm scope did not apply: {hnorm.group_size} != {group_size}")
    return {
        "hnorm_group_size": group_size,
        "hnorm_scope": "full_8192" if group_size is None else "per_stream_2048",
    }


def load_raw_mtp_model(
    main_model: nn.Module,
    checkpoint_dir: str | Path,
    manifest_path: str | Path,
    *,
    device: str | torch.device,
    hnorm_group_size: int | None = 2048,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load raw MTP weights using HF's map; default to its per-stream 2048 norm."""
    receipt = verify_raw_mtp_manifest(checkpoint_dir, manifest_path)
    main_model.config.name_or_path = str(Path(checkpoint_dir).resolve())
    from transformers.modeling_layers import MtpModel

    mtp = MtpModel.from_pretrained(main_model, device_map={"": device})
    if len(mtp.layers) != 1:
        raise RuntimeError(f"expected one Qwen4 MTP layer, found {len(mtp.layers)}")
    norm_scope = configure_mtp_hnorm_scope(mtp, hnorm_group_size)
    loaded_numel = sum(int(p.numel()) for p in mtp.layers.parameters())
    if loaded_numel != receipt["numel"]:
        raise RuntimeError(f"loaded MTP parameter count {loaded_numel} != raw manifest {receipt['numel']}")
    mtp.eval()
    receipt.update({"hf_mtp_class": type(mtp.layers[0]).__name__, "loaded_numel": loaded_numel, **norm_scope})
    return mtp, receipt


def inject_mtp_sync_lora(
    mtp: nn.Module,
    *,
    rank: int = 4,
    max_cum_rank: int = 192,
) -> dict[str, Any]:
    """Wrap every Linear under ``mtp.layers``; shared embeddings/head and fused experts stay frozen."""
    for p in mtp.layers.parameters():
        p.requires_grad_(False)
    targets = [(name, mod) for name, mod in mtp.layers.named_modules()
               if name and isinstance(mod, nn.Linear) and ".indexer." not in name.lower()]
    if not targets:
        raise RuntimeError("Qwen4 MTP stack contains no Linear modules to synchronize")
    wrapped_names: list[str] = []
    for name, linear in targets:
        parent_path, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = mtp.layers.get_submodule(parent_path) if parent_path else mtp.layers
        setattr(parent, attr, D.AnchorRefreshLoRALinear(linear, r=rank, max_cum_rank=max_cum_rank))
        wrapped_names.append(name)
    return {"wrapped_linears": len(wrapped_names), "names": wrapped_names, "rank": rank,
            "max_cum_rank": max_cum_rank, "trainable_shared_head": False,
            "trainable_shared_embedding": False, "trainable_fused_experts": False}


def _head_logits(head: nn.Module, hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
    weight = head.weight[start:end].float()
    bias = getattr(head, "bias", None)
    return F.linear(hidden.float(), weight, None if bias is None else bias[start:end].float())


@torch.no_grad()
def extract_chunked_topk_teacher(
    hidden: torch.Tensor,
    head: nn.Module,
    mask: torch.Tensor,
    *,
    top_k: int = 64,
    vocab_chunk: int = 8192,
) -> SparseTeacher:
    """Exact top-K probabilities and aggregated tail mass without allocating [tokens, vocab] logits."""
    flat = hidden[mask].detach()
    if flat.shape[0] == 0:
        raise ValueError("MTP sync mask selects no prediction positions")
    vocab = int(getattr(head, "out_features", head.weight.shape[0]))
    unpadded = getattr(getattr(head, "config", None), "unpadded_vocab_size", None)
    if unpadded is not None:
        vocab = min(vocab, int(unpadded))
    k = min(int(top_k), vocab)
    log_z = torch.full((flat.shape[0],), -torch.inf, device=flat.device, dtype=torch.float32)
    best_val = torch.empty((flat.shape[0], 0), device=flat.device, dtype=torch.float32)
    best_idx = torch.empty((flat.shape[0], 0), device=flat.device, dtype=torch.long)
    for start in range(0, vocab, vocab_chunk):
        end = min(vocab, start + vocab_chunk)
        logits = _head_logits(head, flat, start, end)
        log_z = torch.logaddexp(log_z, torch.logsumexp(logits, dim=-1))
        vals, idx = torch.topk(logits, k=min(k, end - start), dim=-1)
        idx = idx + start
        combined_val = torch.cat((best_val, vals), dim=-1)
        combined_idx = torch.cat((best_idx, idx), dim=-1)
        best_val, which = torch.topk(combined_val, k=min(k, combined_val.shape[-1]), dim=-1)
        best_idx = combined_idx.gather(-1, which)
    top_logp = best_val - log_z[:, None]
    tail_prob = (1.0 - top_logp.exp().sum(dim=-1)).clamp_min(0.0)
    tail_logp = torch.log(tail_prob.clamp_min(1e-30))
    return SparseTeacher(best_idx.to(torch.int32), top_logp, tail_logp, tail_prob)


def chunked_partitioned_kl(
    student_hidden: torch.Tensor,
    head: nn.Module,
    mask: torch.Tensor,
    teacher: SparseTeacher,
    *,
    vocab_chunk: int = 8192,
) -> torch.Tensor:
    """Differentiable KL on the K explicit tokens plus an exactly reduced non-top-K tail partition."""
    flat = student_hidden[mask]
    if flat.shape[0] != teacher.top_idx.shape[0]:
        raise ValueError(f"MTP teacher/student token mismatch: {teacher.top_idx.shape[0]} vs {flat.shape[0]}")
    device = flat.device
    top_idx = teacher.top_idx.to(device=device, dtype=torch.long)
    n, k = top_idx.shape
    vocab = int(head.weight.shape[0])
    unpadded = getattr(getattr(head, "config", None), "unpadded_vocab_size", None)
    if unpadded is not None:
        vocab = min(vocab, int(unpadded))
    log_z = torch.full((n,), -torch.inf, device=device, dtype=torch.float32)
    tail_z = torch.full_like(log_z, -torch.inf)
    top_logits = torch.zeros((n, k), device=device, dtype=torch.float32)
    for start in range(0, vocab, vocab_chunk):
        end = min(vocab, start + vocab_chunk)
        logits = _head_logits(head, flat, start, end)
        log_z = torch.logaddexp(log_z, torch.logsumexp(logits, dim=-1))
        inside = (top_idx >= start) & (top_idx < end)
        rr, cc = inside.nonzero(as_tuple=True)
        tail_logits = logits
        if rr.numel():
            local_idx = top_idx[rr, cc] - start
            top_logits[rr, cc] = logits[rr, local_idx]
            excluded = torch.zeros((n, end - start), dtype=torch.bool, device=device)
            excluded[rr, local_idx] = True
            tail_logits = logits.masked_fill(excluded, -torch.inf)
        tail_z = torch.logaddexp(tail_z, torch.logsumexp(tail_logits, dim=-1))
    s_top_logp = top_logits - log_z[:, None]
    t_logp = teacher.top_logp.to(device=device, dtype=torch.float32)
    t_tail = teacher.tail_prob.to(device=device, dtype=torch.float32)
    t_tail_logp = teacher.tail_logp.to(device=device, dtype=torch.float32)
    top_kl = (t_logp.exp() * (t_logp - s_top_logp)).sum(dim=-1)
    student_tail_logp = tail_z - log_z
    tail_kl = torch.where(t_tail > 0, t_tail * (t_tail_logp - student_tail_logp), torch.zeros_like(t_tail))
    return (top_kl + tail_kl).mean().clamp_min(0.0)


@torch.no_grad()
def chunked_full_kl(
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    head: nn.Module,
    mask: torch.Tensor,
    *,
    vocab_chunk: int = 8192,
) -> torch.Tensor:
    """Exact full-vocabulary KL diagnostic, accumulated by vocabulary chunks without dense logits."""
    t = teacher_hidden[mask].float()
    s = student_hidden[mask].float()
    if t.shape != s.shape or not t.shape[0]:
        raise ValueError(f"full-KL hidden shape mismatch or empty mask: {tuple(t.shape)} vs {tuple(s.shape)}")
    vocab = int(head.weight.shape[0])
    unpadded = getattr(getattr(head, "config", None), "unpadded_vocab_size", None)
    if unpadded is not None:
        vocab = min(vocab, int(unpadded))
    zt = torch.full((t.shape[0],), -torch.inf, device=t.device)
    zs = torch.full_like(zt, -torch.inf)
    for start in range(0, vocab, vocab_chunk):
        end = min(vocab, start + vocab_chunk)
        zt = torch.logaddexp(zt, torch.logsumexp(_head_logits(head, t, start, end), dim=-1))
        zs = torch.logaddexp(zs, torch.logsumexp(_head_logits(head, s, start, end), dim=-1))
    result = torch.zeros_like(zt)
    for start in range(0, vocab, vocab_chunk):
        end = min(vocab, start + vocab_chunk)
        lt = _head_logits(head, t, start, end) - zt[:, None]
        ls = _head_logits(head, s, start, end) - zs[:, None]
        result += (lt.exp() * (lt - ls)).sum(dim=-1)
    return result.mean()


class MTPDraftSynchronizer:
    """MTP-only low-rank draft updates distilled from the currently materialized backbone."""

    def __init__(
        self,
        main_model: nn.Module,
        mtp_model: nn.Module,
        *,
        top_k: int = 64,
        vocab_chunk: int = 8192,
        require_w_serve: bool = True,
        hnorm_group_size: int | None = 2048,
    ) -> None:
        self.main_model = main_model
        self.mtp_model = mtp_model
        self.hnorm_scope = configure_mtp_hnorm_scope(mtp_model, hnorm_group_size)
        self.top_k = top_k
        self.vocab_chunk = vocab_chunk
        self.require_w_serve = require_w_serve
        self.wrappers = [m for m in mtp_model.layers.modules() if isinstance(m, D.AnchorRefreshLoRALinear)]
        if not self.wrappers:
            raise RuntimeError("inject_mtp_sync_lora must run before constructing MTPDraftSynchronizer")
        self.base_hashes = self._fingerprint_base()

    def _base_params(self):
        for name, param in self.mtp_model.layers.named_parameters():
            if name.endswith((".lora_A", ".lora_B")):
                continue
            yield name, param

    def _fingerprint_base(self) -> dict[str, str]:
        return {name: D._fast_tensor_fingerprint(param) for name, param in self._base_params()}

    def verify_mtp_base_unchanged(self) -> dict[str, Any]:
        current = self._fingerprint_base()
        changed = [name for name, digest in self.base_hashes.items() if current.get(name) != digest]
        if set(current) != set(self.base_hashes) or changed:
            raise RuntimeError(f"frozen raw MTP base changed: {changed[:12]}")
        grads = [name for name, p in self._base_params() if p.grad is not None or p.requires_grad]
        if grads:
            raise RuntimeError(f"non-adapter MTP parameters are not frozen: {grads[:12]}")
        return {"base_tensor_count": len(current), "base_mutations": 0, "base_grads": 0}

    def _student_features(
        self,
        previous_hidden: torch.Tensor,
        next_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.mtp_model.forward_layer(
            0,
            previous_hidden,
            position_ids=position_ids,
            mtp_cache=None,
            input_ids=next_ids,
        )

    def sync_mtp_draft(
        self,
        input_ids: torch.Tensor,
        response_mask: torch.Tensor,
        *,
        stage_id: int,
        steps: int = 1,
        lr: float = 1e-4,
        measure_full_kl: bool = False,
    ) -> dict[str, Any]:
        """Train MTP adapter factors against W_serve; commit a compact per-stage delta on success."""
        if input_ids.ndim != 2 or response_mask.shape != input_ids.shape:
            raise ValueError("MTP sync expects [batch, seq] input_ids and a matching response_mask")
        main_wrappers = [m for m in self.main_model.modules() if isinstance(m, D.AnchorRefreshLoRALinear)]
        if self.require_w_serve and not main_wrappers:
            raise RuntimeError("MTP teacher requires the Lane 2A materialized W_serve adapters")
        if main_wrappers and any(m.mode != "merged_serve" for m in main_wrappers):
            raise RuntimeError("MTP teacher must be extracted from the materialized W_serve backbone")
        if steps < 1:
            raise ValueError("MTP sync requires at least one optimizer step")

        input_ids = input_ids.to(next(self.main_model.parameters()).device)
        response_mask = response_mask.to(device=input_ids.device, dtype=torch.bool)
        main_flags = [(p, p.requires_grad) for p in self.main_model.parameters()]
        try:
            for p, _ in main_flags:
                p.requires_grad_(False)
            self.mtp_model.eval()
            for p in self.mtp_model.layers.parameters():
                p.requires_grad_(False)
            for mod in self.wrappers:
                mod.mode = "active"
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)

            decoder = self.main_model.get_decoder()
            with torch.no_grad():
                # HF's HC MTP candidate path disables this tie so hidden_states[-1] stays pre-mixer HC state.
                outputs = decoder(input_ids=input_ids, use_cache=False, output_hidden_states=True,
                                  return_dict=True, tie_last_hidden_states=False)
                previous_hidden = outputs.hidden_states[-1].detach()
                teacher_hidden = outputs.last_hidden_state[:, 1:].detach()
            hc_count = int(getattr(self.mtp_model.config, "hc_count", 4))
            if previous_hidden.shape[-1] != teacher_hidden.shape[-1] * hc_count:
                raise RuntimeError(
                    f"MTP HC input should be {hc_count}x main hidden width: {tuple(previous_hidden.shape)} vs "
                    f"{tuple(teacher_hidden.shape)}"
                )
            distill_mask = response_mask[:, 1:]
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None, None, 1:]
            position_ids = position_ids.expand(1, input_ids.shape[0], input_ids.shape[1] - 1)
            next_ids = input_ids[:, 1:]
            prev_for_mtp = previous_hidden[:, :-1]
            head = self.mtp_model.shared_head
            teacher = extract_chunked_topk_teacher(
                teacher_hidden, head, distill_mask, top_k=self.top_k, vocab_chunk=self.vocab_chunk
            )

            def student_forward():
                return self._student_features(prev_for_mtp, next_ids, position_ids)

            with torch.no_grad():
                before_features = student_forward()
                before = chunked_partitioned_kl(
                    before_features, head, distill_mask, teacher, vocab_chunk=self.vocab_chunk
                )
                before_val = float(before)

            params = D.assert_only_lora_params_trainable(self.mtp_model.layers)
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            losses: list[float] = []
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                student_features = student_forward()
                loss = chunked_partitioned_kl(
                    student_features, head, distill_mask, teacher, vocab_chunk=self.vocab_chunk
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite MTP sync KL at stage {stage_id}")
                loss.backward()
                bad_grads = [name for name, p in self.mtp_model.layers.named_parameters()
                             if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
                if bad_grads:
                    raise RuntimeError(f"missing or non-finite MTP adapter gradients at stage {stage_id}: {bad_grads[:12]}")
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))

            with torch.no_grad():
                after_features = student_forward()
                after = chunked_partitioned_kl(
                    after_features, head, distill_mask, teacher, vocab_chunk=self.vocab_chunk
                )
                after_val = float(after)
                full_kl = (float(chunked_full_kl(
                    teacher_hidden, after_features, head, distill_mask, vocab_chunk=self.vocab_chunk
                )) if measure_full_kl else None)
                tail_mass = teacher.mean_tail_mass

            ranks = [mod.commit_stage(stage_id) for mod in self.wrappers]
            bank_exact = float(all(mod.bank_lossless for mod in self.wrappers))
            with torch.no_grad():
                committed_features = student_forward()
                committed_kl = float(chunked_partitioned_kl(
                    committed_features, head, distill_mask, teacher, vocab_chunk=self.vocab_chunk
                ))
                commit_max_abs = float((committed_features.float() - after_features.float()).abs().max())
            if bank_exact != 1.0:
                raise RuntimeError(f"MTP adapter bank compression was lossy at stage {stage_id}")
            delta_bytes = 0
            delta_sha = hashlib.sha256()
            for name, mod in self.mtp_model.layers.named_modules():
                if isinstance(mod, D.AnchorRefreshLoRALinear) and stage_id in mod.stage_factors:
                    b_factor, a_factor = mod.stage_factors[stage_id]
                    delta_bytes += (b_factor.numel() + a_factor.numel()) * b_factor.element_size()
                    delta_sha.update(name.encode())
                    delta_sha.update(b_factor.contiguous().numpy().tobytes())
                    delta_sha.update(a_factor.contiguous().numpy().tobytes())
            base_integrity = self.verify_mtp_base_unchanged()
            return {
                "stage_id": stage_id, "steps": steps, "lr": lr, "trainable_adapter_tensors": len(params),
                "wrapped_mtp_linears": len(self.wrappers), "sync_kl_before": before_val,
                "sync_kl_after": after_val, "sync_kl_reduced": after_val < before_val,
                "teacher_top_k": self.top_k, "teacher_mean_tail_mass": tail_mass,
                **self.hnorm_scope,
                "full_vocab_kl_after": full_kl, "commit_kl": committed_kl,
                "commit_max_abs_hidden": commit_max_abs, "all_stage_factors_exact": bank_exact,
                "max_mtp_adapter_bank_rank": max(ranks, default=0),
                "stage_delta_bytes": delta_bytes, "stage_delta_sha256": delta_sha.hexdigest(),
                **base_integrity,
            }
        finally:
            for p, requires_grad in main_flags:
                p.requires_grad_(requires_grad)
            for mod in self.wrappers:
                mod.lora_A.requires_grad_(False)
                mod.lora_B.requires_grad_(False)

    def export_stage_delta(self, stage_id: int) -> dict[str, dict[str, torch.Tensor]]:
        """Return CPU FP32 A/B factors for colocating the compact MTP delta with a stage archive."""
        out: dict[str, dict[str, torch.Tensor]] = {}
        for name, mod in self.mtp_model.layers.named_modules():
            if isinstance(mod, D.AnchorRefreshLoRALinear) and stage_id in mod.stage_factors:
                b_factor, a_factor = mod.stage_factors[stage_id]
                out[name] = {"A": a_factor.detach().cpu().clone(), "B": b_factor.detach().cpu().clone()}
        if len(out) != len(self.wrappers):
            raise RuntimeError(f"incomplete MTP stage archive: {len(out)}/{len(self.wrappers)} modules")
        return out

    def save_stage_delta(self, path: str | Path, stage_id: int) -> dict[str, Any]:
        """Persist compact rank factors beside a stage archive using safetensors (no 0.859B base copy)."""
        from safetensors.torch import save_file

        factors = self.export_stage_delta(stage_id)
        tensors: dict[str, torch.Tensor] = {}
        module_map: dict[str, str] = {}
        for i, (name, pair) in enumerate(sorted(factors.items())):
            a_key, b_key = f"module_{i}.A", f"module_{i}.B"
            tensors[a_key], tensors[b_key] = pair["A"].contiguous(), pair["B"].contiguous()
            module_map[str(i)] = name
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(target), metadata={"stage_id": str(stage_id),
                                                  "module_map": json.dumps(module_map, sort_keys=True)})
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return {"path": str(target), "stage_id": stage_id, "modules": len(module_map),
                "bytes": target.stat().st_size, "sha256": digest}

    @torch.no_grad()
    def snapshot_anchor(self) -> dict[str, int]:
        return {name: mod.snapshot_anchor_bank() for name, mod in self.mtp_model.layers.named_modules()
                if isinstance(mod, D.AnchorRefreshLoRALinear)}

    @torch.no_grad()
    def un_merge_stages(self, stage_ids: set[int]) -> dict[str, Any]:
        stats = {name: mod.un_merge_stages(stage_ids, mode="rebuild")
                 for name, mod in self.mtp_model.layers.named_modules()
                 if isinstance(mod, D.AnchorRefreshLoRALinear)}
        if any(v["exact"] != 1.0 or v["anchor_exact"] != 1.0 for v in stats.values()):
            raise RuntimeError(f"MTP stage rollback was lossy: {stats}")
        integrity = self.verify_mtp_base_unchanged()
        return {"rollback_stage_ids": sorted(stage_ids), "module_count": len(stats), "stats": stats,
                **integrity}
