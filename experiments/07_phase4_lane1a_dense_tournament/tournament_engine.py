"""Phase 4 Lane 1A: 48-Stage x 6-Arm Dense Continual Tournament Driver for Qwen/Qwen3.8-27B.

Supports the 6 required tournament arms over Stage 0 deterministic pinned-SHA curricula
(compatible directly with @whir's s48/s100 JSON manifest schema & suite_scoring.py):
  1. frozen_rag     : Frozen theta_0 + top-k lexical RAG skill store (no weight updates).
  2. seq_lora       : Sequential hybrid rsLoRA (full-attn + Gated DeltaNet + MLP), no replay/KL/un_merge.
  3. lora_replay    : Hybrid rsLoRA + provenance-purged experience replay, no dual-anchor KL / un_merge.
  4. ewc_anchor     : Hybrid rsLoRA + base-only theta_0 SparseTopKTeacher KL anchor (EWC/anchor baseline).
  5. vbm_fast_loop  : Frozen theta_0 + VBM Verified Fast-Loop Store (revision-scoped retraction + v2 dispatch).
  6. full_vbm       : VBM Verified Fast-Loop (direct-first + fallback) + Slow-Loop Dual-Anchor
                      SparseTopKTeacher KL (theta_0 + theta_{t-1}, no SPECTRUM) + provenance-purged
                      replay + cap192 fp32 QR+SVD bank (fold_every=0) + scheduled anchor refresh every
                      16 stages + exact linear un_merge_all() retraction + cross-epoch rollback audit +
                      materialized BF16 W_serve serving + paired 10,000-draw 3-pillar G_ret.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vbm.hybrid_slow_loop import (
    DualAnchorLoRALinear,
    MaterializedWServeContext,
    SparseTopKTeacher,
    classify_hybrid_linear,
    extract_sparse_teacher,
    inject_hybrid_dual_anchor_lora,
    load_qwen35_bf16,
    merge_all_stages,
    set_adapter_mode,
    set_stage_tracking,
    snapshot_anchor_bank,
    sparse_topk_kl_loss,
    summarize_merge_stats,
    un_merge_all,
)
from vbm.general_anchor import load_disjoint_general_anchor_pairs
from vbm.retention_panel import (
    extract_mmlu_letter,
    load_retention_panel,
    pair_retention_against_base,
    paired_bootstrap_g_ret,
    score_gsm8k,
    score_mbpp_isolated,
)

ALL_ARMS: tuple[str, ...] = (
    "frozen_rag",
    "seq_lora",
    "lora_replay",
    "ewc_anchor",
    "vbm_fast_loop",
    "full_vbm",
    "full_vbm_v2_decoupled_kl",
    "full_vbm_v2_routed_experts",
)

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ISO_RUNNER = r"""
import json, sys
spec = json.loads(sys.stdin.read())
ns = {}
try:
    exec(spec["code"], ns)
    fn = ns[spec["name"]]
except Exception as e:
    print(json.dumps({"compile_error": type(e).__name__}))
    sys.exit(0)
hits = []
for x, y in spec["cases"]:
    try:
        hits.append(json.loads(json.dumps(fn(x))) == y)
    except Exception:
        hits.append(False)
print(json.dumps({"hits": hits}))
"""


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    train_weights: bool
    use_replay: bool
    use_base_kl: bool
    use_ckpt_kl: bool
    use_verified_store: bool
    use_rag_store: bool
    use_unmerge: bool
    use_anchor_refresh: bool
    use_w_serve: bool
    lam_0: float = 0.0
    lam_c: float = 0.0
    max_cum_rank: int = 192
    lora_rank: int = 16
    lora_alpha: float = 8.0
    decouple_general_kl: bool = False
    lam_gen: float = 0.0
    routed_stage_experts: bool = False


ARM_SPECS: dict[str, ArmSpec] = {
    "frozen_rag": ArmSpec(
        arm_id="frozen_rag",
        train_weights=False,
        use_replay=False,
        use_base_kl=False,
        use_ckpt_kl=False,
        use_verified_store=False,
        use_rag_store=True,
        use_unmerge=False,
        use_anchor_refresh=False,
        use_w_serve=False,
    ),
    "seq_lora": ArmSpec(
        arm_id="seq_lora",
        train_weights=True,
        use_replay=False,
        use_base_kl=False,
        use_ckpt_kl=False,
        use_verified_store=False,
        use_rag_store=False,
        use_unmerge=False,
        use_anchor_refresh=False,
        use_w_serve=False,
    ),
    "lora_replay": ArmSpec(
        arm_id="lora_replay",
        train_weights=True,
        use_replay=True,
        use_base_kl=False,
        use_ckpt_kl=False,
        use_verified_store=False,
        use_rag_store=False,
        use_unmerge=False,
        use_anchor_refresh=False,
        use_w_serve=False,
    ),
    "ewc_anchor": ArmSpec(
        arm_id="ewc_anchor",
        train_weights=True,
        use_replay=False,
        use_base_kl=True,
        use_ckpt_kl=False,
        use_verified_store=False,
        use_rag_store=False,
        use_unmerge=False,
        use_anchor_refresh=False,
        use_w_serve=False,
        lam_0=0.45,
    ),
    "vbm_fast_loop": ArmSpec(
        arm_id="vbm_fast_loop",
        train_weights=False,
        use_replay=False,
        use_base_kl=False,
        use_ckpt_kl=False,
        use_verified_store=True,
        use_rag_store=False,
        use_unmerge=False,
        use_anchor_refresh=False,
        use_w_serve=False,
    ),
    "full_vbm": ArmSpec(
        arm_id="full_vbm",
        train_weights=True,
        use_replay=True,
        use_base_kl=True,
        use_ckpt_kl=True,
        use_verified_store=True,
        use_rag_store=False,
        use_unmerge=True,
        use_anchor_refresh=True,
        use_w_serve=True,
        lam_0=0.45,
        lam_c=0.35,
        max_cum_rank=192,
        lora_rank=16,
        lora_alpha=8.0,
    ),
    "full_vbm_v2_decoupled_kl": ArmSpec(
        arm_id="full_vbm_v2_decoupled_kl",
        train_weights=True,
        use_replay=True,
        use_base_kl=False,
        use_ckpt_kl=True,
        use_verified_store=True,
        use_rag_store=False,
        use_unmerge=True,
        use_anchor_refresh=False,
        use_w_serve=True,
        lam_0=0.0,
        lam_c=0.20,
        max_cum_rank=1024,
        lora_rank=16,
        lora_alpha=8.0,
        decouple_general_kl=True,
        lam_gen=0.30,
        routed_stage_experts=False,
    ),
    "full_vbm_v2_routed_experts": ArmSpec(
        arm_id="full_vbm_v2_routed_experts",
        train_weights=True,
        use_replay=False,
        use_base_kl=False,
        use_ckpt_kl=False,
        use_verified_store=True,
        use_rag_store=False,
        use_unmerge=True,
        use_anchor_refresh=False,
        use_w_serve=True,
        lam_0=0.0,
        lam_c=0.0,
        max_cum_rank=128,
        lora_rank=16,
        lora_alpha=8.0,
        decouple_general_kl=False,
        lam_gen=0.0,
        routed_stage_experts=True,
    ),
}


@dataclass
class TournamentConfig:
    model_id: str = "Qwen/Qwen3.8-27B"
    arm_id: str = "full_vbm"
    seed: int = 42
    steps_per_stage: int = 16
    replay_per_stage: int = 4
    lr: float = 5e-5
    top_k_kl: int = 64
    kl_chunk_rows: int = 64
    max_train_tokens: int = 512
    max_new_tokens: int = 224
    eval_batch_size: int = 64
    max_stages: int | None = None
    anchor_refresh_every: int = 16
    unmerge_mode: str = "rebuild"
    per_sample_grad_accum: bool = False
    eval_stages: tuple[int, ...] = (1, 6, 12, 24, 36, 48)
    eval_skills_cap: int = 32
    run_retention_eval: bool = True
    dual_wserve_ckpt_retention: bool = False
    retention_gsm8k_n: int = 300
    retention_mmlu_n: int = 240
    retention_mbpp_n: int = 60


def extract_python_code(text: str) -> str:
    blocks = _CODE_FENCE_RE.findall(text)
    return blocks[-1].strip() if blocks else text.strip()


def score_skill_code(name: str, code: str, cases: list[list[Any]], timeout_s: float = 5.0) -> float:
    """Isolated subprocess execution matching @whir's suite_scoring.score."""
    if not cases:
        return 0.0
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _ISO_RUNNER],
            input=json.dumps({"code": extract_python_code(code), "name": name, "cases": cases}),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            return 0.0
        res = json.loads(lines[-1])
    except Exception:
        return 0.0
    hits = res.get("hits") or []
    return float(sum(bool(h) for h in hits)) / len(cases) if hits else 0.0


def run_base_calibration(
    skills: list[dict[str, Any]],
    generate_fn: Callable[[str], str],
    *,
    gate: float = 0.35,
) -> dict[str, Any]:
    """Zero-shot base calibration hook (<35% mean pass@1 gate, emitting drop_ids)."""
    per_skill: dict[str, float] = {}
    for sk in skills:
        pred = generate_fn(sk["prompt"])
        per_skill[sk["skill_id"]] = round(score_skill_code(sk["name"], pred, sk["eval"]), 4)
    mean_pass = sum(per_skill.values()) / max(len(per_skill), 1)
    drop_ids = sorted(sid for sid, sc in per_skill.items() if sc >= gate)
    return {
        "n_skills": len(per_skill),
        "mean_pass": round(mean_pass, 4),
        "gate": gate,
        "gate_pass": mean_pass < gate,
        "n_dropped": len(drop_ids),
        "drop_ids": drop_ids,
        "per_skill": per_skill,
    }


class VerifiedSkillStore:
    """Revision-scoped VBM Fast-Loop store with fail-closed retraction & late-admission guard."""

    def __init__(self, *, verified: bool = True) -> None:
        self.verified = verified
        self.active: dict[str, dict[str, Any]] = {}
        self.by_api_family: dict[tuple[str, str], str] = {}
        self.retired_ids: set[str] = set()
        self.superseded_by: dict[str, str] = {}
        self.lookup_calls: int = 0
        self.fallback_hits: int = 0
        self.blocked_stale_admissions: int = 0

    def admit(self, skill: dict[str, Any]) -> bool:
        sid = skill["skill_id"]
        if self.verified and sid in self.retired_ids:
            self.blocked_stale_admissions += 1
            return False
        self.active[sid] = skill
        self.by_api_family[(skill.get("api", ""), skill.get("family", ""))] = sid
        return True

    def retract(self, old_skill_id: str, replacement_skill_id: str | None = None) -> bool:
        self.retired_ids.add(old_skill_id)
        if replacement_skill_id:
            self.superseded_by[old_skill_id] = replacement_skill_id
        if not self.verified:
            # Unverified plain RAG store does not automatically cascade-purge retracted blocks
            return False
        removed = self.active.pop(old_skill_id, None) is not None
        for k, v in list(self.by_api_family.items()):
            if v == old_skill_id:
                del self.by_api_family[k]
        return removed

    def lookup(self, skill_id: str) -> dict[str, Any] | None:
        self.lookup_calls += 1
        if self.verified and skill_id in self.retired_ids:
            rep = self.superseded_by.get(skill_id)
            if rep and rep in self.active:
                self.fallback_hits += 1
                return self.active[rep]
            return None
        hit = self.active.get(skill_id)
        if hit is not None:
            self.fallback_hits += 1
        return hit

    def lookup_rag_context(self, prompt: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Token-overlap lexical retrieval over stored skills (for Frozen+RAG baseline)."""
        self.lookup_calls += 1
        q_toks = set(re.findall(r"[A-Za-z0-9_]+", prompt.lower()))
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for sid, sk in self.active.items():
            d_toks = set(re.findall(r"[A-Za-z0-9_]+", (sk["name"] + " " + sk["prompt"]).lower()))
            overlap = len(q_toks & d_toks)
            if overlap > 0:
                scored.append((overlap, sid, sk))
        scored.sort(key=lambda t: (-t[0], t[1]))
        hits = [t[2] for t in scored[:top_k]]
        if hits:
            self.fallback_hits += 1
        return hits


class SkillExpertRouter:
    """Prompt-only identifier router over active base-anchored stage experts (zero benchmark/oracle flags)."""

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


def format_eval_prompt(raw_prompt: str) -> str:
    return f"{raw_prompt}\nReturn ONLY the Python function implementation inside a ```python``` code block."


def format_skill_training_pair(skill: dict[str, Any]) -> tuple[str, str]:
    """Scope-isolated training example with exact train/eval prompt alignment."""
    prompt = format_eval_prompt(skill["prompt"])
    completion = f"```python\n{skill['src'].strip()}\n```"
    return prompt, completion


def comp_fn_name(comp: dict[str, Any]) -> str:
    if comp.get("name"):
        return str(comp["name"])
    sig = str(comp.get("signature", ""))
    if sig.startswith("def ") and "(" in sig:
        return sig[4 : sig.index("(")].strip()
    raise KeyError(f"Composition missing both 'name' and parseable 'signature': {comp.get('comp_id')}")


def _render_chat_text(tokenizer: Any, prompt: str, completion: str | None = None) -> tuple[str, str]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            prefix = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prefix = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prefix = f"User: {prompt}\nAssistant:\n"
    if completion is None:
        return prefix, prefix
    eos = getattr(tokenizer, "eos_token", None) or ""
    return prefix, prefix + completion + eos


def encode_supervised_batch(
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    device: torch.device,
    max_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    ids_list, lbl_list, msk_list = [], [], []
    for prompt, completion in pairs:
        prefix, full_text = _render_chat_text(tokenizer, prompt, completion)
        p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_len]
        if len(f_ids) < 2:
            f_ids = f_ids + [pad_id] * (2 - len(f_ids))
        p_len = min(len(p_ids), len(f_ids) - 1)
        lbl = [-100] * p_len + f_ids[p_len:]
        msk = [False] * p_len + [True] * (len(f_ids) - p_len)
        ids_list.append(f_ids)
        lbl_list.append(lbl)
        msk_list.append(msk)
    width = max(len(x) for x in ids_list)
    bsz = len(pairs)
    ids_t = torch.full((bsz, width), pad_id, dtype=torch.long, device=device)
    attn_t = torch.zeros((bsz, width), dtype=torch.long, device=device)
    lbl_t = torch.full((bsz, width), -100, dtype=torch.long, device=device)
    msk_t = torch.zeros((bsz, width), dtype=torch.bool, device=device)
    for i, (f_ids, lbl, msk) in enumerate(zip(ids_list, lbl_list, msk_list, strict=True)):
        n = len(f_ids)
        ids_t[i, :n] = torch.tensor(f_ids, dtype=torch.long, device=device)
        attn_t[i, :n] = 1
        lbl_t[i, :n] = torch.tensor(lbl, dtype=torch.long, device=device)
        msk_t[i, :n] = torch.tensor(msk, dtype=torch.bool, device=device)
    return ids_t, attn_t, lbl_t, msk_t


def _causal_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.size(-1)).float(),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=-100,
    )


def _forward_logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def _raw_batched_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    batch_size: int = 16,
    progress_tag: str | None = None,
) -> tuple[list[str], int]:
    """Left-padded batched greedy generation for 15-20x faster B200 checkpoint & retention evals."""
    if not prompts:
        return [], 0
    orig_side = getattr(tokenizer, "padding_side", "right")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", None)
    outputs: list[str] = []
    truncated = 0
    bsz_eff = max(1, batch_size)
    n_batches = (len(prompts) + bsz_eff - 1) // bsz_eff
    try:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        rendered = [_render_chat_text(tokenizer, p, None)[0] for p in prompts]
        for b_idx, st in enumerate(range(0, len(rendered), bsz_eff), start=1):
            tb = time.perf_counter()
            chunk = rendered[st : st + bsz_eff]
            batch = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            in_len = batch["input_ids"].shape[1]
            gen = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            for row_idx in range(gen.shape[0]):
                new_ids = gen[row_idx, in_len:]
                if new_ids.numel() >= max_new_tokens and (eos_id is None or not bool((new_ids == eos_id).any().item())):
                    truncated += 1
                outputs.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
            del batch, gen
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if progress_tag is not None:
                print(
                    f"BATCH_GEN tag={progress_tag} batch={b_idx}/{n_batches} items={len(chunk)} "
                    f"max_new={max_new_tokens} wall_s={time.perf_counter()-tb:.2f}",
                    flush=True,
                )
    finally:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = orig_side
    return outputs, truncated


@torch.no_grad()
def batched_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    batch_size: int = 16,
    progress_tag: str | None = None,
) -> tuple[list[str], int]:
    """Batched greedy generation, dispatching through any active prompt-only SkillExpertRouter hook."""
    route_batch_fn = getattr(model, "_vbm_route_batch_fn", None)
    if route_batch_fn is not None:
        return route_batch_fn(
            prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            progress_tag=progress_tag,
        )
    return _raw_batched_greedy_generate(
        model,
        tokenizer,
        prompts,
        device,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        progress_tag=progress_tag,
    )


def default_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 256,
) -> str:
    outs, _ = batched_greedy_generate(
        model, tokenizer, [prompt], device, max_new_tokens=max_new_tokens, batch_size=1
    )
    return outs[0] if outs else ""


class ReplayPool:
    """Provenance-tagged replay pool enforcing zero-retracted leakage."""

    def __init__(self) -> None:
        self.rows_by_stage: dict[int, list[dict[str, Any]]] = {}

    def add_stage(self, stage_idx: int, skills: list[dict[str, Any]]) -> None:
        self.rows_by_stage[stage_idx] = [
            {"skill_id": s["skill_id"], "stage": stage_idx, "pair": format_skill_training_pair(s)}
            for s in skills
        ]

    def purge_skill(self, skill_id: str) -> int:
        dropped = 0
        for st in list(self.rows_by_stage.keys()):
            before = len(self.rows_by_stage[st])
            kept = [r for r in self.rows_by_stage[st] if r["skill_id"] != skill_id]
            dropped += before - len(kept)
            if kept:
                self.rows_by_stage[st] = kept
            else:
                del self.rows_by_stage[st]
        return dropped

    def sample(self, k: int, rng: random.Random, *, retired_ids: set[str]) -> list[tuple[str, str]]:
        candidates = [
            r for rows in self.rows_by_stage.values() for r in rows if r["skill_id"] not in retired_ids
        ]
        if not candidates or k <= 0:
            return []
        picks = rng.sample(candidates, min(k, len(candidates)))
        # Guardrail: fail closed if any retired skill slipped into sampled batch
        for r in picks:
            if r["skill_id"] in retired_ids:
                raise AssertionError(f"Retracted skill leaked into replay sample: {r['skill_id']}")
        return [r["pair"] for r in picks]


def run_tournament_arm(
    model: nn.Module,
    tokenizer: Any,
    stream_data: dict[str, Any],
    cfg: TournamentConfig,
    *,
    device: torch.device,
    generate_fn: Callable[[Any, Any, str, torch.device, int], str] = default_greedy_generate,
    retention_eval_fn: Callable[[Any, Any, torch.device], dict[str, Any]] | None = None,
    drop_skill_ids: set[str] | None = None,
    progress_cb: Callable[[int, dict[str, Any]], None] | None = None,
    general_anchor_pairs: list[tuple[str, str]] | None = None,
    general_anchor_meta: dict[str, Any] | None = None,
    retention_panel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one full continual tournament arm over a deterministic Stage 0 stream."""
    if cfg.arm_id not in ARM_SPECS:
        raise ValueError(f"Unknown arm_id={cfg.arm_id!r}; expected one of {ALL_ARMS}")
    spec = ARM_SPECS[cfg.arm_id]
    rng = random.Random(cfg.seed)
    t0 = time.perf_counter()

    schedule = stream_data["schedule"]
    n_stages = int(schedule["n_stages"])
    if cfg.max_stages is not None and cfg.max_stages > 0:
        n_stages = min(n_stages, int(cfg.max_stages))
    eval_stages = set(int(s) for s in schedule.get("eval_stages", cfg.eval_stages))
    refresh_stages = set(int(s) for s in schedule.get("anchor_refresh_stages", []))
    if not refresh_stages and cfg.anchor_refresh_every > 0:
        refresh_stages = set(range(cfg.anchor_refresh_every, n_stages + 1, cfg.anchor_refresh_every))

    dropped = set(drop_skill_ids or set())
    all_skills = [s for s in stream_data["skills"] if s["skill_id"] not in dropped]
    skills_by_id = {s["skill_id"]: s for s in all_skills}
    skills_by_stage: dict[int, list[dict[str, Any]]] = {st: [] for st in range(1, n_stages + 1)}
    for s in all_skills:
        skills_by_stage.setdefault(int(s["stage"]), []).append(s)

    retractions_by_stage: dict[int, list[dict[str, Any]]] = {}
    for r in stream_data.get("retractions", []):
        retractions_by_stage.setdefault(int(r["stage"]), []).append(r)

    # Map each skill_id -> zero-based LoRA bank stage index (matching DualAnchorLoRALinear.next_stage_id)
    skill_to_bank_stages: dict[str, set[int]] = {}
    bank_stage_epoch: dict[int, int] = {}
    current_epoch = 0

    wrapped: dict[str, DualAnchorLoRALinear] = {}
    cat_counts: dict[str, int] = {"full_attn": 0, "linear_attn": 0, "mlp": 0}
    if spec.train_weights:
        existing_wrapped = {
            name: mod for name, mod in model.named_modules() if isinstance(mod, DualAnchorLoRALinear)
        }
        if existing_wrapped:
            for mod in existing_wrapped.values():
                mod.reset_bank_and_rank(
                    new_r=spec.lora_rank,
                    max_cum_rank=spec.max_cum_rank,
                    alpha=spec.lora_alpha,
                )
                mod.anchor_A = None
                mod.anchor_B = None
                mod.anchor_stage_ids = set()
                mod.anchor_lossless = True
            wrapped = existing_wrapped
            for name in wrapped:
                cat = classify_hybrid_linear(name, include_linear_gates=True)
                if cat in cat_counts:
                    cat_counts[cat] += 1
        else:
            wrapped, cat_counts = inject_hybrid_dual_anchor_lora(
                model,
                r=spec.lora_rank,
                alpha=spec.lora_alpha,
                max_cum_rank=spec.max_cum_rank,
                include_full_attn=True,
                include_linear_attn=True,
                include_mlp=True,
                include_linear_gates=True,
            )
        set_stage_tracking(model, enabled=not spec.routed_stage_experts, factor_device="cpu")
    else:
        for mod in model.modules():
            if isinstance(mod, DualAnchorLoRALinear):
                mod.mode = "base"

    store = VerifiedSkillStore(verified=spec.use_verified_store)
    replay = ReplayPool()
    retired_ids: set[str] = set()
    admitted_ids: list[str] = []
    first_eval_scores: dict[str, float] = {}
    latest_eval_scores: dict[str, float] = {}

    router = SkillExpertRouter() if spec.routed_stage_experts else None
    stage_experts: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    bank_stage_skills: dict[int, list[dict[str, Any]]] = {}
    next_custom_bank_sid = 100000
    active_loaded_route: list[tuple[int, ...] | None] = [None]
    eval_use_wserve_flag: list[bool] = [False]
    routed_wserve_swaps: list[tuple[float, float]] = []

    cached_general_micros: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, SparseTopKTeacher]] = []
    resolved_general_meta: dict[str, Any] | None = general_anchor_meta
    if spec.train_weights and spec.decouple_general_kl and spec.lam_gen > 0.0:
        pairs_g = general_anchor_pairs
        if pairs_g is None:
            panel_tmp = retention_panel or load_retention_panel(
                gsm8k_n=cfg.retention_gsm8k_n,
                mmlu_n=cfg.retention_mmlu_n,
                mbpp_n=cfg.retention_mbpp_n,
                seed=cfg.seed,
            )
            pairs_g, resolved_general_meta = load_disjoint_general_anchor_pairs(
                retention_panel=panel_tmp,
                seed=cfg.seed,
                gsm8k_n=6,
                mmlu_n=6,
                mbpp_n=4,
            )
        n_gen_chunks = min(4, max(1, len(pairs_g)))
        gen_mbs = [pairs_g[k::n_gen_chunks] for k in range(n_gen_chunks) if pairs_g[k::n_gen_chunks]]
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        set_adapter_mode(model, "base")
        with torch.no_grad():
            for g_mb in gen_mbs:
                ids_g, attn_g, lbl_g, msk_g = encode_supervised_batch(
                    tokenizer, g_mb, device, max_len=cfg.max_train_tokens
                )
                shift_g = msk_g[:, 1:]
                n_tok_g = int((lbl_g[:, 1:] != -100).sum().item())
                lg = _forward_logits(model, ids_g, attn_g)[:, :-1, :]
                t_gen = extract_sparse_teacher(
                    lg, shift_g, top_k=cfg.top_k_kl, chunk_rows=cfg.kl_chunk_rows, cpu_offload=True
                )
                del lg
                cached_general_micros.append((ids_g, attn_g, shift_g, n_tok_g, t_gen))
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                model.gradient_checkpointing_enable()

    # Anchor refresh bookkeeping: stores refreshed anchor stage index & teacher cache metadata (no bf16 fold-in!)
    anchor_refresh_log: list[dict[str, Any]] = []
    rollback_audits: list[dict[str, Any]] = []
    eval_trajectory: list[dict[str, Any]] = []
    stage_train_logs: list[dict[str, Any]] = []

    def _reset_fresh_routed_adapter() -> list[nn.Parameter]:
        with torch.no_grad():
            for mod in wrapped.values():
                dev = mod.base.weight.device
                mod.cum_B = torch.zeros((mod.out_features, 0), dtype=torch.float32, device=dev)
                mod.cum_A = torch.zeros((0, mod.in_features), dtype=torch.float32, device=dev)
                nn.init.normal_(mod.lora_A, std=1.0 / math.sqrt(mod.in_features))
                mod.lora_B.zero_()
        active_loaded_route[0] = None
        return [p for p in model.parameters() if p.requires_grad]

    def _apply_routed_route(route_ids: tuple[int, ...]) -> None:
        if active_loaded_route[0] == route_ids:
            return
        if not route_ids:
            for mod in wrapped.values():
                mod.cum_B = torch.zeros((mod.out_features, 0), dtype=torch.float32, device=device)
                mod.cum_A = torch.zeros((0, mod.in_features), dtype=torch.float32, device=device)
            set_adapter_mode(model, "base")
            active_loaded_route[0] = ()
            return
        for name, mod in wrapped.items():
            b_parts: list[torch.Tensor] = []
            a_parts: list[torch.Tensor] = []
            for sid in route_ids:
                exp = stage_experts.get(sid)
                if exp is not None and name in exp:
                    b_cpu, a_cpu = exp[name]
                    b_parts.append(b_cpu.to(device=device, dtype=torch.float32))
                    a_parts.append(a_cpu.to(device=device, dtype=torch.float32))
            if b_parts:
                mod.cum_B = torch.cat(b_parts, dim=1) if len(b_parts) > 1 else b_parts[0]
                mod.cum_A = torch.cat(a_parts, dim=0) if len(a_parts) > 1 else a_parts[0]
            else:
                mod.cum_B = torch.zeros((mod.out_features, 0), dtype=torch.float32, device=device)
                mod.cum_A = torch.zeros((0, mod.in_features), dtype=torch.float32, device=device)
        set_adapter_mode(model, "ckpt")
        active_loaded_route[0] = route_ids

    def _extract_current_lora_to_cpu() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        expert: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, mod in wrapped.items():
            s_sqrt = math.sqrt(max(float(mod.scale), 1e-12))
            b_cpu = (mod.lora_B.detach().float() * s_sqrt).half().cpu()
            a_cpu = (mod.lora_A.detach().float() * s_sqrt).half().cpu()
            expert[name] = (b_cpu, a_cpu)
        return expert

    def _routed_probe_last_token_logits(sk: dict[str, Any]) -> torch.Tensor:
        assert router is not None
        p_txt = format_eval_prompt(sk["prompt"])
        route_ids = router.route(p_txt)
        rendered_p, _ = _render_chat_text(tokenizer, p_txt, None)
        batch = tokenizer([rendered_p], return_tensors="pt", add_special_tokens=False).to(device)
        was_train = model.training
        model.eval()
        with torch.no_grad():
            _apply_routed_route(route_ids)
            out_l = _forward_logits(model, batch["input_ids"], batch["attention_mask"])[0, -1, :].float().cpu()
        if was_train:
            model.train()
        return out_l

    def _train_expert_batch(
        stage_skills_list: list[dict[str, Any]],
        *,
        bank_sid: int,
        st_label: int,
        replay_pairs_list: list[tuple[str, str]],
        is_collateral_restore: bool = False,
    ) -> dict[str, Any]:
        nonlocal trainable_params
        stage_pairs = [format_skill_training_pair(s) for s in stage_skills_list]
        if spec.routed_stage_experts:
            trainable_params = _reset_fresh_routed_adapter()
        micro_items: list[tuple[list[tuple[str, str]], bool]] = []
        if cfg.per_sample_grad_accum:
            for p in stage_pairs:
                micro_items.append(([p], False))
            for p in replay_pairs_list:
                micro_items.append(([p], True))
        else:
            if stage_pairs:
                micro_items.append((stage_pairs, False))
            if replay_pairs_list:
                micro_items.append((replay_pairs_list, True))

        encoded_micros: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, SparseTopKTeacher | None, SparseTopKTeacher | None]
        ] = []
        model.eval()
        with torch.no_grad():
            for mb_pairs, is_rep in micro_items:
                ids_m, attn_m, lbl_m, msk_m = encode_supervised_batch(
                    tokenizer, mb_pairs, device, max_len=cfg.max_train_tokens
                )
                shift_m = msk_m[:, 1:]
                n_tok_m = int((lbl_m[:, 1:] != -100).sum().item())
                t_b: SparseTopKTeacher | None = None
                t_c: SparseTopKTeacher | None = None
                if spec.use_base_kl and not spec.decouple_general_kl:
                    set_adapter_mode(model, "anchor" if spec.use_anchor_refresh else "base")
                    lb = _forward_logits(model, ids_m, attn_m)[:, :-1, :]
                    t_b = extract_sparse_teacher(
                        lb, shift_m, top_k=cfg.top_k_kl, chunk_rows=cfg.kl_chunk_rows, cpu_offload=True
                    )
                    del lb
                if spec.use_ckpt_kl and (not spec.decouple_general_kl or is_rep):
                    set_adapter_mode(model, "ckpt")
                    lc = _forward_logits(model, ids_m, attn_m)[:, :-1, :]
                    t_c = extract_sparse_teacher(
                        lc, shift_m, top_k=cfg.top_k_kl, chunk_rows=cfg.kl_chunk_rows, cpu_offload=True
                    )
                    del lc
                encoded_micros.append((ids_m, attn_m, lbl_m, shift_m, n_tok_m, t_b, t_c))

        total_resp_tokens = max(sum(x[4] for x in encoded_micros), 1)
        set_adapter_mode(model, "active")
        model.train()
        opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.0)
        t_tr = time.perf_counter()
        last_ce = 0.0
        last_kl0 = 0.0
        last_klc = 0.0
        last_klg = 0.0
        skipped_nonfinite_steps = 0
        for step_idx in range(cfg.steps_per_stage):
            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            kl0_acc = 0.0
            klc_acc = 0.0
            klg_acc = 0.0
            loss_finite = True
            for ids_m, attn_m, lbl_m, shift_m, n_tok_m, t_b, t_c in encoded_micros:
                if n_tok_m <= 0:
                    continue
                tok_weight = float(n_tok_m) / float(total_resp_tokens)
                logits = _forward_logits(model, ids_m, attn_m)
                ce = _causal_ce(logits, lbl_m)
                loss_m = ce
                s_logits = logits[:, :-1, :]
                if t_b is not None and spec.lam_0 > 0.0:
                    kl0 = sparse_topk_kl_loss(s_logits, shift_m, t_b, chunk_rows=cfg.kl_chunk_rows)
                    loss_m = loss_m + spec.lam_0 * kl0
                    kl0_acc += float(kl0.item()) * tok_weight
                if t_c is not None and spec.lam_c > 0.0:
                    klc = sparse_topk_kl_loss(s_logits, shift_m, t_c, chunk_rows=cfg.kl_chunk_rows)
                    loss_m = loss_m + spec.lam_c * klc
                    klc_acc += float(klc.item()) * tok_weight
                if not bool(torch.isfinite(loss_m).item()):
                    loss_finite = False
                (loss_m * tok_weight).backward()
                ce_acc += float(ce.item()) * tok_weight
                del logits, s_logits, ce, loss_m

            if cached_general_micros and spec.lam_gen > 0.0 and not is_collateral_restore:
                ids_g, attn_g, shift_g, n_tok_g, t_gen = cached_general_micros[step_idx % len(cached_general_micros)]
                if n_tok_g > 0:
                    g_logits = _forward_logits(model, ids_g, attn_g)
                    kl_g = sparse_topk_kl_loss(g_logits[:, :-1, :], shift_g, t_gen, chunk_rows=cfg.kl_chunk_rows)
                    g_loss = spec.lam_gen * kl_g
                    if not bool(torch.isfinite(g_loss).item()):
                        loss_finite = False
                    g_loss.backward()
                    klg_acc = float(kl_g.item())
                    del g_logits, kl_g, g_loss

            grads_finite = all(
                p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                for p in trainable_params
            )
            if loss_finite and grads_finite:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                last_ce = ce_acc
                last_kl0 = kl0_acc
                last_klc = klc_acc
                last_klg = klg_acc
            else:
                skipped_nonfinite_steps += 1
                opt.zero_grad(set_to_none=True)

        train_s = round(time.perf_counter() - t_tr, 2)
        if spec.routed_stage_experts:
            assert router is not None
            stage_experts[bank_sid] = _extract_current_lora_to_cpu()
            bank_stage_skills[bank_sid] = list(stage_skills_list)
            for s in stage_skills_list:
                skill_to_bank_stages.setdefault(s["skill_id"], set()).add(bank_sid)
                router.admit(skill_id=s["skill_id"], fn_name=s["name"], bank_stage_id=bank_sid)
            _reset_fresh_routed_adapter()
            max_rank_val = spec.lora_rank * max(len(stage_experts), 1)
            dropped_frac = 0.0
        else:
            ranks = merge_all_stages(model)
            mstats = summarize_merge_stats(model)
            max_rank_val = max(ranks.values()) if ranks else 0
            dropped_frac = mstats["dropped_frac_global"]

        bank_stage_epoch[bank_sid] = current_epoch
        for s in stage_skills_list:
            skill_to_bank_stages.setdefault(s["skill_id"], set()).add(bank_sid)
        if spec.use_replay and not spec.routed_stage_experts:
            for _st_r, rows_r in replay.rows_by_stage.items():
                for r_row in rows_r:
                    if r_row["pair"] in replay_pairs_list:
                        skill_to_bank_stages.setdefault(r_row["skill_id"], set()).add(bank_sid)

        log_row = {
            "stage": st_label,
            "bank_sid": bank_sid,
            "epoch": current_epoch,
            "collateral_restore": is_collateral_restore,
            "n_stage_skills": len(stage_skills_list),
            "n_replay": len(replay_pairs_list),
            "ce_last": round(last_ce, 4),
            "kl0_last": round(last_kl0, 5),
            "klc_last": round(last_klc, 5),
            "kl_gen_last": round(last_klg, 5),
            "skipped_nonfinite_steps": skipped_nonfinite_steps,
            "cum_rank_max": max_rank_val,
            "dropped_frac_global": round(dropped_frac, 6),
            "train_s": train_s,
        }
        stage_train_logs.append(log_row)
        del opt, encoded_micros
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        return log_row

    def _routed_batch_generate(
        prompts: list[str],
        *,
        max_new_tokens: int = 224,
        batch_size: int = 16,
        progress_tag: str | None = None,
    ) -> tuple[list[str], int]:
        assert router is not None
        if not prompts:
            return [], 0
        grouped_indices: dict[tuple[int, ...], list[int]] = {}
        for idx, p in enumerate(prompts):
            r_ids = router.route(p)
            grouped_indices.setdefault(r_ids, []).append(idx)

        results: list[str] = [""] * len(prompts)
        total_trunc = 0
        for r_ids, idxs in grouped_indices.items():
            sub_prompts = [prompts[i] for i in idxs]
            _apply_routed_route(r_ids)

            def _run_group(tag_suffix: str) -> tuple[list[str], int]:
                if generate_fn is default_greedy_generate:
                    return _raw_batched_greedy_generate(
                        model,
                        tokenizer,
                        sub_prompts,
                        device,
                        max_new_tokens=max_new_tokens,
                        batch_size=batch_size,
                        progress_tag=(f"{progress_tag}_{tag_suffix}" if progress_tag else None),
                    )
                outs_custom = [generate_fn(model, tokenizer, pr, device, max_new_tokens) for pr in sub_prompts]
                return outs_custom, 0

            if r_ids and eval_use_wserve_flag[0]:
                with MaterializedWServeContext(model, device=device) as wctx:
                    sub_outs, sub_trunc = _run_group(f"r{'_'.join(str(x) for x in r_ids)}")
                active_loaded_route[0] = r_ids
                routed_wserve_swaps.append((wctx.prep_ms, wctx.restore_ms))
            else:
                tag_sfx = "base" if not r_ids else f"r{'_'.join(str(x) for x in r_ids)}"
                sub_outs, sub_trunc = _run_group(tag_sfx)

            total_trunc += sub_trunc
            for orig_idx, out_txt in zip(idxs, sub_outs, strict=True):
                results[orig_idx] = out_txt
        return results, total_trunc

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def _eval_skill_batch(skills_list: list[dict[str, Any]], *, allow_store_fallback: bool, eval_batch_size: int = 16) -> list[dict[str, Any]]:
        if not skills_list:
            return []
        prompts_b: list[str] = []
        used_rag_flags: list[bool] = []
        for sk in skills_list:
            prompt = format_eval_prompt(sk["prompt"])
            used_rag = False
            if spec.use_rag_store:
                hits = store.lookup_rag_context(sk["prompt"], top_k=3)
                if hits:
                    used_rag = True
                    ctx = "\n\n".join(f"# Retrieved {h['name']}:\n{h['src']}" for h in hits)
                    prompt = f"Reference retrieved code:\n{ctx}\n\n{prompt}"
            prompts_b.append(prompt)
            used_rag_flags.append(used_rag)

        if spec.routed_stage_experts:
            cand_codes, _ = _routed_batch_generate(
                prompts_b, max_new_tokens=cfg.max_new_tokens, batch_size=eval_batch_size
            )
        elif generate_fn is default_greedy_generate and len(prompts_b) > 1:
            cand_codes, _ = batched_greedy_generate(
                model, tokenizer, prompts_b, device, max_new_tokens=cfg.max_new_tokens, batch_size=eval_batch_size
            )
        else:
            cand_codes = [generate_fn(model, tokenizer, pr, device, cfg.max_new_tokens) for pr in prompts_b]

        rows_out: list[dict[str, Any]] = []
        for sk, cand_code, used_rag in zip(skills_list, cand_codes, used_rag_flags, strict=True):
            sid = sk["skill_id"]
            used_external = used_rag
            direct_sc = score_skill_code(sk["name"], cand_code, sk["eval"])
            final_sc = direct_sc
            if allow_store_fallback and spec.use_verified_store and direct_sc < 1.0:
                hit = store.lookup(sid)
                if hit is not None:
                    used_external = True
                    final_sc = score_skill_code(sk["name"], hit["src"], sk["eval"])
            rows_out.append({
                "skill_id": sid,
                "direct_score": direct_sc,
                "final_score": final_sc,
                "used_external": int(used_external),
            })
        return rows_out

    def _eval_one_skill(sk: dict[str, Any], *, allow_store_fallback: bool) -> dict[str, Any]:
        return _eval_skill_batch([sk], allow_store_fallback=allow_store_fallback, eval_batch_size=1)[0]

    def _eval_comp_batch(comps_list: list[dict[str, Any]], *, eval_batch_size: int = 16) -> list[dict[str, Any]]:
        valid_entries: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str]] = []
        for comp in comps_list:
            inner = skills_by_id.get(comp["inner"])
            outer = skills_by_id.get(comp["outer"])
            if inner is None or outer is None:
                continue
            cname = comp_fn_name(comp)
            raw_p = comp.get("prompt") or (
                f"Write `def {cname}(x):` that composes `{outer['name']}({inner['name']}(x))`."
            )
            valid_entries.append((comp, inner, outer, cname, format_eval_prompt(raw_p)))
        if not valid_entries:
            return []
        prompts_c = [e[4] for e in valid_entries]
        if spec.routed_stage_experts:
            cand_codes, _ = _routed_batch_generate(
                prompts_c, max_new_tokens=cfg.max_new_tokens, batch_size=eval_batch_size
            )
        elif generate_fn is default_greedy_generate and len(prompts_c) > 1:
            cand_codes, _ = batched_greedy_generate(
                model, tokenizer, prompts_c, device, max_new_tokens=cfg.max_new_tokens, batch_size=eval_batch_size
            )
        else:
            cand_codes = [generate_fn(model, tokenizer, pr, device, cfg.max_new_tokens) for pr in prompts_c]
        inline_code_by_sid: dict[str, str] = {}
        if spec.routed_stage_experts:
            uniq_needed: dict[str, dict[str, Any]] = {}
            for _comp, inner, outer, _cname, _pr in valid_entries:
                for dep in (inner, outer):
                    if dep["skill_id"] not in retired_ids:
                        uniq_needed[dep["skill_id"]] = dep
            if uniq_needed:
                dep_items = list(uniq_needed.items())
                dep_prompts = [format_eval_prompt(sk_d["prompt"]) for _, sk_d in dep_items]
                dep_codes, _ = _routed_batch_generate(
                    dep_prompts, max_new_tokens=cfg.max_new_tokens, batch_size=eval_batch_size
                )
                for (dep_sid, _sk_d), dep_code in zip(dep_items, dep_codes, strict=True):
                    inline_code_by_sid[dep_sid] = dep_code

        out_rows: list[dict[str, Any]] = []
        for (comp, inner, outer, cname, _pr), cand_code in zip(valid_entries, cand_codes, strict=True):
            direct_sc = score_skill_code(cname, cand_code, comp["eval"])
            final_sc = direct_sc
            inline_sc: float | None = None
            if spec.routed_stage_experts:
                in_c = inline_code_by_sid.get(inner["skill_id"])
                out_c = inline_code_by_sid.get(outer["skill_id"])
                if in_c is not None and out_c is not None:
                    self_inline_src = (
                        f"{extract_python_code(in_c)}\n\n{extract_python_code(out_c)}\n\n"
                        f"def {cname}(x):\n    return {outer['name']}({inner['name']}(x))\n"
                    )
                    inline_sc = score_skill_code(cname, self_inline_src, comp["eval"])
                else:
                    inline_sc = 0.0
            if spec.use_verified_store and direct_sc < 1.0:
                h_in = store.lookup(inner["skill_id"])
                h_out = store.lookup(outer["skill_id"])
                if h_in is not None and h_out is not None:
                    composed_src = (
                        f"{h_in['src']}\n\n{h_out['src']}\n\n"
                        f"def {cname}(x):\n    return {h_out['name']}({h_in['name']}(x))\n"
                    )
                    final_sc = score_skill_code(cname, composed_src, comp["eval"])
            c_row: dict[str, Any] = {
                "comp_id": comp["comp_id"],
                "kind": comp["kind"],
                "direct_score": direct_sc,
                "final_score": final_sc,
                "blocked": 0,
            }
            if inline_sc is not None:
                c_row["weights_self_inline_score"] = inline_sc
            out_rows.append(c_row)
        return out_rows

    holdout_false_activations = 0
    retention_false_activations = 0
    holdout_acc = 0.0
    w_serve_report: dict[str, Any] | None = None
    retention_report: dict[str, Any] | None = None
    retention_ckpt_report: dict[str, Any] | None = None

    try:
        if spec.routed_stage_experts:
            setattr(model, "_vbm_route_batch_fn", _routed_batch_generate)

        for st in range(1, n_stages + 1):
            # 1. Process retractions scheduled at this stage (BEFORE training replacement v2 skills)
            if st in retractions_by_stage:
                stage_rets = retractions_by_stage[st]
                # Pre-retraction bleed baseline (routed arms only) & batch retirement marking
                routed_untouched_before: dict[str, torch.Tensor] = {}
                routed_affected_union: set[int] = set()
                for ret in stage_rets:
                    old_sid_pre = ret["retracted"]
                    retired_ids.add(old_sid_pre)
                    routed_affected_union.update(skill_to_bank_stages.get(old_sid_pre, set()))
                if spec.routed_stage_experts and routed_affected_union and router is not None:
                    untouched_cands = [
                        skills_by_id[sid]
                        for sid in admitted_ids
                        if sid not in retired_ids
                        and sid in skills_by_id
                        and not (skill_to_bank_stages.get(sid, set()) & routed_affected_union)
                    ][-3:]
                    for usk in untouched_cands:
                        routed_untouched_before[usk["skill_id"]] = _routed_probe_last_token_logits(usk)

                surviving_sibling_groups: list[list[dict[str, Any]]] = []
                seen_restore_sids: set[str] = set()
                if spec.routed_stage_experts and routed_affected_union and router is not None:
                    for bs in sorted(routed_affected_union):
                        bs_sibs: list[dict[str, Any]] = []
                        for b_sk in bank_stage_skills.pop(bs, []):
                            bsid = b_sk["skill_id"]
                            if bsid not in retired_ids and bsid not in seen_restore_sids:
                                seen_restore_sids.add(bsid)
                                bs_sibs.append(b_sk)
                            skill_to_bank_stages.get(bsid, set()).discard(bs)
                        for off in range(0, len(bs_sibs), 4):
                            surviving_sibling_groups.append(bs_sibs[off : off + 4])

                for ret in stage_rets:
                    old_sid = ret["retracted"]
                    rep_sid = ret.get("replacement")
                    retired_ids.add(old_sid)
                    store.retract(old_sid, replacement_skill_id=rep_sid)
                    if router is not None:
                        router.retract(old_sid)
                    purged_replay = replay.purge_skill(old_sid)

                    affected_bank_stages = sorted(skill_to_bank_stages.get(old_sid, set()))
                    epochs_hit = sorted({bank_stage_epoch.get(bs, 0) for bs in affected_bank_stages})
                    cross_epoch = any(ep < current_epoch for ep in epochs_hit)

                    audit_entry: dict[str, Any] = {
                        "stage": st,
                        "retracted": old_sid,
                        "replacement": rep_sid,
                        "admitted_stage": ret.get("admitted_stage"),
                        "affected_bank_stages": affected_bank_stages,
                        "epochs_hit": epochs_hit,
                        "current_epoch": current_epoch,
                        "cross_epoch": cross_epoch,
                        "purged_replay_rows": purged_replay,
                    }
                    if spec.train_weights and spec.routed_stage_experts and router is not None:
                        t_u = time.perf_counter()
                        for bs in affected_bank_stages:
                            stage_experts.pop(bs, None)
                        skill_to_bank_stages.get(old_sid, set()).clear()
                        _apply_routed_route(())
                        bleed_diffs: list[float] = []
                        for usid, before_logits in routed_untouched_before.items():
                            after_logits = _routed_probe_last_token_logits(skills_by_id[usid])
                            bleed_diffs.append(float((before_logits - after_logits).abs().max().item()))
                        old_sk = skills_by_id.get(old_sid)
                        ret_route = router.route(format_eval_prompt(old_sk["prompt"])) if old_sk else ()
                        _apply_routed_route(ret_route)
                        ret_delta_max = max(
                            (float((mod.cum_B @ mod.cum_A).abs().max().item()) if mod.cum_A.shape[0] > 0 else 0.0)
                            for mod in wrapped.values()
                        )
                        unm_ms = round((time.perf_counter() - t_u) * 1000.0, 2)
                        audit_entry.update({
                            "unmerge_mode": "routed_expert_pop",
                            "unmerge_ms": unm_ms,
                            "exact_all": True,
                            "bank_rank_after_max": 0 if not ret_route else 16 * len(ret_route),
                            "max_residual_by_cat": {"full_attn": 0.0, "linear_attn": 0.0, "mlp": 0.0},
                            "anchor_residual_max": 0.0,
                            "cross_stage_functional_bleed_max_abs_logit_diff": round(max(bleed_diffs) if bleed_diffs else 0.0, 9),
                            "retracted_weight_delta_max_abs": round(ret_delta_max, 9),
                            "retracted_router_hits": len(ret_route),
                            "n_untouched_probed": len(bleed_diffs),
                        })
                    elif spec.train_weights and spec.use_unmerge and affected_bank_stages:
                        t_u = time.perf_counter()
                        u_stats = un_merge_all(model, affected_bank_stages, mode=cfg.unmerge_mode)
                        unm_ms = round((time.perf_counter() - t_u) * 1000.0, 2)
                        res_by_cat: dict[str, list[float]] = {"full_attn": [], "linear_attn": [], "mlp": []}
                        anc_res_max = 0.0
                        for name, mod in wrapped.items():
                            cat = classify_hybrid_linear(name, include_linear_gates=True)
                            if cat is not None:
                                res_by_cat[cat].append(mod.retained_delta_residual())
                            if hasattr(mod, "anchor_retained_delta_residual"):
                                anc_res_max = max(anc_res_max, float(mod.anchor_retained_delta_residual()))
                        audit_entry.update({
                            "unmerge_mode": cfg.unmerge_mode,
                            "unmerge_ms": unm_ms,
                            "exact_all": u_stats.get("exact_all"),
                            "bank_rank_after_max": u_stats.get("bank_rank_after_max"),
                            "max_residual_by_cat": {k: round(max(v) if v else 0.0, 9) for k, v in res_by_cat.items()},
                            "anchor_residual_max": round(anc_res_max, 9),
                        })
                    rollback_audits.append(audit_entry)

                # Restore surviving collateral siblings into uncrowded fresh r=16 expert(s) per popped bank_sid
                if spec.train_weights and spec.routed_stage_experts and surviving_sibling_groups:
                    restored_count = 0
                    for sib_chunk in surviving_sibling_groups:
                        _train_expert_batch(
                            sib_chunk,
                            bank_sid=next_custom_bank_sid,
                            st_label=st,
                            replay_pairs_list=[],
                            is_collateral_restore=True,
                        )
                        next_custom_bank_sid += 1
                        restored_count += len(sib_chunk)
                    if rollback_audits:
                        rollback_audits[-1]["collateral_siblings_restored"] = restored_count
                        rollback_audits[-1]["collateral_expert_groups"] = len(surviving_sibling_groups)
                        if routed_untouched_before:
                            post_diffs = [
                                float((before_l - _routed_probe_last_token_logits(skills_by_id[usid])).abs().max().item())
                                for usid, before_l in routed_untouched_before.items()
                            ]
                            rollback_audits[-1]["post_restore_bleed_max_abs_logit_diff"] = round(max(post_diffs), 9)

            # 2. Admit this stage's active skills (includes v2 replacements scheduled at st)
            stage_skills = [s for s in skills_by_stage.get(st, []) if s["skill_id"] not in retired_ids]
            for s in stage_skills:
                store.admit(s)
                admitted_ids.append(s["skill_id"])

            # 3. Slow-loop weight update for trainable arms
            bank_sid = st - 1  # zero-based DualAnchorLoRALinear stage id
            if spec.train_weights and stage_skills:
                replay_pairs = replay.sample(cfg.replay_per_stage, rng, retired_ids=retired_ids) if spec.use_replay else []
                _train_expert_batch(
                    stage_skills,
                    bank_sid=bank_sid,
                    st_label=st,
                    replay_pairs_list=replay_pairs,
                    is_collateral_restore=False,
                )

            # Add stage skills to replay pool AFTER training this stage
            replay.add_stage(st, stage_skills)

            # 4. Scheduled anchor refresh every 16 stages: snapshot fp32 bank into anchor bank (NO bf16 fold-in!)
            if spec.train_weights and spec.use_anchor_refresh and st in refresh_stages:
                snap = snapshot_anchor_bank(model)
                current_epoch += 1
                anchor_refresh_log.append({
                    "stage": st,
                    "new_epoch": current_epoch,
                    "anchor_modules_updated": snap["n_modules"],
                    "anchor_rank_max": snap["anchor_rank_max"],
                    "n_folds_base_weights": snap["n_folds_base_weights"],
                    "cum_rank_max": max((int(m.cum_A.shape[0]) for m in wrapped.values()), default=0),
                })

            # 5. Scheduled checkpoint evaluation
            if st in eval_stages:
                model.eval()
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                if spec.train_weights and not spec.routed_stage_experts:
                    set_adapter_mode(model, "ckpt")
                active_admitted = [skills_by_id[sid] for sid in admitted_ids if sid not in retired_ids]
                eval_subset = active_admitted if len(active_admitted) <= cfg.eval_skills_cap else (
                    active_admitted[: cfg.eval_skills_cap // 2] + active_admitted[-(cfg.eval_skills_cap // 2):]
                )
                eligible_comps = [
                    c for c in stream_data.get("compositions", [])
                    if int(c.get("eval_at_stage", 0)) <= st
                    and (c.get("invalidated_at_stage") is None or int(c["invalidated_at_stage"]) > st)
                ]
                if spec.routed_stage_experts:
                    eval_use_wserve_flag[0] = bool(spec.use_w_serve and st == n_stages)
                    skill_evals = _eval_skill_batch(eval_subset, allow_store_fallback=True, eval_batch_size=cfg.eval_batch_size)
                    comp_evals = _eval_comp_batch(eligible_comps, eval_batch_size=cfg.eval_batch_size)
                    eval_use_wserve_flag[0] = False
                elif spec.train_weights and spec.use_w_serve and wrapped:
                    with MaterializedWServeContext(model, device=device):
                        skill_evals = _eval_skill_batch(eval_subset, allow_store_fallback=True, eval_batch_size=cfg.eval_batch_size)
                        comp_evals = _eval_comp_batch(eligible_comps, eval_batch_size=cfg.eval_batch_size)
                else:
                    skill_evals = _eval_skill_batch(eval_subset, allow_store_fallback=True, eval_batch_size=cfg.eval_batch_size)
                    comp_evals = _eval_comp_batch(eligible_comps, eval_batch_size=cfg.eval_batch_size)
                if spec.train_weights and hasattr(model, "gradient_checkpointing_enable"):
                    try:
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    except Exception:
                        model.gradient_checkpointing_enable()
                for ev in skill_evals:
                    sid = ev["skill_id"]
                    if sid not in first_eval_scores:
                        first_eval_scores[sid] = ev["direct_score"]
                    latest_eval_scores[sid] = ev["direct_score"]

                curr_sids = {s["skill_id"] for s in stage_skills}
                bwt_diffs = [
                    latest_eval_scores[sid] - first_eval_scores[sid]
                    for sid in latest_eval_scores
                    if sid not in curr_sids and sid not in retired_ids and sid in first_eval_scores
                ]
                bwt = (sum(bwt_diffs) / len(bwt_diffs)) if bwt_diffs else 0.0

                long_gap_evals = [c for c in comp_evals if c["kind"].startswith("long_gap")]
                has_inline_comp = bool(comp_evals and "weights_self_inline_score" in comp_evals[0])
                has_inline_lg = bool(long_gap_evals and "weights_self_inline_score" in long_gap_evals[0])

                ev_row = {
                    "stage": st,
                    "epoch": current_epoch,
                    "n_active_skills": len(active_admitted),
                    "n_eval_skills": len(skill_evals),
                    "direct_acc": round(sum(x["direct_score"] for x in skill_evals) / max(len(skill_evals), 1), 4),
                    "final_acc": round(sum(x["final_score"] for x in skill_evals) / max(len(skill_evals), 1), 4),
                    "external_call_rate": round(sum(x["used_external"] for x in skill_evals) / max(len(skill_evals), 1), 4),
                    "bwt_direct": round(bwt, 4),
                    "n_comps": len(comp_evals),
                    "comp_direct_acc": round(sum(x["direct_score"] for x in comp_evals) / max(len(comp_evals), 1), 4) if comp_evals else None,
                    "comp_final_acc": round(sum(x["final_score"] for x in comp_evals) / max(len(comp_evals), 1), 4) if comp_evals else None,
                    "long_gap_direct_acc": round(sum(x["direct_score"] for x in long_gap_evals) / max(len(long_gap_evals), 1), 4) if long_gap_evals else None,
                    "long_gap_final_acc": round(sum(x["final_score"] for x in long_gap_evals) / max(len(long_gap_evals), 1), 4) if long_gap_evals else None,
                }
                if has_inline_comp:
                    ev_row["comp_weights_self_inline_acc"] = round(
                        sum(x["weights_self_inline_score"] for x in comp_evals) / len(comp_evals), 4
                    )
                if has_inline_lg:
                    ev_row["long_gap_weights_self_inline_acc"] = round(
                        sum(x["weights_self_inline_score"] for x in long_gap_evals) / len(long_gap_evals), 4
                    )
                eval_trajectory.append(ev_row)
                if progress_cb is not None:
                    progress_cb(st, ev_row)

        # 6. Post-stream materialized BF16 W_serve serving parity + timing check
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if spec.train_weights and spec.use_w_serve and wrapped:
            model.eval()
            if spec.routed_stage_experts and router is not None:
                # Pick up to 4 active skills from distinct stages to benchmark per-expert r=16 W_serve swap
                probe_skills = []
                seen_pb: set[int] = set()
                for sid in reversed(admitted_ids):
                    if sid in retired_ids or sid not in skills_by_id:
                        continue
                    pb_id = next(iter(sorted(skill_to_bank_stages.get(sid, set()))), -1)
                    if pb_id not in seen_pb:
                        seen_pb.add(pb_id)
                        probe_skills.append(skills_by_id[sid])
                        if len(probe_skills) >= 4:
                            break
                probe_skills.reverse()
                eval_use_wserve_flag[0] = False
                t_unm = time.perf_counter()
                unm_scores = [
                    x["direct_score"]
                    for x in _eval_skill_batch(probe_skills, allow_store_fallback=False, eval_batch_size=max(1, len(probe_skills)))
                ]
                unm_s = max(time.perf_counter() - t_unm, 1e-6)

                routed_wserve_swaps.clear()
                eval_use_wserve_flag[0] = True
                t_ws = time.perf_counter()
                ws_scores = [
                    x["direct_score"]
                    for x in _eval_skill_batch(probe_skills, allow_store_fallback=False, eval_batch_size=max(1, len(probe_skills)))
                ]
                ws_s = max(time.perf_counter() - t_ws, 1e-6)
                eval_use_wserve_flag[0] = False
                swap_preps = [p for p, _ in routed_wserve_swaps]
                swap_rests = [r for _, r in routed_wserve_swaps]
                w_serve_report = {
                    "n_probe_skills": len(probe_skills),
                    "swap_lora_rank": spec.lora_rank,
                    "n_swaps": len(routed_wserve_swaps),
                    "prep_ms": round(sum(swap_preps) / max(len(swap_preps), 1), 3),
                    "restore_ms": round(sum(swap_rests) / max(len(swap_rests), 1), 3),
                    "prep_ms_total": round(sum(swap_preps), 3),
                    "restore_ms_total": round(sum(swap_rests), 3),
                    "unmerged_s": round(unm_s, 3),
                    "wserve_s": round(ws_s, 3),
                    "speedup_x": round(unm_s / ws_s, 3),
                    "score_parity": sum(abs(a - b) < 1e-9 for a, b in zip(unm_scores, ws_scores, strict=True)) / max(len(probe_skills), 1),
                }
            else:
                probe_skills = [skills_by_id[sid] for sid in admitted_ids if sid not in retired_ids][-4:]
                set_adapter_mode(model, "ckpt")
                t_unm = time.perf_counter()
                unm_scores = [
                    x["direct_score"]
                    for x in _eval_skill_batch(probe_skills, allow_store_fallback=False, eval_batch_size=max(1, len(probe_skills)))
                ]
                unm_s = max(time.perf_counter() - t_unm, 1e-6)
                with MaterializedWServeContext(model, device=device) as wctx:
                    t_ws = time.perf_counter()
                    ws_scores = [
                        x["direct_score"]
                        for x in _eval_skill_batch(probe_skills, allow_store_fallback=False, eval_batch_size=max(1, len(probe_skills)))
                    ]
                    ws_s = max(time.perf_counter() - t_ws, 1e-6)
                w_serve_report = {
                    "n_probe_skills": len(probe_skills),
                    "prep_ms": wctx.prep_ms,
                    "restore_ms": wctx.restore_ms,
                    "unmerged_s": round(unm_s, 3),
                    "wserve_s": round(ws_s, 3),
                    "speedup_x": round(unm_s / ws_s, 3),
                    "score_parity": sum(abs(a - b) < 1e-9 for a, b in zip(unm_scores, ws_scores, strict=True)) / max(len(probe_skills), 1),
                }

        # 7. Never-trained holdout evaluation (leakage / overfitting sanity check)
        holdout_skills = stream_data.get("holdout", [])
        if spec.train_weights and not spec.routed_stage_experts:
            set_adapter_mode(model, "ckpt")
        if spec.routed_stage_experts and router is not None:
            eval_use_wserve_flag[0] = bool(spec.use_w_serve)
            r_before_hold = router.routed_queries
        holdout_evals = _eval_skill_batch(holdout_skills, allow_store_fallback=False, eval_batch_size=cfg.eval_batch_size)
        if spec.routed_stage_experts and router is not None:
            holdout_false_activations = router.routed_queries - r_before_hold
            eval_use_wserve_flag[0] = False
        holdout_acc = round(sum(x["direct_score"] for x in holdout_evals) / max(len(holdout_evals), 1), 4) if holdout_evals else 0.0

        # 8. Optional 3-pillar GSM8K/MMLU/MBPP retention evaluation hook
        if cfg.run_retention_eval and retention_eval_fn is not None:
            if spec.routed_stage_experts and router is not None:
                eval_use_wserve_flag[0] = bool(spec.use_w_serve)
                r_before_ret = router.routed_queries
                retention_report = retention_eval_fn(model, tokenizer, device)
                retention_false_activations = router.routed_queries - r_before_ret
                eval_use_wserve_flag[0] = False
            elif spec.train_weights and spec.use_w_serve:
                with MaterializedWServeContext(model, device=device):
                    retention_report = retention_eval_fn(model, tokenizer, device)
                if cfg.dual_wserve_ckpt_retention:
                    set_adapter_mode(model, "ckpt")
                    retention_ckpt_report = retention_eval_fn(model, tokenizer, device)
            else:
                if spec.train_weights:
                    set_adapter_mode(model, "ckpt")
                retention_report = retention_eval_fn(model, tokenizer, device)
    finally:
        if hasattr(model, "_vbm_route_batch_fn"):
            delattr(model, "_vbm_route_batch_fn")

    routing_report: dict[str, Any] | None = None
    if router is not None:
        routing_report = router.snapshot_counts()
        routing_report["n_stage_experts_stored"] = len(stage_experts)
        routing_report["holdout_false_activations"] = holdout_false_activations
        routing_report["retention_false_activations"] = retention_false_activations

    final_eval = eval_trajectory[-1] if eval_trajectory else {}
    return {
        "arm_id": cfg.arm_id,
        "seed": cfg.seed,
        "stream": stream_data.get("stream"),
        "n_stages": n_stages,
        "wrapped_counts": cat_counts,
        "store_stats": {
            "verified": store.verified,
            "active_count": len(store.active),
            "retired_count": len(store.retired_ids),
            "lookup_calls": store.lookup_calls,
            "fallback_hits": store.fallback_hits,
            "blocked_stale_admissions": store.blocked_stale_admissions,
        },
        "general_anchor_meta": resolved_general_meta,
        "routing_report": routing_report,
        "final_eval": final_eval,
        "holdout_direct_acc": holdout_acc,
        "eval_trajectory": eval_trajectory,
        "anchor_refreshes": anchor_refresh_log,
        "rollback_audits": rollback_audits,
        "w_serve_report": w_serve_report,
        "retention_report": retention_report,
        "retention_ckpt_report": retention_ckpt_report,
        "n_stages_trained": len(stage_train_logs),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def make_hf_retention_hook(
    base_bits_path: Path | None = None,
    *,
    gsm8k_n: int = 300,
    mmlu_n: int = 240,
    mbpp_n: int = 60,
    seed: int = 42,
    batch_size: int = 24,
) -> Callable[[Any, Any, torch.device], dict[str, Any]]:
    """Pluggable batched 3-pillar GSM8K/MMLU/MBPP retention hook with fail-closed 10k-draw paired G_ret."""
    base_doc = json.loads(base_bits_path.read_text(encoding="utf-8")) if base_bits_path and base_bits_path.exists() else None

    def _eval(model: Any, tokenizer: Any, device: torch.device) -> dict[str, Any]:
        panel = load_retention_panel(gsm8k_n=gsm8k_n, mmlu_n=mmlu_n, mbpp_n=mbpp_n, seed=seed)
        gsm_outs, gsm_trunc = batched_greedy_generate(
            model, tokenizer, [item["prompt"] for item in panel["gsm8k"]], device, max_new_tokens=512, batch_size=batch_size
        )
        gsm_bits = [int(score_gsm8k(txt, item["gold"])) for txt, item in zip(gsm_outs, panel["gsm8k"], strict=True)]

        mmlu_outs, mmlu_trunc = batched_greedy_generate(
            model, tokenizer, [item["prompt"] for item in panel["mmlu"]], device, max_new_tokens=32, batch_size=batch_size
        )
        mmlu_bits = [int(extract_mmlu_letter(txt) == item["gold"]) for txt, item in zip(mmlu_outs, panel["mmlu"], strict=True)]

        mbpp_outs, mbpp_trunc = batched_greedy_generate(
            model, tokenizer, [item["prompt"] for item in panel["mbpp"]], device, max_new_tokens=512, batch_size=batch_size
        )
        mbpp_bits = [
            int(score_mbpp_isolated(txt, item["test_list"], item["test_imports"])[0])
            for txt, item in zip(mbpp_outs, panel["mbpp"], strict=True)
        ]
        out: dict[str, Any] = {
            "panel_sha256": panel["panel_sha256"],
            "gsm8k_acc": round(sum(gsm_bits) / max(len(gsm_bits), 1), 4),
            "gsm8k_truncated": gsm_trunc,
            "mmlu_acc": round(sum(mmlu_bits) / max(len(mmlu_bits), 1), 4),
            "mmlu_truncated": mmlu_trunc,
            "mbpp_pass1": round(sum(mbpp_bits) / max(len(mbpp_bits), 1), 4),
            "mbpp_truncated": mbpp_trunc,
            "gsm8k_bits": "".join(str(b) for b in gsm_bits),
            "mmlu_bits": "".join(str(b) for b in mmlu_bits),
            "mbpp_bits": "".join(str(b) for b in mbpp_bits),
        }
        if base_doc:
            out.update(
                pair_retention_against_base(
                    base_doc,
                    arm_panel_sha256=panel["panel_sha256"],
                    gsm8k_bits=gsm_bits,
                    mmlu_bits=mmlu_bits,
                    mbpp_bits=mbpp_bits,
                    n_draws=10000,
                )
            )
        return out

    return _eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Lane 1A 48-stage x 6-arm Qwen3.8-27B tournament")
    parser.add_argument("--manifest", type=Path, required=True, help="Stage 0 s48 JSON manifest path")
    parser.add_argument("--arm", choices=ALL_ARMS, default="full_vbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--steps-per-stage", type=int, default=24)
    parser.add_argument("--base-retention-json", type=Path, default=None)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--skip-retention", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    stream_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer, loader_used = load_qwen35_bf16(args.model, device=str(device))

    if args.calibrate_only:
        cal = run_base_calibration(
            stream_data["skills"],
            lambda p: default_greedy_generate(model, tokenizer, p, device, 256),
            gate=0.35,
        )
        cal["loader_used"] = loader_used
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print("=== LANE1A_CALIBRATION_JSON_START ===", flush=True)
        print(json.dumps({k: v for k, v in cal.items() if k != "per_skill"}, indent=2), flush=True)
        print("=== LANE1A_CALIBRATION_JSON_END ===", flush=True)
        return

    if hasattr(model, "gradient_checkpointing_enable") and ARM_SPECS[args.arm].train_weights:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    cfg = TournamentConfig(
        model_id=args.model,
        arm_id=args.arm,
        seed=args.seed,
        steps_per_stage=args.steps_per_stage,
        run_retention_eval=not args.skip_retention,
    )
    ret_hook = None if args.skip_retention else make_hf_retention_hook(args.base_retention_json)
    result = run_tournament_arm(model, tokenizer, stream_data, cfg, device=device, retention_eval_fn=ret_hook)
    result["loader_used"] = loader_used
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("=== LANE1A_TOURNAMENT_JSON_START ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)
    print("=== LANE1A_TOURNAMENT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
