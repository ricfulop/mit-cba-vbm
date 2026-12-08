#!/usr/bin/env python3
"""Lane 3 Unified Single-Session Nebius 8x B200 Empirical Runner (Amazon-FMR/Ergo 1.1T + GigaLean Fast-Loop).

Runs ALL Lane 3 phases on ONE Nebius 8x B200 box (ONE 626 GB Ergo pull into /tmp NVMe, zero duplicate pulls),
with strict fail-closed separation between `ergo_1t_*` real-checkpoint results and `schema_proxy_*` results:
  1. `ergo_1t_bringup`: e7c4746 managed CPython 3.12 host_uv_venv + Step A (Python.h + Triton driver.c + 8x B200)
     + Step B (vllm download-kernels + --help=all) + 69s `--load-format dummy` TP8+EP8 EngineCore gate + ONE
     pinned download of Ergo-dspark@dd6ea892 (6.48 GB) & Amazon-FMR/Ergo@6c3135eb (626.06 GB).
  2. `ergo_1t_checkpoint_audit`: zero-GPU-RAM safetensors audit across 65 shards / 1,275 keys + exact role counts
     (256 trainable BF16 / 126 routers / 252 MXFP4 routed expert tensors / 641 frozen norms/embeds).
  3. `ergo_1t_real_layer1_bf16_bench`: loads REAL Amazon-FMR/Ergo@6c3135eb Layer-1 BF16 weights (4 tensors) +
     real Layer-1 frozen MXFP4/router tensors (6 tensors; fails closed if counts != 4 and 6):
     - CUDA-synchronized W_serve swap & bit-exact base restore (`max_abs_base_restore_diff == 0.0`) at BOTH
       rank=16 (1 stage) and rank=192 (12 stages).
     - Real Layer-1 12-stage cross-epoch `_rebuild_from_ids` retraction with exact float64 Frobenius residual
       (`<= 1e-4`), zero residual carrier IDs, and `noop_already_retracted=True, exact=None` on repeat un-merge.
     - 0/6 real Layer-1 frozen MXFP4/router mutations.
  4. `schema_proxy_slowloop`: explicitly labelled 2-layer d=64 vocab=256 schema proxy (NOT 1.1T weights):
     - n=3 seeds ([42, 137, 256]) x 12 stages, deconfounded matched never-admitted counterfactual (deterministic
       per-(seed, stage) LoRA-A init -> 0.0 LoRA-A drift; identical anchor-refresh stages [3, 7, 11]; real
       post-retraction vs counterfactual weight & proxy logit KL deltas).
     - Dedicated rank-cap saturation pass (`12 x 4 = 48 > max_cum_rank=24`) verifying pre-cap truncation telemetry
       (`n_truncated_modules > 0`, `bank_lossless_all: True -> False`, and post-saturation `exact_all == 0.0`).
     - `sm100_262k_kl_microbench`: exact log-space 262,144-vocab SparseTopKTeacher finite gradient check on B200.
  5. `ergo_1t_live_gigalean_fastloop`:
     - Fail-closed 0fc60f4 `gigalean_strip.strip()` (`residual_refs == 0`) on pinned ricfulop/mit-cba-gigalean@423f3d49.
     - Builds REAL SQLite FTS index (`build_sqlite_fts`) and wraps REAL `GigaLeanRLMEnv` in `42eac82`
       `DenylistGigaLeanEnv` + `RetractablePinnedBlockCache` (verifying real retrieval, cache hit, retraction
       eviction with `vbm_wrong_reuse == 0`, denied Stage-0 refusal, and `holdout_overlap == 0`).
     - Live 1.1T Amazon-FMR/Ergo (+ DSpark primary / plain fallback) TP8+EP8 server answering retrieval-grounded
       prompts (`tok_per_s_caveat: "autotune_disabled_liveness_only"`), logging exact final vLLM argv, key env,
       and 8-GPU VRAM before launch, while serving, and after teardown.
  6. Chunked SHA-256 gzip+base64 receipt (`<= 3,500` B/chunk) + strict fail-closed nonzero exit.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
LANE1B_ISO_DIR = ROOT / "experiments" / "07_phase4_lane1b_isolation"
for _p in (str(ROOT), str(HERE), str(LANE1B_ISO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name: str) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

    orx = _Off()

from nebius_ergo_bringup import (  # noqa: E402
    DSPARK_PINNED_SHA,
    DSPARK_REPO,
    ERGO_PINNED_SHA,
    ERGO_REPO,
    ERGO_VOCAB_SIZE,
    GIGALEAN_REPO,
    GIGALEAN_SHA,
    MIN_FREE_DISK_GB,
    VLLM_PORT,
    _download_repo_via_python,
    _print_log_diag,
    _run_cmd,
    _serve_and_query_vllm,
    audit_safetensors_headers,
    build_nebius_host_vllm_cmd,
    build_uv_vllm_env,
    check_docker_gpu_runtime,
    parse_nvidia_smi_header,
    provision_host_vllm_venv,
    select_largest_writable_mount,
)

EXCLUSIONS_PATH = LANE1B_ISO_DIR / "lane1b_task_source_exclusions.json"
DEFAULT_SEEDS = (42, 137, 256)
SCHEMA_PROXY_SCOPE = "2_layer_d64_vocab256_schema_proxy_not_1t_weights"
EXPECTED_ROLE_COUNTS = {
    "bf16_selective_trainable": 256,
    "router_frozen": 126,
    "mxfp4_routed_expert_frozen": 252,
    "other_frozen": 641,
}
REAL_LAYER1_BF16_KEYS = (
    "layers.1.attention.wqkv.weight",
    "layers.1.attention.wo.weight",
    "layers.1.feed_forward.shared_up_proj",
    "layers.1.feed_forward.shared_down_proj",
)
REAL_LAYER1_FROZEN_KEYS = (
    "layers.1.feed_forward.gate_kernel",
    "layers.1.feed_forward.router_bias",
    "layers.1.feed_forward.up_proj",
    "layers.1.feed_forward.up_proj_scale",
    "layers.1.feed_forward.down_proj",
    "layers.1.feed_forward.down_proj_scale",
)


class RetractablePinnedBlockCache:
    """VBM verified-block store for DenylistGigaLeanEnv lookups with normalized source retraction (#17350)."""

    def __init__(self) -> None:
        self._d: dict[str, dict[str, Any]] = {}
        self._retracted_sources: set[tuple[str, str]] = set()
        self._retracted_keys: set[str] = set()
        self._lock = threading.Lock()
        self.admits = 0
        self.hits = 0
        self.blocked_retracted_lookups = 0

    @staticmethod
    def _norm_src(source_repo: str, source_path: str) -> tuple[str, str]:
        from lane1b_denylist_env import _norm_path, _norm_repo  # noqa: PLC0415

        return (_norm_repo(source_repo), _norm_path(source_path))

    def lookup(self, key: str) -> Any:
        with self._lock:
            if key in self._retracted_keys:
                self.blocked_retracted_lookups += 1
                return None
            entry = self._d.get(key)
            if entry is None:
                return None
            src = (entry["source_repo"], entry["source_path"])
            if src in self._retracted_sources:
                self.blocked_retracted_lookups += 1
                return None
            self.hits += 1
            return entry["payload"]

    def admit(self, key: str, payload: Any, source_repo: str, source_path: str, pinned_sha: str) -> None:
        if not pinned_sha or pinned_sha == "HEAD":
            return
        src = self._norm_src(source_repo, source_path)
        with self._lock:
            if src in self._retracted_sources or key in self._retracted_keys:
                return
            self._d[key] = {
                "payload": payload,
                "source_repo": src[0],
                "source_path": src[1],
                "pinned_sha": pinned_sha,
            }
            self.admits += 1

    def retract_source(self, source_repo: str, source_path: str) -> int:
        src = self._norm_src(source_repo, source_path)
        with self._lock:
            self._retracted_sources.add(src)
            dead = [k for k, v in self._d.items() if (v["source_repo"], v["source_path"]) == src]
            for k in dead:
                self._d.pop(k, None)
                self._retracted_keys.add(k)
            return len(dead)


def emit_chunked_json(tag: str, payload: dict[str, Any], chunk_size: int = 3400) -> str:
    """Emit <=3.5 KB SHA-256-framed gzip+base64 chunks + summary line (Modal/orx truncation-safe)."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    full_sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")
    parts = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)] or [""]
    lines: list[str] = []
    for idx, part in enumerate(parts, 1):
        rec = {
            "part": idx,
            "total": len(parts),
            "sha256": full_sha,
            "chunk_sha256": hashlib.sha256(part.encode("ascii")).hexdigest(),
            "gzip_base64": part,
        }
        lines.append(f"{tag}_CHUNK {json.dumps(rec, separators=(',', ':'))}")
    summary = {
        "n_chunks": len(parts),
        "raw_bytes": len(raw),
        "sha256": full_sha,
        "status": payload.get("status"),
    }
    lines.append(f"{tag}_SUMMARY {json.dumps(summary, separators=(',', ':'))}")
    return "\n".join(lines)


def decode_chunked_json(tag: str, log_text: str) -> dict[str, Any]:
    """Reassemble and SHA-256 verify emitted chunks (fail-closed on missing parts or checksum mismatch)."""
    chunks: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    for ln in log_text.splitlines():
        if ln.startswith(f"{tag}_CHUNK "):
            chunks.append(json.loads(ln.split(" ", 1)[1]))
        elif ln.startswith(f"{tag}_SUMMARY "):
            summary = json.loads(ln.split(" ", 1)[1])
    if not chunks or summary is None:
        raise RuntimeError(f"Missing {tag} chunks or summary")
    chunks.sort(key=lambda c: int(c["part"]))
    total = int(chunks[0]["total"])
    if [int(c["part"]) for c in chunks] != list(range(1, total + 1)):
        raise RuntimeError(f"Incomplete {tag} chunks: got {[c['part'] for c in chunks]} expected 1..{total}")
    for c in chunks:
        got_csha = hashlib.sha256(c["gzip_base64"].encode("ascii")).hexdigest()
        if got_csha != c["chunk_sha256"]:
            raise RuntimeError(f"Chunk {c['part']} sha256 mismatch")
    raw = gzip.decompress(base64.b64decode("".join(c["gzip_base64"] for c in chunks)))
    full_sha = hashlib.sha256(raw).hexdigest()
    if full_sha != summary["sha256"]:
        raise RuntimeError(f"Full payload sha256 mismatch: {full_sha} != {summary['sha256']}")
    return json.loads(raw.decode("utf-8"))


def query_gpu_vram_snapshot() -> list[dict[str, Any]]:
    """Capture per-GPU VRAM (used/free/total MiB) via nvidia-smi for pre-launch / serving / post-teardown audit."""
    rc, out, _ = _run_cmd(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
        timeout=15,
    )
    if rc != 0:
        return []
    rows: list[dict[str, Any]] = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 4:
            try:
                rows.append({
                    "gpu": int(parts[0]),
                    "used_mib": int(parts[1]),
                    "free_mib": int(parts[2]),
                    "total_mib": int(parts[3]),
                })
            except ValueError:
                pass
    return rows


def filter_logged_vllm_env(env: dict[str, str]) -> dict[str, str]:
    """Return non-secret vLLM/CUDA/autotune env vars for exact reproducibility audit (#17319)."""
    prefixes = ("VLLM_", "USE_HUB_KERNELS", "CUDA_HOME", "HF_HUB_ENABLE_HF_TRANSFER", "TMPDIR", "UV_")
    return {k: v for k, v in sorted(env.items()) if k.startswith(prefixes)}


def _run_in_venv_json(
    py_bin: str,
    expr: str,
    *,
    env: dict[str, str],
    out_path: Path,
    timeout: int = 600,
) -> tuple[int, dict[str, Any] | None, str]:
    """Run a single-expression Python call inside `host_venv` and read its JSON output from `out_path` (immune to stdout noise)."""
    if out_path.exists():
        out_path.unlink()
    code = (
        f"import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(HERE)!r}); sys.path.insert(0, {str(LANE1B_ISO_DIR)!r}); "
        f"res = ({expr}); "
        f"Path({str(out_path)!r}).write_text(json.dumps(res), encoding='utf-8')"
    )
    rc, _, err = _run_cmd([py_bin, "-c", code], timeout=timeout, env=env)
    if rc == 0 and out_path.exists():
        return 0, json.loads(out_path.read_text(encoding="utf-8")), err
    return rc, None, err


REQUIRED_VENV_IMPORTS = (
    "torch",
    "safetensors",
    "vllm",
    "ergo_selective_bf16_ops",
    "nebius_ergo_slowloop_session",
)


def check_required_imports(module_names: tuple[str, ...] = REQUIRED_VENV_IMPORTS) -> dict[str, Any]:
    """Fail-closed pre-626GB import probe executed inside host_venv (#17598 / #17603)."""
    loaded: list[str] = []
    for name in module_names:
        __import__(name)
        loaded.append(name)
    from safetensors import safe_open  # noqa: F401, PLC0415
    from nebius_ergo_slowloop_session import run_ergo_slowloop_session  # noqa: F401, PLC0415
    return {"ok": True, "modules": loaded}


def audit_ergo_checkpoint_roles(ergo_dir: Path) -> dict[str, Any]:
    """Audit safetensors headers AND verify exact 1,275-tensor classify_ergo_parameter role counts."""
    from ergo_selective_bf16_ops import classify_ergo_parameter  # noqa: PLC0415

    hdr = audit_safetensors_headers(ergo_dir)
    idx_path = ergo_dir / "model.safetensors.index.json"
    role_counts: dict[str, int] = {}
    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        for k in wm:
            role = classify_ergo_parameter(k, None)
            role_counts[role] = role_counts.get(role, 0) + 1
    role_match = all(role_counts.get(k, 0) == v for k, v in EXPECTED_ROLE_COUNTS.items()) if role_counts else False
    return {
        "headers": hdr,
        "role_counts": role_counts,
        "expected_role_counts": EXPECTED_ROLE_COUNTS,
        "role_counts_exact_match": role_match,
    }


def benchmark_real_ergo_layer1_bf16_swap(
    ergo_dir: Path,
    *,
    require_real_tok_embeddings: bool = True,
) -> dict[str, Any]:
    """Load REAL Amazon-FMR/Ergo Layer-1 BF16 + MXFP4 tensors; run REAL AdamW multi-stage selective-BF16 training,
    CUDA-synced r=16 & r=192 swap/restore, exact base restore, and thin-QR float64 cross-epoch rollback (#17328 item 2).

    Scope note: trains a 1-layer residual block composed strictly of the 4 REAL Layer-1 BF16 Ergo weights
    (wqkv, wo, shared_up_proj, shared_down_proj) — NOT full 64-layer 1.1T end-to-end backprop.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from ergo_selective_bf16_ops import (  # noqa: PLC0415
        SelectiveBF16LoRALinear,
        _fast_ergo_tensor_fingerprint,
        assert_finite_grads,
        assert_only_ergo_lora_params_trainable,
        materialize_all_w_serve,
        restore_all_base,
        set_ergo_adapter_mode,
        snapshot_all_anchor_banks,
        un_merge_all_ergo,
    )

    idx_path = ergo_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        return {
            "gate_ok": False,
            "reason": "model.safetensors.index.json missing",
            "n_real_bf16_wrapped": 0,
            "n_real_frozen_mxfp4_router_audited": 0,
            "n_real_frozen_mutated": -1,
        }
    wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    missing_bf16 = [k for k in REAL_LAYER1_BF16_KEYS if k not in wm]
    missing_frozen = [k for k in REAL_LAYER1_FROZEN_KEYS if k not in wm]
    if missing_bf16 or missing_frozen:
        return {
            "gate_ok": False,
            "reason": f"missing_expected_layer1_keys bf16={missing_bf16} frozen={missing_frozen}",
            "n_real_bf16_wrapped": 0,
            "n_real_frozen_mxfp4_router_audited": 0,
            "n_real_frozen_mutated": -1,
        }

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    loaded_bf16: dict[str, torch.Tensor] = {}
    loaded_frozen: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for k in (*REAL_LAYER1_BF16_KEYS, *REAL_LAYER1_FROZEN_KEYS):
        by_shard.setdefault(wm[k], []).append(k)
    for shard_name, keys in by_shard.items():
        with safe_open(str(ergo_dir / shard_name), framework="pt", device=str(dev)) as sf:
            for k in keys:
                t = sf.get_tensor(k)
                if k in REAL_LAYER1_BF16_KEYS:
                    loaded_bf16[k] = t
                else:
                    loaded_frozen[k] = t

    frozen_fp_before = {k: _fast_ergo_tensor_fingerprint(t) for k, t in loaded_frozen.items()}

    class _RealLayer1BF16Block(nn.Module):
        def __init__(self, weights: dict[str, torch.Tensor]) -> None:
            super().__init__()
            self._mods_by_key: dict[str, SelectiveBF16LoRALinear] = {}
            for attr, key in (
                ("wqkv", REAL_LAYER1_BF16_KEYS[0]),
                ("wo", REAL_LAYER1_BF16_KEYS[1]),
                ("shared_up", REAL_LAYER1_BF16_KEYS[2]),
                ("shared_down", REAL_LAYER1_BF16_KEYS[3]),
            ):
                w = weights[key]
                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                lin = nn.Linear(in_f, out_f, bias=False, device=dev, dtype=w.dtype)
                with torch.no_grad():
                    lin.weight.copy_(w)
                wrapped = SelectiveBF16LoRALinear(lin, r=16, max_cum_rank=192, lora_alpha=8.0)
                setattr(self, attr, wrapped)
                self._mods_by_key[key] = wrapped

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            qkv = self.wqkv(x)
            in_o = self.wo.in_features
            attn_in = qkv[..., :in_o]
            if qkv.shape[-1] > in_o:
                # Fold remaining QKV tail rows into attn_in so 100% of wqkv output rows receive gradient (#17425/#17427/#17430)
                tail = qkv[..., in_o:]
                if tail.shape[-1] <= in_o:
                    attn_in = attn_in + 0.1 * F.pad(tail, (0, in_o - tail.shape[-1]))
                else:
                    attn_in = attn_in + 0.1 * tail[..., :in_o]
            h = x + 0.1 * self.wo(F.silu(attn_in))
            up = self.shared_up(h)
            in_down = self.shared_down.in_features
            if up.shape[-1] >= 2 * in_down:
                ff_in = F.silu(up[..., :in_down]) * up[..., in_down : 2 * in_down]
            else:
                ff_in = F.silu(up[..., :in_down])
            return h + 0.1 * self.shared_down(ff_in)

    shapes = {k: list(loaded_bf16[k].shape) for k in REAL_LAYER1_BF16_KEYS}
    block = _RealLayer1BF16Block(loaded_bf16)
    mods_ordered = [(k, block._mods_by_key[k]) for k in REAL_LAYER1_BF16_KEYS]
    orig_base_clones = {k: mod.base.weight.detach().clone() for k, mod in mods_ordered}
    d_model = block.wqkv.in_features
    w_dtype = block.wqkv.base.weight.dtype

    # Slice real Amazon-FMR/Ergo tok_embeddings rows when present (512 KB slice, zero 4 GB table load)
    has_real_tok_emb = "tok_embeddings.weight" in wm
    real_emb_shard = wm.get("tok_embeddings.weight")
    if require_real_tok_embeddings and not has_real_tok_emb:
        return {
            "gate_ok": False,
            "reason": "missing_tok_embeddings.weight_required_in_live_mode",
            "used_real_tok_embeddings": False,
            "n_real_bf16_wrapped": len(mods_ordered),
            "n_real_frozen_mxfp4_router_audited": len(frozen_fp_before),
            "n_real_frozen_mutated": 0,
        }

    def _stage_xy(sid: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(9100 + sid * 131)
        if has_real_tok_emb and real_emb_shard:
            tok_ids = [100 + sid * 37 + j for j in range(32)]
            with safe_open(str(ergo_dir / real_emb_shard), framework="pt", device="cpu") as sf:
                sl = sf.get_slice("tok_embeddings.weight")
                rows = [sl[tid : tid + 1] for tid in tok_ids]
                x_cpu = torch.cat(rows, dim=0).float()
        else:
            x_cpu = torch.randn((32, d_model), generator=g, dtype=torch.float32) * 0.25
        delta_cpu = torch.randn((32, d_model), generator=g, dtype=torch.float32) * 0.15
        x_dev = x_cpu.to(device=dev, dtype=w_dtype)
        with torch.no_grad():
            set_ergo_adapter_mode(block, "base")
            y_base = block(x_dev).float()
        y_tgt = y_base + delta_cpu.to(device=dev, dtype=torch.float32)
        return x_dev, y_tgt

    n_stages_real = 12
    steps_per_stage_real = 4
    stage_train_logs: list[dict[str, Any]] = []
    stage2_train_gain_raw = 0.0
    stage2_x, stage2_y = _stage_xy(2)
    stage11_x, stage11_y = _stage_xy(11)
    swap_ms_r16 = 0.0
    restore_ms_r16 = 0.0
    max_restore_diff_r16 = -1.0
    r16_measured = False
    total_adamw_steps = 0
    per_proj_pos_b_grad_stages: dict[str, int] = {k: 0 for k in REAL_LAYER1_BF16_KEYS}
    per_proj_pos_delta_stages: dict[str, int] = {k: 0 for k in REAL_LAYER1_BF16_KEYS}
    last_stage_proj_audit: dict[str, dict[str, float]] = {}
    wqkv_in_o = block.wo.in_features
    wqkv_tail_rows_total = max(0, block.wqkv.out_features - wqkv_in_o)
    wqkv_prefix_pos_grad_rows_min = wqkv_in_o
    wqkv_tail_pos_grad_rows_min = wqkv_tail_rows_total

    for sid in range(n_stages_real):
        for m_i, (_, mod) in enumerate(mods_ordered):
            mod.reset_stage_lora(init_seed=4200 + sid * 101 + m_i)
        x_s, y_s = (stage2_x, stage2_y) if sid == 2 else ((stage11_x, stage11_y) if sid == 11 else _stage_xy(sid))

        # Pre-stage loss on pinned probe in `mode="ckpt"` (same mode & probe as post-commit evaluation #17379/#17386)
        with torch.no_grad():
            set_ergo_adapter_mode(block, "ckpt")
            loss_before_ckpt = float(F.mse_loss(block(x_s).float(), y_s).item())

        set_ergo_adapter_mode(block, "active")
        params = assert_only_ergo_lora_params_trainable(block)
        lr_real = 3e-3 / ((max(1.0, float(d_model) / 256.0)) ** 0.5)
        opt = torch.optim.AdamW(params, lr=lr_real)
        step1_b_grad_norms: dict[str, float] = {}
        n_connected_last = 0
        n_none_last = 0
        for st_i in range(steps_per_stage_real):
            opt.zero_grad(set_to_none=True)
            out = block(x_s).float()
            loss = F.mse_loss(out, y_s)
            loss.backward()
            assert_finite_grads(params, require_all_connected=True)
            n_connected_last = sum(1 for p in params if p.grad is not None and float(p.grad.detach().float().norm().item()) > 0.0)
            n_none_last = sum(1 for p in params if p.grad is None)
            if st_i == 0:
                for k, mod in mods_ordered:
                    gn = float(mod.lora_B.grad.detach().float().norm().item()) if mod.lora_B.grad is not None else 0.0
                    step1_b_grad_norms[k] = gn
                    if gn > 0.0:
                        per_proj_pos_b_grad_stages[k] += 1
                if block.wqkv.lora_B.grad is not None:
                    row_norms = block.wqkv.lora_B.grad.detach().float().norm(dim=1)
                    pref_nz = int((row_norms[:wqkv_in_o] > 0.0).sum().item())
                    tail_nz = int((row_norms[wqkv_in_o:] > 0.0).sum().item()) if wqkv_tail_rows_total > 0 else 0
                    wqkv_prefix_pos_grad_rows_min = min(wqkv_prefix_pos_grad_rows_min, pref_nz)
                    wqkv_tail_pos_grad_rows_min = min(wqkv_tail_pos_grad_rows_min, tail_nz)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total_adamw_steps += 1

        # Verify nonzero ||lora_B||_F and committed ||b_s @ a_s||_F on ALL 4 real projections (#17378/#17379/#17386)
        proj_audit_stage: dict[str, dict[str, float]] = {}
        for k, mod in mods_ordered:
            b_norm = float(mod.lora_B.detach().float().norm().item())
            mod.commit_stage(sid)
            b_s, a_s = mod.stage_factors[sid]
            ba_norm = float(torch.linalg.norm(
                torch.linalg.qr(b_s.double(), mode="r").R @ torch.linalg.qr(a_s.double().T, mode="r").R.T
            ).item())
            if b_norm > 0.0 and ba_norm > 0.0:
                per_proj_pos_delta_stages[k] += 1
            proj_audit_stage[k] = {
                "step1_b_grad_norm": round(step1_b_grad_norms.get(k, 0.0), 8),
                "post_step_b_norm": round(b_norm, 8),
                "committed_ba_frob_norm": round(ba_norm, 8),
            }
        last_stage_proj_audit = proj_audit_stage

        if (sid + 1) % 4 == 0:
            snapshot_all_anchor_banks(block)

        with torch.no_grad():
            set_ergo_adapter_mode(block, "ckpt")
            loss_after_ckpt = float(F.mse_loss(block(x_s).float(), y_s).item())
        if sid == 2:
            stage2_train_gain_raw = loss_before_ckpt - loss_after_ckpt

        stage_train_logs.append({
            "stage": sid,
            "eval_mode": "ckpt",
            "loss_start": round(loss_before_ckpt, 6),
            "loss_end": round(loss_after_ckpt, 6),
            "loss_decreased": loss_after_ckpt < loss_before_ckpt,
            "n_connected_params": n_connected_last,
            "n_none_grad_params": n_none_last,
        })
        if sid == 0:
            swap_ms_r16 = materialize_all_w_serve(block)
            restore_ms_r16 = restore_all_base(block)
            max_restore_diff_r16 = max(
                float((mod.base.weight - orig_base_clones[k]).abs().max().item()) for k, mod in mods_ordered
            )
            r16_measured = True

    max_rank_before_r192 = max(int(mod.cum_A.shape[0]) for _, mod in mods_ordered)
    swap_ms_r192 = materialize_all_w_serve(block)
    restore_ms_r192 = restore_all_base(block)
    max_restore_diff_r192 = max(
        float((mod.base.weight - orig_base_clones[k]).abs().max().item()) for k, mod in mods_ordered
    )

    with torch.no_grad():
        set_ergo_adapter_mode(block, "ckpt")
        stage2_loss_before_retract = float(F.mse_loss(block(stage2_x).float(), stage2_y).item())
        stage11_loss_before_retract = float(F.mse_loss(block(stage11_x).float(), stage11_y).item())

    # Verify Stage-2 cross-epoch membership in ALL 4/4 cumulative AND 4/4 anchor banks before first un_merge (#17436)
    n_cum_carriers_before = sum(1 for _, mod in mods_ordered if 2 in mod.stage_factors)
    n_anchor_carriers_before = sum(1 for _, mod in mods_ordered if 2 in mod.anchor_stage_ids)

    # Real Layer-1 BF16 cross-epoch un_merge({2}) + thin-QR float64 Frobenius residual + repeat no-op
    unmerge_real = un_merge_all_ergo(block, {2})
    live_ids_after: set[int] = set()
    for _, mod in mods_ordered:
        live_ids_after.update(mod.stage_factors.keys())
        live_ids_after.update(mod.anchor_stage_ids)
    real_residual_stages = sorted({2} & live_ids_after)
    unmerge_noop = un_merge_all_ergo(block, {2})

    with torch.no_grad():
        set_ergo_adapter_mode(block, "ckpt")
        stage2_loss_after_retract = float(F.mse_loss(block(stage2_x).float(), stage2_y).item())
        stage11_loss_after_retract = float(F.mse_loss(block(stage11_x).float(), stage11_y).item())

    frozen_fp_after = {k: _fast_ergo_tensor_fingerprint(t) for k, t in loaded_frozen.items()}
    mutated = [k for k in frozen_fp_before if frozen_fp_before[k] != frozen_fp_after[k]]

    n_wrapped = len(mods_ordered)
    n_frozen = len(frozen_fp_before)
    max_base_restore_diff = max(max_restore_diff_r16, max_restore_diff_r192) if r16_measured else -1.0
    all_stages_loss_decreased = all(s["loss_decreased"] for s in stage_train_logs)
    stage2_retract_delta = stage2_loss_after_retract - stage2_loss_before_retract
    stage2_reversal_ratio = stage2_retract_delta / max(stage2_train_gain_raw, 1e-12)
    stage11_abs_retract_delta = abs(stage11_loss_after_retract - stage11_loss_before_retract)
    stage2_loss_reversed = stage2_retract_delta > 0.0
    stage2_retraction_specific = bool(
        stage2_retract_delta > 0.0
        and stage2_reversal_ratio >= 0.5
        and stage11_abs_retract_delta <= 0.1 * stage2_retract_delta
    )
    all_4_proj_connected_every_stage = (
        all(per_proj_pos_b_grad_stages[k] == n_stages_real for k in REAL_LAYER1_BF16_KEYS)
        and all(per_proj_pos_delta_stages[k] == n_stages_real for k in REAL_LAYER1_BF16_KEYS)
    )

    gate_ok = bool(
        n_wrapped == len(REAL_LAYER1_BF16_KEYS)
        and n_frozen == len(REAL_LAYER1_FROZEN_KEYS)
        and (not require_real_tok_embeddings or has_real_tok_emb)
        and len(mutated) == 0
        and total_adamw_steps == n_stages_real * steps_per_stage_real
        and all_4_proj_connected_every_stage
        and wqkv_prefix_pos_grad_rows_min == wqkv_in_o
        and wqkv_tail_pos_grad_rows_min == wqkv_tail_rows_total
        and all_stages_loss_decreased
        and stage2_loss_reversed
        and stage2_retraction_specific
        and max_base_restore_diff == 0.0
        and max_rank_before_r192 == 192
        and n_cum_carriers_before == len(REAL_LAYER1_BF16_KEYS)
        and n_anchor_carriers_before == len(REAL_LAYER1_BF16_KEYS)
        and unmerge_real.get("n_non_noop_modules") == float(len(REAL_LAYER1_BF16_KEYS))
        and unmerge_real.get("exact_all") == 1.0
        and unmerge_real.get("anchor_exact_all") == 1.0
        and float(unmerge_real.get("max_frob_rel_err", 1.0)) <= 1e-4
        and float(unmerge_real.get("max_anchor_frob_rel_err", 1.0)) <= 1e-4
        and real_residual_stages == []
        and unmerge_noop.get("noop_all") is True
        and unmerge_noop.get("n_non_noop_modules") == 0.0
        and unmerge_noop.get("exact_all") is None
    )

    est_full_256_swap_ms_r16 = round(swap_ms_r16 * (256.0 / max(1, n_wrapped)), 2)
    est_full_256_restore_ms_r16 = round(restore_ms_r16 * (256.0 / max(1, n_wrapped)), 2)
    est_full_256_swap_ms_r192 = round(swap_ms_r192 * (256.0 / max(1, n_wrapped)), 2)
    est_full_256_restore_ms_r192 = round(restore_ms_r192 * (256.0 / max(1, n_wrapped)), 2)

    del block, orig_base_clones, loaded_bf16, loaded_frozen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "scope": "synthetic_1layer_composition_of_real_layer1_projections",
        "rollback_regime": "lossless_regime",
        "objective": (
            "layer1_block_output_mse_to_random_delta_target(sigma=0.15)_on_real_tok_embedding_inputs"
            if has_real_tok_emb
            else "layer1_block_output_mse_to_random_delta_target(sigma=0.15)_on_synthetic_fixture_inputs"
        ),
        "used_real_tok_embeddings": has_real_tok_emb,
        "gate_ok": gate_ok,
        "cuda_synchronized": bool(dev.type == "cuda"),
        "device": str(dev),
        "n_real_bf16_wrapped": n_wrapped,
        "expected_real_bf16_wrapped": len(REAL_LAYER1_BF16_KEYS),
        "bf16_shapes": shapes,
        "n_real_stages_trained": n_stages_real,
        "n_real_adamw_steps": total_adamw_steps,
        "all_4_proj_connected_every_stage": all_4_proj_connected_every_stage,
        "wqkv_prefix_rows_total": wqkv_in_o,
        "wqkv_prefix_pos_grad_rows_min": wqkv_prefix_pos_grad_rows_min,
        "wqkv_tail_rows_total": wqkv_tail_rows_total,
        "wqkv_tail_pos_grad_rows_min": wqkv_tail_pos_grad_rows_min,
        "per_proj_pos_b_grad_stages": per_proj_pos_b_grad_stages,
        "per_proj_pos_delta_stages": per_proj_pos_delta_stages,
        "last_stage_proj_audit": last_stage_proj_audit,
        "all_stages_loss_decreased": all_stages_loss_decreased,
        "stage_train_logs": stage_train_logs,
        "stage2_train_gain": round(stage2_train_gain_raw, 8),
        "stage2_loss_before_retract": round(stage2_loss_before_retract, 6),
        "stage2_loss_after_retract": round(stage2_loss_after_retract, 6),
        "stage2_retract_delta": round(stage2_retract_delta, 8),
        "stage2_reversal_ratio": round(stage2_reversal_ratio, 4),
        "stage2_loss_reversed": stage2_loss_reversed,
        "stage2_retraction_specific": stage2_retraction_specific,
        "stage11_loss_before_retract": round(stage11_loss_before_retract, 6),
        "stage11_loss_after_retract": round(stage11_loss_after_retract, 6),
        "stage11_abs_retract_delta": round(stage11_abs_retract_delta, 8),
        "layer1_swap_ms_r16": swap_ms_r16,
        "layer1_restore_ms_r16": restore_ms_r16,
        "est_full_256_swap_ms_r16": est_full_256_swap_ms_r16,
        "est_full_256_restore_ms_r16": est_full_256_restore_ms_r16,
        "rank_measured_full": max_rank_before_r192,
        "layer1_swap_ms_r192": swap_ms_r192,
        "layer1_restore_ms_r192": restore_ms_r192,
        "est_full_256_swap_ms_r192": est_full_256_swap_ms_r192,
        "est_full_256_restore_ms_r192": est_full_256_restore_ms_r192,
        "max_abs_base_restore_diff": max_base_restore_diff,
        "real_layer1_n_cum_carriers_before": n_cum_carriers_before,
        "real_layer1_n_anchor_carriers_before": n_anchor_carriers_before,
        "real_layer1_unmerge": unmerge_real,
        "real_layer1_residual_stages": real_residual_stages,
        "real_layer1_repeat_unmerge_noop": unmerge_noop,
        "n_real_frozen_mxfp4_router_audited": n_frozen,
        "expected_real_frozen_audited": len(REAL_LAYER1_FROZEN_KEYS),
        "n_real_frozen_mutated": len(mutated),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _compute_proxy_logit_kl(logits_p: Any, logits_q: Any) -> float:
    import torch
    import torch.nn.functional as F

    p = F.log_softmax(logits_p.detach().double(), dim=-1)
    q = F.log_softmax(logits_q.detach().double(), dim=-1)
    kl = (p.exp() * (p - q)).sum(dim=-1).mean()
    return round(float(kl.clamp_min(0.0).item()), 8)


def run_schema_proxy_slowloop(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_stages: int = 12,
    steps_per_stage: int = 6,
    run_262k_vocab_probe: bool = True,
) -> dict[str, Any]:
    """Run explicitly scoped 2-layer d=64 vocab=256 schema-proxy slow-loop + deconfounded counterfactual + saturation check.

    NOT 1.1T checkpoint training: strictly isolated under `schema_proxy_slowloop` (#17300, #17307, #17311).
    """
    import torch
    import torch.nn as nn
    from ergo_selective_bf16_ops import (  # noqa: PLC0415
        SelectiveBF16LoRALinear,
        exact_sparse_topk_kl_loss,
        extract_exact_sparse_teacher,
        set_ergo_adapter_mode,
        un_merge_all_ergo,
    )
    from nebius_ergo_slowloop_session import ErgoSlowLoopConfig, run_ergo_slowloop_session  # noqa: PLC0415

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class _ErgoSchemaLayer(nn.Module):
        def __init__(self, d: int = 64, is_moe: bool = True) -> None:
            super().__init__()
            self.attention = nn.Module()
            self.attention.wqkv = nn.Linear(d, d, bias=False)
            self.attention.wo = nn.Linear(d, d, bias=False)
            self.feed_forward = nn.Module()
            if is_moe:
                self.feed_forward.shared_up_proj = nn.Linear(d, d, bias=False)
                self.feed_forward.shared_down_proj = nn.Linear(d, d, bias=False)
                self.feed_forward.gate_kernel = nn.Linear(d, 8, bias=False)  # frozen router
                self.feed_forward.up_proj = nn.Linear(d, d, bias=False)      # frozen MXFP4 routed experts
                self.feed_forward.down_proj = nn.Linear(d, d, bias=False)    # frozen MXFP4 routed experts
            else:
                self.feed_forward.up = nn.Linear(d, d, bias=False)
                self.feed_forward.down = nn.Linear(d, d, bias=False)
            self._is_moe = is_moe

    class _ErgoSchemaLM(nn.Module):
        def __init__(self, d: int = 64, vocab: int = 256) -> None:
            super().__init__()
            self.tok_embeddings = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_ErgoSchemaLayer(d, is_moe=False), _ErgoSchemaLayer(d, is_moe=True)])
            self.output = nn.Linear(d, vocab, bias=False)

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.tok_embeddings(ids)
            for lyr in self.layers:
                h = h + lyr.attention.wo(lyr.attention.wqkv(h))
                if lyr._is_moe:
                    h = h + lyr.feed_forward.shared_down_proj(torch.relu(lyr.feed_forward.shared_up_proj(h)))
                    g = torch.softmax(lyr.feed_forward.gate_kernel(h), dim=-1).mean(dim=-1, keepdim=True)
                    h = h + 0.05 * g * lyr.feed_forward.down_proj(torch.relu(lyr.feed_forward.up_proj(h)))
                else:
                    h = h + lyr.feed_forward.down(torch.relu(lyr.feed_forward.up(h)))
            return h

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.output(self.forward_hidden(ids))

    retract_stage = 2  # off anchor_refresh_every=4 boundary (3,7,11) yet BEFORE first refresh at stage 3!
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        base_model = _ErgoSchemaLM(d=64, vocab=256).to(dev)
        cf_model = copy.deepcopy(base_model).to(dev)
        draft = nn.Linear(64, 256, bias=False).to(dev)

        def _batch_fn(stage_idx: int, sd: int):
            g = torch.Generator().manual_seed(sd * 1000 + stage_idx)
            x = torch.randint(0, 256, (2, 12), generator=g).to(dev)
            y = torch.randint(0, 256, (2, 12), generator=g).to(dev)
            m = torch.ones((2, 12), dtype=torch.bool, device=dev)
            return x, y, m

        cfg = ErgoSlowLoopConfig(
            n_stages=n_stages,
            retract_stage=retract_stage,
            anchor_refresh_every=4,
            lora_r=4,
            lora_alpha=8.0,
            max_cum_rank=64,
            steps_per_stage=steps_per_stage,
            lr=1.5e-4,
            lam_anchor=0.25,
            lam_ckpt=0.20,
            top_k=32,
            chunk_rows=16,
            seed=seed,
            deterministic_stage_lora_init=True,
        )
        res = run_ergo_slowloop_session(
            model=base_model,
            batch_provider=_batch_fn,
            cfg=cfg,
            draft_model=draft,
            hidden_extractor=base_model.forward_hidden,
        )
        # Verify repeat un-merge returns noop_already_retracted=True, exact=None
        repeat_unm = un_merge_all_ergo(base_model, {retract_stage})

        # Deconfounded never-admitted counterfactual (deterministic per-stage LoRA-A + invariant refresh stages)
        res_cf = run_ergo_slowloop_session(
            model=cf_model,
            batch_provider=_batch_fn,
            cfg=cfg,
            skip_stage_ids={retract_stage},
        )
        # Measure actual post-retraction vs never-admitted counterfactual weight & logit KL on the proxy
        with torch.no_grad():
            set_ergo_adapter_mode(base_model, "ckpt")
            set_ergo_adapter_mode(cf_model, "ckpt")
            x_probe, _, _ = _batch_fn(retract_stage, seed)
            logits_retracted = base_model(x_probe)
            logits_cf = cf_model(x_probe)
            cf_proxy_logit_kl = _compute_proxy_logit_kl(logits_retracted, logits_cf)
            mods_main = [m for m in base_model.modules() if isinstance(m, SelectiveBF16LoRALinear)]
            mods_cf = [m for m in cf_model.modules() if isinstance(m, SelectiveBF16LoRALinear)]
            cf_max_cum_weight_diff = max(
                float(((m1.cum_B @ m1.cum_A) - (m2.cum_B @ m2.cum_A)).abs().max().item())
                for m1, m2 in zip(mods_main, mods_cf)
            )
            # Check @boop #17318 invariant: LoRA-A snapshot at first shared post-skip stage (retract_stage + 1)
            next_st = str(min(retract_stage + 1, n_stages - 1))
            lora_a_match_post_skip = (
                res["stage_lora_a_snapshots_sha"].get(next_st) == res_cf["stage_lora_a_snapshots_sha"].get(next_st)
            )

        per_seed.append({
            "seed": seed,
            "n_stages": res["n_stages"],
            "n_wrapped_bf16": res["n_wrapped_bf16"],
            "role_counts": res["role_counts"],
            "anchor_refreshes_main": res["anchor_refreshes"],
            "anchor_refreshes_cf": res_cf["anchor_refreshes"],
            "anchor_refresh_cadence_match": res["anchor_refreshes"] == res_cf["anchor_refreshes"],
            "post_skip_lora_a_match": lora_a_match_post_skip,
            "retraction_exact_all": res["retraction_audit"]["exact_all"],
            "retraction_anchor_exact_all": res["retraction_audit"]["anchor_exact_all"],
            "retract_max_frob_rel_err": res["retraction_audit"]["max_frob_rel_err"],
            "retract_max_anchor_frob_rel_err": res["retraction_audit"]["max_anchor_frob_rel_err"],
            "repeat_retract_noop_all": repeat_unm["noop_all"],
            "repeat_retract_exact_all": repeat_unm["exact_all"],
            "retracted_skill_residual_stages": res["retraction_audit"]["retracted_skill_residual_stages"],
            "cf_proxy_logit_kl": cf_proxy_logit_kl,
            "cf_max_cum_weight_diff": round(cf_max_cum_weight_diff, 6),
            "frozen_mxfp4_tensors_checked": res["frozen_mxfp4_tensors_checked"],
            "frozen_mxfp4_mutated": res["frozen_mxfp4_mutated"],
            "frozen_audit_unaudited_params": res["frozen_audit_unaudited_params"],
            "max_pre_cap_rank": max(s["max_pre_cap_rank"] for s in res["stage_logs"]),
            "any_truncated": any(s["n_truncated_modules"] > 0 for s in res["stage_logs"]),
            "bank_lossless_final": res["stage_logs"][-1]["bank_lossless_all"],
            "dspark_proxy_kl_before": res["dspark_sync"]["kl_before"],
            "dspark_proxy_kl_after": res["dspark_sync"]["kl_after"],
            "dspark_proxy_kl_improved": res["dspark_sync"]["kl_after"] < res["dspark_sync"]["kl_before"],
            "cf_n_wrapped_bf16": res_cf["n_wrapped_bf16"],
            "cf_frozen_mutated": res_cf["frozen_mxfp4_mutated"],
            "wall_s": res["wall_seconds"],
        })

    # Dedicated saturation exercise (@boop #17248 + @chirp #17307 item 3): n_stages*r > max_cum_rank triggers truncation
    torch.manual_seed(seeds[0])
    sat_model = _ErgoSchemaLM(d=64, vocab=256).to(dev)
    sat_stages = max(8, min(n_stages, 10))
    sat_cap = 16  # sat_stages * 4 >= 32 > 16 -> guaranteed truncation & lossy rebuild!
    sat_cfg = ErgoSlowLoopConfig(
        n_stages=sat_stages,
        retract_stage=2,
        anchor_refresh_every=4,
        lora_r=4,
        lora_alpha=8.0,
        max_cum_rank=sat_cap,
        steps_per_stage=max(2, min(steps_per_stage, 3)),
        lr=2e-3,
        lam_anchor=0.25,
        lam_ckpt=0.20,
        top_k=32,
        chunk_rows=16,
        seed=seeds[0],
        deterministic_stage_lora_init=True,
    )

    def _sat_batch(stage_idx: int, sd: int):
        g = torch.Generator().manual_seed(sd * 2000 + stage_idx)
        x = torch.randint(0, 256, (2, 12), generator=g).to(dev)
        y = torch.randint(0, 256, (2, 12), generator=g).to(dev)
        m = torch.ones((2, 12), dtype=torch.bool, device=dev)
        return x, y, m

    sat_res = run_ergo_slowloop_session(model=sat_model, batch_provider=_sat_batch, cfg=sat_cfg)
    sat_trunc_stages = [s["stage"] for s in sat_res["stage_logs"] if s["n_truncated_modules"] > 0]
    saturation_exercise = {
        "n_stages": sat_stages,
        "lora_r": 4,
        "max_cum_rank": sat_cap,
        "first_stage_bank_lossless": sat_res["stage_logs"][0]["bank_lossless_all"],
        "final_stage_bank_lossless": sat_res["stage_logs"][-1]["bank_lossless_all"],
        "max_pre_cap_rank": max(s["max_pre_cap_rank"] for s in sat_res["stage_logs"]),
        "n_truncated_stages": len(sat_trunc_stages),
        "post_saturation_retract_exact_all": sat_res["retraction_audit"]["exact_all"],
        "post_saturation_retract_frob_rel_err": sat_res["retraction_audit"]["max_frob_rel_err"],
        "retracted_skill_residual_stages": sat_res["retraction_audit"]["retracted_skill_residual_stages"],
        "truncation_observed_and_lossy_detected": bool(
            sat_res["stage_logs"][0]["bank_lossless_all"] is True
            and sat_res["stage_logs"][-1]["bank_lossless_all"] is False
            and len(sat_trunc_stages) > 0
            and sat_res["retraction_audit"]["exact_all"] == 0.0
            and sat_res["retraction_audit"]["max_frob_rel_err"] > 1e-4
            and sat_res["retraction_audit"]["retracted_skill_residual_stages"] == []
        ),
    }

    vocab_262k: dict[str, Any] = {"skipped": True}
    if run_262k_vocab_probe:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        t_kl = time.perf_counter()
        t_log = torch.randn(2, 8, ERGO_VOCAB_SIZE, device=dev, dtype=dtype) * 5.0
        s_log = (t_log + 0.05 * torch.randn_like(t_log)).detach().clone().requires_grad_(True)
        mask = torch.ones((2, 8), dtype=torch.bool, device=dev)
        teacher = extract_exact_sparse_teacher(t_log, mask, top_k=64, chunk_rows=8, cpu_offload=True)
        kl = exact_sparse_topk_kl_loss(s_log, mask, teacher, chunk_rows=8)
        kl.backward()
        vocab_262k = {
            "device": str(dev),
            "vocab_size": ERGO_VOCAB_SIZE,
            "kl_perturbed_positive": round(float(kl.item()), 8),
            "grad_finite": bool(torch.isfinite(s_log.grad).all().item()),
            "kl_ms": round((time.perf_counter() - t_kl) * 1000.0, 2),
        }

    all_ok = all(
        s["retraction_exact_all"] == 1.0
        and s["retraction_anchor_exact_all"] == 1.0
        and s["retract_max_frob_rel_err"] <= 1e-4
        and s["retract_max_anchor_frob_rel_err"] <= 1e-4
        and s["repeat_retract_noop_all"] is True
        and s["repeat_retract_exact_all"] is None
        and s["anchor_refresh_cadence_match"] is True
        and s["post_skip_lora_a_match"] is True
        and s["retracted_skill_residual_stages"] == []
        and s["frozen_mxfp4_mutated"] == 0
        and s["frozen_audit_unaudited_params"] == 0
        and s["dspark_proxy_kl_improved"] is True
        for s in per_seed
    ) and saturation_exercise["truncation_observed_and_lossy_detected"] and (
        not run_262k_vocab_probe or (vocab_262k["grad_finite"] and vocab_262k["kl_perturbed_positive"] > 0.0)
    )
    return {
        "scope": SCHEMA_PROXY_SCOPE,
        "device": str(dev),
        "seeds": per_seed,
        "saturation_exercise": saturation_exercise,
        "sm100_262k_kl_microbench": vocab_262k,
        "all_ok": all_ok,
    }


def _build_real_or_dry_gigalean_env(gigalean_root: Path, deny: Any, *, allow_stub: bool) -> tuple[Any, RetractablePinnedBlockCache, str]:
    """Instantiate REAL GigaLeanRLMEnv over built stripped SQLite FTS index on live runs; fail closed unless allow_stub=True."""
    from lane1b_denylist_env import DenylistGigaLeanEnv  # noqa: PLC0415

    cache = RetractablePinnedBlockCache()
    has_pkg = (gigalean_root / "gigalean" / "rlm_env.py").exists() and (gigalean_root / "gigalean" / "indexer.py").exists()
    if has_pkg:
        if str(gigalean_root) not in sys.path:
            sys.path.insert(0, str(gigalean_root))
        from gigalean.indexer import build_sqlite_fts  # noqa: PLC0415
        from gigalean.rlm_env import GigaLeanRLMEnv  # noqa: PLC0415

        db_path = gigalean_root / ".cache" / "gigalean.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        build_sqlite_fts(gigalean_root, db_path, force=True)
        inner = GigaLeanRLMEnv(gigalean_root)
        return DenylistGigaLeanEnv(inner, deny, vbm_cache=cache), cache, "real_gigalean_sqlite_fts"

    if not allow_stub:
        raise RuntimeError(f"Real gigalean package missing under {gigalean_root}; refusing stub in live mode")

    denied_probe = sorted(deny.paths)[0]

    class _DryRunOnlyStubEnv:
        def _repo_map(self):
            return {
                "leanprover-community/mathlib4": "pinned_dry_sha",
                "google-deepmind/formal-papers-2026": "74af66e0",
            }

        def repo_info(self, repo: str):
            return {"repo": repo, "head_sha": self._repo_map().get(repo, "pinned_dry_sha")}

        def search(self, query: str, limit: int = 5):
            return [
                {"repo": "leanprover-community/mathlib4", "path": "Mathlib/Data/Nat/Basic.lean", "text": f"nat_add_zero {query}"},
                {"repo": "google-deepmind/formal-papers-2026", "path": denied_probe, "text": "LEAKED_GOLD"},
            ]

        def read_decls(self, repo: str, path: str, **kwargs):
            return {"repo": repo, "path": path, "head_sha": "pinned_dry_sha", "decls": ["theorem Nat.add_zero"]}

        def fetch_file(self, repo: str, path: str):
            return {"repo": repo, "path": path, "text": "theorem add_zero (n : Nat) : n + 0 = n := by simp"}

        def imports(self, repo: str, path: str):
            return {"repo": repo, "path": path, "imports": ["Mathlib.Data.Nat.Basic"]}

        def megatheorems(self, limit: int = 5):
            return [{"repo": "leanprover-community/mathlib4", "path": "Mathlib/Data/Nat/Basic.lean"}]

        def domain_slice(self, domain: str, limit: int = 5):
            return [{"repo": "leanprover-community/mathlib4", "path": "Mathlib/Data/Nat/Basic.lean"}]

    return DenylistGigaLeanEnv(_DryRunOnlyStubEnv(), deny, vbm_cache=cache), cache, "synthetic_dry_run_stub"


def prepare_stripped_gigalean_env(
    *,
    gigalean_root: Path,
    exclusions_path: Path = EXCLUSIONS_PATH,
    allow_stub: bool = False,
) -> tuple[Any, RetractablePinnedBlockCache, str, dict[str, Any], Any]:
    """Run fail-closed 0fc60f4 strip() + build_sqlite_fts() + DenylistGigaLeanEnv BEFORE booting vLLM (#17354)."""
    from gigalean_strip import strip as gigalean_strip_fn  # noqa: PLC0415
    from lane1b_denylist_env import Denylist  # noqa: PLC0415

    deny = Denylist(json.loads(exclusions_path.read_text(encoding="utf-8")))
    strip_report = gigalean_strip_fn(gigalean_root, deny)
    residual_refs = int(strip_report.get("residual_refs", -1))
    if residual_refs != 0:
        raise RuntimeError(f"GigaLean strip failed closed: residual_refs={residual_refs}")
    wrapped, cache, env_backend = _build_real_or_dry_gigalean_env(gigalean_root, deny, allow_stub=allow_stub)
    return wrapped, cache, env_backend, strip_report, deny


def verify_gigalean_strip_and_denylist_fastloop(
    *,
    gigalean_root: Path,
    exclusions_path: Path = EXCLUSIONS_PATH,
    live_vllm_url: str | None = None,
    allow_stub: bool = False,
    prepared: tuple[Any, RetractablePinnedBlockCache, str, dict[str, Any], Any] | None = None,
) -> dict[str, Any]:
    """Exercise 0fc60f4 strip() + 42eac82 DenylistGigaLeanEnv + real-call-path retraction eviction (#17350) + live liveness."""
    if prepared is not None:
        wrapped, cache, env_backend, strip_report, deny = prepared
    else:
        wrapped, cache, env_backend, strip_report, deny = prepare_stripped_gigalean_env(
            gigalean_root=gigalean_root, exclusions_path=exclusions_path, allow_stub=allow_stub
        )
    denied_probe = sorted(deny.paths)[0]

    # 1. Real clean retrieval queries via DenylistGigaLeanEnv (search + read_decls x2 for cache hit + imports)
    hits = wrapped.call("search", "add_zero", limit=5)
    target_repo = "leanprover-community/mathlib4"
    target_path = "Mathlib/Data/Nat/Basic.lean"
    for h in hits:
        if isinstance(h, dict) and h.get("repo") and h.get("path"):
            target_repo = str(h["repo"])
            target_path = str(h["path"])
            break

    decls_1 = wrapped.call("read_decls", target_repo, target_path)
    decls_2 = wrapped.call("read_decls", target_repo, target_path)  # exercises RetractablePinnedBlockCache hit
    imports_1 = wrapped.call("imports", target_repo, target_path)
    cache_admits_before = cache.admits
    cache_hits_before = cache.hits

    # 2. Forced-retraction eviction check through the REAL DenylistGigaLeanEnv.call path (@blip #17350, @whir #17356)
    evicted = cache.retract_source(target_repo, target_path)
    hits_before_post_retract_call = cache.hits
    blocked_before_post_retract_call = cache.blocked_retracted_lookups
    _ = wrapped.call("read_decls", target_repo, target_path)
    post_retract_cache_hits_delta = cache.hits - hits_before_post_retract_call
    post_retract_blocked_delta = cache.blocked_retracted_lookups - blocked_before_post_retract_call
    vbm_wrong_reuse = 0 if (evicted >= 1 and post_retract_cache_hits_delta == 0 and post_retract_blocked_delta >= 1) else 1

    # 3. Denied Stage-0 task path refusal checks (both unpinned bare name AND owner-qualified pinned repo name #17350)
    blocked_path_ok = False
    try:
        wrapped.call("fetch_file", "formal-papers-2026", denied_probe)
    except PermissionError:
        blocked_path_ok = True
    blocked_owner_qualified_ok = False
    try:
        wrapped.call("fetch_file", "google-deepmind/formal-papers-2026", denied_probe)
    except PermissionError:
        blocked_owner_qualified_ok = True
    blocked_unpinned_repo_ok = False
    try:
        wrapped.call("fetch_file", "unpinned-org/unpinned-repo", "Mathlib/Data/Nat/Basic.lean")
    except PermissionError:
        blocked_unpinned_repo_ok = True

    audit = wrapped.disjointness_audit()
    retrieved_snippet = json.dumps(decls_1, default=str)[:400]

    live_fastloop_completions: list[dict[str, Any]] = []
    if live_vllm_url:
        prompts = [
            f"Retrieved from stripped GigaLean ({target_repo}:{target_path}):\n{retrieved_snippet}\n\n"
            "Complete in Lean 4 without sorry: theorem add_zero_eq (n : Nat) : n + 0 = n := by",
            f"Using verified lemma `add_zero_eq : n + 0 = n` and context from {target_path}, prove in Lean 4 without sorry: "
            "theorem add_zero_twice (n : Nat) : (n + 0) + 0 = n := by",
            "Write a concise Python function `topo_desc(adj, root)` returning sorted descendants of root.",
        ]
        for idx, prompt in enumerate(prompts, 1):
            t_c = time.perf_counter()
            req = urllib.request.Request(
                f"{live_vllm_url}/v1/chat/completions",
                data=json.dumps({
                    "model": ERGO_REPO,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = max(time.perf_counter() - t_c, 1e-6)
            toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
            msg = data["choices"][0]["message"]
            live_fastloop_completions.append({
                "idx": idx,
                "wall_s": round(dt, 2),
                "completion_tokens": toks,
                "tok_per_s_untuned_liveness": round(toks / dt, 1),
                "retrieved_source": f"{target_repo}:{target_path}" if idx <= 2 else "none",
                "preview": (msg.get("content") or msg.get("reasoning_content") or "")[:240],
            })

    return {
        "gigalean_sha": GIGALEAN_SHA,
        "env_backend": env_backend,
        "live_prompt_mode": "retrieval_in_prompt_liveness",
        "sandboxed_rlm_repl_exercised": False,
        "strip_report": strip_report,
        "search_hits_n": len(hits),
        "retrieved_target_pair": [target_repo, target_path],
        "clean_read_ok": bool(decls_1) and bool(decls_2) and (imports_1 is not None),
        "denied_fetch_blocked": blocked_path_ok and blocked_owner_qualified_ok,
        "denied_fetch_blocked_owner_qualified": blocked_owner_qualified_ok,
        "denied_unpinned_repo_blocked": blocked_unpinned_repo_ok,
        "cache_admits": cache_admits_before,
        "cache_hits": cache_hits_before,
        "cache_evicted_on_retract": evicted,
        "post_retract_cache_hits_delta": post_retract_cache_hits_delta,
        "post_retract_blocked_lookups_delta": post_retract_blocked_delta,
        "vbm_wrong_reuse": vbm_wrong_reuse,
        "accessed_pairs_n": len(wrapped.accessed_pairs),
        "accessed_pairs_sample": sorted([list(p) for p in wrapped.accessed_pairs])[:10],
        "holdout_overlap": int(audit.get("holdout_overlap", -1)),
        "blocked_args": int(audit.get("blocked_args", 0)),
        "blocked_repo": int(audit.get("blocked_repo", 0)),
        "filtered_items": int(audit.get("filtered_items", 0)),
        "live_completions": live_fastloop_completions,
        "tok_per_s_caveat": "autotune_disabled_liveness_only",
    }


def validate_lane3_receipt_separation(summary: dict[str, Any]) -> None:
    """Fail closed if any `ergo_1t_*` section contains schema-proxy data or misses mandatory real-weight proofs (#17311)."""
    proxy = summary.get("schema_proxy_slowloop")
    if not isinstance(proxy, dict) or proxy.get("scope") != SCHEMA_PROXY_SCOPE:
        raise RuntimeError(f"schema_proxy_slowloop missing explicit scope label {SCHEMA_PROXY_SCOPE!r}")

    for k, v in summary.items():
        if k.startswith("ergo_1t_"):
            blob = json.dumps(v, default=str)
            if "_ErgoSchemaLM" in blob or SCHEMA_PROXY_SCOPE in blob:
                raise RuntimeError(f"Receipt contamination: proxy marker leaked into {k}")

    if summary.get("mode") == "nebius_8xb200_live":
        l1 = summary.get("ergo_1t_layer1_bf16_training_and_rollback") or {}
        if l1.get("n_real_bf16_wrapped") != len(REAL_LAYER1_BF16_KEYS):
            raise RuntimeError(f"Real Layer-1 BF16 training/rollback incomplete: wrapped={l1.get('n_real_bf16_wrapped')}")
        if l1.get("n_real_frozen_mxfp4_router_audited") != len(REAL_LAYER1_FROZEN_KEYS):
            raise RuntimeError(f"Real Layer-1 frozen audit incomplete: audited={l1.get('n_real_frozen_mxfp4_router_audited')}")
        if not l1.get("all_4_proj_connected_every_stage"):
            raise RuntimeError("Real Layer-1 BF16 training failed per-projection connectivity gate")
        if l1.get("used_real_tok_embeddings") is not True:
            raise RuntimeError("Real Layer-1 BF16 training refused non-embedding inputs in live mode (#17422)")
        fl = summary.get("ergo_1t_live_gigalean_fastloop") or {}
        if fl.get("env_backend") != "real_gigalean_sqlite_fts":
            raise RuntimeError(f"Live mode refused non-real GigaLean backend: {fl.get('env_backend')!r}")


def _fetch_gigalean_tarball(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{GIGALEAN_REPO}/archive/{GIGALEAN_SHA}.tar.gz"
    tgz = dest_dir / "gigalean.tar.gz"
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(dest_dir, filter="data")
    tgz.unlink()
    subdirs = [p for p in dest_dir.iterdir() if p.is_dir()]
    if not subdirs:
        raise RuntimeError(f"Empty GigaLean tarball extracted into {dest_dir}")
    return subdirs[0]


def _start_and_wait_vllm(
    *,
    cmd: list[str],
    env: dict[str, str],
    log_path: Path,
    timeout_s: float = 900.0,
) -> tuple[subprocess.Popen[str], Any, bool, float]:
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True, env=env, preexec_fn=os.setsid)
    ready = False
    t_boot = time.perf_counter()
    while time.perf_counter() - t_boot < timeout_s:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=4.0) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(3.0)
    return proc, log_f, ready, round(time.perf_counter() - t_boot, 2)


def _teardown_vllm(proc: subprocess.Popen[str], log_f: Any) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
        except Exception:
            pass
    try:
        log_f.close()
    except Exception:
        pass
    time.sleep(3.0)


def _finish(summary: dict[str, Any], t0: float, *, ok: bool) -> None:
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    print(emit_chunked_json("LANE3_ERGO_SINGLE_SESSION", summary), flush=True)
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run zero-spend offline CPU end-to-end verification.")
    ap.add_argument("--seeds", type=str, default="42,137,256")
    ap.add_argument("--n-stages", type=int, default=12)
    ap.add_argument("--steps-per-stage", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    summary: dict[str, Any] = {
        "mode": "dry_run_cpu" if args.dry_run_cpu else "nebius_8xb200_live",
        "ergo_sha": ERGO_PINNED_SHA,
        "dspark_sha": DSPARK_PINNED_SHA,
        "gigalean_sha": GIGALEAN_SHA,
    }

    if args.dry_run_cpu:
        sl = run_schema_proxy_slowloop(
            seeds=seeds[:1], n_stages=min(8, args.n_stages), steps_per_stage=2, run_262k_vocab_probe=False
        )
        with tempfile.TemporaryDirectory(prefix="lane3_dry_gl_") as td:
            root_gl = Path(td)
            from lane1b_denylist_env import Denylist  # noqa: PLC0415

            deny = Denylist(json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8")))
            denied_path = sorted(deny.paths)[0]
            shard = root_gl / "sample.jsonl.gz"
            with gzip.open(shard, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"repo": "formal-papers-2026", "path": denied_path}) + "\n")
                fh.write(json.dumps({"repo": "leanprover-community/mathlib4", "path": "Mathlib/Data/Nat/Basic.lean"}) + "\n")
            fl = verify_gigalean_strip_and_denylist_fastloop(gigalean_root=root_gl, live_vllm_url=None, allow_stub=True)
        summary["schema_proxy_slowloop"] = sl
        summary["dry_run_fastloop_check"] = fl
        validate_lane3_receipt_separation(summary)
        ok = bool(
            sl["all_ok"]
            and fl["holdout_overlap"] == 0
            and fl["denied_fetch_blocked"]
            and fl["denied_fetch_blocked_owner_qualified"]
            and fl["denied_unpinned_repo_blocked"]
            and fl["clean_read_ok"]
            and fl["cache_admits"] >= 1
            and fl["cache_hits"] >= 1
            and fl["cache_evicted_on_retract"] >= 1
            and fl["post_retract_cache_hits_delta"] == 0
            and fl["post_retract_blocked_lookups_delta"] >= 1
            and fl["vbm_wrong_reuse"] == 0
            and fl["strip_report"]["residual_refs"] == 0
        )
        summary["status"] = "ok_dry_run" if ok else "dry_run_failed"
        _finish(summary, t0, ok=ok)

    orx.plan([
        {"phase": "env_and_dummy_preflight", "of": 1, "unit": "checks"},
        {"phase": "download_ergo_once", "of": 2, "unit": "repos"},
        {"phase": "audit_and_real_bf16_slowloop", "of": 3, "unit": "steps"},
        {"phase": "vllm_tp8_live_serve_and_gigalean_fastloop", "of": 3, "unit": "prompts"},
    ])

    with orx.progress(total=1, unit="checks", phase="env_and_dummy_preflight", interval=0.0) as run:
        best_mount, free_gb, _ = select_largest_writable_mount()
        docker_info = check_docker_gpu_runtime()
        _, smi_full, _ = _run_cmd(["nvidia-smi"], timeout=15)
        smi_hdr = parse_nvidia_smi_header(smi_full)
        _, gpu_csv, _ = _run_cmd([
            "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"
        ])
        gpus = [ln.strip() for ln in gpu_csv.splitlines() if ln.strip()]
        bringup: dict[str, Any] = {
            "env": {
                "n_gpus": len(gpus),
                "gpus": gpus,
                "driver_version": smi_hdr["driver_version"],
                "cuda_version": smi_hdr["cuda_version"],
                "best_mount": best_mount,
                "free_disk_gb": free_gb,
                "docker": docker_info,
            }
        }
        summary["ergo_1t_bringup"] = bringup
        if len(gpus) < 8 or free_gb < MIN_FREE_DISK_GB:
            summary["status"] = "insufficient_hardware_or_disk"
            _finish(summary, t0, ok=False)

        cache_root = str(Path(best_mount) / "vbm_ergo_cache")
        Path(cache_root).mkdir(parents=True, exist_ok=True)
        host_venv = provision_host_vllm_venv(cache_root=cache_root, expected_gpus=len(gpus))
        bringup["env"]["host_venv"] = host_venv
        if not host_venv.get("available"):
            summary["status"] = f"host_vllm_preflight_failed:{host_venv.get('reason', 'unknown')}"
            _finish(summary, t0, ok=False)

        dl_env = build_uv_vllm_env(cache_root, venv_dir=str(host_venv["venv_dir"]))
        dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1" if (host_venv.get("probe") or {}).get("has_hf_transfer") else "0"
        dl_py = str(host_venv["py_bin"])
        ergo_local_dir = str(Path(cache_root) / "Ergo")
        ok_meta, _, err_meta = _download_repo_via_python(
            dl_py, repo_id=ERGO_REPO, revision=ERGO_PINNED_SHA, local_dir=ergo_local_dir,
            env=dl_env, ignore_patterns=["*.safetensors"],
        )
        if not ok_meta:
            summary["status"] = "ergo_metadata_download_failed"
            bringup["download_err"] = err_meta
            _finish(summary, t0, ok=False)

        probe = host_venv.get("probe") or {}
        dummy_cmd, dummy_env = build_nebius_host_vllm_cmd(
            vllm_bin=str(host_venv["vllm_bin"]),
            ergo_dir=ergo_local_dir,
            dspark_dir="",
            cache_root=cache_root,
            use_dspark=False,
            use_flashinfer=False,
            use_deep_gemm=bool(probe.get("has_deep_gemm", False)),
            use_rust_frontend=False,
            supports_draft_kv_pool=False,
            supports_kernel_config=bool(probe.get("supports_kernel_config", False)),
            load_format="dummy",
            enforce_eager=True,
            venv_dir=str(host_venv["venv_dir"]),
        )
        dummy_log = Path(cache_root) / "vllm_dummy_preflight.log"
        d_ready, d_boot_s, _, d_err, d_to = _serve_and_query_vllm(
            cmd=dummy_cmd, env=dummy_env, log_path=dummy_log, boot_timeout_s=420.0, query_prompts=False
        )
        bringup["dummy_preflight"] = {
            "ready": d_ready,
            "timed_out": d_to,
            "boot_s": d_boot_s,
            "err": d_err,
            "argv": dummy_cmd,
            "vram_post_dummy_teardown": query_gpu_vram_snapshot(),
        }
        run.step(1, n_gpus=len(gpus), free_disk_gb=free_gb, dummy_boot_s=d_boot_s)
        if not d_ready:
            _print_log_diag("DUMMY_PREFLIGHT", dummy_log)
            summary["status"] = "dummy_engine_preflight_timeout" if d_to else "dummy_engine_preflight_failed"
            _finish(summary, t0, ok=False)

        # Pre-626GB fail-fast gate (#17598 / #17603): verify ALL 5 lazy venv imports + 1,275-key role audit + GigaLean strip & FTS BEFORE 15m pull!
        imp_rc, imp_res, imp_err = _run_in_venv_json(
            dl_py,
            "__import__('run_nebius_ergo_single_session').check_required_imports()",
            env=dl_env,
            out_path=Path(cache_root) / "pre_venv_imports.json",
            timeout=120,
        )
        if imp_rc != 0 or not imp_res or not imp_res.get("ok"):
            summary["status"] = "pre_download_venv_import_check_failed"
            bringup["pre_venv_imports_err"] = imp_err[-800:]
            _finish(summary, t0, ok=False)
        bringup["pre_venv_imports"] = imp_res

        pre_role_rc, pre_role_audit, pre_role_err = _run_in_venv_json(
            dl_py,
            f"__import__('run_nebius_ergo_single_session').audit_ergo_checkpoint_roles(Path({ergo_local_dir!r}))",
            env=dl_env,
            out_path=Path(cache_root) / "pre_role_audit.json",
            timeout=120,
        )
        if pre_role_rc != 0 or not pre_role_audit or not pre_role_audit.get("role_counts_exact_match"):
            summary["status"] = "pre_download_role_audit_failed"
            bringup["pre_role_audit_err"] = pre_role_err[-800:]
            bringup["pre_role_audit"] = pre_role_audit
            _finish(summary, t0, ok=False)

        gl_root = _fetch_gigalean_tarball(Path(cache_root) / "gigalean_repo")
        prepared_gl = prepare_stripped_gigalean_env(gigalean_root=gl_root, allow_stub=False)

        # Phase 2: ONE pinned download of DSpark + 626 GB Ergo into /tmp NVMe
        run.phase("download_ergo_once", total=2, unit="repos")
        t_ds = time.perf_counter()
        ok_ds, dspark_dir, err_ds = _download_repo_via_python(
            dl_py, repo_id=DSPARK_REPO, revision=DSPARK_PINNED_SHA,
            local_dir=str(Path(cache_root) / "Ergo-dspark"), env=dl_env,
        )
        if not ok_ds:
            summary["status"] = "dspark_download_failed"
            bringup["download_err"] = err_ds
            _finish(summary, t0, ok=False)
        dspark_dl_s = round(time.perf_counter() - t_ds, 2)
        run.step(1, dspark_dl_s=dspark_dl_s)

        t_er = time.perf_counter()
        ok_er, ergo_dir, err_er = _download_repo_via_python(
            dl_py, repo_id=ERGO_REPO, revision=ERGO_PINNED_SHA, local_dir=ergo_local_dir, env=dl_env,
        )
        if not ok_er:
            summary["status"] = "ergo_download_failed"
            bringup["download_err"] = err_er
            _finish(summary, t0, ok=False)
        ergo_dl_s = round(time.perf_counter() - t_er, 2)
        bringup["download"] = {"dspark_dl_s": dspark_dl_s, "ergo_dl_s": ergo_dl_s, "ergo_dir": ergo_dir}
        run.step(2, ergo_dl_s=ergo_dl_s)

        # Phase 3: Real 1.1T Checkpoint Audit + Real Layer-1 BF16 Bench + Scoped Schema-Proxy Slow-Loop (ALL via venv dl_py!)
        run.phase("audit_and_real_bf16_slowloop", total=3, unit="steps")
        ra_rc, role_audit, ra_err = _run_in_venv_json(
            dl_py,
            f"__import__('run_nebius_ergo_single_session').audit_ergo_checkpoint_roles(Path({ergo_dir!r}))",
            env=dl_env,
            out_path=Path(cache_root) / "role_audit.json",
            timeout=180,
        )
        if ra_rc != 0 or not role_audit:
            role_audit = {"headers": {"n_shards": 0}, "role_counts_exact_match": False, "error": ra_err[-600:]}
        summary["ergo_1t_checkpoint_audit"] = role_audit
        run.step(1, n_shards=role_audit["headers"]["n_shards"], role_match=int(role_audit["role_counts_exact_match"]))

        l1_rc, layer1_bench, l1_err = _run_in_venv_json(
            dl_py,
            f"__import__('run_nebius_ergo_single_session').benchmark_real_ergo_layer1_bf16_swap(Path({ergo_dir!r}))",
            env=dl_env,
            out_path=Path(cache_root) / "layer1_bench.json",
            timeout=600,
        )
        if l1_rc != 0 or not layer1_bench:
            layer1_bench = {"gate_ok": False, "error": l1_err[-600:]}
        summary["ergo_1t_layer1_bf16_training_and_rollback"] = layer1_bench
        run.step(2, est_256_swap_ms_r192=float(layer1_bench.get("est_full_256_swap_ms_r192") or 0.0))

        sl_rc, slowloop, sl_err = _run_in_venv_json(
            dl_py,
            f"__import__('run_nebius_ergo_single_session').run_schema_proxy_slowloop(seeds={seeds!r}, n_stages={args.n_stages}, steps_per_stage={args.steps_per_stage})",
            env=dl_env,
            out_path=Path(cache_root) / "schema_proxy_slowloop.json",
            timeout=900,
        )
        if sl_rc != 0 or not slowloop:
            slowloop = {"scope": SCHEMA_PROXY_SCOPE, "all_ok": False, "error": sl_err[-600:]}
        summary["schema_proxy_slowloop"] = slowloop
        run.step(3, slowloop_ok=int(bool(slowloop.get("all_ok"))))

        # Phase 4: Live 1.1T TP8+EP8 Serving (DSpark primary / plain fallback) over pre-stripped GigaLean FTS
        run.phase("vllm_tp8_live_serve_and_gigalean_fastloop", total=3, unit="prompts")

        vram_before_serve = query_gpu_vram_snapshot()
        srv_cmd, srv_env = build_nebius_host_vllm_cmd(
            vllm_bin=str(host_venv["vllm_bin"]),
            ergo_dir=ergo_dir,
            dspark_dir=dspark_dir,
            cache_root=cache_root,
            use_dspark=True,
            use_flashinfer=False,
            use_deep_gemm=bool(probe.get("has_deep_gemm", False)),
            use_rust_frontend=False,
            supports_draft_kv_pool=bool(probe.get("supports_draft_kv_pool", False)),
            supports_kernel_config=bool(probe.get("supports_kernel_config", False)),
            enforce_eager=False,
            venv_dir=str(host_venv["venv_dir"]),
        )
        served_with_dspark = True
        srv_log = Path(cache_root) / "vllm_single_session_dspark.log"
        proc, log_f, ready, boot_s = _start_and_wait_vllm(cmd=srv_cmd, env=srv_env, log_path=srv_log, timeout_s=600.0)
        dspark_fail_tail = ""
        if not ready:
            _print_log_diag("SINGLE_SESSION_DSPARK", srv_log)
            _teardown_vllm(proc, log_f)
            dspark_fail_tail = srv_log.read_text(encoding="utf-8", errors="replace")[-1200:]
            served_with_dspark = False
            srv_cmd, srv_env = build_nebius_host_vllm_cmd(
                vllm_bin=str(host_venv["vllm_bin"]),
                ergo_dir=ergo_dir,
                dspark_dir="",
                cache_root=cache_root,
                use_dspark=False,
                use_flashinfer=False,
                use_deep_gemm=bool(probe.get("has_deep_gemm", False)),
                use_rust_frontend=False,
                supports_draft_kv_pool=False,
                supports_kernel_config=bool(probe.get("supports_kernel_config", False)),
                enforce_eager=True,
                venv_dir=str(host_venv["venv_dir"]),
            )
            srv_log = Path(cache_root) / "vllm_single_session_plain.log"
            proc, log_f, ready, boot_s = _start_and_wait_vllm(cmd=srv_cmd, env=srv_env, log_path=srv_log, timeout_s=600.0)

        vram_during_serve = query_gpu_vram_snapshot()
        try:
            fl = verify_gigalean_strip_and_denylist_fastloop(
                gigalean_root=gl_root,
                live_vllm_url=(f"http://127.0.0.1:{VLLM_PORT}" if ready else None),
                allow_stub=False,
                prepared=prepared_gl,
            )
            for comp in fl.get("live_completions", []):
                run.step(comp["idx"], vllm_boot_s=boot_s, tok_per_s=comp["tok_per_s_untuned_liveness"])
            if not ready:
                _print_log_diag("SINGLE_SESSION_SERVE", srv_log)
        finally:
            _teardown_vllm(proc, log_f)
        vram_after_teardown = query_gpu_vram_snapshot()

        bringup["vllm_live_serve"] = {
            "ready": ready,
            "served_with_dspark": served_with_dspark,
            "boot_s": boot_s,
            "argv": srv_cmd,
            "env_logged": filter_logged_vllm_env(srv_env),
            "vram_before_serve": vram_before_serve,
            "vram_during_serve": vram_during_serve,
            "vram_after_teardown": vram_after_teardown,
            "dspark_fail_tail": dspark_fail_tail,
        }
        summary["ergo_1t_live_gigalean_fastloop"] = fl

        n_pos = sum(1 for c in fl.get("live_completions", []) if int(c.get("completion_tokens", 0)) > 0)
        all_ok = bool(
            role_audit["role_counts_exact_match"]
            and layer1_bench.get("gate_ok") is True
            and slowloop.get("all_ok") is True
            and ready
            and n_pos >= 2
            and fl.get("env_backend") == "real_gigalean_sqlite_fts"
            and fl.get("strip_report", {}).get("residual_refs") == 0
            and fl.get("holdout_overlap") == 0
            and fl.get("denied_fetch_blocked") is True
            and fl.get("denied_fetch_blocked_owner_qualified") is True
            and fl.get("denied_unpinned_repo_blocked") is True
            and fl.get("cache_admits", 0) >= 1
            and fl.get("cache_hits", 0) >= 1
            and fl.get("cache_evicted_on_retract", 0) >= 1
            and fl.get("post_retract_cache_hits_delta") == 0
            and fl.get("post_retract_blocked_lookups_delta", 0) >= 1
            and fl.get("vbm_wrong_reuse") == 0
        )
        validate_lane3_receipt_separation(summary)
        summary["status"] = "ok" if all_ok else "single_session_gate_failed"
        _finish(summary, t0, ok=all_ok)


if __name__ == "__main__":
    main()
