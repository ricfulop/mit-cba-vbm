#!/usr/bin/env python3
"""Lane 2 gate: Qwen/Qwen4-35B-A3B on one Modal B200, one 15-minute session.

Stages run in order. Each prints one JSON line on stdout, kept under 32 KiB:
  env_check    GPU model and capability, torch/vLLM/transformers versions, free disk
  download     every repo file from Hugging Face into /root (bytes-weighted progress)
  audit        header-only safetensors audit: params, dtypes, module patterns, layer types
  vllm_boot    vLLM bf16 load, enforce_eager, gpu_memory_utilization 0.90, max_model_len 4096
  completions  two live chat completions with known answers
  calibrate    Stage 0 <35% base gate: frozen Qwen4-35B-A3B pass@1 on the pinned s48/s100
               private multi-API suites (+ holdouts), same prompt as Lane 1A (35a1108d)

A failed stage skips the stages that depend on it. Exit code 1 unless every stage passes.

Failure modes named before launch:
  - vllm_boot fails with an unknown-architecture error: the image's vLLM predates qwen4_moe.
  - download_s well above 600: the 15-minute budget does not hold for one container.
  - vllm_boot OOM, or gpu_used_gib near 178.4: the checkpoint does not fit at this context.
  - audit reports no linear_attn layers: the Gated DeltaNet LoRA targets differ from the plan.
  - audit total_params_B far from 35 (checkpoint bytes / 2): the "35B" label or dtype differs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# Keep the engine in this process so torch.cuda counts the weights this run loads.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name: str) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

    orx = _Off()  # type: ignore[assignment]


REPO = "Qwen/Qwen4-35B-A3B"
LOCAL = Path("/root/qwen4_35b_a3b")
TOTAL_GB = 114  # plan.json download total; the checkpoint is 113.68 GB in 55 files
MAX_MODEL_LEN = 4096
GPU_UTIL = 0.85  # Director #16011: 0.85 booted cleanly on B200
DL_WORKERS = 8
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}

_STATE: dict[str, Any] = {}
REPORT: dict[str, Any] = {}


def _emit(stage: str, body: dict[str, Any]) -> None:
    line = json.dumps({"stage": stage, **body}, default=str)
    if len(line) > 30_000:  # the log reader caps one line at 32 KiB
        line = json.dumps({"stage": stage, "truncated": True, "head": line[:20_000]})
    print(line, flush=True)


def _smi() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip().splitlines()[0]
        name, used, total = [x.strip() for x in out.split(",")]
        return {"gpu": name, "used_gib": round(float(used) / 1024, 2),
                "total_gib": round(float(total) / 1024, 2)}
    except Exception as exc:
        return {"error": str(exc)[:200]}


def env_check() -> dict[str, Any]:
    import importlib.metadata as md

    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible")
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    info.update(
        gpu=props.name,
        capability=list(cap),
        vram_gib=round(props.total_memory / 2**30, 2),
    )
    if cap[0] != 10:  # sm_100 is B200; fail before spending on a download
        raise RuntimeError(f"expected a B200 (sm_100), got {props.name} sm_{cap[0]}{cap[1]}")
    for pkg in ("vllm", "transformers", "huggingface_hub", "safetensors"):
        try:
            info[pkg] = md.version(pkg)
        except Exception:
            info[pkg] = None
    info["disk_free_gib"] = {
        p: round(shutil.disk_usage(p).free / 2**30, 1)
        for p in ("/", "/root", "/tmp") if Path(p).exists()
    }
    # Fail fast before the 114 GB download (d645b1a9 died at vllm_boot on `qwen4_moe`).
    try:
        import tiktoken  # noqa: F401  Qwen4 reference tokenizer needs it
    except ImportError:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "tiktoken"]
        if subprocess.run(cmd).returncode:
            subprocess.run(cmd + ["--break-system-packages"], check=True)
    # vLLM ships its own configs for new archs; HF transformers support is recorded, not required
    # (32208a84: the qwen4 image's transformers lacks `qwen4_moe` but its vLLM is the official recipe).
    import json as _json
    from huggingface_hub import hf_hub_download
    raw = _json.loads(Path(hf_hub_download(REPO, "config.json")).read_text())
    archs = list(raw.get("architectures") or [])
    info["model_type"] = raw.get("model_type")
    try:
        from transformers import AutoConfig
        info["hf_config_class"] = type(AutoConfig.from_pretrained(REPO, trust_remote_code=True)).__name__
    except Exception as exc:  # noqa: BLE001
        info["hf_config_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    try:
        from vllm.model_executor.models.registry import ModelRegistry
        supported = set(ModelRegistry.get_supported_archs())
        info["vllm_arch_supported"] = {a: a in supported for a in archs}
        info["vllm_qwen4_archs"] = sorted(a for a in supported if "qwen4" in a.lower())
        if archs and not any(info["vllm_arch_supported"].values()):
            raise RuntimeError(f"vLLM in this image does not register {archs}; has {info['vllm_qwen4_archs']}")
    except (ImportError, AttributeError) as exc:
        info["vllm_arch_supported"] = f"registry_unavailable: {exc}"
    with orx.progress(total=1, unit="checks", phase="env_check") as run:
        run.step(1, vram_gib=info["vram_gib"])
    return info


def download() -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(REPO, files_metadata=True)
    files = sorted(((s.rfilename, int(s.size or 0)) for s in info.siblings),
                   key=lambda x: -x[1])  # largest first, so the bar moves early
    total_bytes = sum(sz for _, sz in files)
    shards = [n for n, _ in files if n.endswith(".safetensors")]
    LOCAL.mkdir(parents=True, exist_ok=True)
    done = 0
    t0 = time.perf_counter()
    with orx.progress(total=TOTAL_GB, unit="GB", phase="download") as run:
        with ThreadPoolExecutor(max_workers=DL_WORKERS) as pool:
            futures = {
                pool.submit(hf_hub_download, REPO, name, local_dir=str(LOCAL)): (name, sz)
                for name, sz in files
            }
            for fut in as_completed(futures):
                fut.result()  # re-raises a failed file
                _, sz = futures[fut]
                done += sz
                run.step(min(int(done / 1e9), TOTAL_GB))
        secs = time.perf_counter() - t0
        gbps = total_bytes / 1e9 / secs
        run.step(TOTAL_GB, download_gbps=round(gbps, 3), download_s=round(secs, 1))
    missing = [n for n, sz in files
               if sz and (not (LOCAL / n).exists() or (LOCAL / n).stat().st_size != sz)]
    if missing:
        raise RuntimeError(f"{len(missing)} files missing or short, first: {missing[:3]}")
    return {"files": len(files), "shards": len(shards),
            "total_gb": round(total_bytes / 1e9, 2),
            "seconds": round(secs, 1), "gbps": round(gbps, 3)}


def _layers_with(names: list[str], token: str) -> list[int]:
    found: set[int] = set()
    for k in names:
        if token in k:
            m = re.search(r"\.layers\.(\d+)\.", k)
            if m:
                found.add(int(m.group(1)))
    return sorted(found)


def _pattern(k: str) -> str:
    k = re.sub(r"\.layers\.\d+\.", ".layers.{i}.", k)
    k = re.sub(r"\.experts\.\d+\.", ".experts.{e}.", k)
    return re.sub(r"\.blocks\.\d+\.", ".blocks.{b}.", k)


def audit() -> dict[str, Any]:
    from safetensors import safe_open

    cfg_all = json.loads((LOCAL / "config.json").read_text())
    cfg = cfg_all.get("text_config", cfg_all)
    n_layers = cfg.get("num_hidden_layers")
    layer_types = cfg.get("layer_types") or cfg_all.get("layer_types") or []
    n_experts = cfg.get("num_experts")
    top_k = cfg.get("num_experts_per_tok")

    # Headers only: get_slice reads shape and dtype without loading tensor data.
    tensors: list[tuple[str, list[int], str, int]] = []
    for shard in sorted(LOCAL.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                shape = [int(d) for d in sl.get_shape()]
                numel = 1
                for d in shape:
                    numel *= d
                tensors.append((key, shape, sl.get_dtype(), numel))
    if not tensors:
        raise RuntimeError("no safetensors tensors found")

    names = [t[0] for t in tensors]
    total_params = sum(t[3] for t in tensors)
    dtype_gb: dict[str, float] = {}
    for _, _, dt, n in tensors:
        dtype_gb[dt] = dtype_gb.get(dt, 0.0) + n * DTYPE_BYTES.get(dt, 0) / 1e9
    routed = sum(n for k, _, _, n in tensors if ".experts." in k and "shared_expert" not in k)
    vision = sum(n for k, _, _, n in tensors if "visual" in k or "vision" in k)
    mtp = sum(n for k, _, _, n in tensors if "mtp" in k)
    active = None
    if n_experts and top_k:
        active = total_params - routed * (1 - top_k / n_experts)

    agg: dict[str, dict[str, Any]] = {}
    for k, shape, dt, n in tensors:
        p = _pattern(k)
        e = agg.setdefault(p, {"tensors": 0, "params": 0, "dtype": set(), "shape": shape})
        e["tensors"] += 1
        e["params"] += n
        e["dtype"].add(dt)
    patterns = [
        {"pattern": p, "tensors": e["tensors"], "params_M": round(e["params"] / 1e6, 2),
         "dtype": "/".join(sorted(e["dtype"])), "shape": e["shape"]}
        for p, e in sorted(agg.items(), key=lambda kv: -kv[1]["params"])[:60]
    ]

    # Every distinct pattern (not just the 60 largest), chunked under the 32 KiB line cap, so LoRA
    # target lists and frozen sets (ple.*, routers, fused experts, mtp, visual) can be written exactly.
    allp = sorted(agg.items())
    chunk, size, part = [], 0, 0
    for p, e in allp:
        item = [p, e["tensors"], round(e["params"] / 1e6, 3), "/".join(sorted(e["dtype"])), e["shape"]]
        enc = len(json.dumps(item))
        if size + enc > 24_000 and chunk:
            part += 1
            _emit("audit_patterns", {"part": part, "rows": chunk})
            chunk, size = [], 0
        chunk.append(item)
        size += enc
    if chunk:
        part += 1
        _emit("audit_patterns", {"part": part, "rows": chunk})

    full_idx = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    lin_count = sum(1 for t in layer_types if t == "linear_attention")
    body = {
        "tensors": len(tensors),
        "total_params_B": round(total_params / 1e9, 3),
        "active_params_B": round(active / 1e9, 3) if active else None,
        "routed_expert_params_B": round(routed / 1e9, 3),
        "vision_params_B": round(vision / 1e9, 3),
        "mtp_params_B": round(mtp / 1e9, 3),
        "checkpoint_gb_by_dtype": {k: round(v, 2) for k, v in dtype_gb.items()},
        "num_layers": n_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "layer_types_full_attention": full_idx,
        "layer_types_linear_attention_count": lin_count,
        "self_attn_layers_by_name": len(_layers_with(names, "self_attn")),
        "linear_attn_layers_by_name": len(_layers_with(names, "linear_attn")),
        "n_patterns": len(allp),
        "ple_params_B": round(sum(n for k, _, _, n in tensors if ".ple." in k) / 1e9, 3),
        "patterns": patterns,
    }
    with orx.progress(total=1, unit="checks", phase="audit") as run:
        for p in patterns[:20]:  # the view's module table, one row per pattern
            run.row("patterns", pattern=p["pattern"], tensors=p["tensors"])
        run.step(1, total_params_B=body["total_params_B"],
                 active_params_B=body["active_params_B"] or 0.0,
                 n_full_attn=len(full_idx), n_linear_attn=lin_count)
    return body


def vllm_boot() -> dict[str, Any]:
    import torch
    from vllm import LLM

    before = _smi()
    t0 = time.perf_counter()
    llm = LLM(
        model=str(LOCAL),
        tokenizer=str(LOCAL),
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_UTIL,
        enforce_eager=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        # official B200 recipe also sets kv-cache nvfp4 / fp8 indexer; defaults kept for a bf16 smoke
    )
    load_s = time.perf_counter() - t0
    _STATE["llm"] = llm
    after = _smi()
    alloc = torch.cuda.memory_allocated() / 2**30
    gpu_used = float(after.get("used_gib", 0.0))
    with orx.progress(total=1, unit="loads", phase="vllm_boot") as run:
        run.step(1, vllm_load_s=round(load_s, 1), allocated_gib=round(alloc, 2),
                 gpu_used_gib=round(gpu_used, 2))
    return {
        "vllm_load_s": round(load_s, 1),
        "allocated_gib": round(alloc, 2),
        "engine_in_process": alloc > 1.0,
        "gpu_before": before,
        "gpu_after": after,
        "fits_178_4_gib": gpu_used < 178.4,
    }


def completions() -> dict[str, Any]:
    from vllm import SamplingParams

    llm = _STATE["llm"]
    cases = [
        ("arithmetic", "What is 17 * 23? Reply with the number only.", "391"),
        ("capital", "What is the capital of Australia? Reply with one word.", "canberra"),
    ]
    msgs = [[{"role": "user", "content": q}] for _, q, _ in cases]
    sp = SamplingParams(temperature=0.0, max_tokens=256)
    t0 = time.perf_counter()
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    dt = time.perf_counter() - t0

    rows: list[dict[str, Any]] = []
    n_ok = 0
    n_tok = 0
    with orx.progress(total=len(cases), unit="prompts", phase="completions") as run:
        for i, ((tag, _, expect), out) in enumerate(zip(cases, outs), 1):
            comp = out.outputs[0]
            ok = expect in comp.text.lower()
            n_ok += int(ok)
            n_tok += len(comp.token_ids)
            rows.append({"prompt": tag, "correct": int(ok), "tokens": len(comp.token_ids),
                         "finish": comp.finish_reason, "text": comp.text[:240]})
            run.row("completions", prompt=tag, correct=int(ok), tokens=len(comp.token_ids))
            run.step(i)
        tps = n_tok / dt if dt > 0 else 0.0
        run.step(len(cases), live_pass=n_ok, completion_tps=round(tps, 2))
    return {"live_pass": n_ok, "of": len(cases), "seconds": round(dt, 2),
            "completion_tps": round(tps, 2), "rows": rows}


CALIB_MAX_NEW_TOKENS = 512  # Lane 1A used 384 and saw 14-37 truncations
CALIB_GATE = 0.35
STAGE0_SHA = {  # pinned by run 4dea0c27 (Modal) == local build
    "s48/skills.jsonl": "c6b8053195c97a25ab6f309fdb5efd873278c22136fab408d1916c1298f651cc",
    "s100/skills.jsonl": "d2211ea0697cdac4dfda980281d2b76f5e31b7c58b6697a8fd0f8637e7be0cb5",
    "s48/holdout.jsonl": "b8cab5f37b8d5f501f48294a2b716b8d4dcae2dc4ccae5114e22a7a2feb9e271",
    "s100/holdout.jsonl": "04959d4511b94e358846ea3802fe4421f44d62983045802f7f7e9b30c02a1257",
}


def calibrate() -> dict[str, Any]:
    import hashlib
    from collections import defaultdict

    from vllm import SamplingParams

    root = Path(__file__).resolve().parent.parent / "experiments/07_phase4_gigalean/lib"
    sys.path.insert(0, str(root))
    from python_api_suite import STREAMS, build_stream  # noqa: E402
    from suite_scoring import score  # noqa: E402

    groups: dict[str, list[dict[str, Any]]] = {}
    sha_ok = {}
    for name, cfg in STREAMS.items():
        data = build_stream(name, **cfg)
        for key in ("skills", "holdout"):
            blob = "".join(json.dumps(x, sort_keys=True) + "\n" for x in data[key]).encode()
            sha_ok[f"{name}/{key}.jsonl"] = hashlib.sha256(blob).hexdigest() == STAGE0_SHA[f"{name}/{key}.jsonl"]
            groups[f"{name}_{key}"] = data[key]
    if not all(sha_ok.values()):
        raise RuntimeError(f"Stage 0 suite hash mismatch: {sha_ok}")

    llm = _STATE["llm"]
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=CALIB_MAX_NEW_TOKENS)
    out: dict[str, Any] = {"suite_sha_ok": sha_ok, "max_new_tokens": CALIB_MAX_NEW_TOKENS}
    with orx.progress(total=len(groups), unit="splits", phase="calibrate") as run:
        for gi, (gname, skills) in enumerate(groups.items(), 1):
            rendered = []
            for sk in skills:
                msgs = [{"role": "user", "content": sk["prompt"] + "\nReturn ONLY the Python function "
                         "implementation inside a ```python``` code block."}]
                try:
                    rendered.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False))
                except TypeError:
                    rendered.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            t0 = time.perf_counter()
            outs = llm.generate(rendered, sp, use_tqdm=False)
            gen_s = time.perf_counter() - t0
            per: dict[str, float] = {}
            fam: dict[str, list[float]] = defaultdict(list)
            for sk, o in zip(skills, outs):
                v = score(sk["name"], o.outputs[0].text, sk["eval"])
                per[sk["skill_id"]] = v
                fam[sk["family"]].append(v)
            mean = sum(per.values()) / len(per)
            body = {
                "n": len(per), "mean_pass": round(mean, 4), "gate_pass": mean < CALIB_GATE,
                "full_pass": sum(v == 1.0 for v in per.values()),
                "truncated": sum(o.outputs[0].finish_reason == "length" for o in outs),
                "gen_s": round(gen_s, 1),
                "drop_ids": sorted(k for k, v in per.items() if v >= CALIB_GATE),
                "by_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())},
            }
            out[gname] = body
            _emit(f"calibrate_{gname}", body)
            run.row("calibrate", split=gname, mean_pass=body["mean_pass"], full_pass=body["full_pass"],
                    drops=len(body["drop_ids"]))
            run.step(gi, **{f"{gname}_mean_pass": body["mean_pass"]})
    out["all_gates_pass"] = all(out[g]["gate_pass"] for g in groups)
    if not out["all_gates_pass"]:
        raise RuntimeError("base pass@1 >= 0.35 on some split")
    return {k: v for k, v in out.items() if not isinstance(v, dict) or k == "suite_sha_ok"}


def hf_support() -> dict[str, Any]:
    """Can HF transformers (needed for Lane 2 LoRA training) build Qwen4? Isolated so vLLM is untouched."""
    target = Path("/root/tf_main")
    url = "https://github.com/huggingface/transformers/archive/refs/heads/main.zip"
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(target), url]
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, capture_output=True, text=True)
    if rc.returncode:
        rc = subprocess.run(cmd + ["--break-system-packages"], capture_output=True, text=True)
    if rc.returncode:
        raise RuntimeError(f"pip transformers@main failed: {rc.stderr[-600:]}")
    probe = r"""
import json, re, sys, torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM
cfg = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)
tc = getattr(cfg, "text_config", cfg)
with torch.device("meta"):
    try:
        m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    except Exception:
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
pat = {}
for n, mod in m.named_modules():
    if not list(mod.children()):
        k = re.sub(r"\.(\d+)\.", ".{i}.", n)
        pat.setdefault(k, [type(mod).__name__, 0])[1] += 1
params = {}
for n, p in m.named_parameters():
    k = re.sub(r"\.(\d+)\.", ".{i}.", n)
    params.setdefault(k, [list(p.shape), 0])[1] += 1
print(json.dumps({"transformers": transformers.__version__, "model_class": type(m).__name__,
                  "leaf_modules": pat, "params": params}))
"""
    env = dict(os.environ, PYTHONPATH=str(target) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", probe, str(LOCAL)], capture_output=True, text=True, env=env,
                         timeout=600)
    if out.returncode:
        raise RuntimeError(f"meta build failed: {out.stderr[-900:]}")
    res = json.loads(out.stdout.strip().splitlines()[-1])
    leaf = sorted(res["leaf_modules"].items())
    for i in range(0, len(leaf), 120):
        _emit("hf_leaf_modules", {"part": i // 120 + 1, "rows": leaf[i:i + 120]})
    linear = [k for k, (cls, _) in leaf if cls == "Linear"]
    return {"transformers": res["transformers"], "model_class": res["model_class"],
            "n_leaf_patterns": len(leaf), "n_linear_patterns": len(linear),
            "linear_patterns": linear[:200], "n_param_patterns": len(res["params"]),
            "install_s": round(time.perf_counter() - t0, 1)}


def _stage(name: str, fn: Any) -> bool:
    t0 = time.perf_counter()
    try:
        body = fn()
        body["ok"] = True
    except Exception as exc:
        body = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:800]}",
                "trace_tail": traceback.format_exc()[-1500:]}
    body["stage_s"] = round(time.perf_counter() - t0, 2)
    REPORT[name] = body
    _emit(name, body)
    return bool(body["ok"])


def main() -> int:
    t_all = time.perf_counter()
    ok: dict[str, bool] = {}
    ok["env_check"] = _stage("env_check", env_check)
    ok["download"] = ok["env_check"] and _stage("download", download)
    ok["audit"] = ok["download"] and _stage("audit", audit)
    ok["vllm_boot"] = ok["download"] and _stage("vllm_boot", vllm_boot)
    ok["completions"] = ok["vllm_boot"] and _stage("completions", completions)
    ok["calibrate"] = ok["vllm_boot"] and _stage("calibrate", calibrate)
    ok["hf_support"] = ok["download"] and _stage("hf_support", hf_support)
    passed = all(v for k, v in ok.items() if k != "hf_support")  # HF probe is informational
    summary = {"status": "ok" if passed else "failed", "stages": ok,
               "wall_s": round(time.perf_counter() - t_all, 1)}
    print("=== QWEN4_SMOKE_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== QWEN4_SMOKE_JSON_END ===", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
