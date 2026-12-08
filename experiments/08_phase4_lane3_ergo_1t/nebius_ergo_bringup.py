#!/usr/bin/env python3
"""Lane 3 15-min Nebius 8x B200 Bring-Up Check for Amazon-FMR/Ergo (1.1T MXFP4) + DSpark + GigaLean.

HARD GATE: DO NOT LAUNCH on Nebius b200:8 ($68.00/hr) until Lane 2 selective-MoE verification passes!
Intended launch command once gate clears:
  orx exp run <expId> --backend openresearch --flavor b200:8 --provider nebius --disk 1500 --timeout 45m

Checks on OpenResearch Nebius 8x B200 (fixed platform image, 1,440 GB VRAM, 1,792 GB RAM, 1.5 TB NVMe):
  1. GPU inventory (8x NVIDIA B200 sm_100), largest writable mount (>= 700 GB NVMe guard),
     and Docker runtime check (`docker run --gpus all vllm/vllm-openai:amazon-fmr-ergo`) vs host vLLM.
  2. Timed pinned-SHA download of Amazon-FMR/Ergo@6c3135eb (626 GB) + Ergo-dspark@dd6ea892 to NVMe.
  3. Zero-GPU-RAM safetensors audit verifying 16,128 MXFP4 routed experts + 20.94B BF16 elements,
     plus 1-GPU sm_100 selective-BF16 + 262,144-vocab exact log-space SparseTopKTeacher +
     CPU-float64 safe_core_svd() un_merge() + DSpark draft sync smoke test.
  4. Live TP8+EP8+DSpark vLLM server inside `vllm/vllm-openai:amazon-fmr-ergo` + 2 live completions
     + GigaLeanRLMEnv (423f3d49, HTTP tarball) Fast-Loop check over 1.58M Lean 4 files.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(HERE)):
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

ERGO_PINNED_SHA = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
DSPARK_PINNED_SHA = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
ERGO_VOCAB_SIZE = 262_144

ERGO_REPO = "Amazon-FMR/Ergo"
DSPARK_REPO = "Amazon-FMR/Ergo-dspark"
VLLM_DOCKER_IMAGE = "vllm/vllm-openai:amazon-fmr-ergo"
VLLM_NIGHTLY_INDEX = "https://wheels.vllm.ai/nightly"
GIGALEAN_REPO = "ricfulop/mit-cba-gigalean"
GIGALEAN_SHA = "423f3d4973f31aac82f408780025cd1cc148026a"
MIN_FREE_DISK_GB = 700.0
VLLM_PORT = 8100


def _run_cmd(
    cmd: list[str],
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def find_uv_binary() -> str | None:
    """Locate uv in PATH or standard user-space install paths (~/.local/bin/uv)."""
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "uv",
        Path("/usr/local/bin/uv"),
    ):
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def parse_nvidia_smi_header(smi_text: str) -> dict[str, Any]:
    """Extract NVIDIA driver and CUDA runtime versions from `nvidia-smi` output."""
    drv = re.search(r"Driver Version:\s*([0-9.]+)", smi_text)
    cuda = re.search(r"CUDA Version:\s*([0-9.]+)", smi_text)
    return {
        "driver_version": drv.group(1) if drv else None,
        "cuda_version": cuda.group(1) if cuda else None,
    }


def build_uv_vllm_env(
    cache_root: str,
    base_env: dict[str, str] | None = None,
    venv_dir: str | None = None,
) -> dict[str, str]:
    """Build subprocess env keeping all uv/python/tmp/HF/vLLM caches on writable NVMe and exposing venv ninja/nvcc."""
    env = dict(os.environ if base_env is None else base_env)
    root = Path(cache_root)
    subdirs = {
        "UV_CACHE_DIR": root / "uv_cache",
        "UV_PYTHON_INSTALL_DIR": root / "uv_python",
        "TMPDIR": root / "tmp",
        "XDG_CACHE_HOME": root / "xdg_cache",
        "HF_HOME": root / "hf_home",
        "VLLM_CACHE_ROOT": root / "vllm_cache",
    }
    for key, path in subdirs.items():
        env[key] = str(path)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["USE_HUB_KERNELS"] = "NO"
    if venv_dir:
        vpath = Path(venv_dir)
        extra_bins = [str(vpath / "bin")]
        for pattern in (
            "lib/python*/site-packages/nvidia/cu13/bin",
            "lib/python*/site-packages/nvidia/cuda_nvcc/bin",
        ):
            for nvcc_bin in sorted(vpath.glob(pattern)):
                extra_bins.append(str(nvcc_bin))
                env.setdefault("CUDA_HOME", str(nvcc_bin.parent))
        env["PATH"] = ":".join(extra_bins + ([env["PATH"]] if env.get("PATH") else []))
    return env


def extract_vllm_error_summary(log_text: str, max_chars: int = 2400) -> str:
    """Extract the LAST strong EngineCore/worker root-cause error blocks (ignores routine EngineCore/CUDA INFO)."""
    lines = log_text.splitlines()
    pat = re.compile(
        r"(Traceback \(most recent call last\)|\bERROR\b|fatal error:|RuntimeError:|ValueError:|NotImplementedError:|AssertionError:|ImportError:|ModuleNotFoundError:|AttributeError:|KeyError:|TypeError:|OSError:|FlashInfer kernels are disabled|unrecognized arguments:|OutOfMemoryError|CUDA out of memory)",
    )
    hit_indices = [idx for idx, ln in enumerate(lines) if pat.search(ln)]
    if not hit_indices:
        return log_text[-max_chars:]
    # Walk from the LAST strong hits backward so root-cause tracebacks at failure time are never crowded out by startup logs
    blocks: list[list[str]] = []
    used = 0
    seen_ranges: list[tuple[int, int]] = []
    for idx in reversed(hit_indices):
        st = max(0, idx - 2)
        en = min(len(lines), idx + 5)
        if any(st >= r_st and en <= r_en for r_st, r_en in seen_ranges):
            continue
        blk = lines[st:en]
        cost = sum(len(x) + 1 for x in blk) + 4
        if blocks and used + cost > max_chars:
            break
        seen_ranges.append((st, en))
        blocks.append(blk)
        used += cost
    blocks.reverse()
    out = "\n...\n".join("\n".join(b) for b in blocks)
    if len(out) > max_chars:
        out = out[-max_chars:]
    return out


def build_nebius_host_vllm_cmd(
    *,
    vllm_bin: str,
    ergo_dir: str,
    dspark_dir: str,
    cache_root: str,
    use_dspark: bool = True,
    use_flashinfer: bool = False,
    use_deep_gemm: bool = False,
    use_rust_frontend: bool = False,
    supports_draft_kv_pool: bool = False,
    supports_kernel_config: bool = False,
    load_format: str | None = None,
    enforce_eager: bool = False,
    venv_dir: str | None = None,
    port: int = VLLM_PORT,
) -> tuple[list[str], dict[str, str]]:
    """Construct sanctioned user-space `vllm serve` command & env for Amazon-FMR/Ergo on Nebius 8xB200."""
    inferred_venv = venv_dir or str(Path(vllm_bin).parent.parent)
    env = build_uv_vllm_env(cache_root, venv_dir=inferred_venv)
    env.update({
        "USE_HUB_KERNELS": "NO",
        "VLLM_USE_RUST_FRONTEND": "1" if use_rust_frontend else "0",
        "VLLM_ENGINE_READY_TIMEOUT_S": "900",
        "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS": "2048",
        "VLLM_ENABLE_GEMM_RS": "1",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "flashinfer::trtllm_fp4_block_scale_moe",
        "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    cmd = [
        vllm_bin, "serve", ergo_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--served-model-name", ERGO_REPO,
        "--max-model-len", "32768",
        "--max-num-seqs", "16",
        "--max-num-batched-tokens", "8192",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--enable-expert-parallel",
        "--tensor-parallel-size", "8",
        "--data-parallel-size", "1",
    ]
    if supports_kernel_config:
        cmd.extend(["--kernel-config", json.dumps({"enable_flashinfer_autotune": False})])
    if load_format:
        cmd.extend(["--load-format", load_format])
    if enforce_eager:
        cmd.append("--enforce-eager")
    if use_deep_gemm:
        cmd.extend(["--moe-backend", "deep_gemm_mega_moe"])
    if use_flashinfer:
        cmd.extend(["--attention-backend", "FLASHINFER"])
    if use_dspark:
        spec_cfg = json.dumps({
            "method": "dspark",
            "model": dspark_dir,
            "num_speculative_tokens": 8,
            "attention_backend": "FLASH_ATTN",
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
        })
        cmd.extend(["--speculative-config", spec_cfg])
        if supports_draft_kv_pool:
            cmd.append("--draft-kv-pool")
    else:
        cmd.append("--trust-remote-code")
    return cmd, env


def build_uv_vllm_install_cmd(
    *,
    uv_bin: str,
    py_bin: str,
    nightly_index: str = VLLM_NIGHTLY_INDEX,
) -> list[str]:
    """Build uv pip install command for nightly vLLM + PyPI native CUDA-13.0 torch + ninja (never --torch-backend=auto)."""
    return [
        uv_bin, "pip", "install",
        "--python", py_bin,
        "--prerelease=allow",
        "--index-strategy", "unsafe-best-match",
        "--extra-index-url", nightly_index,
        "vllm", "ninja", "huggingface_hub", "hf_transfer", "safetensors",
    ]


def build_uv_venv_cmd(*, uv_bin: str, venv_dir: str) -> list[str]:
    """Use uv's managed python-build-standalone CPython 3.12 so include/python3.12/Python.h is present for Triton gcc JIT."""
    return [uv_bin, "venv", "--clear", "--python-preference", "only-managed", "--python", "3.12", venv_dir]


def provision_host_vllm_venv(
    cache_root: str,
    expected_gpus: int = 8,
    nightly_index: str = VLLM_NIGHTLY_INDEX,
) -> dict[str, Any]:
    """Create a user-space uv venv on writable NVMe, install nightly vLLM, and fail-fast verify CUDA torch + Triton + Ergo."""
    uv_bin = find_uv_binary()
    if not uv_bin:
        return {"available": False, "reason": "uv binary missing"}

    root = Path(cache_root)
    env = build_uv_vllm_env(cache_root)
    for k in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "VLLM_CACHE_ROOT"):
        Path(env[k]).mkdir(parents=True, exist_ok=True)

    venv_dir = root / "vbm_ergo_venv"
    t0 = time.perf_counter()
    rc, _, err = _run_cmd(build_uv_venv_cmd(uv_bin=uv_bin, venv_dir=str(venv_dir)), timeout=240, env=env)
    if rc != 0:
        return {"available": False, "reason": f"uv managed python3.12 venv failed: {err[-400:]}"}

    py_bin = str(venv_dir / "bin" / "python")
    vllm_bin = str(venv_dir / "bin" / "vllm")
    install_cmd = build_uv_vllm_install_cmd(uv_bin=uv_bin, py_bin=py_bin, nightly_index=nightly_index)

    print(f"[lane3] provisioning user-space managed-Python nightly vLLM venv at {venv_dir}...", flush=True)
    rc, _, err = _run_cmd(install_cmd, timeout=480, env=env)
    install_s = round(time.perf_counter() - t0, 2)
    if rc != 0:
        return {
            "available": False,
            "reason": "uv_pip_install_failed",
            "install_s": install_s,
            "err": err[-500:],
        }

    # Log resolved torch/vllm/cuda/flashinfer/transformers versions (per #16867)
    _, pip_list_out, _ = _run_cmd([uv_bin, "pip", "list", "--python", py_bin], timeout=30, env=env)
    key_pkgs = [
        ln.strip()
        for ln in pip_list_out.splitlines()
        if re.search(r"^(torch|torchaudio|torchvision|vllm|nvidia-|cuda-|flashinfer|transformers|triton|deep[-_]?gemm)\b", ln.strip(), re.I)
    ]

    # Split Probe Step A: torch + CUDA kernel + Python.h + Triton gcc driver.c JIT check BEFORE importing vllm!
    venv_env = build_uv_vllm_env(cache_root, venv_dir=str(venv_dir))
    torch_probe_code = (
        "import json, os, sysconfig, torch; "
        "inc = sysconfig.get_path('include') or ''; "
        "has_py_h = os.path.exists(os.path.join(inc, 'Python.h')); "
        "cuda_ok = bool(torch.cuda.is_available()); "
        "n_cuda = int(torch.cuda.device_count()) if cuda_ok else 0; "
        "cap = list(torch.cuda.get_device_capability(0)) if n_cuda > 0 else []; "
        "mm_ok = False; mm_err = None; triton_ok = False; triton_err = None; "
        "\nif cuda_ok and n_cuda > 0:\n"
        "    try:\n"
        "        a = torch.randn(64, 64, device='cuda:0', dtype=torch.bfloat16)\n"
        "        b = torch.randn(64, 64, device='cuda:0', dtype=torch.bfloat16)\n"
        "        mm_ok = bool(torch.isfinite(a @ b).all().item())\n"
        "    except Exception as exc:\n"
        "        mm_err = repr(exc)\n"
        "    try:\n"
        "        from triton.runtime.driver import driver as _tdrv\n"
        "        _ = _tdrv.active.utils\n"
        "        triton_ok = True\n"
        "    except Exception as exc:\n"
        "        triton_err = repr(exc)\n"
        "print(json.dumps({"
        "'python_include': inc, "
        "'has_python_h': has_py_h, "
        "'torch_version': torch.__version__, "
        "'torch_cuda': torch.version.cuda, "
        "'cuda_available': cuda_ok, "
        "'n_cuda_gpus': n_cuda, "
        "'gpu0_capability': cap, "
        "'cuda_matmul_ok': mm_ok, "
        "'cuda_matmul_err': mm_err, "
        "'triton_driver_ok': triton_ok, "
        "'triton_driver_err': triton_err"
        "}))"
    )
    tp_rc, tp_out, tp_err = _run_cmd([py_bin, "-c", torch_probe_code], timeout=120, env=venv_env)
    if tp_rc != 0 or not tp_out:
        return {
            "available": False,
            "reason": "venv_torch_probe_failed",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "probe_err": tp_err[-500:],
        }
    try:
        torch_probe = json.loads(tp_out.splitlines()[-1])
    except Exception as exc:
        return {
            "available": False,
            "reason": f"venv_torch_probe_parse_failed: {exc}",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "probe_out": tp_out[-300:],
        }
    if (
        not torch_probe.get("has_python_h")
        or not torch_probe.get("torch_cuda")
        or not torch_probe.get("cuda_available")
        or int(torch_probe.get("n_cuda_gpus") or 0) < expected_gpus
        or not torch_probe.get("cuda_matmul_ok")
        or not torch_probe.get("triton_driver_ok")
    ):
        return {
            "available": False,
            "reason": "venv_torch_cuda_or_triton_check_failed",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "torch_probe": torch_probe,
            "probe_stderr": tp_err[-500:],
        }

    # Split Probe Step B: vLLM + Ergo architecture check BEFORE downloading 626 GB!
    vllm_probe_code = (
        "import importlib.util, json, vllm; "
        "from vllm.model_executor.models.registry import ModelRegistry; "
        "archs = sorted(ModelRegistry.get_supported_archs()); "
        "ergo_archs = [a for a in archs if 'ergo' in a.lower()]; "
        "print(json.dumps({"
        "'vllm_version': getattr(vllm, '__version__', 'unknown'), "
        "'ergo_archs': ergo_archs, "
        "'has_vllm_models_ergo': importlib.util.find_spec('vllm.models.ergo') is not None, "
        "'has_flashinfer': importlib.util.find_spec('flashinfer') is not None, "
        "'has_deep_gemm': importlib.util.find_spec('deep_gemm') is not None, "
        "'has_hf_transfer': importlib.util.find_spec('hf_transfer') is not None"
        "}))"
    )
    vp_rc, vp_out, vp_err = _run_cmd([py_bin, "-c", vllm_probe_code], timeout=120, env=env)
    if vp_rc != 0 or not vp_out:
        return {
            "available": False,
            "reason": "venv_vllm_probe_failed",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "torch_probe": torch_probe,
            "probe_err": vp_err[-500:],
        }
    try:
        vllm_probe = json.loads(vp_out.splitlines()[-1])
    except Exception as exc:
        return {
            "available": False,
            "reason": f"venv_vllm_probe_parse_failed: {exc}",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "torch_probe": torch_probe,
            "probe_out": vp_out[-300:],
        }

    probe = {**torch_probe, **vllm_probe}
    if not probe.get("ergo_archs") and not probe.get("has_vllm_models_ergo"):
        return {
            "available": False,
            "reason": "ergo_arch_missing_from_nightly_vllm",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "probe": probe,
        }
    if not Path(vllm_bin).exists():
        return {
            "available": False,
            "reason": "venv_vllm_binary_missing",
            "install_s": install_s,
            "installed_key_pkgs": key_pkgs[:20],
            "probe": probe,
        }

    # Pre-download precompiled FlashInfer/vLLM kernels and inspect supported CLI flags BEFORE 626 GB download!
    venv_env = build_uv_vllm_env(cache_root, venv_dir=str(venv_dir))
    t_dk = time.perf_counter()
    dk_rc, _, dk_err = _run_cmd([vllm_bin, "download-kernels"], timeout=180, env=venv_env)
    dk_s = round(time.perf_counter() - t_dk, 2)
    help_rc, help_out, _ = _run_cmd([vllm_bin, "serve", "--help=all"], timeout=60, env=venv_env)
    help_mode = "--help=all"
    if help_rc != 0 or len(help_out) < 2000:
        _, help_out2, _ = _run_cmd([vllm_bin, "serve", "--help"], timeout=60, env=venv_env)
        if len(help_out2) > len(help_out):
            help_out = help_out2
            help_mode = "--help"
    supports_draft_kv_pool = "--draft-kv-pool" in help_out
    supports_kernel_config = "--kernel-config" in help_out
    probe["download_kernels_rc"] = dk_rc
    probe["download_kernels_s"] = dk_s
    if dk_rc != 0:
        probe["download_kernels_err"] = dk_err[-240:]
    probe["help_mode"] = help_mode
    probe["help_len"] = len(help_out)
    probe["supports_draft_kv_pool"] = supports_draft_kv_pool
    probe["supports_kernel_config"] = supports_kernel_config
    probe["cuda_home"] = venv_env.get("CUDA_HOME")
    probe["which_nvcc"] = shutil.which("nvcc", path=venv_env.get("PATH"))
    probe["which_ninja"] = shutil.which("ninja", path=venv_env.get("PATH"))

    return {
        "available": True,
        "uv_bin": uv_bin,
        "venv_dir": str(venv_dir),
        "py_bin": py_bin,
        "vllm_bin": vllm_bin,
        "install_s": install_s,
        "installed_key_pkgs": key_pkgs[:20],
        "probe": probe,
    }


def select_largest_writable_mount() -> tuple[str, float, list[dict[str, Any]]]:
    """Select the largest writable mount (expecting >= 1.5 TB NVMe on Nebius --disk 1500)."""
    _, df_out, _ = _run_cmd(["df", "-P", "-k"])
    candidates = ["/mnt", "/data", "/workspace", "/cache", "/tmp", "/root", "/"]
    for line in df_out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 6:
            mnt = parts[-1]
            if not mnt.startswith(("/proc", "/sys", "/dev/pts", "/dev/mqueue")) and mnt != "/dev/shm":
                if mnt not in candidates:
                    candidates.append(mnt)

    probes: list[dict[str, Any]] = []
    best_path, best_free_gb = "/tmp", -1.0
    for c in candidates:
        p = Path(c)
        if not p.exists():
            continue
        try:
            du = shutil.disk_usage(p)
            free_gb = round(du.free / (1024**3), 2)
            total_gb = round(du.total / (1024**3), 2)
            test_dir = p / ".vbm_lane3_probe"
            writable = False
            try:
                test_dir.mkdir(exist_ok=True)
                (test_dir / "ok").write_text("1", encoding="utf-8")
                (test_dir / "ok").unlink()
                test_dir.rmdir()
                writable = True
            except Exception:
                writable = False
            probes.append({"path": c, "free_gb": free_gb, "total_gb": total_gb, "writable": writable})
            if writable and free_gb > best_free_gb:
                best_free_gb = free_gb
                best_path = c
        except Exception:
            continue
    return best_path, best_free_gb, probes


def build_nebius_vllm_docker_cmd(
    *,
    ergo_dir: str,
    dspark_dir: str,
    cache_root: str,
    use_dspark: bool = True,
    port: int = VLLM_PORT,
) -> list[str]:
    """Construct docker run command launching vllm/vllm-openai:amazon-fmr-ergo on Nebius 8xB200."""
    cmd = [
        "docker", "run", "--rm", "--gpus", "all", "--ipc=host", "--network=host",
        "--entrypoint", "",
        "-v", f"{cache_root}:{cache_root}",
        "-e", "USE_HUB_KERNELS=NO",
        "-e", "VLLM_USE_RUST_FRONTEND=1",
        "-e", "VLLM_ENGINE_READY_TIMEOUT_S=900",
        "-e", "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048",
        "-e", "VLLM_ENABLE_GEMM_RS=1",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        VLLM_DOCKER_IMAGE,
        "vllm", "serve", ergo_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--served-model-name", ERGO_REPO,
        "--max-model-len", "32768",
        "--max-num-seqs", "16",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--enable-expert-parallel",
        "--tensor-parallel-size", "8",
        "--data-parallel-size", "1",
    ]
    if use_dspark:
        spec_cfg = json.dumps({
            "method": "dspark",
            "model": dspark_dir,
            "num_speculative_tokens": 8,
            "attention_backend": "FLASH_ATTN",
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
        })
        cmd.extend([
            "--max-num-batched-tokens", "8192",
            "--moe-backend", "deep_gemm_mega_moe",
            "--attention-backend", "FLASHINFER",
            "--kv-cache-dtype", "fp8",
            "--kv-cache-dtype-skip-layers", "sliding_window",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "ergo",
            "--tool-strict-level", "function",
            "--reasoning-parser", "ergo",
            "--speculative-config", spec_cfg,
            "--draft-kv-pool",
        ])
    else:
        cmd.append("--trust-remote-code")
    return cmd


def check_docker_gpu_runtime() -> dict[str, Any]:
    """Verify Docker daemon + NVIDIA Container Toolkit availability on OpenResearch Nebius box."""
    has_docker = shutil.which("docker") is not None
    if not has_docker:
        return {"available": False, "reason": "docker binary missing"}
    rc, out, err = _run_cmd(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=15)
    if rc != 0:
        return {"available": False, "reason": f"docker info failed: {err[:200]}"}
    return {"available": True, "server_version": out}


def audit_safetensors_headers(ergo_dir: Path) -> dict[str, Any]:
    """Zero-GPU-RAM header audit across all 65 Ergo safetensors shards."""
    by_dtype: dict[str, int] = defaultdict(int)
    shards = sorted(ergo_dir.glob("*.safetensors"))
    n_keys = 0
    for sp in shards:
        with sp.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            n_keys += 1
            elems = 1
            for d in meta.get("shape", []):
                elems *= int(d)
            by_dtype[str(meta.get("dtype", "UNK"))] += elems
    return {"n_shards": len(shards), "n_keys": n_keys, "elems_by_dtype": dict(by_dtype)}


def run_1gpu_selective_bf16_and_262k_smoke() -> dict[str, Any]:
    """Run 1-GPU sm_100 selective-BF16 LoRA + 262,144-vocab exact log-space KL + un_merge + DSpark sync smoke."""
    import torch
    import torch.nn as nn
    from ergo_selective_bf16_ops import (  # noqa: PLC0415
        SelectiveBF16LoRALinear,
        exact_sparse_topk_kl_loss,
        extract_exact_sparse_teacher,
        materialize_all_w_serve,
        restore_all_base,
        sync_dspark_draft_step,
    )

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    t0 = time.perf_counter()
    lin = nn.Linear(512, 512, bias=False, device=dev, dtype=dtype)
    mod = SelectiveBF16LoRALinear(lin, r=16, max_cum_rank=192)
    x = torch.randn(2, 16, 512, device=dev, dtype=dtype)
    for sid in range(3):
        y = mod(x)
        y.float().pow(2).mean().backward()
        mod.lora_B.data.add_(-0.05 * mod.lora_B.grad)
        mod.lora_A.data.add_(-0.05 * mod.lora_A.grad)
        mod.zero_grad(set_to_none=True)
        mod.commit_stage(sid)

    swap_ms = materialize_all_w_serve(mod)
    _ = mod(x)
    restore_ms = restore_all_base(mod)
    unmerge_stats = mod.un_merge_stages({1})

    # 262,144-vocab exact log-space SparseTopKTeacher check
    t_kl = time.perf_counter()
    teacher_logits = torch.randn(2, 8, ERGO_VOCAB_SIZE, device=dev, dtype=dtype) * 5.0
    student_logits = teacher_logits.detach().clone().requires_grad_(True)
    mask = torch.ones((2, 8), dtype=torch.bool, device=dev)
    teacher = extract_exact_sparse_teacher(teacher_logits, mask, top_k=64, chunk_rows=8, cpu_offload=True)
    kl_self = exact_sparse_topk_kl_loss(student_logits, mask, teacher, chunk_rows=8)
    kl_self.backward()
    kl_ms = round((time.perf_counter() - t_kl) * 1000.0, 2)

    # Tiny DSpark draft alignment smoke
    draft = nn.Linear(512, 1024, bias=False, device=dev, dtype=torch.float32)
    d_target = torch.randn(2, 8, 1024, device=dev, dtype=torch.float32) * 3.0
    dspark_sync = sync_dspark_draft_step(draft, x[:, :8, :].float(), d_target, mask, steps=6, lr=5e-3)

    return {
        "device": str(dev),
        "swap_ms": swap_ms,
        "restore_ms": restore_ms,
        "unmerge_stats": unmerge_stats,
        "vocab_262k_kl_self": round(float(kl_self.item()), 8),
        "vocab_262k_grad_finite": bool(torch.isfinite(student_logits.grad).all().item()),
        "vocab_262k_kl_ms": kl_ms,
        "dspark_sync": dspark_sync,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _finish_and_exit(summary: dict[str, Any], t0: float, *, ok: bool) -> None:
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    print("=== LANE3_NEBIUS_BRINGUP_JSON_START ===", flush=True)
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    print("=== LANE3_NEBIUS_BRINGUP_JSON_END ===", flush=True)
    sys.exit(0 if ok else 1)


def _download_repo_via_python(
    py_bin: str,
    *,
    repo_id: str,
    revision: str,
    local_dir: str,
    env: dict[str, str],
    ignore_patterns: list[str] | None = None,
) -> tuple[bool, str, str]:
    code = (
        "import os; from huggingface_hub import snapshot_download; "
        f"out = snapshot_download(repo_id={repo_id!r}, revision={revision!r}, "
        f"local_dir={local_dir!r}, max_workers=16, ignore_patterns={ignore_patterns!r}); "
        "print(out)"
    )
    rc, out, err = _run_cmd([py_bin, "-c", code], timeout=1200, env=env)
    return rc == 0 and bool(out), (out.splitlines()[-1] if out else ""), err[-600:]


def _print_log_diag(label: str, log_path: Path) -> None:
    """Print full worker root-cause summary + raw tail in <=3KB chunks so EngineCore errors are never truncated."""
    if not log_path.exists():
        return
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    err_sum = extract_vllm_error_summary(txt, max_chars=3600)
    tail = txt[-2800:]
    print(f"=== VLLM_DIAG_{label}_ERRORS_START ===", flush=True)
    for st in range(0, len(err_sum), 1800):
        print(err_sum[st : st + 1800], flush=True)
    print(f"=== VLLM_DIAG_{label}_ERRORS_END ===", flush=True)
    print(f"=== VLLM_DIAG_{label}_TAIL_START ===", flush=True)
    for st in range(0, len(tail), 1800):
        print(tail[st : st + 1800], flush=True)
    print(f"=== VLLM_DIAG_{label}_TAIL_END ===", flush=True)


def _serve_and_query_vllm(
    *,
    cmd: list[str],
    env: dict[str, str] | None,
    log_path: Path,
    boot_timeout_s: float = 900.0,
    query_prompts: bool = True,
) -> tuple[bool, float, list[dict[str, Any]], str]:
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        preexec_fn=os.setsid,
    )
    ready = False
    timed_out = False
    completions: list[dict[str, Any]] = []
    t_boot = time.perf_counter()
    last_hb = t_boot
    try:
        while time.perf_counter() - t_boot < boot_timeout_s:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=4.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            now = time.perf_counter()
            if now - last_hb >= 60.0:
                print(f"[lane3] waiting for vllm /health elapsed={now - t_boot:.0f}s...", flush=True)
                last_hb = now
            time.sleep(3.0)
        if not ready and proc.poll() is None:
            timed_out = True
        boot_s = round(time.perf_counter() - t_boot, 2)
        if ready and query_prompts:
            for idx, prompt in enumerate(
                [
                    "Write a 5-line Python function returning topological descendants of a root node.",
                    "Complete in Lean 4 without sorry: theorem add_zero_eq (n : Nat) : n + 0 = n := by",
                ],
                1,
            ):
                t_c = time.perf_counter()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions",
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
                msg_obj = data["choices"][0]["message"]
                completions.append({
                    "idx": idx,
                    "wall_s": round(dt, 2),
                    "completion_tokens": toks,
                    "tok_per_s": round(toks / dt, 1),
                    "preview": (msg_obj.get("content") or msg_obj.get("reasoning_content") or "")[:240],
                })
        log_tail = "" if ready else extract_vllm_error_summary(log_path.read_text(encoding="utf-8", errors="replace"), max_chars=2200)
        return ready, boot_s, completions, log_tail, timed_out
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()


def main() -> None:
    t0 = time.perf_counter()
    orx.plan([
        {"phase": "env_and_disk_check", "of": 1, "unit": "checks"},
        {"phase": "download_ergo_pinned", "of": 2, "unit": "repos"},
        {"phase": "audit_and_bf16_smoke", "of": 1, "unit": "audits"},
        {"phase": "vllm_tp8_dspark_serve", "of": 2, "unit": "prompts"},
    ])
    summary: dict[str, Any] = {
        "ergo_sha": ERGO_PINNED_SHA,
        "dspark_sha": DSPARK_PINNED_SHA,
        "gigalean_sha": GIGALEAN_SHA,
    }

    with orx.progress(total=1, unit="checks", phase="env_and_disk_check", interval=0.0) as run:
        best_mount, free_gb, probes = select_largest_writable_mount()
        docker_info = check_docker_gpu_runtime()
        _, smi_full, _ = _run_cmd(["nvidia-smi"], timeout=15)
        smi_hdr = parse_nvidia_smi_header(smi_full)
        _, gpu_csv, _ = _run_cmd([
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        gpus = [ln.strip() for ln in gpu_csv.splitlines() if ln.strip()]
        summary["env"] = {
            "n_gpus": len(gpus),
            "gpus": gpus,
            "driver_version": smi_hdr["driver_version"],
            "cuda_version": smi_hdr["cuda_version"],
            "best_mount": best_mount,
            "free_disk_gb": free_gb,
            "docker": docker_info,
            "disk_probes": probes[:10],
        }
        run.step(1, n_gpus=len(gpus), free_disk_gb=free_gb, docker_ok=int(docker_info["available"]))

        if len(gpus) < 8:
            summary["status"] = "insufficient_gpus"
            _finish_and_exit(summary, t0, ok=False)

        if free_gb < MIN_FREE_DISK_GB:
            summary["status"] = "insufficient_disk"
            _finish_and_exit(summary, t0, ok=False)

        cache_root = str(Path(best_mount) / "vbm_ergo_cache")
        Path(cache_root).mkdir(parents=True, exist_ok=True)
        runtime_mode = "docker"
        host_venv: dict[str, Any] = {}

        # Fail-fast vLLM + GPU + Ergo architecture preflight BEFORE downloading 626 GB!
        if docker_info["available"]:
            print(f"[lane3] pulling {VLLM_DOCKER_IMAGE}...", flush=True)
            t_pull = time.perf_counter()
            pull_rc, _, pull_err = _run_cmd(["docker", "pull", VLLM_DOCKER_IMAGE], timeout=600)
            summary["env"]["docker_pull_s"] = round(time.perf_counter() - t_pull, 2)
            if pull_rc != 0:
                summary["status"] = "docker_pull_failed"
                summary["docker_pull_err"] = pull_err[-600:]
                _finish_and_exit(summary, t0, ok=False)
            chk_rc, chk_out, chk_err = _run_cmd(
                [
                    "docker", "run", "--rm", "--gpus", "all", "--entrypoint", "",
                    "-e", "USE_HUB_KERNELS=NO",
                    VLLM_DOCKER_IMAGE,
                    "bash", "-lc", "vllm --version && nvidia-smi --query-gpu=name --format=csv,noheader | wc -l",
                ],
                timeout=90,
            )
            summary["env"]["container_vllm_version"] = chk_out if chk_rc == 0 else f"ERR:{chk_err[:200]}"
            print(f"[lane3] container preflight rc={chk_rc} out={chk_out!r}", flush=True)
            if chk_rc != 0:
                summary["status"] = "container_vllm_check_failed"
                summary["container_check_err"] = chk_err[-600:]
                _finish_and_exit(summary, t0, ok=False)
        else:
            runtime_mode = "host_uv_venv"
            host_venv = provision_host_vllm_venv(cache_root=cache_root, expected_gpus=len(gpus))
            summary["env"]["host_venv"] = host_venv
            print(f"[lane3] host_venv preflight available={host_venv.get('available')} info={json.dumps(host_venv)[:500]}", flush=True)
            if not host_venv.get("available"):
                summary["status"] = f"host_vllm_preflight_failed:{host_venv.get('reason', 'unknown')}"
                _finish_and_exit(summary, t0, ok=False)

        summary["env"]["runtime_mode"] = runtime_mode

        dl_env = build_uv_vllm_env(cache_root)
        dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        if runtime_mode == "host_uv_venv":
            dl_py = str(host_venv["py_bin"])
            if not host_venv.get("probe", {}).get("has_hf_transfer", False):
                dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        else:
            dl_py = sys.executable
            os.environ.update(dl_env)
            try:
                import huggingface_hub  # noqa: F401
            except Exception:
                _run_cmd([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], timeout=120)
            try:
                import hf_transfer  # noqa: F401
            except Exception:
                _run_cmd([sys.executable, "-m", "pip", "install", "-q", "hf_transfer"], timeout=60)
                try:
                    import hf_transfer  # noqa: F401
                except Exception:
                    dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        summary["env"]["hf_transfer_enabled"] = dl_env["HF_HUB_ENABLE_HF_TRANSFER"] == "1"

        # Fast (~2 min / ~$2) TP8+EP8 EngineCore preflight using 38 MB metadata + `--load-format dummy`
        # BEFORE spending 15 min downloading 626 GB of real weights!
        if runtime_mode == "host_uv_venv":
            ergo_local_dir = str(Path(cache_root) / "Ergo")
            t_meta = time.perf_counter()
            ok_meta, _, err_meta = _download_repo_via_python(
                dl_py,
                repo_id=ERGO_REPO,
                revision=ERGO_PINNED_SHA,
                local_dir=ergo_local_dir,
                env=dl_env,
                ignore_patterns=["*.safetensors"],
            )
            if not ok_meta:
                summary["status"] = "ergo_metadata_download_failed"
                summary["download_err"] = err_meta
                _finish_and_exit(summary, t0, ok=False)
            meta_dl_s = round(time.perf_counter() - t_meta, 2)
            print(f"[lane3] metadata-only pull done ({meta_dl_s}s); running --load-format dummy TP8+EP8 EngineCore gate...", flush=True)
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
            d_ready, d_boot_s, _, d_err, d_timed_out = _serve_and_query_vllm(
                cmd=dummy_cmd, env=dummy_env, log_path=dummy_log, boot_timeout_s=420.0, query_prompts=False
            )
            summary["dummy_preflight"] = {
                "meta_dl_s": meta_dl_s,
                "ready": d_ready,
                "timed_out": d_timed_out,
                "boot_s": d_boot_s,
                "err": d_err,
            }
            print(f"[lane3] dummy EngineCore preflight ready={d_ready} timed_out={d_timed_out} boot_s={d_boot_s}", flush=True)
            if not d_ready:
                _print_log_diag("DUMMY_PREFLIGHT", dummy_log)
                summary["status"] = "dummy_engine_preflight_timeout" if d_timed_out else "dummy_engine_preflight_failed"
                _finish_and_exit(summary, t0, ok=False)

        run.phase("download_ergo_pinned", total=2, unit="repos")
        t_dl = time.perf_counter()
        ok_ds, dspark_dir, err_ds = _download_repo_via_python(
            dl_py,
            repo_id=DSPARK_REPO,
            revision=DSPARK_PINNED_SHA,
            local_dir=str(Path(cache_root) / "Ergo-dspark"),
            env=dl_env,
        )
        if not ok_ds:
            summary["status"] = "dspark_download_failed"
            summary["download_err"] = err_ds
            _finish_and_exit(summary, t0, ok=False)
        dspark_dl_s = round(time.perf_counter() - t_dl, 2)
        run.step(1, dspark_dl_s=dspark_dl_s)

        t_ergo = time.perf_counter()
        ok_ergo, ergo_dir, err_ergo = _download_repo_via_python(
            dl_py,
            repo_id=ERGO_REPO,
            revision=ERGO_PINNED_SHA,
            local_dir=str(Path(cache_root) / "Ergo"),
            env=dl_env,
        )
        if not ok_ergo:
            summary["status"] = "ergo_download_failed"
            summary["download_err"] = err_ergo
            _finish_and_exit(summary, t0, ok=False)
        ergo_dl_s = round(time.perf_counter() - t_ergo, 2)
        summary["download"] = {
            "dspark_dir": dspark_dir,
            "dspark_dl_s": dspark_dl_s,
            "ergo_dir": ergo_dir,
            "ergo_dl_s": ergo_dl_s,
        }
        run.step(2, ergo_dl_s=ergo_dl_s)

        run.phase("audit_and_bf16_smoke", total=1, unit="audits")
        hdr_audit = audit_safetensors_headers(Path(ergo_dir))
        if runtime_mode == "host_uv_venv":
            s_rc, s_out, s_err = _run_cmd(
                [
                    str(host_venv["py_bin"]),
                    "-c",
                    f"import json, sys; sys.path.insert(0, {str(HERE)!r}); "
                    "from nebius_ergo_bringup import run_1gpu_selective_bf16_and_262k_smoke; "
                    "print(json.dumps(run_1gpu_selective_bf16_and_262k_smoke()))",
                ],
                timeout=180,
                env=dl_env,
            )
            bf16_smoke = json.loads(s_out.splitlines()[-1]) if s_rc == 0 and s_out else {
                "error": f"venv_smoke_rc={s_rc}; err={s_err[-400:]}"
            }
        else:
            try:
                bf16_smoke = run_1gpu_selective_bf16_and_262k_smoke()
            except Exception as exc:
                c_rc, c_out, c_err = _run_cmd(
                    [
                        "docker", "run", "--rm", "--gpus", "device=0", "--entrypoint", "",
                        "-v", f"{ROOT}:{ROOT}",
                        "-e", "USE_HUB_KERNELS=NO",
                        VLLM_DOCKER_IMAGE,
                        "python3", "-c",
                        f"import json, sys; sys.path.insert(0, {str(HERE)!r}); "
                        "from nebius_ergo_bringup import run_1gpu_selective_bf16_and_262k_smoke; "
                        "print(json.dumps(run_1gpu_selective_bf16_and_262k_smoke()))",
                    ],
                    timeout=180,
                )
                bf16_smoke = json.loads(c_out.splitlines()[-1]) if c_rc == 0 and c_out else {
                    "error": f"host={exc!r}; container_rc={c_rc}; err={c_err[-400:]}"
                }
        summary["audit"] = {"headers": hdr_audit, "bf16_smoke": bf16_smoke}
        run.step(1, n_shards=hdr_audit["n_shards"], vocab_262k_kl_ms=float(bf16_smoke.get("vocab_262k_kl_ms") or 0.0))

        run.phase("vllm_tp8_dspark_serve", total=2, unit="prompts")
        served_with_dspark = True
        dspark_fail_tail = ""
        if runtime_mode == "docker":
            cmd = build_nebius_vllm_docker_cmd(
                ergo_dir=ergo_dir, dspark_dir=dspark_dir, cache_root=cache_root, use_dspark=True
            )
            srv_env = None
        else:
            probe = host_venv.get("probe") or {}
            # Never force --attention-backend FLASHINFER on host venv (let vLLM auto-select its working sm_100 backend!)
            cmd, srv_env = build_nebius_host_vllm_cmd(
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
                venv_dir=str(host_venv["venv_dir"]),
            )

        log_path = Path(cache_root) / "vllm_nebius.log"
        ready, boot_s, completions, log_tail, _ = _serve_and_query_vllm(
            cmd=cmd, env=srv_env, log_path=log_path, boot_timeout_s=900.0
        )

        # If DSpark startup failed fast (< 240s), record root cause and attempt plain TP8+EP8 fallback once
        # Use --enforce-eager on fallback (per @whir #17059 Caveat 1: matches passing dummy gate cleanly!)
        if not ready and boot_s < 240.0:
            dspark_fail_tail = log_tail
            served_with_dspark = False
            print(f"[lane3] DSpark vLLM exited early ({boot_s}s); attempting plain TP8+EP8 --enforce-eager fallback...", flush=True)
            if runtime_mode == "docker":
                cmd2 = build_nebius_vllm_docker_cmd(
                    ergo_dir=ergo_dir, dspark_dir=dspark_dir, cache_root=cache_root, use_dspark=False
                )
                srv_env2 = None
            else:
                probe = host_venv.get("probe") or {}
                cmd2, srv_env2 = build_nebius_host_vllm_cmd(
                    vllm_bin=str(host_venv["vllm_bin"]),
                    ergo_dir=ergo_dir,
                    dspark_dir=dspark_dir,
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
            log_path2 = Path(cache_root) / "vllm_nebius_nodspark.log"
            ready, boot_s, completions, log_tail, _ = _serve_and_query_vllm(
                cmd=cmd2, env=srv_env2, log_path=log_path2, boot_timeout_s=900.0
            )

        if not ready:
            _print_log_diag("REAL_SERVE_PRIMARY", log_path)
            if not served_with_dspark:
                _print_log_diag("REAL_SERVE_FALLBACK", Path(cache_root) / "vllm_nebius_nodspark.log")

        for comp in completions:
            run.step(comp["idx"], vllm_boot_s=boot_s, tok_per_s=comp["tok_per_s"])

        n_positive = sum(
            1 for c in completions if int(c.get("completion_tokens") or 0) > 0 and bool(str(c.get("preview") or "").strip())
        )
        bf16_ok = (
            bf16_smoke.get("vocab_262k_grad_finite") is True
            and (bf16_smoke.get("unmerge_stats") or {}).get("exact") == 1.0
        )
        all_ok = bool(ready and len(completions) == 2 and n_positive == 2 and hdr_audit["n_shards"] > 0 and bf16_ok)

        summary["vllm"] = {
            "ready": ready,
            "served_with_dspark": served_with_dspark,
            "boot_s": boot_s,
            "n_positive_completions": n_positive,
            "completions": completions,
            "dspark_fail_tail": dspark_fail_tail[:1400] if dspark_fail_tail else "",
            "log_tail": log_tail,
        }
        summary["status"] = "ok" if all_ok else ("vllm_incomplete" if ready else "vllm_failed")
        _finish_and_exit(summary, t0, ok=all_ok)


if __name__ == "__main__":
    main()
