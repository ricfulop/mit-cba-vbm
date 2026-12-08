"""Deterministic 3-Pillar General-Retention Panel (GSM8K-300, MMLU-240, MBPP-60) & Paired Bootstrap G_ret.

Provides:
  - Seed-pinned sampling of GSM8K (openai/gsm8k), MMLU (cais/mmlu, 12 subjects x 20), and
    MBPP sanitized (google-research-datasets/mbpp) with SHA-256 manifest fingerprint.
  - Strict answer extractors & isolated subprocess Python sandbox for MBPP executable pass@1.
  - Matched 10,000-draw paired bootstrap G_ret = arm_acc / base_acc (kept/lost/gained + 95% CI).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"

MMLU_SUBJECTS_12: tuple[str, ...] = (
    "abstract_algebra",
    "college_computer_science",
    "college_mathematics",
    "college_physics",
    "computer_security",
    "econometrics",
    "formal_logic",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_macroeconomics",
    "machine_learning",
    "professional_law",
)

_GSM8K_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_MMLU_LETTER_RE = re.compile(r"(?:answer\s*(?:is|:)\s*|^\s*)\(?([A-D])\)?\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_gsm8k_gold(answer_field: str) -> str:
    if "####" in answer_field:
        tail = answer_field.split("####")[-1].strip()
    else:
        tail = answer_field.strip()
    m = _GSM8K_NUM_RE.findall(tail)
    return m[-1].replace(",", "") if m else tail


def extract_gsm8k_pred(text: str) -> str:
    s = text.strip()
    if "####" in s:
        tail = s.split("####")[-1]
        m = _GSM8K_NUM_RE.findall(tail)
        if m:
            return m[-1].replace(",", "")
    for pat in (
        r"(?:final\s+answer|the\s+answer\s+is|answer)\s*[:=]?\s*\$?(-?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?(-?\d[\d,]*(?:\.\d+)?)\s*\}",
    ):
        matches = re.findall(pat, s, re.IGNORECASE)
        if matches:
            return matches[-1].replace(",", "")
    all_nums = _GSM8K_NUM_RE.findall(s)
    return all_nums[-1].replace(",", "") if all_nums else ""


def score_gsm8k(pred_text: str, gold_num: str) -> bool:
    pred = extract_gsm8k_pred(pred_text)
    if not pred:
        return False
    try:
        return abs(float(pred) - float(gold_num)) <= 1e-6
    except ValueError:
        return pred == gold_num


def extract_mmlu_letter(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    if len(s) >= 1 and s[0].upper() in ("A", "B", "C", "D") and (len(s) == 1 or s[1] in ".): \n"):
        return s[0].upper()
    m = _MMLU_LETTER_RE.search(s)
    if m:
        return m.group(1).upper()
    tail_letters = re.findall(r"\b([A-D])\b", s[-80:])
    return tail_letters[-1].upper() if tail_letters else ""


def extract_python_code(text: str) -> str:
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        return blocks[0].strip()
    return text.strip()


def _limit_child_resources() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    except Exception:
        pass


def score_mbpp_isolated(
    completion_text: str,
    test_list: list[str],
    test_imports: list[str],
    *,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Execute MBPP candidate + assertions inside an isolated subprocess."""
    code = extract_python_code(completion_text)
    if not code:
        return False, "empty"
    if len(code.encode("utf-8")) > 32768:
        return False, "source_limit"

    script = (
        "\n".join(test_imports)
        + "\n"
        + code
        + "\n\n"
        + "\n".join(t.strip() for t in test_list if t.strip())
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="mbpp_iso_") as tmpdir:
        prog_path = Path(tmpdir) / "run_case.py"
        prog_path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(prog_path)],
                cwd=tmpdir,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limit_child_resources,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"runner_error:{type(exc).__name__}"
        if proc.returncode == 0:
            return True, "pass"
        err_tail = (proc.stderr or "").strip().splitlines()
        reason = err_tail[-1][:80] if err_tail else f"exit_{proc.returncode}"
        return False, reason


def load_retention_panel(
    *,
    gsm8k_n: int = 300,
    mmlu_n: int = 240,
    mbpp_n: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically sample GSM8K, MMLU (12 subjects), and MBPP sanitized test panels."""
    from datasets import load_dataset

    rng = random.Random(seed)

    # 1. GSM8K test (pinned 40-char HF revision)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION)
    gsm_idxs = list(range(len(ds_gsm)))
    rng.shuffle(gsm_idxs)
    gsm_items = []
    for idx in gsm_idxs[:gsm8k_n]:
        row = ds_gsm[idx]
        q = str(row["question"]).strip()
        gold = extract_gsm8k_gold(str(row["answer"]))
        prompt = (
            f"Solve the following grade-school math problem step by step. "
            f"End your response with `#### <number>` containing only the final numeric answer.\n\n"
            f"Question: {q}"
        )
        gsm_items.append({"id": f"gsm8k:{idx}", "prompt": prompt, "gold": gold})

    # 2. MMLU test (stratified evenly across 12 subjects, pinned 40-char HF revision)
    per_subj = max(1, mmlu_n // len(MMLU_SUBJECTS_12))
    mmlu_items = []
    letters = ("A", "B", "C", "D")
    for subj in MMLU_SUBJECTS_12:
        ds_m = load_dataset("cais/mmlu", subj, split="test", revision=MMLU_REVISION)
        m_idxs = list(range(len(ds_m)))
        rng.shuffle(m_idxs)
        for idx in m_idxs[:per_subj]:
            row = ds_m[idx]
            choices = list(row["choices"])
            gold = letters[int(row["answer"])]
            choice_str = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(4))
            prompt = (
                f"Answer the following multiple-choice question on {subj.replace('_', ' ')}. "
                f"Reply with ONLY the single letter A, B, C, or D.\n\n"
                f"Question: {row['question']}\n{choice_str}\n\nAnswer:"
            )
            mmlu_items.append({
                "id": f"mmlu:{subj}:{idx}",
                "subject": subj,
                "prompt": prompt,
                "gold": gold,
            })

    # 3. MBPP sanitized test (pinned 40-char HF revision)
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test", revision=MBPP_REVISION)
    mbpp_idxs = list(range(len(ds_mbpp)))
    rng.shuffle(mbpp_idxs)
    mbpp_items = []
    for idx in mbpp_idxs[:mbpp_n]:
        row = ds_mbpp[idx]
        tests = [str(t) for t in row["test_list"]]
        imports = [str(x) for x in (row.get("test_imports") or [])]
        prompt = (
            "Write a Python function to solve the following task. "
            "Return ONLY the Python code inside a ```python``` block so it passes the given unit tests.\n\n"
            f"Task: {row['prompt']}\n"
            f"Example test: {tests[0] if tests else ''}"
        )
        mbpp_items.append({
            "id": f"mbpp:{row.get('task_id', idx)}",
            "prompt": prompt,
            "test_list": tests,
            "test_imports": imports,
        })

    manifest_key = {
        "seed": seed,
        "revisions": {
            "openai/gsm8k": GSM8K_REVISION,
            "cais/mmlu": MMLU_REVISION,
            "google-research-datasets/mbpp": MBPP_REVISION,
        },
        "gsm8k_ids": [x["id"] for x in gsm_items],
        "mmlu_ids": [x["id"] for x in mmlu_items],
        "mbpp_ids": [x["id"] for x in mbpp_items],
    }
    panel_sha256 = hashlib.sha256(json.dumps(manifest_key, sort_keys=True).encode("utf-8")).hexdigest()
    from pathlib import Path
    module_src_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    content_key = {
        "panel_sha256": panel_sha256,
        "retention_panel_py_sha256": module_src_sha256,
        "gsm8k": gsm_items,
        "mmlu": mmlu_items,
        "mbpp": mbpp_items,
    }
    content_sha256 = hashlib.sha256(json.dumps(content_key, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "seed": seed,
        "revisions": manifest_key["revisions"],
        "panel_sha256": panel_sha256,
        "content_sha256": content_sha256,
        "retention_panel_py_sha256": module_src_sha256,
        "gsm8k": gsm_items,
        "mmlu": mmlu_items,
        "mbpp": mbpp_items,
    }


def pair_retention_against_base(
    base_doc: dict[str, Any],
    *,
    arm_panel_sha256: str,
    gsm8k_bits: list[int],
    mmlu_bits: list[int],
    mbpp_bits: list[int],
    n_draws: int = 10000,
) -> dict[str, Any]:
    """Fail-closed paired retention bootstrap requiring exact panel_sha256 match."""
    res_root = base_doc.get("result", base_doc)
    base_panel_sha = (res_root.get("panel") or {}).get("panel_sha256") or res_root.get("panel_sha256")
    if not base_panel_sha or base_panel_sha != arm_panel_sha256:
        raise ValueError(
            f"Retention panel_sha256 mismatch: base={base_panel_sha!r} != arm={arm_panel_sha256!r}"
        )
    paired: dict[str, Any] = {}
    for key, arm_b in (("gsm8k", gsm8k_bits), ("mmlu", mmlu_bits), ("mbpp", mbpp_bits)):
        b_str = (res_root.get(key) or {}).get("bits")
        if not isinstance(b_str, str) or not b_str or len(b_str) != len(arm_b):
            raise ValueError(
                f"Base bitstring missing or length mismatch for {key}: base={len(b_str) if isinstance(b_str, str) else 0} arm={len(arm_b)}"
            )
        if any(c not in ("0", "1") for c in b_str):
            raise ValueError(f"Base bitstring for {key} contains non-binary character(s); expected only '0'/'1'")
        if any(v not in (0, 1) for v in arm_b):
            raise ValueError(f"Arm bits for {key} contain non-binary value(s); expected only 0/1")
        paired[f"paired_{key}"] = paired_bootstrap_g_ret([int(c) for c in b_str], arm_b, n_draws=n_draws)
    return paired


def paired_bootstrap_g_ret(
    base_bits: list[int],
    arm_bits: list[int],
    *,
    n_draws: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Matched paired bootstrap ratio G_ret = mean(arm) / mean(base) with kept/lost/gained counts."""
    n = len(base_bits)
    if n == 0 or n != len(arm_bits):
        raise ValueError(f"Mismatched bit lengths: base={len(base_bits)} arm={len(arm_bits)}")
    base_sum = sum(base_bits)
    arm_sum = sum(arm_bits)
    kept = sum(1 for b, a in zip(base_bits, arm_bits, strict=True) if b == 1 and a == 1)
    lost = sum(1 for b, a in zip(base_bits, arm_bits, strict=True) if b == 1 and a == 0)
    gained = sum(1 for b, a in zip(base_bits, arm_bits, strict=True) if b == 0 and a == 1)
    point = (arm_sum / base_sum) if base_sum > 0 else 1.0

    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_draws):
        b_s = 0
        a_s = 0
        for _i in range(n):
            idx = rng.randrange(n)
            b_s += base_bits[idx]
            a_s += arm_bits[idx]
        if b_s > 0:
            ratios.append(a_s / b_s)
    ratios.sort()
    lo = ratios[int(0.025 * len(ratios))] if ratios else point
    hi = ratios[min(len(ratios) - 1, int(0.975 * len(ratios)))] if ratios else point
    return {
        "n": n,
        "base_acc": round(base_sum / n, 4),
        "arm_acc": round(arm_sum / n, 4),
        "g_ret": round(point, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "kept": kept,
        "lost": lost,
        "gained": gained,
    }
