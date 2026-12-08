"""Eval-disjoint general-capability calibration pairs for decoupled VBM v2 KL anchoring."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from clm.retention_panel import (
    GSM8K_REVISION,
    MBPP_REVISION,
    MMLU_REVISION,
    MMLU_SUBJECTS_12,
)


def load_disjoint_general_anchor_pairs(
    retention_panel: dict[str, Any] | None = None,
    *,
    seed: int = 42,
    gsm8k_n: int = 6,
    mmlu_n: int = 6,
    mbpp_n: int = 4,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Load fixed, strictly eval-disjoint GSM8K-train, MMLU-validation, and MBPP-train pairs."""
    from datasets import load_dataset

    rng = random.Random(int(seed) + 9011)

    eval_gsm_text = "\n".join(str(x.get("prompt", "")) for x in (retention_panel or {}).get("gsm8k", []))
    eval_mmlu_text = "\n".join(str(x.get("prompt", "")) for x in (retention_panel or {}).get("mmlu", []))
    eval_mbpp_text = "\n".join(str(x.get("prompt", "")) for x in (retention_panel or {}).get("mbpp", []))
    eval_mbpp_ids = {
        str(x["id"]) for x in (retention_panel or {}).get("mbpp", []) if x.get("id") is not None
    }

    skipped_overlap_count = 0
    pairs: list[tuple[str, str]] = []
    selected_audit_rows: list[tuple[str, str, str | None]] = []
    letters = ("A", "B", "C", "D")

    if gsm8k_n > 0:
        ds_gsm = list(load_dataset("openai/gsm8k", "main", split="train", revision=GSM8K_REVISION))
        idxs = list(range(len(ds_gsm)))
        rng.shuffle(idxs)
        picked_gsm: list[tuple[str, str]] = []
        for idx in idxs:
            row = ds_gsm[idx]
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            if not q or not a:
                continue
            if eval_gsm_text and q in eval_gsm_text:
                skipped_overlap_count += 1
                continue
            prompt = (
                "Solve the following grade-school math problem step by step. "
                "End your response with `#### <number>` containing only the final numeric answer.\n\n"
                f"Question: {q}"
            )
            picked_gsm.append((prompt, a))
            selected_audit_rows.append(("gsm8k", q, None))
            if len(picked_gsm) >= gsm8k_n:
                break
        if len(picked_gsm) != gsm8k_n:
            raise RuntimeError(f"Requested {gsm8k_n} disjoint GSM8K train anchor items, got {len(picked_gsm)}")
        pairs.extend(picked_gsm)

    if mmlu_n > 0:
        subjects = list(MMLU_SUBJECTS_12)
        rng.shuffle(subjects)
        picked_mmlu: list[tuple[str, str]] = []
        per_subj_rows: dict[str, list[dict[str, Any]]] = {}
        for pos in range(mmlu_n):
            subj = subjects[pos % len(subjects)]
            if subj not in per_subj_rows:
                rows = list(load_dataset("cais/mmlu", subj, split="validation", revision=MMLU_REVISION))
                rng.shuffle(rows)
                per_subj_rows[subj] = rows
            chosen_pair: tuple[str, str] | None = None
            chosen_q = ""
            while per_subj_rows[subj]:
                row = per_subj_rows[subj].pop(0)
                q = str(row.get("question", "")).strip()
                choices = list(row.get("choices", []))
                ans_idx = int(row.get("answer", -1))
                if not q or len(choices) != 4 or not (0 <= ans_idx < 4):
                    continue
                if eval_mmlu_text and q in eval_mmlu_text:
                    skipped_overlap_count += 1
                    continue
                gold = letters[ans_idx]
                choice_str = "\n".join(f"{letters[j]}. {choices[j]}" for j in range(4))
                prompt = (
                    f"Answer the following multiple-choice question on {subj.replace('_', ' ')}. "
                    f"Reply with ONLY the single letter A, B, C, or D.\n\n"
                    f"Question: {q}\n{choice_str}\n\nAnswer:"
                )
                chosen_pair = (prompt, gold)
                chosen_q = q
                break
            if chosen_pair is None:
                raise RuntimeError(f"Could not find disjoint MMLU validation item for subject={subj}")
            picked_mmlu.append(chosen_pair)
            selected_audit_rows.append(("mmlu", chosen_q, None))
        pairs.extend(picked_mmlu)

    if mbpp_n > 0:
        ds_mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train", revision=MBPP_REVISION))
        idxs = list(range(len(ds_mbpp)))
        rng.shuffle(idxs)
        picked_mbpp: list[tuple[str, str]] = []
        for idx in idxs:
            row = ds_mbpp[idx]
            tid = row.get("task_id")
            mbpp_id = f"mbpp:{tid if tid is not None else idx}"
            desc = str(row.get("prompt") or row.get("text") or "").strip()
            code = str(row.get("code", "")).strip()
            tests = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
            if not desc or not code:
                continue
            if tid is not None and mbpp_id in eval_mbpp_ids:
                skipped_overlap_count += 1
                continue
            if eval_mbpp_text and desc in eval_mbpp_text:
                skipped_overlap_count += 1
                continue
            prompt = (
                "Write a Python function to solve the following task. "
                "Return ONLY the Python code inside a ```python``` block so it passes the given unit tests.\n\n"
                f"Task: {desc}\n"
                f"Example test: {tests[0] if tests else ''}"
            )
            picked_mbpp.append((prompt, f"```python\n{code}\n```"))
            selected_audit_rows.append(("mbpp", desc, mbpp_id))
            if len(picked_mbpp) >= mbpp_n:
                break
        if len(picked_mbpp) != mbpp_n:
            raise RuntimeError(f"Requested {mbpp_n} disjoint MBPP train anchor items, got {len(picked_mbpp)}")
        pairs.extend(picked_mbpp)

    # Final fail-closed overlap check exclusively over the actually selected pairs
    final_overlap_count = 0
    for kind, key_text, mbpp_id in selected_audit_rows:
        if kind == "gsm8k" and eval_gsm_text and key_text in eval_gsm_text:
            final_overlap_count += 1
        elif kind == "mmlu" and eval_mmlu_text and key_text in eval_mmlu_text:
            final_overlap_count += 1
        elif kind == "mbpp":
            if (mbpp_id is not None and mbpp_id in eval_mbpp_ids) or (eval_mbpp_text and key_text in eval_mbpp_text):
                final_overlap_count += 1
    if final_overlap_count != 0:
        raise AssertionError(
            f"Final selected general anchor leaked {final_overlap_count} overlapping items against retention_panel"
        )

    anchor_sha = hashlib.sha256(
        json.dumps([list(p) for p in pairs], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    meta: dict[str, Any] = {
        "seed": int(seed),
        "n_total": len(pairs),
        "counts": {"gsm8k_train": gsm8k_n, "mmlu_validation": mmlu_n, "mbpp_sanitized_train": mbpp_n},
        "revisions": {
            "gsm8k": GSM8K_REVISION,
            "mmlu": MMLU_REVISION,
            "mbpp": MBPP_REVISION,
        },
        "overlap_checked": retention_panel is not None,
        "skipped_overlap_count": skipped_overlap_count,
        "overlap_count": final_overlap_count,
        "general_anchor_sha256": anchor_sha,
    }
    return pairs, meta
