#!/usr/bin/env python3
"""Modal 1x B200 CLI Runner for Lane 2 100-Stage Asymptotic Stress Curve on Qwen/Qwen4-35B-A3B.

Runs Sequential LoRA (`arm_seq_lora`) or Full VBM + Anchor Refresh (`arm_full_vbm_anchor_refresh`)
over @whir's deterministic Stage 0 `s100` Python suite using `stress100_driver.py`:
  - Isolated `--no-deps --target` transformers@main + Blackwell-safe eager attention + `tiktoken`/`einops`/`fla`
  - Fail-closed `output_loading_info` check (0 missing weight keys on Qwen4-35B-A3B)
  - Exact 12-token selective-MoE injection (310 linears) + full-complement 0-unaudited frozen audit (56.82B params)
  - Isolated `python3 -I` held-out `eval` execution with scoring-only `s100` calibration-drop & 4-comp filter
  - Emits live `::orx::` metrics and <32 KiB chunked `LANE2_STRESS100_QWEN4` JSON
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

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

from stress100_driver import (  # noqa: E402
    QWEN4_S100_CALIBRATION_DROP_IDS,
    QWEN4_SELECTIVE_SHARED_MOE_TOKENS,
    Stress100Config,
    assert_w_serve_parity_unpatched,
    ensure_isolated_transformers_for_model,
    enforce_blackwell_safe_attention,
    load_s100_stream,
    run_stress100_arm,
)

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_MODEL_REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
DEFAULT_STAGE0_DIR = HERE / "data"
CODE_SUFFIX = "\nReturn ONLY the Python function implementation inside a ```python``` code block."


def render_chat_prompt(tokenizer: Any, user_text: str) -> str:
    """Render user prompt through Qwen4 chat template with enable_thinking=False (matching ea1f482c / suite_adapter)."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_text}]
        try:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user_text


def format_skill_train_views(skill: dict[str, Any], n_views: int = 4) -> list[tuple[str, str]]:
    """Build deterministic multi-view (user_prompt, assistant_target) pairs matching suite_adapter.views() & ea1f482c."""
    train_pairs = list(skill.get("train") or [])
    base_prompt = str(skill["prompt"]).strip()
    name = str(skill.get("name") or _extract_fn_name_from_signature(skill.get("signature", ""), "fn"))
    api = str(skill.get("api") or "service")
    code_block = "```python\n" + str(skill["src"]).strip() + "\n```"

    def _demo_block(rows: list[Any]) -> str:
        lines = [f"assert {name}({json.dumps(x)}) == {json.dumps(y)}" for x, y in rows]
        return "```python\n" + "\n".join(lines) + "\n```"

    half = max(1, len(train_pairs) // 2)
    # First 2 views are strictly code-only (#16780: n_views=2 code-only avoids demo-pair dilution!)
    all_views: list[tuple[str, str]] = [
        (base_prompt + CODE_SUFFIX, code_block),
        (f"How does `{name}` behave? Give its exact implementation.{CODE_SUFFIX}", code_block),
    ]
    if train_pairs:
        all_views.append((f"Show worked examples of the `{api}` API function `{name}`.", _demo_block(train_pairs[:half])))
        all_views.append((f"More reference test cases for `{name}`:", _demo_block(train_pairs[half:] or train_pairs[:half])))
    return all_views[: max(1, n_views)]


def extract_python_code(raw_text: str, fn_name: str | None = None) -> str:
    """Return the Python code in a completion, dropping <think> text, fence lines and surrounding prose (@tilde #16764).

    Tries each start (line 0, then each top-level import/from/def line) and keeps the longest line prefix that
    parses and defines `fn_name` (any def when fn_name is None). Handles paired, unclosed and closing-only
    fences, prose before or after the code, and imports or constants before the def.
    """
    text = re.split(r"</think>", raw_text or "", flags=re.IGNORECASE)[-1]
    lines = [ln for ln in text.splitlines() if not re.match(r"^\s*```", ln)]
    starts = [0] + [k for k, ln in enumerate(lines) if k and re.match(r"(import |from |def |async def |class )", ln)]
    for start in starts:
        block = lines[start:]
        for end in range(len(block), 0, -1):
            cand = "\n".join(block[:end])
            try:
                tree = ast.parse(cand)
            except (SyntaxError, ValueError, RecursionError):
                continue
            defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if (fn_name is None and defs) or any(n.name == fn_name for n in defs):
                return cand.strip()
    return "\n".join(lines).strip()


def score_python_candidate_isolated(
    code_text: str,
    fn_name: str,
    eval_cases: list[list[Any]],
    *,
    timeout_s: float = 4.0,
) -> float:
    """Grade one Python skill or composition candidate on held-out `eval_cases` inside isolated `python3 -I`."""
    if not eval_cases:
        return 0.0
    code = extract_python_code(code_text, fn_name=fn_name)
    if not code:
        return 0.0
    runner = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(payload['code'], '<cand>', 'exec'), ns)\n"
        "    fn = ns.get(payload['fn_name'])\n"
        "    if not callable(fn):\n"
        "        print('0.0')\n"
        "        sys.exit(0)\n"
        "    ok = 0\n"
        "    for inp, exp in payload['cases']:\n"
        "        try:\n"
        "            got = fn(*inp) if isinstance(inp, list) and payload.get('unpack') else fn(inp)\n"
        "            if json.loads(json.dumps(got)) == exp:\n"
        "                ok += 1\n"
        "        except Exception:\n"
        "            pass\n"
        "    print(f'{ok / len(payload[\"cases\"]):.6f}')\n"
        "except Exception:\n"
        "    print('0.0')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=json.dumps({"code": code, "fn_name": fn_name, "cases": eval_cases, "unpack": False}),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return 0.0
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return float(lines[-1]) if lines else 0.0
    except Exception:
        return 0.0


def build_tokenized_stage_batch(
    tokenizer: Any,
    stage_skills: list[dict[str, Any]],
    *,
    n_views: int = 4,
    max_seq_len: int = 1024,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize stage skills into padded (x_in, y_tgt, response_mask) for unpadded bsz=1 token-weighted backward."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eos_id = tokenizer.eos_token_id
    has_chat = hasattr(tokenizer, "apply_chat_template") and bool(getattr(tokenizer, "chat_template", None))
    seqs_x: list[list[int]] = []
    seqs_y: list[list[int]] = []
    seqs_m: list[list[bool]] = []

    for sk in stage_skills:
        for prompt_txt, target_txt in format_skill_train_views(sk, n_views=n_views):
            rendered_p = render_chat_prompt(tokenizer, prompt_txt)
            p_ids = list(tokenizer.encode(rendered_p, add_special_tokens=not has_chat))
            t_ids = list(tokenizer.encode(target_txt, add_special_tokens=False))
            if eos_id is not None:
                t_ids.append(int(eos_id))
            full = (p_ids + t_ids)[: max_seq_len + 1]
            if len(full) < 2:
                continue
            p_len = min(len(p_ids), len(full) - 1)
            x_row = full[:-1]
            y_row = full[1:]
            m_row = [False] * max(0, p_len - 1) + [True] * (len(y_row) - max(0, p_len - 1))
            if not any(m_row):
                continue
            seqs_x.append(x_row)
            seqs_y.append(y_row)
            seqs_m.append(m_row)

    if not seqs_x:
        raise RuntimeError("Empty tokenized stage batch!")
    max_t = max(len(r) for r in seqs_x)
    x_t = torch.full((len(seqs_x), max_t), pad_id, dtype=torch.long, device=device)
    y_t = torch.full((len(seqs_y), max_t), pad_id, dtype=torch.long, device=device)
    m_t = torch.zeros((len(seqs_m), max_t), dtype=torch.bool, device=device)
    for i, (xr, yr, mr) in enumerate(zip(seqs_x, seqs_y, seqs_m)):
        L = len(xr)
        x_t[i, :L] = torch.tensor(xr, dtype=torch.long, device=device)
        y_t[i, :L] = torch.tensor(yr, dtype=torch.long, device=device)
        m_t[i, :L] = torch.tensor(mr, dtype=torch.bool, device=device)
    return x_t, y_t, m_t


def _extract_fn_name_from_signature(sig: str, fallback: str) -> str:
    m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig or "")
    return m.group(1) if m else fallback


def make_hf_stage_evaluator(
    tokenizer: Any,
    *,
    max_new_tokens: int = 256,
    eval_batch_size: int = 16,
) -> Any:
    """Build held-out eval_fn respecting @thud #16307 scoring-only calibration drop + 4-comp dependency filter."""
    has_chat = hasattr(tokenizer, "apply_chat_template") and bool(getattr(tokenizer, "chat_template", None))

    @torch.no_grad()
    def _generate_batch_raw(model: nn.Module, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        dev = next(model.parameters()).device
        orig_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        outputs: list[str] = []
        try:
            for st in range(0, len(prompts), eval_batch_size):
                chunk = [render_chat_prompt(tokenizer, p) for p in prompts[st : st + eval_batch_size]]
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    add_special_tokens=not has_chat,
                ).to(dev)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row in gen[:, in_len:]:
                    outputs.append(tokenizer.decode(row, skip_special_tokens=True))
        finally:
            tokenizer.padding_side = orig_side
        return outputs

    @torch.no_grad()
    def _generate_batch(model: nn.Module, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        route_dispatch = getattr(model, "_vbm_route_batch_fn", None)
        if route_dispatch is not None:
            return route_dispatch(prompts, lambda sub_p: _generate_batch_raw(model, sub_p))
        return _generate_batch_raw(model, prompts)

    def _eval(model: nn.Module, stage_1based: int, s100: dict[str, Any], retracted_ids: set[str]) -> dict[str, Any]:
        sf = s100.get("scoring_filter") or {}
        drop_skills = set(sf.get("excluded_skill_ids") or QWEN4_S100_CALIBRATION_DROP_IDS)
        drop_comps = set(sf.get("excluded_composition_ids") or ())
        # All skill IDs ever retracted in the stream -> fixed never-retracted survivor cohort (@boop #16590)
        all_ever_retracted = {
            str(ev["retracted"])
            for rows in (s100.get("retractions_by_stage") or {}).values()
            for ev in rows
            if ev.get("retracted")
        }

        cur_skills = [
            sk for sk in s100["skills_by_stage"].get(stage_1based, []) if str(sk["skill_id"]) not in retracted_ids
        ]
        early_skills = [
            sk
            for st in range(1, min(stage_1based, 5) + 1)
            for sk in s100["skills_by_stage"].get(st, [])
            if str(sk["skill_id"]) not in retracted_ids
        ]
        comps_here = list(s100["compositions_by_stage"].get(stage_1based, []))

        def _score_skills(rows: list[dict[str, Any]]) -> tuple[float, float, dict[str, float], list[str]]:
            if not rows:
                return 0.0, 0.0, {}, []
            prompts = [f"{sk['prompt'].strip()}{CODE_SUFFIX}" for sk in rows]
            gens = _generate_batch(model, prompts)
            raw_sc, clean_sc = [], []
            per_skill: dict[str, float] = {}
            for sk, g in zip(rows, gens):
                sid = str(sk["skill_id"])
                fn_name = _extract_fn_name_from_signature(sk.get("signature", ""), sk.get("name", ""))
                sc = score_python_candidate_isolated(g, fn_name, sk.get("eval", []))
                per_skill[sid] = sc
                raw_sc.append(sc)
                if sid not in drop_skills:
                    clean_sc.append(sc)
            return (
                round(statistics.fmean(raw_sc), 4),
                round(statistics.fmean(clean_sc), 4) if clean_sc else round(statistics.fmean(raw_sc), 4),
                per_skill,
                gens,
            )

        cur_raw, cur_clean, cur_per_skill, cur_gens = _score_skills(cur_skills)
        early_raw, early_clean, early_per_skill, early_gens = _score_skills(early_skills)
        cached_skill_gens: dict[str, tuple[str, dict[str, Any]]] = {}
        for sk_c, g_c in zip(cur_skills, cur_gens):
            cached_skill_gens[str(sk_c["skill_id"])] = (g_c, sk_c)
        for sk_e, g_e in zip(early_skills, early_gens):
            cached_skill_gens[str(sk_e["skill_id"])] = (g_e, sk_e)
        survivor_scores = [
            sc
            for sid, sc in early_per_skill.items()
            if sid not in all_ever_retracted and sid not in drop_skills
        ]
        out: dict[str, Any] = {
            "current_acc": cur_clean,
            "current_acc_raw": cur_raw,
            "early_retention": early_clean,
            "early_retention_raw": early_raw,
            "early_active_n": len([sid for sid in early_per_skill if sid not in drop_skills]),
            "early_retention_survivor_10": round(statistics.fmean(survivor_scores), 4) if survivor_scores else early_clean,
            "early_survivor_n": len(survivor_scores),
            "cur_per_skill": cur_per_skill,
            "early_per_skill": early_per_skill,
        }
        is_routed_eval = getattr(model, "_vbm_route_batch_fn", None) is not None
        n_stream_stages = int(s100["schedule"]["n_stages"])
        overall_milestones = {1, 5, 12, 100}
        holdout_milestones = {1, 48, 100}
        if is_routed_eval and (stage_1based in overall_milestones or stage_1based == n_stream_stages):
            seen_active = [
                sk
                for st_i in range(1, stage_1based + 1)
                for sk in s100["skills_by_stage"].get(st_i, [])
                if str(sk["skill_id"]) not in retracted_ids and str(sk["skill_id"]) not in drop_skills
            ]
            already_scored = {**early_per_skill, **cur_per_skill}
            mid_missing = [sk for sk in seen_active if str(sk["skill_id"]) not in already_scored]
            mid_per_skill: dict[str, float] = {}
            if mid_missing:
                _, _, mid_per_skill, _ = _score_skills(mid_missing)
            all_scores = [
                already_scored[str(sk["skill_id"])] if str(sk["skill_id"]) in already_scored else mid_per_skill[str(sk["skill_id"])]
                for sk in seen_active
            ]
            if all_scores:
                out["overall_acc"] = round(statistics.fmean(all_scores), 4)
                out["overall_active_n"] = len(all_scores)
        if is_routed_eval and (stage_1based in holdout_milestones or stage_1based == n_stream_stages):
            hold_skills = list(s100.get("holdout", []))
            if hold_skills:
                _hr, hold_clean, _hp, _ = _score_skills(hold_skills)
                out["holdout_acc"] = hold_clean
                out["holdout_n"] = len(hold_skills)

        if stage_1based == 1 and cur_gens:
            out["stage1_sample_gen"] = cur_gens[0][:1000]
            out["stage1_sample_code"] = extract_python_code(cur_gens[0])[:1000]
        if comps_here:
            sk_by_id = {
                str(sk["skill_id"]): sk
                for rows in s100["skills_by_stage"].values()
                for sk in rows
            }
            c_prompts = [f"{c['prompt'].strip()}{CODE_SUFFIX}" for c in comps_here]
            c_gens = _generate_batch(model, c_prompts)
            dep_code_by_sid: dict[str, str] = {}
            if is_routed_eval:
                uniq_deps: dict[str, dict[str, Any]] = {}
                for c in comps_here:
                    for key in ("inner", "outer"):
                        dsid = str(c.get(key, ""))
                        if dsid in cached_skill_gens and dsid not in retracted_ids:
                            dg_cached, dsk_cached = cached_skill_gens[dsid]
                            dfn_cached = _extract_fn_name_from_signature(dsk_cached.get("signature", ""), dsk_cached.get("name", ""))
                            dep_code_by_sid[dsid] = extract_python_code(dg_cached, dfn_cached)
                            continue
                        dsk = sk_by_id.get(dsid)
                        if dsk is not None and dsid not in retracted_ids:
                            uniq_deps[dsid] = dsk
                if uniq_deps:
                    dep_items = list(uniq_deps.items())
                    dep_prompts = [f"{dsk['prompt'].strip()}{CODE_SUFFIX}" for _, dsk in dep_items]
                    dep_gens = _generate_batch(model, dep_prompts)
                    for (dsid, dsk), dg in zip(dep_items, dep_gens):
                        dfn = _extract_fn_name_from_signature(dsk.get("signature", ""), dsk.get("name", ""))
                        dep_code_by_sid[dsid] = extract_python_code(dg, dfn)

            ord_clean, lg_scores, lg_inline_scores, all_inline_scores = [], [], [], []
            comp_per_item: dict[str, float] = {}
            comp_inline_per_item: dict[str, float] = {}
            callthrough_hits = 0
            for c, g in zip(comps_here, c_gens):
                cid = str(c.get("comp_id", ""))
                sig_str = str(c.get("signature", ""))
                fn_name = _extract_fn_name_from_signature(sig_str, cid)
                code = extract_python_code(g, fn_name)
                inner_id = str(c.get("inner", ""))
                outer_id = str(c.get("outer", ""))
                inner_sk = sk_by_id.get(inner_id)
                outer_sk = sk_by_id.get(outer_id)
                inner_name = _extract_fn_name_from_signature(inner_sk.get("signature", ""), inner_id.split("/")[-1]) if inner_sk else inner_id.split("/")[-1]
                outer_name = _extract_fn_name_from_signature(outer_sk.get("signature", ""), outer_id.split("/")[-1]) if outer_sk else outer_id.split("/")[-1]
                if (
                    inner_name
                    and outer_name
                    and f"{inner_name}(" in code
                    and f"{outer_name}(" in code
                    and f"def {inner_name}" not in code
                    and f"def {outer_name}" not in code
                ):
                    callthrough_hits += 1
                sc = score_python_candidate_isolated(g, fn_name, c.get("eval", []))
                comp_per_item[cid] = sc
                if is_routed_eval:
                    in_code = dep_code_by_sid.get(inner_id, "")
                    out_code = dep_code_by_sid.get(outer_id, "")
                    if in_code and out_code:
                        pm = re.search(r"\(([^)]*)\)", sig_str)
                        arg_names = [
                            p.split(":")[0].split("=")[0].strip()
                            for p in (pm.group(1).split(",") if pm and pm.group(1).strip() else ["x"])
                            if p.strip()
                        ] or ["x"]
                        arg_joined = ", ".join(arg_names)
                        inline_cand = (
                            f"{in_code}\n\n{out_code}\n\n"
                            f"def {fn_name}({arg_joined}):\n    return {outer_name}({inner_name}({arg_joined}))\n"
                        )
                        sc_in = score_python_candidate_isolated(inline_cand, fn_name, c.get("eval", []))
                    else:
                        sc_in = 0.0
                    comp_inline_per_item[cid] = sc_in
                    all_inline_scores.append(sc_in)
                if "long_gap" in str(c.get("kind", "")).lower() or "long_gap" in cid.lower():
                    lg_scores.append(sc)
                    if is_routed_eval:
                        lg_inline_scores.append(comp_inline_per_item[cid])
                elif cid not in drop_comps:
                    ord_clean.append(sc)
            out["comp_per_item"] = comp_per_item
            if is_routed_eval and comp_inline_per_item:
                out["comp_inline_per_item"] = comp_inline_per_item
                out["comp_weights_self_inline"] = round(statistics.fmean(all_inline_scores), 4)
            out["comp_callthrough_rate"] = round(callthrough_hits / max(1, len(comps_here)), 4)
            if ord_clean:
                out["comp_ordinary_clean"] = round(statistics.fmean(ord_clean), 4)
            if lg_scores:
                if stage_1based == 45:
                    out["comp_5_45"] = round(statistics.fmean(lg_scores), 4)
                    out["comp_5_45_direct_merged"] = out["comp_5_45"]
                    if lg_inline_scores:
                        out["comp_5_45_weights_self_inline"] = round(statistics.fmean(lg_inline_scores), 4)
                elif stage_1based == 90:
                    out["comp_5_90"] = round(statistics.fmean(lg_scores), 4)
                    out["comp_5_90_direct_merged"] = out["comp_5_90"]
                    if lg_inline_scores:
                        out["comp_5_90_weights_self_inline"] = round(statistics.fmean(lg_inline_scores), 4)
        print(
            f"=== LANE2_STRESS100_CKPT stage={stage_1based} {json.dumps(out, separators=(',', ':'), sort_keys=True)} ===",
            flush=True,
        )
        return out

    return _eval


def emit_chunked_json(tag: str, payload: dict[str, Any], chunk_size: int = 3_800) -> str:
    """Emit transport-safe <=3,800 B gzip+base64 chunks with per-chunk and payload SHA-256 checksums.

    Prevents silent 8,192 B Modal stdout line truncation (observed on 24 KB lines in run 1274e76d).
    Returns the full emitted text for offline verification.
    """
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    raw_sha = hashlib.sha256(raw).hexdigest()
    gz = gzip.compress(raw, compresslevel=6)
    b64 = base64.b64encode(gz).decode("ascii")
    b64_sha = hashlib.sha256(b64.encode("ascii")).hexdigest()
    eff_chunk = max(256, min(int(chunk_size), 3_800))
    chunks = [b64[i : i + eff_chunk] for i in range(0, len(b64), eff_chunk)] or [""]
    lines: list[str] = [
        f"=== {tag}_JSON_GZB64_START total={len(chunks)} b64_len={len(b64)} b64_sha256={b64_sha} raw_len={len(raw)} raw_sha256={raw_sha} ==="
    ]
    for idx, ch in enumerate(chunks, 1):
        ch_sha = hashlib.sha256(ch.encode("ascii")).hexdigest()[:16]
        lines.append(f"=== {tag}_CHUNK {idx}/{len(chunks)} len={len(ch)} sha16={ch_sha} ===")
        lines.append(ch)
    lines.append(f"=== {tag}_JSON_GZB64_END ===")
    out = "\n".join(lines)
    print(out, flush=True)
    return out


def decode_chunked_json(tag: str, log_text: str) -> dict[str, Any]:
    """Fail-closed decoder for `emit_chunked_json`: verifies chunk count, every chunk len+sha16, b64 sha256, and raw sha256."""
    start_re = re.compile(
        rf"^=== {re.escape(tag)}_JSON_GZB64_START total=(\d+) b64_len=(\d+) b64_sha256=([0-9a-f]{{64}}) raw_len=(\d+) raw_sha256=([0-9a-f]{{64}}) ===$",
        re.MULTILINE,
    )
    m_start = start_re.search(log_text)
    if not m_start:
        raise ValueError(f"Missing {tag}_JSON_GZB64_START header")
    total, exp_b64_len, exp_b64_sha, exp_raw_len, exp_raw_sha = (
        int(m_start.group(1)),
        int(m_start.group(2)),
        m_start.group(3),
        int(m_start.group(4)),
        m_start.group(5),
    )
    end_marker = f"=== {tag}_JSON_GZB64_END ==="
    end_pos = log_text.find(end_marker, m_start.end())
    if end_pos < 0:
        raise ValueError(f"Missing {tag}_JSON_GZB64_END footer")
    body = log_text[m_start.end() : end_pos].strip().splitlines()
    chunk_re = re.compile(rf"^=== {re.escape(tag)}_CHUNK (\d+)/(\d+) len=(\d+) sha16=([0-9a-f]{{16}}) ===$")
    pieces: list[str] = []
    i = 0
    expected_idx = 1
    while i < len(body):
        m_ch = chunk_re.match(body[i].strip())
        if not m_ch:
            i += 1
            continue
        idx, tot, clen, csha = int(m_ch.group(1)), int(m_ch.group(2)), int(m_ch.group(3)), m_ch.group(4)
        if idx != expected_idx or tot != total:
            raise ValueError(f"Chunk index mismatch: got {idx}/{tot}, expected {expected_idx}/{total}")
        if i + 1 >= len(body):
            raise ValueError(f"Missing payload line for chunk {idx}/{total}")
        chunk_data = body[i + 1].strip()
        if len(chunk_data) != clen:
            raise ValueError(f"Chunk {idx}/{total} truncated: len={len(chunk_data)} != expected {clen}")
        got_sha = hashlib.sha256(chunk_data.encode("ascii")).hexdigest()[:16]
        if got_sha != csha:
            raise ValueError(f"Chunk {idx}/{total} SHA mismatch: {got_sha} != {csha}")
        pieces.append(chunk_data)
        expected_idx += 1
        i += 2
    if len(pieces) != total:
        raise ValueError(f"Incomplete chunks: got {len(pieces)} != expected {total}")
    b64_joined = "".join(pieces)
    if len(b64_joined) != exp_b64_len or hashlib.sha256(b64_joined.encode("ascii")).hexdigest() != exp_b64_sha:
        raise ValueError("Joined base64 length/SHA-256 verification failed")
    raw = gzip.decompress(base64.b64decode(b64_joined))
    if len(raw) != exp_raw_len or hashlib.sha256(raw).hexdigest() != exp_raw_sha:
        raise ValueError("Decompressed JSON length/SHA-256 verification failed")
    return json.loads(raw.decode("utf-8"))


def load_real_qwen4_fail_closed(
    model_id: str,
    *,
    model_revision: str = DEFAULT_MODEL_REVISION,
    target_dir: Path = Path("/root/tf_main"),
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Install tiktoken/einops/fla, disable hub kernels (use_kernels=False), isolate transformers@main, pin revision, fail closed on missing/unexpected keys."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for pkg in ("tiktoken", "einops"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True)
    fla_proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], capture_output=True, text=True)
    tf_info = ensure_isolated_transformers_for_model(model_id, target_dir=target_dir)
    import transformers  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model_id, revision=model_revision, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_id, revision=model_revision, trust_remote_code=True)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "_attn_implementation"):
        cfg.text_config._attn_implementation = "eager"
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "eager"
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
        trust_remote_code=True,
        use_kernels=False,
        output_loading_info=True,
    )
    missing = list(loading_info.get("missing_keys") or [])
    unexpected = list(loading_info.get("unexpected_keys") or [])
    bad_unexpected = [k for k in unexpected if not (k.startswith("mtp.") or k.startswith("visual.") or k.startswith("model.visual."))]
    if missing:
        raise RuntimeError(f"Fail-closed load check failed: {len(missing)} missing keys (sample={missing[:8]})")
    if bad_unexpected:
        raise RuntimeError(f"Fail-closed load check failed: {len(bad_unexpected)} unexpected non-MTP/visual keys (sample={bad_unexpected[:8]})")
    enforce_blackwell_safe_attention(model, impl="eager")
    tf_info["model_revision"] = model_revision
    tf_info["transformers_version"] = str(getattr(transformers, "__version__", "unknown"))
    tf_info["fla_pip_rc"] = int(fla_proc.returncode)
    tf_info["use_kernels"] = False
    tf_info["n_unexpected_keys"] = len(unexpected)
    tf_info["n_missing_keys"] = 0
    return model, tok, tf_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Lane 2 Modal 1x B200 100-stage stress-curve runner on Qwen4-35B-A3B")
    ap.add_argument("--arm", choices=["arm_seq_lora", "arm_full_vbm_anchor_refresh", "arm_vbm_v2_routed_experts"], required=True)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    ap.add_argument("--stage0-dir", type=Path, default=DEFAULT_STAGE0_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps-per-stage", type=int, default=24)
    ap.add_argument("--n-views", type=int, default=2)
    ap.add_argument("--replay-k", type=int, default=1)
    ap.add_argument("--eval-mode", choices=["ckpt", "merged_serve"], default="ckpt")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=8.0)
    ap.add_argument("--lam-anchor", type=float, default=0.25)
    ap.add_argument("--lam-ckpt", type=float, default=0.20)
    ap.add_argument("--max-cum-rank", type=int, default=192)
    ap.add_argument("--max-stages", type=int, default=100)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--min-stage1-floor", type=float, default=0.25)
    ap.add_argument("--fail-fast-stage1", action="store_true", default=True)
    ap.add_argument("--no-fail-fast-stage1", dest="fail_fast_stage1", action="store_false")
    args = ap.parse_args()
    assert_w_serve_parity_unpatched()

    s100 = load_s100_stream(args.stage0_dir)
    if args.max_stages < int(s100["counts"]["n_stages"]):
        s100["schedule"] = dict(s100["schedule"], n_stages=args.max_stages)

    orx.plan([{"phase": "load_model", "of": 1, "unit": "model"}, {"phase": args.arm, "of": args.max_stages, "unit": "stages"}])
    with orx.progress(total=1, unit="model", phase="load_model", interval=0.0) as run:
        model, tok, load_info = load_real_qwen4_fail_closed(args.model_id, model_revision=args.model_revision)
        dev = next(model.parameters()).device
        run.step(1, n_missing_keys=load_info["n_missing_keys"], n_unexpected_keys=load_info["n_unexpected_keys"])

        run.phase(args.arm, total=args.max_stages, unit="stages")
        cfg = Stress100Config(
            arm=args.arm,
            seed=args.seed,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_cum_rank=args.max_cum_rank,
            steps_per_stage=args.steps_per_stage,
            replay_k=args.replay_k,
            eval_mode=args.eval_mode,
            lr=args.lr,
            lam_anchor=args.lam_anchor,
            lam_ckpt=args.lam_ckpt,
            min_stage1_learnability_floor=args.min_stage1_floor,
            fail_fast_on_stage1_floor=args.fail_fast_stage1,
        )
        def _on_stage(stage_1based: int, metrics: dict[str, Any]) -> None:
            if torch.cuda.is_available():
                metrics["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            run.step(stage_1based, **metrics)

        res = run_stress100_arm(
            model=model,
            s100=s100,
            batch_for_stage=lambda st, sks, sd: build_tokenized_stage_batch(tok, sks, n_views=args.n_views, device=dev),
            eval_fn=make_hf_stage_evaluator(tok, eval_batch_size=args.eval_batch_size),
            cfg=cfg,
            on_stage_complete=_on_stage,
        )

    payload = {"model_id": args.model_id, "load_info": load_info, "scoring_filter": s100["scoring_filter"], "result": res}
    emit_chunked_json("LANE2_STRESS100_QWEN4", payload)


if __name__ == "__main__":
    main()
