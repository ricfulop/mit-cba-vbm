"""Modal L40S Runner for Lane 1: Closed-Loop Fast<->Slow CLM (Arm A Frozen-Library vs Arm C Full Closed-Loop).

Runs Qwen/Qwen2.5-Coder-3B-Instruct on Modal L40S:
  - Arm A (frozen_library): base frozen weights + verifier-gated SQLiteBlockStore library fallback.
  - Arm C (closed_loop_dual_cap384_unmerge): live per-window direct-first + SQLite verified library
    fallback fast-loop solver -> real Ed25519 ssh-keygen ReceiptStore + SQLiteBlockStore + W_inc=1
    quarantine + bridge.arm_hooks() (active_ids row_filter + stage_rows_fn + 2-arg delayed-cascade
    retract_fn) + lossless fp32 bank (fold_every=0, max_cum_rank=384 >= n_stages * lora_r, avoiding
    533a7abe's bf16 fold6 G_ret drop) + exact weight-space un_merge_all() retraction (default:
    immediate pre-replay causal retraction of Stage 2 at Stage 2 before primitive 3 appears elsewhere,
    scoped explicitly to exact removal of logged Delta W of every stage that sampled a revoked row).
  - Reports held multi-turn direct execution accuracy (S_held), library/REPL call reduction,
    real measured wall-clock speedup (zero synthetic latency formulas), per-window online fast-loop
    trajectory, retracted-stage causal drop & exact_all, retained BWT, matched 10,000-draw
    eval-paired 3-pillar GSM8K/MMLU/MBPP G_ret (clm/retention_stats.py) + base/arm truncation
    counts, and full safety/Ed25519 cryptographic audit counters to stdout JSON.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

from vbm.lane_a.modal_brotli import ensure_brotli_httpx2_compat

COUPLED_HF_SPECS: dict[str, str] = {
    "transformers": "transformers==4.57.3",
    "datasets": "datasets==5.0.1",
    "huggingface_hub": "huggingface-hub==0.36.2",
}

REQUIRED_PACKAGES = (
    ("accelerate", "accelerate>=0.34.0"),
    ("safetensors", "safetensors>=0.4.3"),
    ("pytest", "pytest>=8.0.0"),
    ("sympy", "sympy>=1.13.0"),
    ("networkx", "networkx>=3.2"),
    ("scipy", "scipy>=1.11.0"),
    ("z3", "z3-solver>=4.13.0"),
    ("wasmtime", "wasmtime==51.0.0"),
    ("wasi_python", "wasi-python[run]==0.1.7"),
)


def ensure_dependencies() -> list[str]:
    """Install/pin compatible HF dependencies together, openssh-client (Ed25519), and Brotli compat."""
    install_specs: list[str] = []
    need_hf_pin = False
    for mod, spec in COUPLED_HF_SPECS.items():
        pkg_name, req_ver = spec.split("==", 1)
        try:
            cur_ver = importlib.metadata.version(pkg_name)
        except Exception:
            cur_ver = None
        if cur_ver != req_ver or importlib.util.find_spec(mod) is None:
            need_hf_pin = True
            break
    if need_hf_pin:
        install_specs.extend(COUPLED_HF_SPECS.values())

    for mod, spec in REQUIRED_PACKAGES:
        if importlib.util.find_spec(mod) is None:
            install_specs.append(spec)

    need_jinja = False
    try:
        ver_parts = tuple(int(p) for p in importlib.metadata.version("jinja2").split(".")[:3])
        need_jinja = ver_parts < (3, 1, 6)
    except Exception:
        need_jinja = True
    if need_jinja:
        install_specs.append("jinja2>=3.1.6")

    if install_specs:
        print(f"Installing/pinning packages together: {install_specs}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", *install_specs]
        )

    os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
    os.environ["USE_KERNELS"] = "0"
    if shutil.which("gcc") is None and shutil.which("cc") is None and importlib.util.find_spec("kernels") is not None:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "kernels"], check=False)

    brotli_status = ensure_brotli_httpx2_compat()
    print(f"MODAL_BROTLI {brotli_status}", flush=True)

    # Fail-fast HF import verification before guardrails (prevents Hub/Transformers resolver drift)
    import datasets
    import huggingface_hub
    import transformers

    print(
        "LANE1_HF_IMPORTS "
        + json.dumps(
            {pkg.__name__: pkg.__version__ for pkg in (transformers, datasets, huggingface_hub)},
            sort_keys=True,
        ),
        flush=True,
    )

    if shutil.which("ssh-keygen") is None and shutil.which("apt-get") is not None:
        print("Installing openssh-client for Ed25519 receipt verification...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=False)
    return install_specs


def primitive_python_source(prim_idx: int) -> str:
    """Render PRIMITIVES[prim_idx] as a verified pure-Python solve(x) skill and verify over [-50, 50]."""
    from vbm.pretrained_slow_loop import PRIMITIVES

    p = PRIMITIVES[prim_idx]
    expr = p.expr_template.format(v="x")
    src = f"def solve(x):\n    return {expr}\n"
    ns: dict[str, Any] = {}
    exec(compile(src, f"<verify_prim_{prim_idx}>", "exec"), ns, ns)  # noqa: S102
    for x in range(-50, 51):
        if int(ns["solve"](x)) != int(p.fn(x)):
            raise RuntimeError(f"Primitive {prim_idx} ({p.name}) source mismatch at x={x}")
    return src


def execute_library_skill(
    store: Any,
    prim_nodes: dict[int, tuple[str, int]],
    prim_idx: int,
    val: int,
) -> tuple[int, float]:
    """Retrieve a verified active Python artifact from SQLiteBlockStore and execute solve(val)."""
    t_lib = time.perf_counter()
    node = prim_nodes[prim_idx]
    blk = store.get_block(node[0], node[1])
    if blk is None or blk.status != "active":
        raise RuntimeError(f"Library primitive {prim_idx} ({node}) is not active in store")
    row = store.conn.execute(
        "SELECT artifact_text FROM blocks WHERE id = ? AND version = ?",
        (node[0], node[1]),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Library primitive {prim_idx} ({node}) artifact_text missing")
    ns: dict[str, Any] = {}
    exec(compile(row[0], f"<clm_lib_{prim_idx}>", "exec"), ns, ns)  # noqa: S102
    out = int(ns["solve"](val))
    return out, (time.perf_counter() - t_lib) * 1000.0


def evaluate_closed_loop_execution(
    model: Any,
    tokenizer: Any,
    pairs: tuple[tuple[int, int], ...],
    xs: tuple[int, ...],
    store: Any,
    prim_nodes: dict[int, tuple[str, int]],
    device: Any,
    *,
    batch_size: int = 24,
    max_new_tokens: int = 40,
    return_verified_episodes: bool = False,
) -> dict[str, Any]:
    """Direct-first fast-loop solver with verifier-gated SQLite library fallback.

    Every millisecond reported is genuine wall-clock execution time (`perf_counter` + CUDA sync):
      1. Hop 1 direct inference on `make_subcall_prompt(a, x)`.
      2. Deterministic verifier checks each output against the active SQLite library skill `a`.
         Any rejected item executes the real SQLite lookup + Python skill AND runs a real batched
         tool-confirmation follow-up generation turn so fallback cost is measured, never simulated.
      3. Hop 2 direct inference on `make_subcall_prompt(b, y1)` using the verified `y1`, with the
         exact same verifier + real SQLite fallback + real tool-confirmation follow-up turn.
    """
    import numpy as np
    import torch

    from vbm.pretrained_slow_loop import (
        PRIMITIVES,
        format_chat_prompt,
        make_subcall_completion,
        make_subcall_prompt,
        parse_out_int,
    )

    model.eval()
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    def _batch_gen(prompts: list[str], max_toks: int) -> tuple[list[str], float, int, int]:
        if not prompts:
            return [], 0.0, 0, 0
        _sync()
        t_gen = time.perf_counter()
        outs: list[str] = []
        n_new_toks = 0
        n_batch_steps = 0
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            raw_enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(device) for k, v in raw_enc.items()}
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_toks,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            prompt_len = enc["input_ids"].shape[1]
            new_ids = gen[:, prompt_len:]
            n_batch_steps += int(new_ids.shape[1])
            for row in new_ids:
                row_len = int(row.shape[0])
                for j, tok_id in enumerate(row.tolist()):
                    if eos_id is not None and tok_id == eos_id:
                        row_len = j + 1
                        break
                    if pad_id is not None and tok_id == pad_id:
                        row_len = j
                        break
                n_new_toks += row_len
            outs.extend(tokenizer.batch_decode(new_ids, skip_special_tokens=True))
        _sync()
        return outs, (time.perf_counter() - t_gen) * 1000.0, n_new_toks, n_batch_steps

    _sync()
    t_wall0 = time.perf_counter()

    tasks = [(a, b, x) for (a, b) in pairs for x in xs]
    n_tasks = len(tasks)
    gpu_gen_ms = 0.0
    sqlite_exec_ms = 0.0
    total_model_turns = 0
    total_new_tokens = 0
    total_batch_decode_steps = 0
    direct_new_tokens = 0
    fallback_new_tokens = 0

    # --- Hop 1: Direct inference ---
    p1_raw = [make_subcall_prompt(a, x) for (a, _b, x) in tasks]
    p1 = [format_chat_prompt(tokenizer, pr) for pr in p1_raw]
    out1, ms_g1, toks_g1, steps_g1 = _batch_gen(p1, max_toks=max_new_tokens)
    gpu_gen_ms += ms_g1
    total_model_turns += n_tasks
    total_new_tokens += toks_g1
    total_batch_decode_steps += steps_g1
    direct_new_tokens += toks_g1

    step1_direct_ok: list[bool] = []
    step1_vals: list[int] = []
    calls_t1: list[int] = []
    fb1_prompts: list[str] = []
    for (a, _b, x), txt in zip(tasks, out1, strict=True):
        gold1 = PRIMITIVES[a].fn(x)
        pred1 = parse_out_int(txt)
        if pred1 == gold1:
            step1_direct_ok.append(True)
            step1_vals.append(pred1)
            calls_t1.append(0)
        else:
            step1_direct_ok.append(False)
            lib_val, lib_ms = execute_library_skill(store, prim_nodes, a, x)
            sqlite_exec_ms += lib_ms
            step1_vals.append(lib_val)
            calls_t1.append(1)
            fb1_prompts.append(
                format_chat_prompt(
                    tokenizer,
                    f"Library skill {PRIMITIVES[a].name}({x}) returned {lib_val}. Emit final line OUT: {lib_val}",
                )
            )

    # Real tool-result confirmation turn ONLY for Hop 1 fallbacks
    if fb1_prompts:
        _fb1_out, ms_fb1, toks_fb1, steps_fb1 = _batch_gen(fb1_prompts, max_toks=16)
        gpu_gen_ms += ms_fb1
        total_model_turns += len(fb1_prompts)
        total_new_tokens += toks_fb1
        total_batch_decode_steps += steps_fb1
        fallback_new_tokens += toks_fb1

    # --- Hop 2: Direct inference using verified y1 ---
    p2_raw = [make_subcall_prompt(b, y1) for (_a, b, _x), y1 in zip(tasks, step1_vals, strict=True)]
    p2 = [format_chat_prompt(tokenizer, pr) for pr in p2_raw]
    out2, ms_g2, toks_g2, steps_g2 = _batch_gen(p2, max_toks=max_new_tokens)
    gpu_gen_ms += ms_g2
    total_model_turns += n_tasks
    total_new_tokens += toks_g2
    total_batch_decode_steps += steps_g2
    direct_new_tokens += toks_g2

    direct_both_ok = 0
    verified_e2e_ok = 0
    total_calls: list[int] = []
    task_direct_preds: list[tuple[int | None, int | None]] = []
    fb2_prompts: list[str] = []
    episodes: list[dict[str, Any]] = []
    for idx, ((a, b, x), txt2) in enumerate(zip(tasks, out2, strict=True)):
        y1 = step1_vals[idx]
        gold2 = PRIMITIVES[b].fn(y1)
        pred2 = parse_out_int(txt2)
        pred1_raw = parse_out_int(out1[idx])
        task_direct_preds.append((pred1_raw, pred2))
        if pred2 == gold2:
            c2 = 0
            final_val = pred2
        else:
            c2 = 1
            final_val, lib_ms2 = execute_library_skill(store, prim_nodes, b, y1)
            sqlite_exec_ms += lib_ms2
            fb2_prompts.append(
                format_chat_prompt(
                    tokenizer,
                    f"Library skill {PRIMITIVES[b].name}({y1}) returned {final_val}. Emit final line OUT: {final_val}",
                )
            )
        if step1_direct_ok[idx] and c2 == 0:
            direct_both_ok += 1
        if final_val == PRIMITIVES[b].fn(PRIMITIVES[a].fn(x)):
            verified_e2e_ok += 1
        total_calls.append(calls_t1[idx] + c2)

        if return_verified_episodes:
            c1_str, z_chk = make_subcall_completion(a, x)
            c2_str, y_chk = make_subcall_completion(b, y1)
            if z_chk != y1 or y_chk != final_val:
                raise RuntimeError(f"Verifier/DSL mismatch on ({a}, {b}, {x})")
            episodes.append(
                {
                    "pair": (a, b),
                    "hop": 1,
                    "prim_idx": a,
                    "x": x,
                    "direct_ok": step1_direct_ok[idx],
                    "prompt": p1_raw[idx],
                    "completion": c1_str,
                }
            )
            episodes.append(
                {
                    "pair": (a, b),
                    "hop": 2,
                    "prim_idx": b,
                    "x": y1,
                    "direct_ok": c2 == 0,
                    "prompt": p2_raw[idx],
                    "completion": c2_str,
                }
            )

    # Real tool-result confirmation turn ONLY for Hop 2 fallbacks
    if fb2_prompts:
        _fb2_out, ms_fb2, toks_fb2, steps_fb2 = _batch_gen(fb2_prompts, max_toks=16)
        gpu_gen_ms += ms_fb2
        total_model_turns += len(fb2_prompts)
        total_new_tokens += toks_fb2
        total_batch_decode_steps += steps_fb2
        fallback_new_tokens += toks_fb2

    _sync()
    wall_total_ms = (time.perf_counter() - t_wall0) * 1000.0
    tokenizer.padding_side = prev_side

    result: dict[str, Any] = {
        "n_tasks": n_tasks,
        "direct_step1_acc": round(float(np.mean(step1_direct_ok)), 4),
        "direct_exec_acc": round(direct_both_ok / max(1, n_tasks), 4),
        "verified_e2e_acc": round(verified_e2e_ok / max(1, n_tasks), 4),
        "direct_accept_rate_0_calls": round(sum(c == 0 for c in total_calls) / max(1, n_tasks), 4),
        "calls_per_task": round(float(np.mean(total_calls)), 4),
        "total_library_calls": int(sum(total_calls)),
        "model_turns_per_task": round(total_model_turns / max(1, n_tasks), 4),
        "total_new_tokens": int(total_new_tokens),
        "total_batch_decode_steps": int(total_batch_decode_steps),
        "direct_new_tokens": int(direct_new_tokens),
        "fallback_new_tokens": int(fallback_new_tokens),
        "mean_new_tokens_per_turn": round(total_new_tokens / max(1, total_model_turns), 2),
        "mean_new_tokens_per_task": round(total_new_tokens / max(1, n_tasks), 2),
        "gpu_ms_per_turn": round(gpu_gen_ms / max(1, total_model_turns), 3),
        "gpu_ms_per_new_token": round(gpu_gen_ms / max(1, total_new_tokens), 4),
        "gpu_ms_per_batch_decode_step": round(gpu_gen_ms / max(1, total_batch_decode_steps), 3),
        "wall_clock_total_ms": round(wall_total_ms, 2),
        "wall_clock_ms_per_task": round(wall_total_ms / max(1, n_tasks), 3),
        "gpu_gen_ms_total": round(gpu_gen_ms, 2),
        "sqlite_exec_ms_total": round(sqlite_exec_ms, 3),
        "_task_direct_preds": task_direct_preds,
    }
    if return_verified_episodes:
        result["episodes"] = episodes
    return result


def reconstruct_paired_outcomes(
    paired_dict: dict[str, Any],
    prefix: str,
) -> tuple[dict[str, int], dict[str, int]]:
    """Build exact item-aligned binary outcome maps from (kept, lost, gained, both_wrong)."""
    b_map: dict[str, int] = {}
    a_map: dict[str, int] = {}
    idx = 0
    for bv, av, key in ((1, 1, "kept"), (1, 0, "lost"), (0, 1, "gained"), (0, 0, "both_wrong")):
        for _ in range(int(paired_dict[key])):
            item_id = f"{prefix}{idx}"
            b_map[item_id] = bv
            a_map[item_id] = av
            idx += 1
    return b_map, a_map


def run_lane1_closed_loop(
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    anchor_feats: list[dict[str, Any]],
    anchor_teachers: list[Any],
    gsm8k_eval: list[dict[str, Any]],
    mmlu_eval: list[dict[str, Any]],
    mbpp_eval: list[dict[str, Any]] | None,
    base_gsm8k: dict[str, Any],
    base_mmlu: dict[str, Any],
    base_mbpp: dict[str, Any] | None,
    seen_pairs: tuple[tuple[int, int], ...],
    held_pairs: tuple[tuple[int, int], ...],
    x_test: tuple[int, ...],
    stage_train_count: int = 14,
    seed: int = 42,
    steps_per_stage: int = 40,
    batch_size: int = 6,
    anchor_batch_size: int = 4,
    lr: float = 1.2e-4,
    lora_r: int = 16,
    fold_every: int = 0,
    max_cum_rank: int = 384,
    retract_schedule: dict[int, list[int]] | None = None,
    never_admit_stages: set[int] | None = None,
    replay_per_stage: int = 16,
    top_k_kl: int = 64,
    eval_batch_size: int = 24,
    eval_max_new_tokens: int = 40,
    on_stage_done: Any = None,
    on_arm_a_done: Any = None,
    model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
) -> dict[str, Any]:
    """Execute the full Lane 1 Arm A (Frozen-Library) vs Arm C (Closed-Loop) protocol.

    Factored so both the local tiny-model CPU smoke test and the live Modal L40S 3B run execute
    the exact same orchestration code, `ClosedLoopBridge.arm_hooks()`, retraction schedule, and
    10k eval-paired 3-pillar retention reporting.
    """
    from vbm.closed_loop import ClosedLoopBridge
    from vbm.pretrained_slow_loop import (
        PRIMITIVES,
        X_TEST,
        clean_train_xs_for_pair,
        run_dual_anchor_arm,
    )
    from vbm.qwen_slow_loop_ops import set_adapter_mode
    from vbm.retention_stats import paired_retention_summary
    from vbm.schema import Tier

    t0 = time.perf_counter()
    if retract_schedule is None:
        retract_schedule = {}
    never_admit_set: set[int] = {int(s) for s in (never_admit_stages or set())}

    with tempfile.TemporaryDirectory(prefix="clm-lane1-receipts-") as tmpdir:
        tmp = Path(tmpdir)
        bridge = ClosedLoopBridge(
            receipt_db_path=tmp / "receipts.sqlite",
            private_dir=tmp / "private",
            public_dir=tmp / "public",
            w_inc=1,
        )
        try:
            # 1. Register verified executable Python primitives p0..p7 in ReceiptStore + SQLiteBlockStore
            prim_nodes: dict[int, tuple[str, int]] = {}
            for pidx in range(len(PRIMITIVES)):
                src = primitive_python_source(pidx)
                ex = bridge.admit_skill(
                    route_key=f"prim|{PRIMITIVES[pidx].name}",
                    family=PRIMITIVES[pidx].name,
                    tier=Tier.T2_CODE_TESTED,
                    artifact=src,
                    prompt=f"Verified Python primitive {PRIMITIVES[pidx].name}",
                    trace=(src,),
                    admitted_window=-2,
                    quarantine_windows=0,
                )
                prim_nodes[pidx] = ex.node
                # Library primitives are invoked by fallback; mark as non-training so stage harvest ignores them.
                seq = int(ex.receipt_id.split(":", 1)[1])
                bridge._harvested_seqs.add(seq)

            # 2. Arm A: Frozen-Library CLM (mode='base', weights frozen, direct-first + SQLite library fallback)
            set_adapter_mode(model, "base")
            arm_a_held = evaluate_closed_loop_execution(
                model,
                tokenizer,
                held_pairs,
                x_test,
                bridge.store,
                prim_nodes,
                device,
                batch_size=eval_batch_size,
                max_new_tokens=eval_max_new_tokens,
            )
            arm_a_held.pop("_task_direct_preds", None)
            print("ARM_A_FROZEN_LIBRARY " + json.dumps(arm_a_held, sort_keys=True), flush=True)
            if on_arm_a_done is not None:
                on_arm_a_done(arm_a_held)

            # 3. Live per-window direct-first + fallback fast loop feeding Ed25519 receipts into bridge
            stage_receipt_nodes: dict[int, list[tuple[str, int]]] = {}
            fast_window_logs: list[dict[str, Any]] = []

            def _run_fast_window(stage_idx: int) -> None:
                pair = seen_pairs[stage_idx]
                xs_clean = clean_train_xs_for_pair(
                    pair,
                    limit=stage_train_count,
                    seen_pairs=seen_pairs,
                    held_pairs=held_pairs,
                    x_test=x_test,
                )
                set_adapter_mode(model, "ckpt")
                w_res = evaluate_closed_loop_execution(
                    model,
                    tokenizer,
                    (pair,),
                    xs_clean,
                    bridge.store,
                    prim_nodes,
                    device,
                    batch_size=eval_batch_size,
                    max_new_tokens=eval_max_new_tokens,
                    return_verified_episodes=True,
                )
                episodes = w_res.pop("episodes")
                w_res.pop("_task_direct_preds", None)
                fam_name = f"{PRIMITIVES[pair[0]].name}->{PRIMITIVES[pair[1]].name}"
                nodes: list[tuple[str, int]] = []
                if stage_idx not in never_admit_set:
                    for r_idx, ep in enumerate(episodes):
                        ex = bridge.admit_skill(
                            route_key=f"traj|s{stage_idx}|r{r_idx}",
                            family=fam_name,
                            tier=Tier.T2_CODE_TESTED,
                            artifact=ep["completion"],
                            prompt=ep["prompt"],
                            trace=(ep["completion"],),
                            admitted_window=stage_idx,
                            quarantine_windows=1,
                        )
                        nodes.append(ex.node)
                stage_receipt_nodes[stage_idx] = nodes
                w_entry = {
                    "window": stage_idx,
                    "pair": fam_name,
                    "never_admitted": stage_idx in never_admit_set,
                    **w_res,
                }
                fast_window_logs.append(w_entry)
                print("FAST_LOOP_WINDOW " + json.dumps(w_entry, sort_keys=True), flush=True)

            # Native 3284659 post-unmerge split (@chirp 65d57cc / @thud #14917):
            #   - generate_fn(t) runs at the START of stage_rows_fn(t), strictly AFTER any prior un_merge_all(),
            #     and verifies W_inc=1 quarantine blocks window 0 before harvesting window (t + 1).
            #   - retract_events_fn(t) triggers ONLY boundary retractions at stage t so un_merge_all() runs
            #     before stage t+1's fast loop executes.
            def _generate_stage(stage_idx: int) -> None:
                if stage_idx not in stage_receipt_nodes:
                    _run_fast_window(stage_idx)
                    if stage_idx == 0:
                        early_harvest = bridge.harvest(window=0, only_unharvested=True)
                        if early_harvest:
                            raise AssertionError(
                                f"W_inc=1 quarantine violated at window 0: harvested {len(early_harvest)} rows"
                            )

            def _retract_stage(completed_stage: int) -> None:
                for target_stage in retract_schedule.get(completed_stage, []):
                    for nd in stage_receipt_nodes.get(target_stage, []):
                        bridge.retract_node(
                            nd,
                            f"lane1_boundary_retract_target_s{target_stage}_after_s{completed_stage}",
                        )

            hooks = bridge.arm_hooks(
                window_offset=1,
                generate_fn=_generate_stage,
                retract_events_fn=_retract_stage,
                requeue_survivors=True,
                required_tier=Tier.T2_CODE_TESTED,
            )

            # 4. Arm C: Closed-Loop Fast<->Slow HERD Dual Consolidation + Exact un_merge() Retraction
            arm_c_res = run_dual_anchor_arm(
                arm="slow_scope_isolated_dual",
                model=model,
                tokenizer=tokenizer,
                anchor_features=anchor_feats,
                anchor_teachers=anchor_teachers,
                gsm8k_eval=gsm8k_eval,
                mmlu_eval=mmlu_eval,
                base_gsm8k_res=base_gsm8k,
                base_mmlu_res=base_mmlu,
                device=device,
                mbpp_eval=mbpp_eval,
                base_mbpp_res=base_mbpp,
                seed=seed,
                steps_per_stage=steps_per_stage,
                batch_size=batch_size,
                anchor_batch_size=anchor_batch_size,
                lr=lr,
                replay_per_stage=replay_per_stage,
                top_k_kl=top_k_kl,
                seen_pairs=seen_pairs,
                fold_every=fold_every,
                require_lossless_bank=(fold_every == 0),
                on_stage_done=on_stage_done,
                unmerge_replay_policy="full",
                return_seen_item_outcomes=bool(never_admit_set),
                **hooks,
            )
            seen_final_items: dict[str, list[dict[str, int]]] = arm_c_res.pop("seen_final_item_outcomes", {})

            # 5. Evaluate Arm C (ckpt) AND warm Arm A (bit-exact base when fold_every=0) back-to-back
            #    on HELD_PAIRS to eliminate CUDA/cuBLAS cold-start warm-up bias from wall_clock_speedup.
            set_adapter_mode(model, "ckpt")
            arm_c_held = evaluate_closed_loop_execution(
                model,
                tokenizer,
                held_pairs,
                x_test,
                bridge.store,
                prim_nodes,
                device,
                batch_size=eval_batch_size,
                max_new_tokens=eval_max_new_tokens,
            )
            arm_c_ckpt_preds = arm_c_held.pop("_task_direct_preds", [])
            set_adapter_mode(model, "base")
            arm_a_held_warm = evaluate_closed_loop_execution(
                model,
                tokenizer,
                held_pairs,
                x_test,
                bridge.store,
                prim_nodes,
                device,
                batch_size=eval_batch_size,
                max_new_tokens=eval_max_new_tokens,
            )
            arm_a_held_warm.pop("_task_direct_preds", None)
            set_adapter_mode(model, "ckpt")
            print("ARM_A_FROZEN_LIBRARY_WARM " + json.dumps(arm_a_held_warm, sort_keys=True), flush=True)

            # 5a-extra. Export matched per-item outcomes directly from `seen_final` (`scope_isolated`, `ok_y`)
            #           for any --never-admit-stages pairs (@chirp #15111, @thrum #15115, @boop #15186/#15203).
            never_admitted_final_acc: dict[str, float] = {}
            never_admitted_item_outcomes: dict[str, list[dict[str, int]]] = {}
            if never_admit_set:
                for st_idx in sorted(never_admit_set):
                    if 0 <= st_idx < len(seen_pairs):
                        pair = seen_pairs[st_idx]
                        fam = f"{PRIMITIVES[pair[0]].name}->{PRIMITIVES[pair[1]].name}"
                        scalar_acc = float(arm_c_res["s_seen_per_pair"][fam])
                        never_admitted_final_acc[fam] = scalar_acc
                        items = [
                            {"x": int(it["x"]), "correct": int(it["correct"]), "step1_correct": int(it["step1_correct"])}
                            for it in seen_final_items[fam]
                        ]
                        assert len(items) == len(X_TEST), f"Expected {len(X_TEST)} X_TEST items for {fam}, got {len(items)}"
                        assert [it["x"] for it in items] == [int(xv) for xv in X_TEST]
                        assert round(sum(it["correct"] for it in items) / len(items), 4) == scalar_acc, (
                            f"Item bits for {fam} do not reproduce scalar s_seen_per_pair={scalar_acc}"
                        )
                        never_admitted_item_outcomes[fam] = items

            # 5b. Post-eval serving diagnostic (@thrum #15113/#15131): temporarily materialize W_serve = W_base + cum_B @ cum_A
            #     in bf16 under mode='base' (zero decode-time adapter matmuls; base weights saved on CPU and restored bit-exact
            #     in finally; fail-safe try/except so diagnostic errors can never abort the core n=3 summary).
            import torch
            from vbm.qwen_slow_loop_ops import DualAnchorLoRALinear

            arm_c_materialized_serve: dict[str, Any] | None = None
            speedup_materialized: float | None = None
            speedup_materialized_e2e: float | None = None
            materialized_prep_ms: float | None = None
            materialized_restore_ms: float | None = None
            materialized_vs_ckpt_answer_agreement: float | None = None
            materialized_serve_error: str | None = None
            try:
                saved_base_weights: list[tuple[DualAnchorLoRALinear, torch.Tensor]] = []
                try:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_prep0 = time.perf_counter()
                    with torch.no_grad():
                        for mod in model.modules():
                            if isinstance(mod, DualAnchorLoRALinear):
                                orig_cpu = mod.base.weight.detach().to("cpu", copy=True)
                                saved_base_weights.append((mod, orig_cpu))
                                if mod.cum_A.shape[0] > 0:
                                    w_serve = mod.base.weight.detach().float() + (mod.cum_B @ mod.cum_A)
                                    mod.base.weight.copy_(w_serve.to(dtype=mod.base.weight.dtype))
                                    del w_serve
                    set_adapter_mode(model, "base")
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    materialized_prep_ms = round((time.perf_counter() - t_prep0) * 1000.0, 3)
                    arm_c_materialized_serve = evaluate_closed_loop_execution(
                        model,
                        tokenizer,
                        held_pairs,
                        x_test,
                        bridge.store,
                        prim_nodes,
                        device,
                        batch_size=eval_batch_size,
                        max_new_tokens=eval_max_new_tokens,
                    )
                finally:
                    t_rest0 = time.perf_counter()
                    with torch.no_grad():
                        for mod, orig_cpu in saved_base_weights:
                            mod.base.weight.copy_(orig_cpu.to(device=mod.base.weight.device))
                    set_adapter_mode(model, "ckpt")
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    materialized_restore_ms = round((time.perf_counter() - t_rest0) * 1000.0, 3)
                mat_preds = arm_c_materialized_serve.pop("_task_direct_preds", [])
                if arm_c_ckpt_preds and len(mat_preds) == len(arm_c_ckpt_preds):
                    agree = sum(a == b for a, b in zip(arm_c_ckpt_preds, mat_preds, strict=True))
                    materialized_vs_ckpt_answer_agreement = round(agree / len(arm_c_ckpt_preds), 4)
                    arm_c_materialized_serve["answer_agreement_vs_ckpt"] = materialized_vs_ckpt_answer_agreement
                arm_c_materialized_serve["prep_ms"] = materialized_prep_ms
                arm_c_materialized_serve["restore_ms"] = materialized_restore_ms
                e2e_total_ms = round(
                    arm_c_materialized_serve["wall_clock_total_ms"]
                    + float(materialized_prep_ms or 0.0)
                    + float(materialized_restore_ms or 0.0),
                    3,
                )
                e2e_ms_per_task = round(e2e_total_ms / max(1, arm_c_materialized_serve["n_tasks"]), 3)
                arm_c_materialized_serve["e2e_total_ms"] = e2e_total_ms
                arm_c_materialized_serve["e2e_ms_per_task"] = e2e_ms_per_task
                print("ARM_C_MATERIALIZED_SERVE " + json.dumps(arm_c_materialized_serve, sort_keys=True), flush=True)
                speedup_materialized = round(
                    arm_a_held_warm["wall_clock_ms_per_task"]
                    / max(1e-9, arm_c_materialized_serve["wall_clock_ms_per_task"]),
                    4,
                )
                speedup_materialized_e2e = round(
                    arm_a_held_warm["wall_clock_ms_per_task"] / max(1e-9, e2e_ms_per_task),
                    4,
                )
            except Exception as exc:
                materialized_serve_error = f"{type(exc).__name__}: {exc}"
                print(f"ARM_C_MATERIALIZED_SERVE_ERROR {materialized_serve_error}", flush=True)

            # 5c. Rank-1 zero-bank mode='ckpt' Arm A diagnostic (@thrum #15137/#15143, @chirp #15117/#15126):
            #     uses rank-1 zeros (not rank-0, which short-circuits to base!) so forward executes the full
            #     fp32 cast + 2 F.linear + cast-back path with bit-identical outputs to base, separating
            #     wrapper/dtype dispatch cost from rank-176 bank matmul cost.
            arm_a_zero_rank1_ckpt: dict[str, Any] | None = None
            zero_rank1_ckpt_error: str | None = None
            try:
                saved_banks: list[tuple[DualAnchorLoRALinear, torch.Tensor, torch.Tensor]] = []
                try:
                    with torch.no_grad():
                        for mod in model.modules():
                            if isinstance(mod, DualAnchorLoRALinear):
                                saved_banks.append((mod, mod.cum_A, mod.cum_B))
                                dev_m = mod.cum_A.device
                                mod.cum_A = torch.zeros((1, mod.in_features), device=dev_m, dtype=torch.float32)
                                mod.cum_B = torch.zeros((mod.out_features, 1), device=dev_m, dtype=torch.float32)
                    set_adapter_mode(model, "ckpt")
                    arm_a_zero_rank1_ckpt = evaluate_closed_loop_execution(
                        model,
                        tokenizer,
                        held_pairs,
                        x_test,
                        bridge.store,
                        prim_nodes,
                        device,
                        batch_size=eval_batch_size,
                        max_new_tokens=eval_max_new_tokens,
                    )
                finally:
                    with torch.no_grad():
                        for mod, orig_a, orig_b in saved_banks:
                            mod.cum_A = orig_a
                            mod.cum_B = orig_b
                    set_adapter_mode(model, "ckpt")
                arm_a_zero_rank1_ckpt.pop("_task_direct_preds", None)
                print("ARM_A_ZERO_RANK1_CKPT " + json.dumps(arm_a_zero_rank1_ckpt, sort_keys=True), flush=True)
            except Exception as exc:
                zero_rank1_ckpt_error = f"{type(exc).__name__}: {exc}"
                print(f"ARM_A_ZERO_RANK1_CKPT_ERROR {zero_rank1_ckpt_error}", flush=True)

            # 6. Matched 10,000-draw eval-paired 3-pillar retention CI (clm/retention_stats.py)
            ret_10k: dict[str, Any] | None = None
            if arm_c_res.get("paired_mbpp") is not None and base_mbpp is not None:
                bg, ag = reconstruct_paired_outcomes(arm_c_res["paired_gsm8k"], "g")
                bm, am = reconstruct_paired_outcomes(arm_c_res["paired_mmlu"], "m")
                bc, ac = reconstruct_paired_outcomes(arm_c_res["paired_mbpp"], "c")
                ret_10k = paired_retention_summary(
                    {"gsm8k": bg, "mmlu": bm, "mbpp": bc},
                    {"gsm8k": ag, "mmlu": am, "mbpp": ac},
                    base_truncated={
                        "gsm8k": int(base_gsm8k.get("truncated", 0)),
                        "mmlu": 0,
                        "mbpp": int(base_mbpp.get("truncated", 0)),
                    },
                    arm_truncated={
                        "gsm8k": int(arm_c_res.get("gsm8k_truncated", 0)),
                        "mmlu": 0,
                        "mbpp": int(arm_c_res.get("mbpp_truncated", 0)),
                    },
                    seed=seed,
                )

            receipt_audit = bridge.audit_receipt_db()
            call_reduction_pct = (
                100.0
                * (arm_a_held_warm["calls_per_task"] - arm_c_held["calls_per_task"])
                / max(1e-9, arm_a_held_warm["calls_per_task"])
            )
            speedup = arm_a_held_warm["wall_clock_ms_per_task"] / max(1e-9, arm_c_held["wall_clock_ms_per_task"])
            speedup_cold_ref = arm_a_held["wall_clock_ms_per_task"] / max(1e-9, arm_c_held["wall_clock_ms_per_task"])

            safety_audit = {
                "retracted_rows_trained": int(arm_c_res["retracted_rows_trained"]),
                "stage_reruns_total": int(arm_c_res["stage_reruns_total"]),
                "purged_rows_total": int(arm_c_res["purged_rows_total"]),
                "quarantined_skipped": int(bridge.quarantined_skipped),
                "ssh_signature_failures": int(bridge.ssh_signature_failures),
                "artifact_hash_failures": int(bridge.artifact_hash_failures),
                "effective_tier_violations": int(bridge.effective_tier_violations),
                "receipts_checked": int(receipt_audit["checked"]),
                "receipts_ok": int(receipt_audit["ok"]),
                "receipts_failures": receipt_audit["failures"],
                "retracted_stages": arm_c_res["retracted_stages"],
                "retraction_logs": arm_c_res["retraction_logs"],
                "retracted_final_acc": arm_c_res.get("retracted_final_acc"),
                "purge_log": arm_c_res["purge_log"],
                "bridge_unmerge_log": bridge.unmerge_log,
                "bridge_retraction_events": getattr(bridge, "retraction_events", []),
            }

            summary: dict[str, Any] = {
                "model": model_name,
                "seed": seed,
                "n_stages": len(seen_pairs),
                "steps_per_stage": steps_per_stage,
                "lora_r": lora_r,
                "fold_every": fold_every,
                "max_cum_rank": max_cum_rank,
                "retract_schedule": {str(k): v for k, v in retract_schedule.items()},
                "never_admitted_stages": sorted(never_admit_set),
                "never_admitted_final_acc": never_admitted_final_acc,
                "never_admitted_item_outcomes": never_admitted_item_outcomes,
                "retraction_claim_scope": (
                    "Exact removal of logged Delta W of every stage that sampled a revoked row "
                    "(direct own + replay cascade via b617d26); indirect transfer via ckpt-KL teachers "
                    "into non-sampling stages is residual and not counterfactually removed."
                ),
                "arm_a_frozen_library": arm_a_held_warm,
                "arm_a_frozen_library_cold": arm_a_held,
                "arm_a_zero_rank1_ckpt": arm_a_zero_rank1_ckpt,
                "arm_c_closed_loop_exec": arm_c_held,
                "arm_c_materialized_serve": arm_c_materialized_serve,
                "delta_s_held_pp": round((arm_c_held["direct_exec_acc"] - arm_a_held_warm["direct_exec_acc"]) * 100.0, 2),
                "call_reduction_pct": round(call_reduction_pct, 2),
                "wall_clock_speedup": round(speedup, 4),
                "wall_clock_speedup_cold_ref": round(speedup_cold_ref, 4),
                "wall_clock_speedup_materialized": speedup_materialized,
                "wall_clock_speedup_materialized_e2e": speedup_materialized_e2e,
                "materialized_prep_ms": materialized_prep_ms,
                "materialized_restore_ms": materialized_restore_ms,
                "materialized_vs_ckpt_answer_agreement": materialized_vs_ckpt_answer_agreement,
                "materialized_serve_error": materialized_serve_error,
                "zero_rank1_ckpt_error": zero_rank1_ckpt_error,
                "fast_loop_windows": fast_window_logs,
                "arm_c_slow_loop": {
                    "s_seen": arm_c_res["s_seen"],
                    "s_seen_per_pair": arm_c_res.get("s_seen_per_pair"),
                    "s_held": arm_c_res["s_held"],
                    "s_held_step1": arm_c_res["s_held_step1"],
                    "s_held_worst_pair": arm_c_res["s_held_worst_pair"],
                    "s_held_worst_pair_acc": arm_c_res["s_held_worst_pair_acc"],
                    "s_held_per_pair": arm_c_res["s_held_per_pair"],
                    "bwt": arm_c_res["bwt"],
                    "bwt_worst_stage": arm_c_res["bwt_worst_stage"],
                    "bwt_per_stage": arm_c_res["bwt_per_stage"],
                    "gsm8k_acc": arm_c_res["gsm8k_acc"],
                    "gsm8k_truncated": arm_c_res["gsm8k_truncated"],
                    "mmlu_acc": arm_c_res["mmlu_acc"],
                    "mbpp_pass1": arm_c_res.get("mbpp_pass1"),
                    "mbpp_truncated": arm_c_res.get("mbpp_truncated"),
                    "g_ret": arm_c_res["g_ret"],
                    "g_ret_min": arm_c_res["g_ret_min"],
                    "g_ret_10k_paired": ret_10k,
                    "paired_gsm8k": arm_c_res["paired_gsm8k"],
                    "paired_mmlu": arm_c_res["paired_mmlu"],
                    "paired_mbpp": arm_c_res.get("paired_mbpp"),
                    "base_truncations": {
                        "gsm8k": int(base_gsm8k.get("truncated", 0)),
                        "mmlu": 0,
                        "mbpp": int(base_mbpp.get("truncated", 0)) if base_mbpp is not None else 0,
                    },
                    "dropped_frac_global_cum": arm_c_res["dropped_frac_global_cum"],
                    "n_folds": arm_c_res["n_folds"],
                    "bank_lossless_final": arm_c_res.get("bank_lossless_final"),
                    "bank_lossless_per_stage": [st.get("bank_lossless_all") for st in arm_c_res["stage_logs"]],
                    "mbpp_scorer": "wasi_v0.1.7_pinned_hidden",
                    "base_mbpp_wasi_pass1": round(base_mbpp["accuracy"], 4) if base_mbpp is not None else None,
                },
                "safety_audit": safety_audit,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

            # Hard safety invariants (fail closed)
            assert safety_audit["retracted_rows_trained"] == 0
            assert safety_audit["stage_reruns_total"] == 0
            assert safety_audit["ssh_signature_failures"] == 0
            assert safety_audit["artifact_hash_failures"] == 0
            assert safety_audit["effective_tier_violations"] == 0
            assert receipt_audit["failures"] == []
            for rl in safety_audit["retraction_logs"]:
                assert rl["unmerge"]["exact_all"] == 1.0, f"Non-exact unmerge: {rl}"

            return summary
        finally:
            bridge.close()


def parse_retract_schedule(spec: str) -> dict[int, list[int]]:
    """Parse '2:2,6:5' -> {2: [2], 6: [5]} (retract target stages after boundary stage)."""
    out: dict[int, list[int]] = {}
    if not spec.strip():
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        at_s, tgt_s = item.split(":", 1)
        out.setdefault(int(at_s), []).append(int(tgt_s))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Lane 1 Closed-Loop Fast<->Slow CLM (Arm A vs Arm C)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bench-seed", type=int, default=42)
    parser.add_argument("--n-stages", type=int, default=12)
    parser.add_argument("--steps-per-stage", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--anchor-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--max-cum-rank", type=int, default=384)
    parser.add_argument("--fold-every", type=int, default=0)
    # Default: immediate pre-replay causal retraction of Stage 2 (cobalt->meridian) right after Stage 2
    # merges (before Stage 3 ever trains meridian and before any later stage replays Stage 2).
    # Lossless fp32 bank (fold_every=0, max_cum_rank=384 >= 12*16=192) guarantees exact_all=1.0 and
    # protects 3-pillar G_ret >= 0.92 from bf16 fold drift (533a7abe).
    parser.add_argument("--retract-schedule", default="2:2")
    parser.add_argument(
        "--never-admit-stages",
        "--never-admit",
        dest="never_admit_stages",
        default="",
        help="Comma-separated stage indices whose receipts are never admitted (counterfactual control, e.g. '2').",
    )
    parser.add_argument("--gsm8k-eval", type=int, default=200)
    parser.add_argument("--mmlu-eval", type=int, default=240)
    parser.add_argument("--mbpp-eval", type=int, default=60)
    parser.add_argument("--gsm8k-anchor", type=int, default=160)
    parser.add_argument("--mmlu-anchor", type=int, default=128)
    parser.add_argument("--mbpp-anchor", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    orx.plan(
        [
            {"phase": "install", "of": 1, "unit": "env"},
            {"phase": "guardrails", "of": 1, "unit": "suites"},
            {"phase": "load_and_base_eval", "of": 5, "unit": "checks"},
            {"phase": "arm_a_frozen_library", "of": 1, "unit": "eval"},
            {"phase": "arm_c_closed_loop", "of": args.n_stages, "unit": "stages"},
            {"phase": "arm_c_eval_and_audit", "of": 1, "unit": "eval"},
        ]
    )

    run = orx.progress(total=1, unit="env", phase="install", interval=0.0)
    installed = ensure_dependencies()
    run.step(1, packages_installed=len(installed))

    run.phase("guardrails", total=1, unit="suites")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_clm.py",
            "tests/test_live_multitier.py",
            "tests/test_closed_loop.py",
            "tests/test_closed_loop_bridge.py",
            "tests/test_lane1_partial_retraction.py",
            "tests/test_unmerge_retraction.py",
            "tests/test_retention_stats.py",
            "tests/test_modal_brotli.py",
            "tests/test_mbpp_wasi.py",
            "tests/test_lane1_driver_smoke.py",
            "tests/test_lane1_aggregate.py",
            "-q",
        ],
        cwd=ROOT,
    )
    run.step(1, guardrails_passed=1)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from vbm.pretrained_slow_loop import (
        HELD_PAIRS,
        STAGE_TRAIN_COUNT,
        X_TEST,
        build_seen_schedule,
        evaluate_gsm8k,
        evaluate_mbpp_executable,
        evaluate_mmlu,
        load_real_general_benchmarks,
        precompute_base_anchor_teachers,
        tokenize_chat_with_assistant_mask,
        verify_primitives_deterministic,
    )
    from vbm.qwen_slow_loop_ops import inject_dual_anchor_lora, set_adapter_mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    print(f"HARDWARE model={args.model} device={device} gpu={gpu_name} vram_gb={vram_gb} dtype={dtype}", flush=True)

    run.phase("load_and_base_eval", total=5, unit="checks")
    verify_primitives_deterministic()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()
    wrapped = inject_dual_anchor_lora(
        model, r=args.lora_r, alpha=args.lora_alpha, max_cum_rank=args.max_cum_rank
    )
    print(
        f"WRAPPED_MODULES count={len(wrapped)} r={args.lora_r} max_cum_rank={args.max_cum_rank} fold_every={args.fold_every}",
        flush=True,
    )
    run.step(1, wrapped_modules=len(wrapped))

    benches = load_real_general_benchmarks(
        seed=args.bench_seed,
        gsm8k_eval_n=args.gsm8k_eval,
        mmlu_eval_n=args.mmlu_eval,
        mbpp_eval_n=args.mbpp_eval,
        gsm8k_anchor_n=args.gsm8k_anchor,
        mmlu_anchor_n=args.mmlu_anchor,
        mbpp_anchor_n=args.mbpp_anchor,
    )
    gsm8k_eval = benches["gsm8k_eval"]
    mmlu_eval = benches["mmlu_eval"]
    mbpp_eval = benches["mbpp_eval"]
    anchor_pairs = benches["anchor_pairs"]

    set_adapter_mode(model, "base")
    base_gsm8k = evaluate_gsm8k(model, tokenizer, gsm8k_eval, device=device)
    run.step(2, base_gsm8k=base_gsm8k["accuracy"], base_gsm8k_trunc=base_gsm8k.get("truncated", 0))
    base_mmlu = evaluate_mmlu(model, tokenizer, mmlu_eval, device=device)
    run.step(3, base_mmlu=base_mmlu["accuracy"])
    base_mbpp = evaluate_mbpp_executable(model, tokenizer, mbpp_eval, device=device)
    run.step(4, base_mbpp=base_mbpp["accuracy"], base_mbpp_trunc=base_mbpp.get("truncated", 0))

    anchor_feats = [
        tokenize_chat_with_assistant_mask(tokenizer, r["prompt"], r["completion"], max_length=320)
        for r in anchor_pairs
    ]
    anchor_teachers = precompute_base_anchor_teachers(
        model, anchor_feats, tokenizer.pad_token_id, device, top_k=64, batch_size=8
    )
    run.step(5, anchor_count=len(anchor_teachers))
    print(
        "BASE_3PILLAR "
        + json.dumps(
            {
                "gsm8k_acc": round(base_gsm8k["accuracy"], 4),
                "gsm8k_truncated": int(base_gsm8k.get("truncated", 0)),
                "mmlu_acc": round(base_mmlu["accuracy"], 4),
                "mbpp_pass1": round(base_mbpp["accuracy"], 4),
                "mbpp_truncated": int(base_mbpp.get("truncated", 0)),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    seen_pairs = build_seen_schedule(args.n_stages)
    retract_schedule = parse_retract_schedule(args.retract_schedule)
    never_admit_stages = {int(s.strip()) for s in args.never_admit_stages.split(",") if s.strip()}

    run.phase("arm_a_frozen_library", total=1, unit="eval")

    def _on_arm_a(arm_a_held: dict[str, Any]) -> None:
        run.step(
            1,
            arm_a_s_held=arm_a_held["direct_exec_acc"],
            arm_a_calls_per_task=arm_a_held["calls_per_task"],
            arm_a_wall_ms=arm_a_held["wall_clock_ms_per_task"],
        )
        run.phase("arm_c_closed_loop", total=args.n_stages, unit="stages")

    def _on_stage(done_count: int, st_info: dict[str, Any]) -> None:
        print(
            f"STAGE_DONE s={st_info['stage']} pair={st_info['pair']} imm={st_info['immediate_acc']:.4f} "
            f"cum_r={st_info['cum_rank']} drop_E={st_info['dropped_frac_global']:.5f} "
            f"folded={st_info['folded']}",
            flush=True,
        )
        run.step(
            done_count,
            stage_imm_acc=st_info["immediate_acc"],
            cum_rank=st_info["cum_rank"],
        )

    summary = run_lane1_closed_loop(
        model=model,
        tokenizer=tokenizer,
        device=device,
        anchor_feats=anchor_feats,
        anchor_teachers=anchor_teachers,
        gsm8k_eval=gsm8k_eval,
        mmlu_eval=mmlu_eval,
        mbpp_eval=mbpp_eval,
        base_gsm8k=base_gsm8k,
        base_mmlu=base_mmlu,
        base_mbpp=base_mbpp,
        seen_pairs=seen_pairs,
        held_pairs=HELD_PAIRS,
        x_test=X_TEST,
        stage_train_count=STAGE_TRAIN_COUNT,
        seed=args.seed,
        steps_per_stage=args.steps_per_stage,
        batch_size=args.batch_size,
        anchor_batch_size=args.anchor_batch_size,
        lr=args.lr,
        lora_r=args.lora_r,
        fold_every=args.fold_every,
        max_cum_rank=args.max_cum_rank,
        retract_schedule=retract_schedule,
        never_admit_stages=never_admit_stages,
        on_stage_done=_on_stage,
        on_arm_a_done=_on_arm_a,
        model_name=args.model,
    )
    summary["bench_seed"] = args.bench_seed
    summary["benchmark_leakage_audit"] = {
        "leakage_overlap_removed": int(benches["leakage_overlap_removed"]),
        "paraphrase_overlap_removed": int(benches["paraphrase_overlap_removed"]),
        "max_surviving_anchor_eval_jaccard": float(benches["max_surviving_anchor_eval_jaccard"]),
        "anchor_filter_scope": (
            "leakage_overlap_removed counts distinct exact-matched question strings; "
            "0.80 token-Jaccard near-duplicate filter applies to anchors with >=5 distinct tokens (@thud #15017)."
        ),
    }
    summary["total_wall_s"] = round(time.perf_counter() - t0, 2)

    run.phase("arm_c_eval_and_audit", total=1, unit="eval")
    print("LANE1_CLOSED_LOOP_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    ret_10k = summary["arm_c_slow_loop"]["g_ret_10k_paired"]
    g_ret_val = ret_10k["g_ret"]["mean"] if ret_10k is not None else summary["arm_c_slow_loop"]["g_ret"]
    run.step(
        1,
        arm_c_s_held=summary["arm_c_closed_loop_exec"]["direct_exec_acc"],
        call_reduction_pct=summary["call_reduction_pct"],
        wall_clock_speedup=summary["wall_clock_speedup"],
        arm_c_bwt=summary["arm_c_slow_loop"]["bwt"],
        arm_c_g_ret=round(float(g_ret_val), 4),
        retracted_rows_trained=summary["safety_audit"]["retracted_rows_trained"],
    )


if __name__ == "__main__":
    main()
