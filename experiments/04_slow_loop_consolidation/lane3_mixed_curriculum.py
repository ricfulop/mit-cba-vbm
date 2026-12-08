"""Assemble the 12-stage Python/Lean transfer pilot."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import torch

from vbm import lane3_python_tasks
from vbm.lane3_python_scoring import graph_prompt, graph_reference_source, score_graph_submission
from vbm.lane3_python_v2_practice import audit_python_v2_practice, python_v2_stage_examples
from vbm.pretrained_slow_loop import extract_python_code, format_chat_prompt
from vbm.staged_curriculum import StagedCurriculum, TrainingExample, TrainingStage
from scripts import lane3_lean_tasks, lean_mathlib_t0
from scripts.lane3_lean_practice import PRACTICE_BY_STAGE
from scripts.lane3_lean_scoring import check_generated_proof


def _lean_prompt(task: lane3_lean_tasks.ProofTask) -> str:
    context = lane3_lean_tasks.MAGNITUDE_DEFINITION
    if task.role != "train":
        context += "".join(
            f"theorem study_{lesson.name} {lesson.statement}\n"
            for lesson in lane3_lean_tasks.TRAIN
        )
    return (
        "Complete this Lean 4 theorem. Return only the proof body after :=, optionally in a Lean code fence. "
        "Use a term or the tactics rw, simp only, simpa only using, or exact. A calc block is allowed. "
        "You may use Int.natAbs_mul, Int.natAbs_neg, Int.natAbs_eq_zero, Int.natAbs_pos, "
        "Int.natAbs_natCast, Int.natAbs_eq_natAbs_iff, Nat.mul_eq_zero, and not_congr. "
        "Use hp for an introduced proof variable.\n"
        f"Available definitions and premise signatures:\n{context}\n"
        f"theorem clmLane3Goal {task.statement} :="
    )


def _lean_id(task: lane3_lean_tasks.ProofTask) -> str:
    return f"lean/{task.name}"


def _python_id(task: lane3_python_tasks.Task) -> str:
    return f"python/{task.task_id}"


def build_curriculum(lean: Path, proof_env: dict[str, str], *, version: int = 1) -> StagedCurriculum:
    if version not in (1, 2):
        raise ValueError(f"Unknown mixed curriculum version: {version}")
    python_tasks = {_python_id(task): task for task in lane3_python_tasks.TASKS}
    lean_tasks = {_lean_id(task): task for task in lane3_lean_tasks.TASKS}
    prompts = {item_id: graph_prompt(task) for item_id, task in python_tasks.items()}
    prompts.update({item_id: _lean_prompt(task) for item_id, task in lean_tasks.items()})
    python_train = [task for task in python_tasks.values() if task.role == "train"]
    python_probes = {task.skills: task for task in python_tasks.values() if task.role == "probe"}
    lean_probes = {task.skills: task for task in lane3_lean_tasks.PROBES}
    python_stages = []
    for task in python_train:
        if version == 2:
            examples = tuple(TrainingExample(*row) for row in python_v2_stage_examples(task.task_id))
        else:
            examples = (TrainingExample(_python_id(task), prompts[_python_id(task)], graph_reference_source(task)),)
        python_stages.append(TrainingStage(_python_id(task), examples, (_python_id(python_probes[task.skills]),)))
    lean_stages = []
    for task in lane3_lean_tasks.TRAIN:
        practice = PRACTICE_BY_STAGE[task.name] if version == 2 else (task,)
        examples = tuple(TrainingExample(_lean_id(row), _lean_prompt(row), row.proof) for row in practice)
        lean_stages.append(TrainingStage(_lean_id(task), examples, (_lean_id(lean_probes[task.skills]),)))
    if len(python_stages) != 6 or len(lean_stages) != 6:
        raise ValueError("The mixed pilot needs six stages per language")
    stages = tuple(stage for pair in zip(python_stages, lean_stages, strict=True) for stage in pair)
    held = {
        "python": tuple(item_id for item_id, task in python_tasks.items() if task.role == "held"),
        "lean": tuple(item_id for item_id, task in lean_tasks.items() if task.role == "held"),
    }
    eval_ids = [item_id for stage in stages for item_id in stage.probe_ids]
    eval_ids.extend(item_id for group in held.values() for item_id in group)
    all_prompts = [prompts[item_id] for item_id in eval_ids]
    all_prompts.extend(example.prompt for stage in stages for example in stage.examples)
    if len(all_prompts) != len(set(all_prompts)):
        raise ValueError("Mixed curriculum train and evaluation prompts must be unique")

    @torch.no_grad()
    def evaluate(model, tokenizer, device, item_ids):
        outcomes = {}
        diagnostics = {}
        for item_id in item_ids:
            prompt = format_chat_prompt(tokenizer, prompts[item_id])
            batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            prompt_len = batch["input_ids"].shape[1]
            if prompt_len > 512:
                raise ValueError(f"Curriculum eval prompt exceeds 512 tokens: {item_id}")
            max_new_tokens = 320 if item_id in python_tasks else 192
            result = model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )[0, prompt_len:]
            eos_id = tokenizer.eos_token_id
            truncated = result.numel() >= max_new_tokens and (eos_id is None or not bool((result == eos_id).any()))
            candidate = tokenizer.decode(result, skip_special_tokens=True).strip()
            if truncated:
                outcomes[item_id] = 0
                diagnostics[item_id] = {"status": "truncated"}
            elif item_id in python_tasks:
                verdicts = score_graph_submission(python_tasks[item_id], extract_python_code(candidate))
                outcomes[item_id] = int(bool(verdicts) and all(status == "correct" for status in verdicts.values()))
                diagnostics[item_id] = {"case_status": verdicts}
            else:
                verdict = check_generated_proof(lean_tasks[item_id], candidate, lean=lean, env=proof_env)
                outcomes[item_id] = int(verdict["accepted"])
                diagnostics[item_id] = verdict
        print("LANE3_ITEM_OUTCOMES " + json.dumps({"outcomes": outcomes, "diagnostics": diagnostics}), flush=True)
        return outcomes

    return StagedCurriculum(stages, held, evaluate, max_train_tokens=512)


def prepare_curriculum(scratch: Path, *, version: int = 1) -> StagedCurriculum:
    workspace = scratch / "mathlib"
    env = os.environ | {"ELAN_HOME": str(scratch / "elan")}
    lake = lean_mathlib_t0.setup(workspace, scratch, env)
    digest = lean_mathlib_t0.graph_digest(lean_mathlib_t0.import_graph(workspace))
    if digest != lean_mathlib_t0.GRAPH_SHA:
        raise RuntimeError(f"Unexpected Mathlib import graph digest {digest}")
    subprocess.run(
        [str(lake), "exe", "cache", "get", lean_mathlib_t0.TARGET],
        cwd=workspace, env=env, check=True,
    )
    warmup_ms = lean_mathlib_t0.timed_build(lake, workspace, env)
    lean_path = subprocess.check_output(
        [str(lake), "env", "printenv", "LEAN_PATH"], cwd=workspace, env=env, text=True,
    ).strip()
    lean = lake.with_name("lean")
    # Give Lean only the pinned loader and dependency paths it needs.
    proof_env = {name: env[name] for name in ("ELAN_HOME", "PATH")}
    proof_env["LEAN_PATH"] = lean_path
    reference_tasks = lane3_lean_tasks.TASKS
    if version == 2:
        print("LANE3_PYTHON_PRACTICE_REFS " + json.dumps(audit_python_v2_practice(verify_wasi=True)), flush=True)
        reference_tasks += tuple(task for practice in PRACTICE_BY_STAGE.values() for task in practice)
    proofs = {
        _lean_id(task): check_generated_proof(task, task.proof, lean=lean, env=proof_env)
        for task in reference_tasks
    }
    print("LANE3_LEAN_SCORER_REFS " + json.dumps({
        "mathlib_commit": lean_mathlib_t0.MATHLIB_REV, "graph_sha256": digest,
        "warmup_ms": round(warmup_ms), "proofs": proofs,
    }), flush=True)
    if not all(record["accepted"] for record in proofs.values()):
        raise RuntimeError("Mixed scorer failed the pinned Lean reference checks")
    return build_curriculum(lean, proof_env, version=version)
