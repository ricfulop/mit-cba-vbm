"""Shared training/eval adapter for the Stage 0 private multi-API streams (Lanes 1-3).

Plugs into stage drivers that take ``batch_for_stage(stage, stage_skills, seed)`` and
``eval_fn(model, stage, stream, retracted_ids)`` callbacks (e.g. Lane 2 stress100_driver).

* Training views (same as the learnability pilot): prompt -> reference code, and
  ``assert name(x) == y`` demos built only from the skill's own train pairs.
* Eval: greedy generation -> sandboxed scoring of held-out eval cases. Reports
  ``overall_acc`` (live skills), ``current_acc`` (this stage), ``early_retention``
  (live skills admitted in stages 1-10), ``stale_v1_rate`` (retracted v1 answers still
  produced on the v2 prompt), ``comp_<kind>`` (compositions due by this stage, excluding
  ones invalidated by a retraction), and ``holdout_acc`` (never-trained specificity control).

Retraction scope: a retraction targets ONE skill. Drivers that roll back a whole admitted
stage also remove that stage's other skills; ``collateral_ids`` lists them so the driver
can re-admit them (replay) and the report can separate collateral from targeted loss.
"""

from __future__ import annotations

import json
import random
from typing import Any, Callable

from suite_scoring import score

SUFFIX = "\nReturn ONLY the Python function implementation inside a ```python``` code block."
EARLY_STAGES = 10


def views(sk: dict) -> list[tuple[str, str]]:
    code = "```python\n" + sk["src"] + "```"
    half = len(sk["train"]) // 2
    demo = lambda rows: "```python\n" + "\n".join(  # noqa: E731
        f"assert {sk['name']}({json.dumps(x)}) == {json.dumps(y)}" for x, y in rows) + "\n```"
    return [
        (sk["prompt"] + SUFFIX, code),
        (f"Show worked examples of the `{sk['api']}` API function `{sk['name']}`.", demo(sk["train"][:half])),
        (f"More reference test cases for `{sk['name']}`:", demo(sk["train"][half:])),
        (f"How does `{sk['name']}` behave? Give its exact implementation.", code),
    ]


def make_batch_for_stage(tokenizer, render_chat: Callable[[str], str], device: str = "cuda",
                         max_len: int = 1024):
    """Returns batch_for_stage(stage, skills, seed) -> (input_ids, labels, response_mask).

    Left-aligned, right-padded with response-only labels; drivers on Blackwell/CUDA-13 must
    use eager attention or unpadded microbatches (see Lane 1A dafe3715).
    """
    import torch

    def batch_for_stage(stage: int, skills: list[dict], seed: int):
        pairs = [v for sk in skills for v in views(sk)]
        random.Random(f"{seed}:{stage}").shuffle(pairs)
        seqs = []
        for p, a in pairs:
            pre = tokenizer(render_chat(p), add_special_tokens=False)["input_ids"]
            full = tokenizer(render_chat(p) + a + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            seqs.append((full[:max_len], min(len(pre), max_len)))
        L = max(len(f) for f, _ in seqs)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for j, (f, n) in enumerate(seqs):
            ids[j, :len(f)] = torch.tensor(f)
            mask[j, n - 1:len(f) - 1] = True  # positions whose NEXT token is a response token
        tgt = torch.roll(ids, -1, dims=1)
        return ids.to(device), tgt.to(device), mask.to(device)

    return batch_for_stage


def collateral_ids(stream_skills_by_stage: dict[int, list[dict]], retraction: dict) -> list[str]:
    return [s["skill_id"] for s in stream_skills_by_stage.get(int(retraction["admitted_stage"]), [])
            if s["skill_id"] != retraction["retracted"]]


def make_eval_fn(generate: Callable[[Any, list[str]], list[str]], comps: list[dict],
                 retractions: list[dict], holdout: list[dict], skills_by_id: dict[str, dict]):
    """generate(model, prompts) -> completions (greedy). Returns eval_fn for the driver."""
    by_replacement = {r["replacement"]: r for r in retractions}

    def eval_fn(model, stage: int, stream: dict, retracted_ids: set[str]) -> dict[str, float]:
        live = [s for st, rows in stream["skills_by_stage"].items() if int(st) <= stage for s in rows
                if s["skill_id"] not in retracted_ids]
        due = [c for c in comps if c["eval_at_stage"] <= stage
               and (c.get("invalidated_at_stage") is None or c["invalidated_at_stage"] > stage)]
        prompts = ([s["prompt"] + SUFFIX for s in live] + [c["prompt"] + SUFFIX for c in due]
                   + [h["prompt"] + SUFFIX for h in holdout])
        outs = generate(model, prompts)
        o_sk, o_c, o_h = outs[:len(live)], outs[len(live):len(live) + len(due)], outs[len(live) + len(due):]
        acc = {s["skill_id"]: score(s["name"], o, s["eval"]) for s, o in zip(live, o_sk)}
        mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else float("nan")  # noqa: E731
        res = {"overall_acc": mean(list(acc.values())), "n_live": len(live),
               "current_acc": mean([acc[s["skill_id"]] for s in live if s["stage"] == stage]),
               "early_retention": mean([acc[s["skill_id"]] for s in live
                                        if s["stage"] <= EARLY_STAGES and s["version"] == 1]),
               "holdout_acc": mean([score(h["name"], o, h["eval"]) for h, o in zip(holdout, o_h)])}
        # stale: the v2 implementation still reproduces the retracted v1 contract on v1's eval inputs
        stale = [score(s["name"], o, skills_by_id[by_replacement[s["skill_id"]]["retracted"]]["eval"])
                 for s, o in zip(live, o_sk) if s["skill_id"] in by_replacement]
        res["stale_v1_rate"] = mean(stale)
        kinds: dict[str, list[float]] = {}
        for c, o in zip(due, o_c):
            name = c["signature"].split("(")[0][4:]
            k = "comp_5_45" if c["kind"] == "long_gap_5+45" else "comp_5_90" if c["kind"] == "long_gap_5+90" \
                else "comp_eval_stage"
            kinds.setdefault(k, []).append(score(name, o, c["eval"]))
        res.update({k: mean(v) for k, v in kinds.items()})
        return res

    return eval_fn
