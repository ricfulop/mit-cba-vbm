"""Exact scope-isolated sub-call leakage filter for Lane B compositional suites.

Root-input disjointness is not sufficient: an intermediate training state can
equal a held-out evaluation sub-call input. This module removes every training
episode whose `(op, input_state)` keys intersect seen-eval, held-2hop, or
held-3hop episodes, then re-draws from the full non-eval root-state pool so
enough clean training coverage remains.
"""

from __future__ import annotations

from typing import Any, Sequence

from clm.pretrained_slowloop_tasks import (
    MOD,
    CompositionalEpisode,
    StageData,
    eval_chain,
)


def episode_subcalls(ep: Any) -> set[tuple[int, tuple[int, int]]]:
    """All scope-isolated ``(op, input_state)`` sub-calls used by an episode."""
    states = [ep.x, *ep.intermediates]
    return {
        (int(op), (int(state[0]), int(state[1])))
        for op, state in zip(ep.ops, states, strict=True)
    }


def filter_subcall_leakage(
    suite: Any, stages: Sequence[Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Return leakage-free ``StageData`` objects plus an auditable manifest."""
    eval_episodes = [ep for stg in suite.stages for ep in stg.eval_episodes]
    eval_episodes += list(suite.held_out_2hop) + list(suite.held_out_3hop)
    forbidden: set[tuple[int, tuple[int, int]]] = set()
    for ep in eval_episodes:
        forbidden |= episode_subcalls(ep)

    eval_root_inputs = {ep.x for ep in eval_episodes}
    candidate_states = [
        (a, b) for a in range(MOD) for b in range(MOD) if (a, b) not in eval_root_inputs
    ]
    filtered: list[Any] = []
    per_stage: list[dict[str, Any]] = []
    for stg in stages:
        clean: list[Any] = []
        for x in candidate_states:
            mids, y = eval_chain(stg.pair, x)
            ep = CompositionalEpisode(
                stage_idx=stg.stage_idx,
                ops=tuple(stg.pair),
                x=x,
                intermediates=mids,
                y=y,
                split="train_seen_subcall_filtered",
            )
            if not (episode_subcalls(ep) & forbidden):
                clean.append(ep)
        if not clean:
            raise AssertionError(f"No leakage-free training episodes remain for stage {stg.stage_idx}")
        n_replay = min(len(stg.replay_episodes), len(clean))
        filtered.append(
            StageData(
                stage_idx=stg.stage_idx,
                pair=stg.pair,
                train_episodes=tuple(clean),
                replay_episodes=tuple(clean[:n_replay]),
                eval_episodes=stg.eval_episodes,
            )
        )
        per_stage.append(
            {
                "stage": stg.stage_idx,
                "pair": list(stg.pair),
                "train_before_suite_sample": len(stg.train_episodes),
                "candidate_root_states": len(candidate_states),
                "train_after": len(clean),
                "replay_after": n_replay,
            }
        )

    train_keys: set[tuple[int, tuple[int, int]]] = set()
    for stg in filtered:
        for ep in stg.train_episodes:
            train_keys |= episode_subcalls(ep)
    overlap = train_keys & forbidden
    if overlap:
        raise AssertionError(f"Sub-call leakage survived filtering: {len(overlap)} keys")
    manifest = {
        "forbidden_eval_subcall_keys": len(forbidden),
        "train_subcall_keys_after": len(train_keys),
        "post_filter_overlap_count": len(overlap),
        "per_stage": per_stage,
        "scope": "seen-eval + held-2hop + held-3hop, op+input-state exact keys",
    }
    return filtered, manifest