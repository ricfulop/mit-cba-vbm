"""Leak-free Lane 3 v2 Python practice fixtures (6 stages x 4 examples = 24).

Preserves all 6 v1 held Python tasks and all 6 v1 probes untouched. Adds 3
verified practice tasks per stage (24 total across 6 stages) using strictly
disjoint train-only graph fixtures (`PRACTICE_GRAPHS`), strictly disjoint task
IDs/prompts, and ONLY current/earlier stage skills with ZERO held skill pairs
(including every 2-skill subset of every 3-skill held task):
  - Stage 0 (descendants): 4 single-skill tasks
  - Stage 1 (effective_tier): 4 single-skill tasks
  - Stage 2 (ancestors): 2 single-skill + 2 safe pair {ancestors, descendants}
  - Stage 3 (depth): 2 single-skill + 2 safe pair {depth, ancestors}
  - Stage 4 (weak_tier): 2 single-skill + 2 safe pair {weak_tier, depth}
  - Stage 5 (tier_order): 2 single-skill + 2 safe pair {tier_order, weak_tier}
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from clm.lane3_python_scoring import (
    GRAPH_CONTRACT,
    graph_acceptable,
    graph_ancestors,
    graph_depth,
    graph_depths,
    graph_descendants,
    graph_effective_tiers,
    graph_order,
    graph_prompt,
    graph_reference_source,
    graph_weak,
)
from clm.lane3_python_tasks import GRAPHS as V1_GRAPHS
from clm.lane3_python_tasks import TASKS as V1_TASKS
from clm.wasi_scoring import score_case

STAGE_ORDER = (
    ("reachable-nodes-v1", "descendants"),
    ("tier-threshold-v1", "effective_tier"),
    ("ancestors-v1", "ancestors"),
    ("depth-v1", "depth"),
    ("weak-tier-v1", "weak_tier"),
    ("tier-order-v1", "tier_order"),
)

# Strictly disjoint train-only graph fixtures (both graph names and node IDs).
PRACTICE_GRAPHS: dict[str, tuple[tuple[str, int, int, tuple[tuple[str, int], ...]], ...]] = {
    "prac_empty": (
        ("prac_solo", 1, 0, ()),
    ),
    "prac_single": (
        ("prac_src", 1, 2, ()),
        ("prac_dst", 1, 0, (("prac_src", 1),)),
    ),
    "prac_chain": (
        ("prac_c0", 1, 0, ()),
        ("prac_c1", 1, 1, (("prac_c0", 1),)),
        ("prac_c2", 1, 2, (("prac_c1", 1),)),
        ("prac_c3", 1, 0, (("prac_c2", 1),)),
    ),
    "prac_fork": (
        ("prac_base", 1, 0, ()),
        ("prac_arm_a", 1, 2, (("prac_base", 1),)),
        ("prac_arm_b", 1, 1, (("prac_base", 1),)),
        ("prac_tip", 1, 0, (("prac_arm_a", 1), ("prac_arm_b", 1))),
        ("prac_island", 1, 3, ()),
    ),
}


# ---- Practice reference implementations (composed from v1 canonical helpers) ----

def graph_descendant_count(records, root):
    return len(graph_descendants(records, root))


def graph_has_descendant(records, root, target):
    return list(target) in graph_descendants(records, root)


def graph_inclusive_cone(records, root):
    return sorted([list(root), *graph_descendants(records, root)])


def graph_effective_tier_value(records, root):
    return graph_effective_tiers(records)[tuple(root)]


def graph_all_acceptable(records, keys, threshold):
    tiers = graph_effective_tiers(records)
    return all(tiers[tuple(key)] <= threshold for key in keys)


def graph_strictly_stronger_tier(records, left, right):
    tiers = graph_effective_tiers(records)
    return tiers[tuple(left)] < tiers[tuple(right)]


def graph_ancestor_count(records, root):
    return len(graph_ancestors(records, root))


def graph_connected_cone(records, root):
    keys = {tuple(k) for k in graph_ancestors(records, root)}
    keys.update(tuple(k) for k in graph_descendants(records, root))
    return [list(k) for k in sorted(keys)]


def graph_between_nodes(records, start, end):
    down = {tuple(k) for k in graph_descendants(records, start)}
    up = {tuple(k) for k in graph_ancestors(records, end)}
    return [list(k) for k in sorted(down & up)]


def graph_max_depth(records):
    depths = graph_depths(records)
    return max(depths.values(), default=0)


def graph_shallow_ancestors(records, root, max_depth):
    depths = graph_depths(records)
    return [key for key in graph_ancestors(records, root) if depths[tuple(key)] <= max_depth]


def graph_deepest_ancestor_depth(records, root):
    depths = graph_depths(records)
    ups = graph_ancestors(records, root)
    return max((depths[tuple(key)] for key in ups), default=-1)


def graph_weak_count(records, threshold):
    return len(graph_weak(records, threshold))


def graph_shallow_weak_nodes(records, tier_min, max_depth):
    depths = graph_depths(records)
    return [key for key in graph_weak(records, tier_min) if depths[tuple(key)] <= max_depth]


def graph_deep_weak_nodes(records, tier_min, min_depth):
    depths = graph_depths(records)
    return [key for key in graph_weak(records, tier_min) if depths[tuple(key)] >= min_depth]


def graph_strongest_key(records, keys):
    ordered = graph_order(records, keys)
    return list(ordered[0]) if ordered else None


def graph_ranked_weak_nodes(records, threshold):
    return graph_order(records, graph_weak(records, threshold))


def graph_top_k_weak_nodes(records, threshold, k):
    return graph_order(records, graph_weak(records, threshold))[:k]


@dataclass(frozen=True)
class PracticeExample:
    stage_task_id: str
    example_id: str
    skills: tuple[str, ...]
    description: str
    helpers: tuple[Callable, ...]
    cases: tuple[tuple[str, tuple[Any, ...], Any], ...]

    @property
    def prompt(self) -> str:
        return f"{GRAPH_CONTRACT}\n{self.description}"

    @property
    def source(self) -> str:
        fn_name = self.helpers[-1].__name__
        return "\n\n".join(inspect.getsource(h) for h in self.helpers) + f"\nsolve = {fn_name}\n"


_V1_TRAIN_BY_ID = {t.task_id: t for t in V1_TASKS if t.role == "train"}

_EXTRA_PRACTICE: tuple[PracticeExample, ...] = (
    # Stage 0: descendants (3 single-skill variations)
    PracticeExample(
        "reachable-nodes-v1", "descendant-count-v2", ("descendants",),
        "solve(records, root): Return the integer count of strict descendants of root.",
        (graph_descendants, graph_descendant_count),
        (("prac_empty", (("prac_solo", 1),), 0),
         ("prac_fork", (("prac_base", 1),), 3)),
    ),
    PracticeExample(
        "reachable-nodes-v1", "has-descendant-v2", ("descendants",),
        "solve(records, root, target): Return True iff target is a strict descendant of root.",
        (graph_descendants, graph_has_descendant),
        (("prac_fork", (("prac_base", 1), ("prac_tip", 1)), True),
         ("prac_fork", (("prac_base", 1), ("prac_island", 1)), False)),
    ),
    PracticeExample(
        "reachable-nodes-v1", "inclusive-cone-v2", ("descendants",),
        "solve(records, root): Return root and all its strict descendants in ascending key order.",
        (graph_descendants, graph_inclusive_cone),
        (("prac_empty", (("prac_solo", 1),), [["prac_solo", 1]]),
         ("prac_single", (("prac_src", 1),), [["prac_dst", 1], ["prac_src", 1]])),
    ),
    # Stage 1: effective_tier (3 single-skill variations)
    PracticeExample(
        "tier-threshold-v1", "effective-tier-value-v2", ("effective_tier",),
        "solve(records, root): Return the integer effective verification tier of root.",
        (graph_effective_tiers, graph_effective_tier_value),
        (("prac_single", (("prac_dst", 1),), 2),
         ("prac_fork", (("prac_tip", 1),), 2)),
    ),
    PracticeExample(
        "tier-threshold-v1", "all-acceptable-v2", ("effective_tier",),
        "solve(records, keys, threshold): Return True iff every key in keys has effective tier <= threshold.",
        (graph_effective_tiers, graph_all_acceptable),
        (("prac_fork", ([["prac_base", 1], ["prac_arm_b", 1]], 1), True),
         ("prac_fork", ([["prac_base", 1], ["prac_tip", 1]], 1), False)),
    ),
    PracticeExample(
        "tier-threshold-v1", "strictly-stronger-tier-v2", ("effective_tier",),
        "solve(records, left, right): Return True iff left has a strictly lower effective tier than right.",
        (graph_effective_tiers, graph_strictly_stronger_tier),
        (("prac_fork", (("prac_arm_b", 1), ("prac_tip", 1)), True),
         ("prac_fork", (("prac_arm_a", 1), ("prac_tip", 1)), False)),
    ),
    # Stage 2: ancestors (1 single-skill + 2 safe pair {ancestors, descendants})
    PracticeExample(
        "ancestors-v1", "ancestor-count-v2", ("ancestors",),
        "solve(records, root): Return the integer count of strict ancestors of root.",
        (graph_ancestors, graph_ancestor_count),
        (("prac_empty", (("prac_solo", 1),), 0),
         ("prac_fork", (("prac_tip", 1),), 3)),
    ),
    PracticeExample(
        "ancestors-v1", "connected-cone-v2", ("ancestors", "descendants"),
        "solve(records, root): Return the sorted union of strict ancestors and strict descendants of root.",
        (graph_ancestors, graph_descendants, graph_connected_cone),
        (("prac_chain", (("prac_c1", 1),), [["prac_c0", 1], ["prac_c2", 1], ["prac_c3", 1]]),
         ("prac_fork", (("prac_island", 1),), [])),
    ),
    PracticeExample(
        "ancestors-v1", "between-nodes-v2", ("ancestors", "descendants"),
        "solve(records, start, end): Return sorted keys that are both strict descendants of start and strict ancestors of end.",
        (graph_descendants, graph_ancestors, graph_between_nodes),
        (("prac_fork", (("prac_base", 1), ("prac_tip", 1)), [["prac_arm_a", 1], ["prac_arm_b", 1]]),
         ("prac_fork", (("prac_island", 1), ("prac_tip", 1)), [])),
    ),
    # Stage 3: depth (1 single-skill + 2 safe pair {depth, ancestors})
    PracticeExample(
        "depth-v1", "max-graph-depth-v2", ("depth",),
        "solve(records): Return the maximum longest-path depth in edges across all nodes in records.",
        (graph_depths, graph_max_depth),
        (("prac_empty", (), 0),
         ("prac_chain", (), 3)),
    ),
    PracticeExample(
        "depth-v1", "shallow-ancestors-v2", ("depth", "ancestors"),
        "solve(records, root, max_depth): Return sorted strict ancestors of root with longest-path depth <= max_depth.",
        (graph_depths, graph_ancestors, graph_shallow_ancestors),
        (("prac_chain", (("prac_c3", 1), 1), [["prac_c0", 1], ["prac_c1", 1]]),
         ("prac_fork", (("prac_tip", 1), 0), [["prac_base", 1]])),
    ),
    PracticeExample(
        "depth-v1", "deepest-ancestor-depth-v2", ("depth", "ancestors"),
        "solve(records, root): Return the largest depth among strict ancestors of root, or -1 if root has none.",
        (graph_depths, graph_ancestors, graph_deepest_ancestor_depth),
        (("prac_chain", (("prac_c3", 1),), 2),
         ("prac_empty", (("prac_solo", 1),), -1)),
    ),
    # Stage 4: weak_tier (1 single-skill + 2 safe pair {weak_tier, depth})
    PracticeExample(
        "weak-tier-v1", "weak-tier-count-v2", ("weak_tier",),
        "solve(records, threshold): Return the integer count of blocks with effective tier >= threshold.",
        (graph_effective_tiers, graph_weak, graph_weak_count),
        (("prac_fork", (2,), 3),
         ("prac_fork", (3,), 1)),
    ),
    PracticeExample(
        "weak-tier-v1", "shallow-weak-nodes-v2", ("weak_tier", "depth"),
        "solve(records, tier_min, max_depth): Return sorted keys with effective tier >= tier_min and depth <= max_depth.",
        (graph_depths, graph_effective_tiers, graph_weak, graph_shallow_weak_nodes),
        (("prac_fork", (2, 1), [["prac_arm_a", 1], ["prac_island", 1]]),
         ("prac_chain", (2, 2), [["prac_c2", 1]])),
    ),
    PracticeExample(
        "weak-tier-v1", "deep-weak-nodes-v2", ("weak_tier", "depth"),
        "solve(records, tier_min, min_depth): Return sorted keys with effective tier >= tier_min and depth >= min_depth.",
        (graph_depths, graph_effective_tiers, graph_weak, graph_deep_weak_nodes),
        (("prac_fork", (2, 2), [["prac_tip", 1]]),
         ("prac_chain", (2, 2), [["prac_c2", 1], ["prac_c3", 1]])),
    ),
    # Stage 5: tier_order (1 single-skill + 2 safe pair {tier_order, weak_tier})
    PracticeExample(
        "tier-order-v1", "strongest-key-v2", ("tier_order",),
        "solve(records, keys): Return the first key in keys ordered by ascending effective tier then key, or None if empty.",
        (graph_effective_tiers, graph_order, graph_strongest_key),
        (("prac_fork", ([["prac_tip", 1], ["prac_arm_b", 1], ["prac_island", 1]],), ["prac_arm_b", 1]),
         ("prac_fork", ([],), None)),
    ),
    PracticeExample(
        "tier-order-v1", "ranked-weak-nodes-v2", ("tier_order", "weak_tier"),
        "solve(records, threshold): Return all blocks with effective tier >= threshold sorted by ascending effective tier, then key.",
        (graph_effective_tiers, graph_weak, graph_order, graph_ranked_weak_nodes),
        (("prac_fork", (2,), [["prac_arm_a", 1], ["prac_tip", 1], ["prac_island", 1]]),
         ("prac_fork", (4,), [])),
    ),
    PracticeExample(
        "tier-order-v1", "top-k-weak-nodes-v2", ("tier_order", "weak_tier"),
        "solve(records, threshold, k): Return the first k blocks with effective tier >= threshold ordered by effective tier, then key.",
        (graph_effective_tiers, graph_weak, graph_order, graph_top_k_weak_nodes),
        (("prac_fork", (2, 2), [["prac_arm_a", 1], ["prac_tip", 1]]),
         ("prac_fork", (2, 0), [])),
    ),
)


def python_v2_stage_examples(stage_task_id: str) -> tuple[tuple[str, str, str], ...]:
    """Return 4 (example_id, prompt, reference_source) tuples for a v1 Python stage."""
    if stage_task_id not in _V1_TRAIN_BY_ID:
        raise KeyError(f"Unknown Lane 3 Python stage task_id: {stage_task_id}")
    base_task = _V1_TRAIN_BY_ID[stage_task_id]
    rows: list[tuple[str, str, str]] = [
        (f"python/{base_task.task_id}", graph_prompt(base_task), graph_reference_source(base_task))
    ]
    for ex in _EXTRA_PRACTICE:
        if ex.stage_task_id == stage_task_id:
            rows.append((f"python/{ex.example_id}", ex.prompt, ex.source))
    if len(rows) != 4:
        raise RuntimeError(f"Expected 4 examples for stage {stage_task_id}, got {len(rows)}")
    return tuple(rows)


def practice_records(graph_name: str) -> list[list[Any]]:
    return [
        [[block_id, version], own_tier, [[pid, pver] for pid, pver in parents]]
        for block_id, version, own_tier, parents in PRACTICE_GRAPHS[graph_name]
    ]


def audit_python_v2_practice(*, verify_wasi: bool = False) -> dict[str, int]:
    """Fail-closed audit verifying zero leakage and 100% reference execution across all 24 examples."""
    eval_tasks = [t for t in V1_TASKS if t.role in ("probe", "held")]
    held_tasks = [t for t in V1_TASKS if t.role == "held"]
    eval_ids = {t.task_id for t in eval_tasks}
    eval_prompts = {graph_prompt(t) for t in eval_tasks}
    eval_graph_names = {g for t in eval_tasks for g, _, _ in t.cases}
    eval_node_ids = {
        block_id
        for g in eval_graph_names
        for block_id, _, _, _ in V1_GRAPHS[g]
    }
    forbidden_skill_pairs = {
        frozenset(pair)
        for t in held_tasks
        for pair in combinations(t.skills, 2)
    }
    forbidden_skill_sets = {frozenset(t.skills) for t in held_tasks}

    # Graph & node disjointness
    if set(PRACTICE_GRAPHS) & set(V1_GRAPHS):
        raise ValueError("PRACTICE_GRAPHS shares graph names with v1 GRAPHS")
    prac_node_ids = {
        block_id
        for rows in PRACTICE_GRAPHS.values()
        for block_id, _, _, _ in rows
    }
    if prac_node_ids & eval_node_ids:
        raise ValueError(f"PRACTICE_GRAPHS shares node IDs with eval graphs: {prac_node_ids & eval_node_ids}")

    seen_skills: set[str] = set()
    all_ids: list[str] = []
    all_prompts: list[str] = []
    cases_passed = 0

    for stage_idx, (stage_id, stage_skill) in enumerate(STAGE_ORDER):
        seen_skills.add(stage_skill)
        stage_examples = python_v2_stage_examples(stage_id)
        for ex_id, prompt, _ in stage_examples:
            raw_id = ex_id.removeprefix("python/")
            if raw_id in eval_ids:
                raise ValueError(f"Practice ID collides with eval ID: {raw_id}")
            if prompt in eval_prompts:
                raise ValueError(f"Practice prompt collides with eval prompt: {raw_id}")
            all_ids.append(ex_id)
            all_prompts.append(prompt)

        stage_extras = [ex for ex in _EXTRA_PRACTICE if ex.stage_task_id == stage_id]
        if len(stage_extras) != 3:
            raise ValueError(f"Stage {stage_id} expected 3 extra examples, got {len(stage_extras)}")
        for ex in stage_extras:
            sk = frozenset(ex.skills)
            if stage_skill not in sk:
                raise ValueError(f"{ex.example_id} missing current stage skill {stage_skill}")
            if not sk <= seen_skills:
                raise ValueError(f"{ex.example_id} uses future skill outside {seen_skills}: {sk}")
            if stage_idx < 2 and len(sk) != 1:
                raise ValueError(f"Early stage {stage_id} must be single-skill only: {ex.example_id}")
            if sk in forbidden_skill_sets:
                raise ValueError(f"{ex.example_id} matches held skill set {sk}")
            for pair in combinations(ex.skills, 2):
                if frozenset(pair) in forbidden_skill_pairs:
                    raise ValueError(f"{ex.example_id} contains forbidden held skill pair {pair}")
            source = ex.source
            if not verify_wasi:
                ns: dict[str, Any] = {}
                exec(compile(source, f"<{ex.example_id}>", "exec"), ns)
                solve = ns["solve"]
            for gname, args, expected in ex.cases:
                records = practice_records(gname)
                correct = (score_case(source, "solve", [records, *args], expected) == "correct"
                           if verify_wasi else solve(records, *args) == expected)
                if not correct:
                    raise ValueError(f"{ex.example_id} reference failed on {gname}{args}")
                cases_passed += 1

    if len(all_ids) != 24 or len(set(all_ids)) != 24:
        raise ValueError("Expected 24 unique practice example IDs")
    if len(set(all_prompts)) != 24:
        raise ValueError("Expected 24 unique practice prompts")

    return {
        "n_stages": len(STAGE_ORDER),
        "n_examples": len(all_ids),
        "n_extra_examples": len(_EXTRA_PRACTICE),
        "n_cases_passed": cases_passed,
    }
