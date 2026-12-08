"""JSON graph contract for the Lane 3 WASI Python evaluator."""

from __future__ import annotations

import inspect

from clm.lane3_python_tasks import GRAPHS, Task
from clm.wasi_scoring import score_case

GRAPH_CONTRACT = (
    "Return only a Python function named solve. "
    "The topologically ordered records are lists [key, own_tier, parents]. "
    "Every block key is a list [block_id, version]. "
    "An effective tier is the maximum own tier over the block and all of its ancestors. "
    "Return keys as lists. The evaluator treats Python lists and tuples as the same JSON array."
)

TASK_CONTRACTS = {
    "strict_descendants": (
        "solve(records, root): List all strict descendants of root in ascending key order.",
        "graph_descendants",
    ),
    "acceptable_tier": (
        "solve(records, root, threshold): Return a bool for whether root's effective tier is at most threshold.",
        "graph_acceptable",
    ),
    "tier_filtered_impact": (
        "solve(records, root, threshold): List eligible strict descendants in ascending key order. "
        "A descendant is eligible if its effective tier is at most threshold.",
        "graph_filtered",
    ),
    "tier_priority_review": (
        "solve(records, root, threshold): List strict descendants whose effective tier is at most threshold. "
        "Sort by ascending effective tier, then ascending key.",
        "graph_priority",
    ),
    "strict_ancestors": (
        "solve(records, root): Return all strict ancestors of root in ascending key order.",
        "graph_ancestors",
    ),
    "dependency_depth": (
        "solve(records, root): Return the length in edges of a longest path from a source to root.",
        "graph_depth",
    ),
    "weak_tier_nodes": (
        "solve(records, threshold): Return all block keys with effective tier >= threshold in ascending key order.",
        "graph_weak",
    ),
    "rank_by_effective_tier": (
        "solve(records, keys): Sort the given block keys by increasing effective tier and then by key.",
        "graph_order",
    ),
    "eligible_ancestors": (
        "solve(records, root, threshold): Return sorted strict ancestors of root whose effective tier is <= threshold.",
        "graph_eligible_upstream",
    ),
    "depth_limited_impact": (
        "solve(records, root, threshold): Return sorted strict descendants of root whose longest path from any source "
        "has at most threshold edges.",
        "graph_limited_impact",
    ),
    "weak_descendants": (
        "solve(records, root, threshold): Return sorted strict descendants of root whose effective tier is >= threshold.",
        "graph_weak_scope",
    ),
    "ancestor_review_order": (
        "solve(records, root): Return strict ancestors of root in increasing effective tier order, then key order.",
        "graph_upstream_order",
    ),
}


def graph_descendants(records, root):
    reached = {tuple(root)}
    for key, _, parents in records:
        if any(tuple(parent) in reached for parent in parents):
            reached.add(tuple(key))
    reached.remove(tuple(root))
    return [list(key) for key in sorted(reached)]


def graph_effective_tiers(records):
    tiers = {}
    for key, own_tier, parents in records:
        tiers[tuple(key)] = max([own_tier, *(tiers[tuple(parent)] for parent in parents)])
    return tiers


def graph_acceptable(records, root, threshold):
    return graph_effective_tiers(records)[tuple(root)] <= threshold


def graph_filtered(records, root, threshold):
    tiers = graph_effective_tiers(records)
    return [key for key in graph_descendants(records, root) if tiers[tuple(key)] <= threshold]


def graph_priority(records, root, threshold):
    tiers = graph_effective_tiers(records)
    return sorted(graph_filtered(records, root, threshold), key=lambda key: (tiers[tuple(key)], key))


def graph_ancestors(records, root):
    reached = {tuple(root)}
    for key, _, parents in reversed(records):
        if tuple(key) in reached:
            reached.update(tuple(parent) for parent in parents)
    reached.remove(tuple(root))
    return [list(key) for key in sorted(reached)]


def graph_depths(records):
    depths = {}
    for key, _, parents in records:
        depths[tuple(key)] = max((depths[tuple(parent)] + 1 for parent in parents), default=0)
    return depths


def graph_depth(records, root):
    return graph_depths(records)[tuple(root)]


def graph_weak(records, threshold):
    tiers = graph_effective_tiers(records)
    return [list(key) for key in sorted(tiers) if tiers[key] >= threshold]


def graph_order(records, keys):
    tiers = graph_effective_tiers(records)
    return sorted(keys, key=lambda key: (tiers[tuple(key)], key))


def graph_eligible_upstream(records, root, threshold):
    tiers = graph_effective_tiers(records)
    return [key for key in graph_ancestors(records, root) if tiers[tuple(key)] <= threshold]


def graph_limited_impact(records, root, threshold):
    depths = graph_depths(records)
    return [key for key in graph_descendants(records, root) if depths[tuple(key)] <= threshold]


def graph_weak_scope(records, root, threshold):
    weak = {tuple(key) for key in graph_weak(records, threshold)}
    return [key for key in graph_descendants(records, root) if tuple(key) in weak]


def graph_upstream_order(records, root):
    return graph_order(records, graph_ancestors(records, root))


def graph_prompt(task: Task) -> str:
    description, _ = TASK_CONTRACTS[task.reference.__name__]
    if task.role == "probe":
        description = task.prompt
    return f"{GRAPH_CONTRACT}\n{description}"


def graph_reference_source(task: Task) -> str:
    name = TASK_CONTRACTS[task.reference.__name__][1]
    helpers = {
        "graph_descendants": (graph_descendants,),
        "graph_acceptable": (graph_effective_tiers, graph_acceptable),
        "graph_filtered": (graph_descendants, graph_effective_tiers, graph_filtered),
        "graph_priority": (graph_descendants, graph_effective_tiers, graph_filtered, graph_priority),
        "graph_ancestors": (graph_ancestors,),
        "graph_depth": (graph_depths, graph_depth),
        "graph_weak": (graph_effective_tiers, graph_weak),
        "graph_order": (graph_effective_tiers, graph_order),
        "graph_eligible_upstream": (graph_ancestors, graph_effective_tiers, graph_eligible_upstream),
        "graph_limited_impact": (graph_descendants, graph_depths, graph_limited_impact),
        "graph_weak_scope": (graph_descendants, graph_effective_tiers, graph_weak, graph_weak_scope),
        "graph_upstream_order": (graph_ancestors, graph_effective_tiers, graph_order, graph_upstream_order),
    }
    return "\n\n".join(inspect.getsource(helper) for helper in helpers[name]) + f"\nsolve = {name}\n"


def score_graph_submission(task: Task, source: str) -> dict[str, str]:
    """Score the supplied function on fixed graph inputs; the gold stays on the host."""
    # Keep the fixture index in the ID because one graph can have multiple thresholds.
    verdicts = {}
    for index, (graph, arguments, expected) in enumerate(task.cases):
        records = [((block_id, version), own_tier, parents)
                   for block_id, version, own_tier, parents in GRAPHS[graph]]
        verdicts[f"{task.task_id}/{graph}/{index}"] = score_case(
            source, "solve", [records, *arguments], expected,
        )
    return verdicts
