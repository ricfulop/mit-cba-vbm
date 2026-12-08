"""Trusted Python task fixtures for CLM dependency-graph skill transfer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import networkx as nx

from clm.dag import BlockDAG
from clm.schema import Tier


def strict_descendants(dag, root):
    return sorted(dag.descendants_topo([root]))


def acceptable_tier(dag, node, threshold):
    return int(dag.compute_effective_tier(node)) <= threshold


def tier_filtered_impact(dag, root, threshold):
    """Keep eligible strict descendants in canonical key order."""
    return [
        node for node in strict_descendants(dag, root)
        if acceptable_tier(dag, node, threshold)
    ]


def tier_priority_review(dag, root, threshold):
    """Prioritize strongest eligible strict descendants, then break ties by key."""
    return sorted(tier_filtered_impact(dag, root, threshold),
                  key=lambda node: (int(dag.compute_effective_tier(node)), node))


def immediate_only(dag, root, threshold):
    return sorted(node for node in dag.graph.successors(root)
                  if acceptable_tier(dag, node, threshold))


def own_tier_only(dag, root, threshold):
    return [node for node in strict_descendants(dag, root)
            if int(dag.graph.nodes[node]["own_tier"]) <= threshold]


def strict_ancestors(dag, key):
    return sorted(nx.ancestors(dag.graph, key))


def dependency_depth(dag, key):
    upstream = {*strict_ancestors(dag, key), key}
    return nx.dag_longest_path_length(dag.graph.subgraph(upstream))


def weak_tier_nodes(dag, threshold):
    return sorted(key for key in dag.graph if int(dag.compute_effective_tier(key)) >= threshold)


def rank_by_effective_tier(dag, keys):
    return sorted(keys, key=lambda key: (int(dag.compute_effective_tier(key)), key))


def eligible_ancestors(dag, key, threshold):
    return [ancestor for ancestor in strict_ancestors(dag, key) if acceptable_tier(dag, ancestor, threshold)]


def depth_limited_impact(dag, root, threshold):
    return [key for key in strict_descendants(dag, root) if dependency_depth(dag, key) <= threshold]


def weak_descendants(dag, root, threshold):
    weak_keys = set(weak_tier_nodes(dag, threshold))
    return [key for key in strict_descendants(dag, root) if key in weak_keys]


def ancestor_review_order(dag, key):
    return rank_by_effective_tier(dag, strict_ancestors(dag, key))


@dataclass(frozen=True)
class Task:
    task_id: str
    role: str
    prompt: str
    skills: tuple[str, ...]
    reference: Callable
    cases: tuple[tuple[str, tuple, object], ...]
    controls: tuple[Callable, ...] = ()


TASKS = (
    Task(
        "reachable-nodes-v1", "train",
        "Write strict_descendants(dag, root). Return all strict downstream node keys sorted by key.",
        ("descendants",), strict_descendants,
        (("empty", (("isolated", 1),), []),
         ("single", (("origin", 1),), [("target", 1)])),
    ),
    Task(
        "tier-threshold-v1", "train",
        "Write acceptable_tier(dag, node, threshold). Compare the node's effective verification tier with the maximum allowed tier.",
        ("effective_tier",), acceptable_tier,
        (("single", (("target", 1), 1), False),
         ("single", (("target", 1), 2), True)),
    ),
    Task(
        "release-impact-v1", "held",
        "Write tier_filtered_impact(dag, root, threshold). List keys impacted by a root change that still meet the effective verification tier cut. Return keys in ascending order and exclude the root.",
        ("descendants", "effective_tier"), tier_filtered_impact,
        (("fanout", (("release", 3), 2), [("alpha", 2), ("zeta", 4)]),
         ("fanout", (("release", 3), 0), []),
         ("deep_chain", (("root", 1), 2), [("chain_leaf", 1), ("chain_mid", 1), ("chain_start", 1)]),
         ("diamond", (("root", 1), 1), [("left", 1)]),
         ("versioned", (("root", 1), 1), [("stage", 1), ("stage", 2)]),
         ("root_inherits", (("root", 1), 2), [("child", 1), ("grandchild", 1)]),
         ("disjoint", (("root", 1), 2), [("affected", 1), ("affected", 3)]),
         ("tier_priority", (("root", 1), 2), [("a_weak", 1), ("m_mid", 1), ("z_strong", 1)])),
        (immediate_only, own_tier_only),
    ),
    Task(
        "review-priority-v1", "held",
        "Write tier_priority_review(dag, root, threshold). For a root revision, build the review queue of downstream blocks at or below the effective tier limit. Put stronger tiers first and break ties by key.",
        ("descendants", "effective_tier", "tier_order"), tier_priority_review,
        (("fanout", (("release", 3), 2), [("zeta", 4), ("alpha", 2)]),
         ("fanout", (("release", 3), 1), [("zeta", 4)]),
         ("deep_chain", (("root", 1), 2), [("chain_mid", 1), ("chain_start", 1), ("chain_leaf", 1)]),
         ("diamond", (("root", 1), 2), [("left", 1), ("join", 1), ("right", 1), ("tail", 1)]),
         ("versioned", (("root", 1), 1), [("stage", 1), ("stage", 2)]),
         ("root_inherits", (("root", 1), 1), []),
         ("disjoint", (("root", 1), 2), [("affected", 3), ("affected", 1)]),
         ("tier_priority", (("root", 1), 2), [("z_strong", 1), ("m_mid", 1), ("a_weak", 1)])),
        (tier_filtered_impact,),
    ),
)

TASKS += (
    Task("ancestors-v1", "train", "List strict dependencies of the target.", ("ancestors",), strict_ancestors,
         (("train_chain", (("train_leaf", 1),), [("train_mid", 1), ("train_root", 1)]),
          ("empty", (("isolated", 1),), []))),
    Task("depth-v1", "train", "Find the longest dependency-chain length.", ("depth",), dependency_depth,
         (("train_chain", (("train_leaf", 1),), 2), ("empty", (("isolated", 1),), 0))),
    Task("weak-tier-v1", "train", "Find all blocks meeting a minimum tier number.", ("weak_tier",), weak_tier_nodes,
         (("single", (1,), [("origin", 1), ("target", 1)]),
          ("train_chain", (2,), [("train_leaf", 1)]))),
    Task("tier-order-v1", "train", "Order selected blocks by effective tier.", ("tier_order",), rank_by_effective_tier,
         (("train_chain", ((("train_leaf", 1), ("train_mid", 1), ("train_root", 1)),),
           [("train_root", 1), ("train_mid", 1), ("train_leaf", 1)]),
          ("single", ((("target", 1), ("origin", 1)),), [("origin", 1), ("target", 1)]))),
    Task("probe-descendants-v1", "probe", "solve(records, root): Return sorted downstream consumers, excluding root.",
         ("descendants",), strict_descendants, (
             ("probe_diamond", (("probe_seed", 1),), [("probe_a", 1), ("probe_b", 1), ("probe_join", 1)]),
             ("probe_diamond", (("probe_a", 1),), [("probe_join", 1)]),
         )),
    Task("probe-tier-v1", "probe", "solve(records, root, threshold): Is the inherited tier at or under the threshold?",
         ("effective_tier",), acceptable_tier, (
             ("probe_diamond", (("probe_join", 1), 2), True),
             ("probe_diamond", (("probe_join", 1), 1), False),
         )),
    Task("probe-ancestors-v1", "probe", "solve(records, root): Return sorted upstream prerequisites, excluding root.",
         ("ancestors",), strict_ancestors, (
             ("probe_diamond", (("probe_join", 1),), [("probe_a", 1), ("probe_b", 1), ("probe_seed", 1)]),
             ("probe_diamond", (("probe_seed", 1),), []),
         )),
    Task("probe-depth-v1", "probe", "solve(records, root): Count edges along a longest chain ending at root.",
         ("depth",), dependency_depth, (
             ("probe_diamond", (("probe_join", 1),), 2),
             ("probe_diamond", (("probe_seed", 1),), 0),
         )),
    Task("probe-weak-v1", "probe", "solve(records, threshold): List sorted blocks with effective tier at least threshold.",
         ("weak_tier",), weak_tier_nodes, (
             ("probe_diamond", (2,), [("probe_a", 1), ("probe_join", 1)]),
             ("probe_diamond", (3,), []),
         )),
    Task("probe-rank-v1", "probe", "solve(records, keys): Order supplied blocks by effective tier, then by block key.",
         ("tier_order",), rank_by_effective_tier, (
             ("probe_diamond", ((("probe_join", 1), ("probe_b", 1), ("probe_a", 1)),),
              [("probe_b", 1), ("probe_a", 1), ("probe_join", 1)]),
             ("probe_diamond", ((),), []),
         )),
    Task("eligible-upstream-v1", "held", "Filter the prerequisite cone by inherited tier.",
         ("ancestors", "effective_tier"), eligible_ancestors, (
             ("diamond", (("tail", 1), 1), [("left", 1), ("root", 1)]),
             ("root_inherits", (("grandchild", 1), 1), []),
         )),
    Task("limited-impact-v1", "held", "Apply a longest-chain depth limit to downstream blocks.",
         ("descendants", "depth"), depth_limited_impact, (
             ("diamond", (("root", 1), 2), [("join", 1), ("left", 1), ("right", 1)]),
             ("deep_chain", (("chain_start", 1), 2), [("chain_mid", 1)]),
         )),
    Task("weak-scope-v1", "held", "Return weak-tier blocks inside the strict downstream cone.",
         ("descendants", "weak_tier"), weak_descendants, (
             ("versioned", (("root", 1), 3), [("indirect", 1), ("stage", 3)]),
             ("disjoint", (("unrelated", 1), 1), []),
         )),
    Task("prioritized-prerequisites-v1", "held", "Build a tier-prioritized queue of upstream dependencies.",
         ("ancestors", "tier_order"), ancestor_review_order, (
             ("diamond", (("tail", 1),), [("root", 1), ("left", 1), ("join", 1), ("right", 1)]),
             ("root_inherits", (("root", 1),), [("parent", 1)]),
         )),
)


GRAPHS = {
    "empty": (("isolated", 1, 0, ()),),
    "single": (("origin", 1, 2, ()), ("target", 1, 0, (("origin", 1),))),
    "train_chain": (
        ("train_root", 1, 0, ()),
        ("train_mid", 1, 1, (("train_root", 1),)),
        ("train_leaf", 1, 2, (("train_mid", 1),)),
    ),
    "probe_diamond": (
        ("probe_seed", 1, 0, ()),
        ("probe_a", 1, 2, (("probe_seed", 1),)),
        ("probe_b", 1, 1, (("probe_seed", 1),)),
        ("probe_join", 1, 0, (("probe_a", 1), ("probe_b", 1))),
    ),
    "fanout": (
        ("release", 3, 0, ()),
        ("zeta", 4, 1, (("release", 3),)),
        ("alpha", 2, 2, (("zeta", 4),)),
        ("branch", 1, 3, (("release", 3),)),
        ("quiet", 1, 0, (("branch", 1),)),
        ("elsewhere", 1, 0, ()),
    ),
    "deep_chain": (
        ("root", 1, 0, ()),
        ("chain_start", 1, 1, (("root", 1),)),
        ("chain_mid", 1, 0, (("chain_start", 1),)),
        ("chain_leaf", 1, 2, (("chain_mid", 1),)),
    ),
    "diamond": (
        ("root", 1, 0, ()),
        ("right", 1, 2, (("root", 1),)),
        ("left", 1, 1, (("root", 1),)),
        ("join", 1, 0, (("right", 1), ("left", 1))),
        ("tail", 1, 0, (("join", 1),)),
    ),
    "versioned": (
        ("root", 1, 0, ()),
        ("stage", 2, 1, (("root", 1),)),
        ("stage", 1, 1, (("root", 1),)),
        ("stage", 3, 3, (("root", 1),)),
        ("indirect", 1, 0, (("stage", 3),)),
    ),
    "root_inherits": (
        ("parent", 1, 2, ()),
        ("root", 1, 0, (("parent", 1),)),
        ("child", 1, 0, (("root", 1),)),
        ("grandchild", 1, 1, (("child", 1),)),
        ("weaker", 1, 3, (("root", 1),)),
    ),
    "disjoint": (
        ("root", 1, 0, ()),
        ("affected", 1, 2, (("root", 1),)),
        ("affected", 3, 1, (("root", 1),)),
        ("unrelated", 1, 0, ()),
        ("affected", 2, 0, (("unrelated", 1),)),
    ),
    "tier_priority": (
        ("root", 1, 0, ()),
        ("a_weak", 1, 2, (("root", 1),)),
        ("z_strong", 1, 0, (("root", 1),)),
        ("m_mid", 1, 1, (("z_strong", 1),)),
    ),
}


def build_graph(name):
    dag = BlockDAG()
    for key, version, tier, parents in GRAPHS[name]:
        dag.add_node((key, version), Tier(tier), parents)
    return dag


def fixture_hits(task: Task, candidate: Callable) -> list[bool]:
    """Replay a trusted reference or known negative control."""
    return [
        candidate(build_graph(graph), *arguments) == expected
        for graph, arguments, expected in task.cases
    ]
