"""Dependency DAG, effective-tier propagation, and topological retraction cascade."""

from __future__ import annotations

from typing import TYPE_CHECKING

import networkx as nx

from clm.schema import NodeKey, RetractReport, Status, Tier

if TYPE_CHECKING:
    from clm.cache import MemoCache
    from clm.store import SQLiteBlockStore


class BlockDAG:
    """Directed acyclic dependency graph over immutable (block_id, version) nodes."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()

    def add_node(
        self,
        key: NodeKey,
        own_tier: Tier,
        deps: list[NodeKey] | tuple[NodeKey, ...],
        status: Status = "active",
    ) -> Tier:
        """Insert a block node with dependency edges dep -> key and validate acyclicity."""
        for dep in deps:
            if dep == key:
                raise ValueError(f"Self-dependency forbidden for {key}")
            if dep not in self.graph:
                raise ValueError(f"Missing dependency node {dep}")
            if key in self.graph and nx.has_path(self.graph, key, dep):
                raise ValueError(f"Cycle detected adding dependency {dep} -> {key}")

        self.graph.add_node(key, own_tier=Tier(own_tier), status=status)
        for dep in deps:
            self.graph.add_edge(dep, key)

        eff = self.compute_effective_tier(key)
        self.graph.nodes[key]["effective_tier"] = eff
        return eff

    def compute_effective_tier(self, key: NodeKey) -> Tier:
        """Compute eff_tier(b) = max(own_tier(b), max_{d in deps} eff_tier(d))."""
        own = Tier(self.graph.nodes[key]["own_tier"])
        max_dep = Tier.T0_LEAN_KERNEL
        for dep in self.graph.predecessors(key):
            dep_eff = self.graph.nodes[dep].get("effective_tier")
            if dep_eff is None:
                dep_eff = self.compute_effective_tier(dep)
                self.graph.nodes[dep]["effective_tier"] = dep_eff
            if dep_eff > max_dep:
                max_dep = Tier(dep_eff)
        eff = Tier(max(int(own), int(max_dep)))
        self.graph.nodes[key]["effective_tier"] = eff
        return eff

    def descendants_topo(self, roots: list[NodeKey]) -> list[NodeKey]:
        """Return all strict descendants of `roots` ordered topologically."""
        desc: set[NodeKey] = set()
        for root in roots:
            if root in self.graph:
                desc.update(nx.descendants(self.graph, root))
        if not desc:
            return []
        sub = self.graph.subgraph(desc)
        return list(nx.topological_sort(sub))

    def retract(
        self,
        block_id: str,
        reason: str,
        store: SQLiteBlockStore | None = None,
        cache: MemoCache | None = None,
        version: int | None = None,
        alt_proofs_map: dict[NodeKey, list[list[NodeKey]]] | None = None,
    ) -> RetractReport:
        """Execute Algorithm 6.4 invalidation cascade across DAG, cache, and training rows."""
        targets = [
            node
            for node in self.graph.nodes
            if node[0] == block_id and (version is None or node[1] == version)
        ]
        if not targets:
            raise KeyError(f"Block {block_id} (version={version}) not found in DAG")

        for tgt in targets:
            self.graph.nodes[tgt]["status"] = "retracted"
            if store is not None:
                store.set_status(tgt, "retracted")

        ordered_desc = self.descendants_topo(targets)
        invalidated: set[NodeKey] = set(targets)
        suspect_nodes: list[NodeKey] = []
        survived_nodes: list[NodeKey] = []

        for node in ordered_desc:
            if store is not None:
                alt_sets = store.get_alt_proofs(node)
            elif alt_proofs_map is not None:
                alt_sets = alt_proofs_map.get(node, [])
            else:
                alt_sets = []
            repaired_deps: list[NodeKey] | None = None
            for alt in alt_sets:
                if alt and all(
                    dep in self.graph
                    and dep not in invalidated
                    and self.graph.nodes[dep]["status"] == "active"
                    for dep in alt
                ):
                    repaired_deps = alt
                    break

            if repaired_deps is not None:
                # Rewire node to its valid alternative proof and recompute effective tier.
                for old_dep in list(self.graph.predecessors(node)):
                    self.graph.remove_edge(old_dep, node)
                for new_dep in repaired_deps:
                    self.graph.add_edge(new_dep, node)
                new_eff = self.compute_effective_tier(node)
                self.graph.nodes[node]["status"] = "active"
                if store is not None:
                    store.update_active_deps(node, repaired_deps, new_eff)
                survived_nodes.append(node)
            else:
                self.graph.nodes[node]["status"] = "suspect"
                invalidated.add(node)
                suspect_nodes.append(node)
                if store is not None:
                    store.set_status(node, "suspect")

        evicted = cache.evict_nodes(invalidated) if cache is not None else 0
        excluded = store.exclude_training_rows(invalidated) if store is not None else 0

        return RetractReport(
            root_block_id=block_id,
            reason=reason,
            retracted_nodes=tuple(targets),
            suspect_nodes=tuple(suspect_nodes),
            survived_via_alt=tuple(survived_nodes),
            evicted_cache_entries=evicted,
            excluded_training_rows=excluded,
        )
