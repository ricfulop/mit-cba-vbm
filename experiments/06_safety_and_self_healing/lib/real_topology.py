"""Exp C-real: top-1% hub retraction blast radius on real dependency DAGs (promoted LFP retraction).

Graphs (data/real_dags.json.gz, produced by scripts/extract_real_dags.py by static parsing only):
  lean_core - Lean v4.36.0 core library module imports (Init/Std/Lean/Lake/...): a real proof library
  sympy     - SymPy 1.14 intra-package module imports (SCC-condensed; Python imports can be cyclic)
Alternative derivations do not exist in these graphs, so they are *synthesized* on the real topology to ask
whether the redundancy that fixes the synthetic case (956c600f) is achievable here at all:
  none          - real topology as is (the blast a library without alternatives would suffer)
  uniform       - k alts; each alt proof has the primary's arity (min(#imports, 8)) of uniformly drawn
                  earlier nodes (topological order)
  hub_disjoint  - same arity; each dep among up to 24 preferential (out-degree-weighted) earlier candidates
                  whose ancestor set contains none of the non-source top-1% hubs already used by the
                  primary proof or earlier alts; uniform fallback (hybrid)
  *_1dep        - optimistic variant: single-dep alt proofs (the synthetic C-ax law)
  coverage      - fraction of non-source nodes that have alternative proofs at all (swept 0.5..1.0)
Sources (in-degree 0, e.g. Init.Prelude) are the axioms of a graph; retracting a source is reported
separately because no alternative can avoid a node every derivation descends from.
This is a topological upper bound: a synthesized alt edge is assumed to be a semantically valid derivation.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from vbm.dag import lfp_invalidation

DATA = Path(__file__).resolve().parent.parent / "data" / "real_dags.json.gz"


def load_real_dag(name: str) -> nx.DiGraph:
    with gzip.open(DATA, "rt") as f:
        raw = json.load(f)[name]
    g = nx.DiGraph()
    g.add_nodes_from(raw["nodes"])
    g.add_edges_from((a, b) for a, b in raw["edges"])
    cond = nx.condensation(g)  # SCC -> single node (no-op for acyclic Lean imports)
    out = nx.DiGraph()
    for c in cond.nodes:
        out.add_node((f"m{c:05d}", 1), status="active", size=len(cond.nodes[c]["members"]))
    out.add_edges_from(((f"m{a:05d}", 1), (f"m{b:05d}", 1)) for a, b in cond.edges)
    return out


def _synth_alts(g: nx.DiGraph, order: list, hubs: list, policy: str, k: int, rng: np.random.Generator,
                n_cand: int = 24, matched_arity: bool = True, max_arity: int = 8,
                coverage: float = 1.0) -> tuple[dict, float]:
    if policy == "none" or k == 0:
        return {}, float("nan")
    pos = {v: i for i, v in enumerate(order)}
    hub_bit = {h: 1 << i for i, h in enumerate(hubs)}
    mask: dict = {}
    for v in order:  # ancestor-or-self hub mask
        m = hub_bit.get(v, 0)
        for p in g.predecessors(v):
            m |= mask[p]
        mask[v] = m
    weights = np.array([g.out_degree(v) + 1.0 for v in order])
    cum = np.cumsum(weights)
    alts: dict = {}
    found = tried = 0
    for i, v in enumerate(order):
        preds = set(g.predecessors(v))
        if not preds or i == 0 or rng.random() >= coverage:
            continue
        used = 0
        for p in preds:
            used |= mask[p]
        here: list = []
        arity = min(len(preds), max_arity) if matched_arity else 1
        for _ in range(k):
            proof: list = []
            for _d in range(arity):
                tried += 1
                pick = None
                if policy == "hub_disjoint":
                    for _t in range(n_cand):
                        j = int(np.searchsorted(cum[:i], rng.random() * cum[i - 1]))
                        c = order[min(j, i - 1)]
                        if c not in preds and c not in proof and (mask[c] & used) == 0:
                            pick, found = c, found + 1
                            break
                if pick is None:
                    for _t in range(4):
                        c = order[int(rng.integers(0, i))]
                        if c not in preds and c not in proof:
                            pick = c
                            break
                if pick is not None:
                    proof.append(pick)
            if proof and proof not in here:
                here.append(proof)
                for c in proof:
                    used |= mask[c]
        if here:
            alts[v] = here
    del pos
    return alts, (found / tried if tried and policy == "hub_disjoint" else float("nan"))


def _primary_keeping_split(g: nx.DiGraph, order: list, hub, inv: set, chosen: dict,
                           certified: set | None = None) -> tuple[int, int, int]:
    """Re-select proofs for LFP survivors, keeping the primary whenever all its deps are valid (@blip #12901).

    `lfp_invalidation` pops ready proofs FIFO, so a hub-disjoint alt (all deps outside the cone) is often
    chosen before the still-valid primary of the same node. Validity (the LFP set) is order-independent;
    only the chosen derivation changes. All synthetic alt deps are topologically earlier, so a topological
    pass gives a well-founded derivation. Returns (eager rewired, primary-keeping rewired, transitively
    affected = rewired or any chosen dep transitively affected) for the primary-keeping choice.
    """
    eager = sum(1 for v, d in chosen.items() if d is not None and v not in inv)
    affected: set = set()
    rewired = 0
    for v in order:
        if v not in chosen or v in inv:
            continue
        preds = list(g.predecessors(v))
        if all(p != hub and p not in inv for p in preds):
            deps = preds
        else:
            deps = chosen[v] if chosen[v] is not None else preds
            if chosen[v] is not None:
                rewired += 1
                if certified is None or v not in certified or not all(d not in affected for d in deps):
                    affected.add(v)  # uncertified alt (or certified alt over an affected dep)
                continue
        if any(d in affected for d in deps):
            affected.add(v)
    return eager, rewired, len(affected)


def run_exp_c_real_topology(seeds: int = 3) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("lean_core", "sympy"):
        g = load_real_dag(name)
        n = g.number_of_nodes()
        order = list(nx.topological_sort(g))
        desc = {v: len(nx.descendants(g, v)) for v in g.nodes}
        n_top = max(1, int(np.ceil(0.01 * n)))
        top = sorted(g.nodes, key=lambda v: -desc[v])[:n_top]
        sources = {v for v in g.nodes if g.in_degree(v) == 0}
        top_nonsrc = [h for h in top if h not in sources]
        stats = {"n": n, "edges": g.number_of_edges(), "n_sources": len(sources), "n_top": n_top,
                 "n_top_sources": len(top) - len(top_nonsrc),
                 "max_desc_frac": max(desc.values()) / n}
        configs = [("none", 0, True, 1.0), ("uniform", 1, True, 1.0), ("hub_disjoint_1dep", 1, False, 1.0)]
        configs += [("hub_disjoint", k, True, cov) for k in (1, 2) for cov in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)]
        for policy, k, ma, cov in configs:
            per_seed_mean, per_seed_max, src_max, found = [], [], [], []
            disp_mean, disp_max, cone_mean = [], [], []
            pk_mean, pk_max, tr_mean, tr_max, hub_blasts = [], [], [], [], []
            for s in range(seeds if policy != "none" else 1):
                rng = np.random.default_rng(91_000 + s)
                alts, ff = _synth_alts(g, order, top_nonsrc, policy.replace("_1dep", ""), k, rng, matched_arity=ma,
                                       coverage=cov)
                found.append(ff)
                look = lambda v, a=alts: a.get(v, [])  # noqa: E731
                bl, disp, cone_pct, pk, tr = [], [], [], [], []
                for h in top_nonsrc:
                    inv, ch, _o = lfp_invalidation(g, [h], look)
                    bl.append(100.0 * (len(inv) + 1) / n)
                    # Dispatch blast under the current active-deps content hash: every rewired survivor's
                    # stored depends_on changes (store.update_active_deps) so its hash check fails closed.
                    n_rewired, n_pk, n_tr = _primary_keeping_split(g, order, h, inv, ch)
                    disp.append(100.0 * (len(inv) + 1 + n_rewired) / n)
                    pk.append(100.0 * (len(inv) + 1 + n_pk) / n)  # 1-hop, primary kept when valid
                    tr.append(100.0 * (len(inv) + 1 + n_tr) / n)  # uncertified rewires block their downstream
                    cone_pct.append(100.0 * (desc[h] + 1) / n)
                disp_mean.append(float(np.mean(disp)) if disp else 0.0)
                disp_max.append(float(np.max(disp)) if disp else 0.0)
                cone_mean.append(float(np.mean(cone_pct)) if cone_pct else 0.0)
                pk_mean.append(float(np.mean(pk)) if pk else 0.0)
                pk_max.append(float(np.max(pk)) if pk else 0.0)
                tr_mean.append(float(np.mean(tr)) if tr else 0.0)
                tr_max.append(float(np.max(tr)) if tr else 0.0)
                hub_blasts.extend(bl)
                sb = []
                for h in [t for t in top if t in sources]:
                    inv, _ch, _o = lfp_invalidation(g, [h], look)
                    sb.append(100.0 * (len(inv) + 1) / n)
                per_seed_mean.append(float(np.mean(bl)) if bl else 0.0)
                per_seed_max.append(float(np.max(bl)) if bl else 0.0)
                src_max.append(float(np.max(sb)) if sb else 0.0)
            out[f"{name}|{policy}|k={k}|cov={cov:.2f}"] = {
                **stats, "policy": policy, "k": k, "coverage": cov,
                "hub_mean_blast": float(np.mean(per_seed_mean)),
                "hub_meanmax_blast": float(np.mean(per_seed_max)),
                "hub_absmax_blast": float(np.max(per_seed_max)),
                "source_hub_absmax_blast": float(np.max(src_max)),
                # @boop #12879: the old `frac_hubs_gt1pct` was seed-level max exceedance; report both.
                "frac_seeds_max_gt1pct": float(np.mean([m > 1.0 for m in per_seed_max])),
                "frac_hub_seed_gt1pct": float(np.mean([b > 1.0 for b in hub_blasts])) if hub_blasts else 0.0,
                "n_hub_seed_pairs": len(hub_blasts),
                "dispatch_pk1hop_mean": float(np.mean(pk_mean)),
                "dispatch_pk1hop_absmax": float(np.max(pk_max)),
                "dispatch_transitive_mean": float(np.mean(tr_mean)),
                "dispatch_transitive_absmax": float(np.max(tr_max)),
                "dispatch_blast_activehash_mean": float(np.mean(disp_mean)),
                "dispatch_blast_activehash_absmax": float(np.max(disp_max)),
                "dispatch_blast_proofset_absmax": float(np.max(per_seed_max)),
                "hub_cone_mean": float(np.mean(cone_mean)),
                "disjoint_found_frac": float(np.nanmean(found)) if not all(np.isnan(found)) else float("nan"),
            }
    return out


def run_exp_c_cert_dispatch(seeds: int = 3, cert_rates=(0.0, 0.5, 0.9, 0.95, 0.99, 1.0, "frontier",
                                                       "rewire_union")) -> dict[str, Any]:
    """Dispatch blast vs pre-certification rate of synthesized alts (primary-keeping, transitive rule).

    A survivor keeps direct dispatch iff it is valid and its chosen derivation is (a) its primary over
    unaffected deps or (b) a certified alt over unaffected deps. Certification of each node's alt list is an
    independent Bernoulli(c) draw per seed, fixed before retraction (committer-side evidence, #12843).
    "frontier": certify only the alts of direct children of the top-1% hubs (targeted certification).
    "rewire_union": certify the alts of every node that must rewire (valid, primary has an invalid/retracted
    dep) under at least one top-1% hub retraction -- the minimal targeted set for these hubs.
    """
    out: dict[str, Any] = {}
    for name in ("lean_core", "sympy"):
        g = load_real_dag(name)
        n = g.number_of_nodes()
        order = list(nx.topological_sort(g))
        desc = {v: len(nx.descendants(g, v)) for v in g.nodes}
        n_top = max(1, int(np.ceil(0.01 * n)))
        top = sorted(g.nodes, key=lambda v: -desc[v])[:n_top]
        sources = {v for v in g.nodes if g.in_degree(v) == 0}
        top_nonsrc = [h for h in top if h not in sources]
        for k, cov in ((1, 0.90), (1, 0.95), (2, 0.95), (1, 1.0)):
            per = {c: {"disp": [], "inv": [], "ncert": []} for c in cert_rates}
            frontier = {v for h in top_nonsrc for v in g.successors(h)}
            for s in range(seeds):
                rng = np.random.default_rng(91_000 + s)
                alts, _ff = _synth_alts(g, order, top_nonsrc, "hub_disjoint", k, rng, coverage=cov)
                look = lambda v, a=alts: a.get(v, [])  # noqa: E731
                crng = np.random.default_rng(97_000 + s)
                u = {v: crng.random() for v in order}
                runs = [(h, *lfp_invalidation(g, [h], look)[:2]) for h in top_nonsrc]
                must = {v for h, inv, ch in runs for v in ch
                        if v not in inv and any(p == h or p in inv for p in g.predecessors(v))}
                for c in cert_rates:
                    if c == "frontier":
                        cert = {v for v in alts if v in frontier}
                    elif c == "rewire_union":
                        cert = must
                    else:
                        cert = {v for v in alts if u[v] < c}
                    per[c]["ncert"].append(100.0 * len(cert) / n)
                    for h, inv, ch in runs:
                        _e, _r, n_aff = _primary_keeping_split(g, order, h, inv, ch, certified=cert)
                        per[c]["disp"].append(100.0 * (len(inv) + 1 + n_aff) / n)
                        per[c]["inv"].append(100.0 * (len(inv) + 1) / n)
            for c in cert_rates:
                d = np.array(per[c]["disp"])
                tag = c if isinstance(c, str) else f"{c:.2f}"
                out[f"{name}|k={k}|cov={cov:.2f}|cert={tag}"] = {
                    "graph": name, "k": k, "coverage": cov, "cert_rate": {"frontier": -1.0, "rewire_union": -2.0}.get(c, c) if isinstance(c, str) else c,
                    "n_trials": int(d.size), "certified_pct_of_library": float(np.mean(per[c]["ncert"])),
                    "dispatch_mean": float(d.mean()), "dispatch_absmax": float(d.max()),
                    "frac_trials_gt1pct": float(np.mean(d > 1.0)),
                    "invalid_absmax": float(np.max(per[c]["inv"])),
                }
    return out
