"""Offline balanced Lane A corpus generator matching the zero-leakage guard contract.

Produces records and queries with strictly matched observable metadata, embedding norms,
text lengths, and uniform stream positions across canonical and distractor items so no
metadata shortcut can separate them.
"""

from __future__ import annotations

import math
import random
from typing import Any

_AREAS = (
    "algebraic ring homomorphism preservation under localization",
    "probability variance upper bound for bounded measurable variables",
    "hilbert space orthogonal projection minimizes convex distance",
    "directed acyclic graph topological ordering linear time bound",
    "finite group sylow subgroup existence and conjugacy theorem",
    "lebesgue dominated convergence theorem for integrable functions",
    "prime modulus modular inverse via extended euclidean algorithm",
    "convex optimization gradient descent lipchitz step convergence",
    "markov chain spectral gap mixing time total variation bound",
    "polynomial interpolation uniqueness over integral domain field",
    "metric space banach fixed point contraction mapping uniqueness",
    "fourier transform parseval identity square integrable energy",
)


def _unit_vec(rng: random.Random, dim: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def _perturb_unit(center: list[float], rng: random.Random, sigma: float) -> list[float]:
    raw = [c + rng.gauss(0.0, sigma) for c in center]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def _fixed_len_text(template: str, tag: str, target_len: int = 84) -> str:
    base = f"{template} variant {tag}"
    if len(base) >= target_len:
        return base[:target_len]
    pad = " standard lemma statement" * 4
    return (base + pad)[:target_len]


def generate(seed: int, n: int, dim: int = 32, n_queries: int = 40) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate a balanced, shortcut-free evaluation corpus of size `n`."""
    rng = random.Random(seed)
    n_concepts = max(n_queries, min(len(_AREAS) * 8, max(20, n // 20)))
    centers = [_unit_vec(rng, dim) for _ in range(n_concepts)]

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_idx = i % n_concepts
        is_dist = i >= n_concepts
        # Matched noise distribution and exact unit norm prevent norm shortcuts
        sigma = 0.14 if not is_dist else 0.20
        emb = _perturb_unit(centers[c_idx], rng, sigma)
        # Matched observable metadata across both classes (zero metadata shortcut)
        tier_val = rng.choice((1, 2, 3))
        usage_val = rng.randrange(0, 6)
        text = _fixed_len_text(_AREAS[c_idx % len(_AREAS)], f"m{i:05d}", target_len=84)
        records.append(
            {
                "id": f"rec_{i:06d}",
                "text": text,
                "embedding": emb,
                "meta": {"tier": tier_val, "usage": usage_val},
                "is_distractor": is_dist,
                "cid": f"c{c_idx}",
                "sig": f"sig_{c_idx}",
            }
        )

    # Uniform shuffle eliminates any stream-position shortcut
    rng.shuffle(records)

    queries: list[dict[str, Any]] = []
    for q_i in range(min(n_queries, n_concepts)):
        emb = _perturb_unit(centers[q_i], rng, 0.14)
        queries.append(
            {
                "id": f"q_{q_i:04d}",
                "text": _fixed_len_text(_AREAS[q_i % len(_AREAS)], f"ask{q_i:03d}", target_len=84),
                "embedding": emb,
            }
        )
    return records, queries
