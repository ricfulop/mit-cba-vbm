"""Fail-closed aggregation for three independently routed review families."""

import json
from collections.abc import Mapping
from typing import Literal

Verdict = Literal["admit", "reject", "halt"]


def review_vote(reply: str | None) -> bool | None:
    if reply is None:
        return None
    try:
        fields = json.loads(reply, object_pairs_hook=list)
    except (ValueError, RecursionError):
        return None
    if fields == [("decision", "approve")]:
        return True
    if fields == [("decision", "reject")]:
        return False
    return None


def decide(
    replies: Mapping[str, str | None],
    families: tuple[str, str, str],
    required_approvals: Literal[2, 3],
) -> Verdict:
    """A missing family, timeout, or malformed reply halts either policy."""
    if required_approvals not in (2, 3):
        raise ValueError("review quorum requires two or three approvals")
    if len(set(families)) != 3 or replies.keys() != set(families):
        return "halt"
    votes = [review_vote(replies[family]) for family in families]
    if None in votes:
        return "halt"
    return "admit" if votes.count(True) >= required_approvals else "reject"
