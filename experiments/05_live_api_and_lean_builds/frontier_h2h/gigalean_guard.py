"""Live GigaLean tools behind Lane 1B's fail-closed guard.

lane1b_denylist_env.py is vendored byte for byte from experiments/07_phase4_lane1b_isolation at fb30ee1
(git blob f46a99de0433be0d603fbdb673405e6f802b774a), and test_lane1b_guard checks that hash. Every route of
GigaLeanRLMEnv goes through the guard, so a held-out argument, path or result is refused before the env reads or
fetches anything, and the guard's audit counts every file it served.

The guard refuses a search query that names a task paper. Every pilot prompt names its own paper (20 of 20 eval
rows in stage0_lean_tasks_4c.jsonl), and plain RAG searches with the prompt, so scrub_query removes the held-out ids
from query text only. The model still sees the whole prompt, and search hits are filtered as before.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .lane1b_denylist_env import Denylist as GuardDenylist
from .lane1b_denylist_env import DenylistGigaLeanEnv, make_proxy

# The guard's own candidate pattern for a yymm.nnnnn id in any spelling. The scrub must match it exactly.
_CANDIDATE = re.compile(r"(?<!\d)(\d{4})[._\-/ ]?(\d{5})(?!\d)")


def scrub_query(text: str, deny: GuardDenylist) -> str:
    """Replace each held-out id in a search query with a space. Raises ValueError if the guard would still refuse it."""

    def _cut(m: re.Match) -> str:
        return " " if m.group(1) + m.group(2) in deny.id_digits else m.group(0)

    out = _CANDIDATE.sub(_cut, text)
    if deny.text_denied(out):
        raise ValueError("query still names a task paper after the scrub")
    return out


def build_env(
    gigalean_root: Any,
    exclusions: dict[str, Any],
    rlm_module: Any,
) -> tuple[Any, DenylistGigaLeanEnv, Callable[[str], str]]:
    """Return (env, guard, scrub): the object EnvTools calls, the guard behind it for the audit, and the query scrub.

    Built once per live run. rlm_module is the imported gigalean.rlm_env, so this module never imports the checkout.
    """
    deny = GuardDenylist(exclusions)
    guard = DenylistGigaLeanEnv(rlm_module.GigaLeanRLMEnv(gigalean_root), deny)
    return make_proxy(guard.call), guard, lambda text: scrub_query(text, deny)
