"""Lane 4C Lean checker: blip's LeanSide, behind the wrapper's Checker.

LeanSide (experiments/07_phase4/lean_calibrate.py, pinned at 05b7041) checks a tactic proof against a
task dict that carries the statement text and the paper root. A 4C Lean row carries file, name, span
and two hashes instead. lean_task() rebuilds the dict from the checked-out file with stage0's own
helpers, and refuses any row whose hashes do not match the manifest.

Nothing here builds Lean on import or in a dry run. start_lean_side() starts LeanSide, whose run() fetches
formal-papers at the pinned SHA from GitHub and installs Lean (apt, elan, lake). The CLI calls it only in a live
run with Lean rows. No test calls it on a real LeanSide, and that build is not authorized yet. LeanChecker
refuses a LeanSide that has not finished building.
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from typing import Any

from .manifest import Task

NEEDED_EXTRA = ("file", "name", "span", "file_sha256", "statement_sha256")


class LeanRowError(ValueError):
    """A Lean row cannot be checked as recorded: its file, statement or paper does not match the checkout."""


def load_side(side_dir: str | Path) -> tuple[Any, Any]:
    """Import stage0_lean_curriculum and lean_calibrate from a 07_phase4 directory. Returns (stage0, lean_calibrate).

    orx_run is stubbed, as lean_to_4c_jsonl.py does. The import is lazy, so the dry run never needs Lean.
    """
    side_dir = Path(side_dir)
    if not (side_dir / "lean_calibrate.py").is_file():
        raise FileNotFoundError(f"no lean_calibrate.py in {side_dir}")
    if str(side_dir) not in sys.path:
        sys.path.insert(0, str(side_dir))
    sys.modules.setdefault("orx_run", types.ModuleType("orx_run"))
    import stage0_lean_curriculum as s0  # noqa: E402
    import lean_calibrate  # noqa: E402

    return s0, lean_calibrate


def paper_of(file: str) -> str:
    """The Lean project a file belongs to: its first two path components, as stage0's paper_dirs() finds them.

    Matches the paper field of all 576 records in blip's preverify manifest.
    """
    path = Path(file)
    parts = path.parts
    if path.is_absolute() or len(parts) < 3 or ".." in parts:
        raise LeanRowError(f"{file!r} is not under a two-level paper directory")
    return "/".join(parts[:2])


def lean_task(row: Task, repo: str | Path, s0: Any) -> dict:
    """The task dict LeanSide.check takes, rebuilt from the file under `repo`.

    Mirrors stage0's extract_tasks: the file must hash to file_sha256, and the statement is the
    comment-stripped span before `:= by`, which must hash to statement_sha256. Raises LeanRowError otherwise.
    """
    repo = Path(repo)
    missing = [key for key in NEEDED_EXTRA if key not in row.extra]
    if missing:
        raise LeanRowError(f"{row.task_id}: no {missing} in the row")
    file, name = row.extra["file"], row.extra["name"]
    paper = paper_of(file)
    if not (repo / paper / "lakefile.toml").is_file():
        raise LeanRowError(f"{row.task_id}: no lakefile.toml for paper {paper}")
    src = (repo / file).read_text(encoding="utf-8", errors="replace")
    if s0.h(src) != row.extra["file_sha256"]:
        raise LeanRowError(f"{row.task_id}: file differs from the manifest")
    clean = s0.strip_comments(src)
    if len(clean) != len(src):
        raise LeanRowError(f"{row.task_id}: comment stripping changed the file length")
    a, b = row.extra["span"]
    body = clean[a:b].rstrip()
    sep = body.find(":= by")
    if sep < 0:
        raise LeanRowError(f"{row.task_id}: the span has no ':= by'")
    statement = body[:sep].rstrip()
    if s0.h(re.sub(r"\s+", " ", statement.split(name, 1)[-1]).strip()) != row.extra["statement_sha256"]:
        raise LeanRowError(f"{row.task_id}: statement differs from the manifest")
    return {"task_id": row.task_id, "file": file, "name": name, "span": [a, b],
            "statement": statement, "paper": paper}


def verify_rows(rows: list[Task], repo: str | Path, s0: Any) -> int:
    """Rebuild every Lean row from the checkout before any model call.

    Returns the Lean row count. Raises on the first mismatch.
    """
    lean_rows = [row for row in rows if row.domain == "lean4"]
    for row in lean_rows:
        lean_task(row, repo, s0)
    return len(lean_rows)


class LeanChecker:
    """Scores lean4 rows through a LeanSide whose build has finished. Wire it as Checker(lean=LeanChecker(...))."""

    def __init__(self, side: Any, s0: Any) -> None:
        if side.is_alive():
            raise RuntimeError("LeanSide is still building: join it before checking")
        if side.error is not None:
            raise RuntimeError(f"LeanSide failed: {side.error}")
        if side.lake is None:
            raise RuntimeError("LeanSide has no Lean toolchain: run it and join it first")
        self._side = side
        self._s0 = s0

    def check(self, row: Task, answer: str) -> bool:
        task = lean_task(row, self._side.repo, self._s0)
        if not self._side.built.get(task["paper"], False):
            raise LeanRowError(f"{row.task_id}: paper {task['paper']} did not build")
        return bool(self._side.check(task, answer)["pass"])


def paper_set(rows: list[Task]) -> list[str]:
    """The Lean projects the rows belong to, sorted: the papers LeanSide builds."""
    return sorted({paper_of(row.extra["file"]) for row in rows if row.domain == "lean4"})


def start_lean_side(
    s0: Any, lean_calibrate: Any, repo: str | Path, rows: list[Task], work_dir: str | Path
) -> LeanChecker:
    """Start LeanSide on the papers of these Lean rows, wait for its build, and return its checker. Live runs only.

    Refused before any build: a row pinned to a SHA other than stage0's PAPERS_SHA, and a row that does not match
    the checkout at `repo`. Then LeanSide starts. LeanChecker re-verifies each row against LeanSide's own clone.
    """
    lean_rows = [row for row in rows if row.domain == "lean4"]
    if not lean_rows:
        raise ValueError("no Lean rows: LeanSide would build nothing")
    other = sorted({row.pinned_sha for row in lean_rows if row.pinned_sha != s0.PAPERS_SHA})
    if other:
        raise LeanRowError(f"rows pinned to {other}, not the LeanSide pin {s0.PAPERS_SHA}")
    verify_rows(lean_rows, repo, s0)
    side = lean_calibrate.LeanSide(Path(work_dir), paper_set(lean_rows))
    side.start()
    side.join()
    return LeanChecker(side, s0)
