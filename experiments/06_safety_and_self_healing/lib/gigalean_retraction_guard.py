"""Persist revision-scoped retirement events in a GigaLean bridge database."""

import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

GUARD_SCHEMA = """
CREATE TABLE IF NOT EXISTS retired_upstream_revisions (
    dep_repo TEXT NOT NULL,
    dep_path TEXT NOT NULL,
    pinned_sha TEXT NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (dep_repo, dep_path, pinned_sha)
);

CREATE TRIGGER IF NOT EXISTS guard_verified_dependency_insert
BEFORE INSERT ON block_deps
BEGIN
    SELECT RAISE(ABORT, 'missing or retracted CLM parent')
    WHERE NEW.dep_repo = 'clm' AND (
        NEW.dep_path = NEW.block_id OR NOT EXISTS (
            SELECT 1 FROM blocks WHERE block_id = NEW.dep_path AND status = 'ACTIVE'
        )
    );
    SELECT RAISE(ABORT, 'retired upstream dependency')
    WHERE EXISTS (
        SELECT 1 FROM retired_upstream_revisions AS retired
        WHERE retired.dep_repo = NEW.dep_repo AND retired.dep_path = NEW.dep_path
          AND (retired.pinned_sha = '' OR NEW.pinned_sha IN ('HEAD', retired.pinned_sha))
    );
END;
"""

# Follow every recorded edge, including through previously retracted parents.
# UNION suppresses duplicates for shared descendants and terminates on old cycles.
AFFECTED = """
WITH RECURSIVE affected(block_id) AS (
    SELECT block_id FROM block_deps
    WHERE dep_repo = :repo AND dep_path = :path
      AND (:sha = '' OR pinned_sha IN ('HEAD', :sha))
    UNION
    SELECT deps.block_id FROM block_deps AS deps
    JOIN affected ON deps.dep_path = affected.block_id
    WHERE deps.dep_repo = 'clm'
)
SELECT blocks.block_id FROM blocks JOIN affected USING (block_id)
WHERE blocks.status = 'ACTIVE'
ORDER BY blocks.block_id
"""


class GigaLeanRetractionGuard:
    """Use alongside the stock store, whose registration transaction runs the trigger."""

    def __init__(self, verified_store):
        self.db_path = verified_store.db_path
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript(GUARD_SCHEMA)

    def retract_affected(self, repo, path, *, reason, pinned_sha=None):
        """Retire one pinned revision, or the entire path if no SHA is supplied."""
        if not repo or repo == "clm" or not path:
            raise ValueError("Expected an upstream repository and path")
        if pinned_sha is not None and not re.fullmatch(r"[0-9a-f]{40}", pinned_sha):
            raise ValueError("Expected a full lowercase Git revision")
        params = {"repo": repo, "path": path, "sha": pinned_sha or "", "reason": reason}
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO retired_upstream_revisions (dep_repo, dep_path, pinned_sha, reason)
                VALUES (:repo, :path, :sha, :reason)
                ON CONFLICT (dep_repo, dep_path, pinned_sha) DO NOTHING
                """,
                params,
            )
            affected = [row[0] for row in conn.execute(AFFECTED, params)]
            conn.executemany(
                """
                UPDATE blocks SET status = 'RETRACTED', retracted_at = ?, retraction_reason = ?
                WHERE block_id = ?
                """,
                ((timestamp, reason, block_id) for block_id in affected),
            )
            survivors = [row[0] for row in conn.execute(AFFECTED, params)]
        return {"retracted_blocks": affected, "surviving_blocks": survivors}
