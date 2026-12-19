from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from filelock import FileLock
from dataclasses import dataclass
from pathlib import Path

# source -> (chunk table, key column, item column, cursor table, cursor key column)
_SOURCE_TABLES = {
    "pr": ("pr_chunk_sources", "repo", "pr_number", "pr_sync_cursors", "repo"),
    "issue": ("issue_chunk_sources", "repo", "issue_number", "issue_sync_cursors", "repo"),
    "jira": ("jira_chunk_sources", "instance_url", "ticket_key", "jira_sync_cursors", "cursor_key"),
    "slack": ("slack_chunk_sources", "channel_id", None, "slack_sync_cursors", "channel_id"),
    "session": ("session_chunk_sources", "session_id", None, "session_sync_cursors", "cursor_key"),
}


@dataclass
class RepoState:
    path: str
    commit: str  # "" when unknown or not a git checkout
    last_indexed: str | None
    attempted_at: str | None = None
    outcome: str = ""
    files_failed: int = 0


class MetadataDB:
    def __init__(self, db_path: str) -> None:
        self._path = Path(db_path).resolve()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._migrate_add_repo_column()
        self._migrate_drop_fts()
        self._migrate_add_indexed_commit()
        self._create_tables()

    def ensure_doc_id_version(self) -> None:
        """Upgrade legacy stores on document indexing, leaving read-only searches alone."""
        # A collision can leave a hash without any chunk mappings. Track the
        # document ID upgrade on the hash row so those files are rebuilt too.
        def versioned() -> bool:
            return any(row[1] == "doc_id_version" for row in self._conn.execute(
                "PRAGMA table_info(file_hashes)"
            ))

        if not versioned():
            # Separate repos may start their first refresh concurrently.
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if not versioned():
                    self._conn.execute(
                        "ALTER TABLE file_hashes ADD COLUMN doc_id_version INTEGER NOT NULL DEFAULT 0"
                    )

    def _migrate_add_indexed_commit(self) -> None:
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(code_repos)").fetchall()}
        if cols and "indexed_commit" not in cols:
            self._conn.execute(
                "ALTER TABLE code_repos ADD COLUMN indexed_commit TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()

    def _migrate_drop_fts(self) -> None:
        """BM25 moved into Qdrant as sparse vectors. Drop the legacy FTS tables."""
        self._conn.executescript("""
            DROP TABLE IF EXISTS chunks_fts;
            DROP TABLE IF EXISTS chunk_collections;
        """)
        self._conn.commit()

    def _migrate_add_repo_column(self) -> None:
        """Migrate file_hashes and chunk_sources to include repo column."""
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(file_hashes)").fetchall()
        }
        if not cols or "repo" in cols:
            return  # Table doesn't exist yet or already migrated

        self._conn.executescript("""
            ALTER TABLE file_hashes RENAME TO _file_hashes_old;

            CREATE TABLE file_hashes (
                repo TEXT NOT NULL DEFAULT '',
                file_path TEXT NOT NULL,
                hash TEXT NOT NULL,
                doc_id_version INTEGER NOT NULL DEFAULT 0,
                last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (repo, file_path)
            );

            INSERT INTO file_hashes (repo, file_path, hash, last_indexed)
                SELECT '', file_path, hash, last_indexed FROM _file_hashes_old;

            DROP TABLE _file_hashes_old;
        """)

        chunk_cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(chunk_sources)").fetchall()
        }
        if chunk_cols and "repo" not in chunk_cols:
            self._conn.executescript("""
                ALTER TABLE chunk_sources RENAME TO _chunk_sources_old;

                CREATE TABLE chunk_sources (
                    chunk_id TEXT PRIMARY KEY,
                    repo TEXT NOT NULL DEFAULT '',
                    file_path TEXT NOT NULL,
                    line_start INTEGER,
                    line_end INTEGER
                );

                INSERT INTO chunk_sources (chunk_id, repo, file_path, line_start, line_end)
                    SELECT chunk_id, '', file_path, line_start, line_end FROM _chunk_sources_old;

                DROP TABLE _chunk_sources_old;
            """)

        self._conn.commit()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS code_repos (
                repo TEXT PRIMARY KEY,
                repo_path TEXT NOT NULL,
                last_indexed TIMESTAMP,
                indexed_commit TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS file_hashes (
                repo TEXT NOT NULL DEFAULT '',
                file_path TEXT NOT NULL,
                hash TEXT NOT NULL,
                doc_id_version INTEGER NOT NULL DEFAULT 0,
                last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (repo, file_path)
            );

            CREATE TABLE IF NOT EXISTS chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL DEFAULT '',
                file_path TEXT NOT NULL,
                line_start INTEGER,
                line_end INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_chunk_sources_file
                ON chunk_sources(file_path);

            CREATE INDEX IF NOT EXISTS idx_chunk_sources_repo_file
                ON chunk_sources(repo, file_path);

            CREATE TABLE IF NOT EXISTS pr_sync_cursors (
                repo TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pr_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pr_chunk_sources_repo_pr
                ON pr_chunk_sources(repo, pr_number);

            CREATE TABLE IF NOT EXISTS issue_sync_cursors (
                repo TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS issue_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                issue_number INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_issue_chunk_sources_repo_issue
                ON issue_chunk_sources(repo, issue_number);

            CREATE TABLE IF NOT EXISTS jira_sync_cursors (
                cursor_key TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jira_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                instance_url TEXT NOT NULL,
                ticket_key TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_jira_chunk_sources_instance_ticket
                ON jira_chunk_sources(instance_url, ticket_key);

            CREATE TABLE IF NOT EXISTS slite_sync_cursors (
                workspace_id TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS slite_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                page_id TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_slite_chunk_sources_workspace_page
                ON slite_chunk_sources(workspace_id, page_id);

            CREATE TABLE IF NOT EXISTS slack_sync_cursors (
                channel_id TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS slack_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_slack_chunk_sources_channel
                ON slack_chunk_sources(channel_id);

            CREATE TABLE IF NOT EXISTS session_mtimes (
                session_id TEXT PRIMARY KEY, mtime REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_sync_cursors (
                cursor_key TEXT PRIMARY KEY,
                last_synced TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_chunk_sources (
                chunk_id TEXT PRIMARY KEY,
                cursor_key TEXT NOT NULL,
                session_id TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_session_chunk_sources_cursor_session
                ON session_chunk_sources(cursor_key, session_id);

            CREATE TABLE IF NOT EXISTS query_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                collections TEXT NOT NULL,
                vector_ms REAL,
                bm25_ms REAL,
                rerank_ms REAL,
                total_ms REAL,
                result_count INTEGER,
                classification TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self._conn.commit()

    def register_repo(self, repo: str, repo_path: str) -> None:
        self._conn.execute(
            """INSERT INTO code_repos (repo, repo_path, last_indexed) VALUES (?, ?, NULL)
               ON CONFLICT (repo) DO UPDATE SET repo_path = excluded.repo_path""",
            (repo, repo_path),
        )
        self._conn.commit()

    def _ensure_attempts(self):
        self._conn.execute("""CREATE TABLE IF NOT EXISTS repo_attempts (
            repo TEXT PRIMARY KEY, attempted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            outcome TEXT NOT NULL, files_failed INTEGER DEFAULT 0)""")

    def skip_attempt(self, repo: str, path: str) -> None:
        self._ensure_attempts()
        self._conn.execute(
            "INSERT OR REPLACE INTO repo_attempts(repo, outcome) "
            "SELECT repo, 'skipped' FROM code_repos WHERE repo=? AND repo_path=?", (repo, path)
        )
        self._conn.commit()

    def begin_attempt(self, repo: str, path: str):
        self.register_repo(repo, path)
        self._ensure_attempts()
        self._conn.execute(
            "INSERT OR REPLACE INTO repo_attempts(repo, outcome) VALUES (?, 'unfinished')", (repo,)
        )
        self._conn.commit()

    def finish_attempt(self, repo: str, commit: str, failures: int, *, aborted=False):
        outcome = "failed" if aborted else "partial" if failures else "complete"
        with self._write_transaction() as conn:
            conn.execute("UPDATE repo_attempts SET outcome=?, files_failed=? WHERE repo=?",
                         (outcome, failures, repo))
            if outcome == "complete":
                conn.execute(
                    "UPDATE code_repos SET last_indexed=CURRENT_TIMESTAMP, indexed_commit=? WHERE repo=?",
                    (commit, repo),
                )

    def get_repo_states(self) -> dict[str, RepoState]:
        rows = self._conn.execute(
            "SELECT repo, repo_path, indexed_commit, last_indexed FROM code_repos"
        )
        states = {r[0]: RepoState(*r[1:]) for r in rows}
        if self._conn.execute("SELECT 1 FROM sqlite_master WHERE name='repo_attempts'").fetchone():
            for repo, at, outcome, failed in self._conn.execute(
                "SELECT repo, attempted_at, outcome, files_failed FROM repo_attempts"
            ):
                if repo in states:
                    state = states[repo]
                    state.attempted_at, state.outcome, state.files_failed = at, outcome, failed
        return states

    def get_all_repos(self) -> list[tuple[str, str]]:
        rows = self._conn.execute("SELECT repo, repo_path FROM code_repos").fetchall()
        return [(r[0], r[1]) for r in rows]

    def repo_chunk_ids(self, repo):
        self.ensure_replacements()
        ids = {row[0] for row in self._conn.execute(
            "SELECT chunk_id FROM chunk_sources WHERE repo=?", (repo,)
        )}
        for row in self._conn.execute(
            "SELECT previous, desired FROM pending_replacements "
            "WHERE scope=? AND kind IN ('documents','code_chunks')", (repo,)
        ):
            for snapshot in row:
                for chunks in json.loads(snapshot).values():
                    ids.update(chunks)
        return sorted(ids)

    def remove_repo(self, repo: str, *, keep_registry=False) -> None:
        self.ensure_replacements()
        self._conn.execute("DELETE FROM pending_replacements WHERE scope=? AND kind IN ('documents','code_chunks')", (repo,))
        self._conn.execute("DELETE FROM chunk_sources WHERE repo = ?", (repo,))
        self._conn.execute("DELETE FROM file_hashes WHERE repo = ?", (repo,))
        if not keep_registry:
            self._ensure_attempts()
            self._conn.execute("DELETE FROM repo_attempts WHERE repo=?", (repo,))
            self._conn.execute("DELETE FROM code_repos WHERE repo = ?", (repo,))
        self._conn.commit()

    def reset_all(self, *, keep_registry=False) -> None:
        """Clear all index state: chunks, cursors, file hashes, repos. Preserves query_metrics."""
        if not keep_registry:
            self._ensure_attempts()
            self._conn.executescript("DELETE FROM repo_attempts; DELETE FROM code_repos;")
        self.ensure_replacements()
        self._conn.executescript("""
            DELETE FROM pending_replacements;
            DELETE FROM chunk_sources;
            DELETE FROM file_hashes;
            DELETE FROM pr_sync_cursors;
            DELETE FROM pr_chunk_sources;
            DELETE FROM issue_sync_cursors;
            DELETE FROM issue_chunk_sources;
            DELETE FROM jira_sync_cursors;
            DELETE FROM jira_chunk_sources;
            DELETE FROM slite_sync_cursors;
            DELETE FROM slite_chunk_sources;
            DELETE FROM slack_sync_cursors;
            DELETE FROM slack_chunk_sources;
            DELETE FROM session_mtimes;
            DELETE FROM session_sync_cursors;
            DELETE FROM session_chunk_sources;
        """)
        self._conn.commit()

    def get_file_hash(self, file_path: str, repo: str = "") -> str | None:
        row = self._conn.execute(
            "SELECT hash FROM file_hashes WHERE repo = ? AND file_path = ?", (repo, file_path)
        ).fetchone()
        return row[0] if row else None

    def set_file_hash(self, file_path: str, hash_value: str, repo: str = "") -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO file_hashes (repo, file_path, hash) VALUES (?, ?, ?)",
            (repo, file_path, hash_value),
        )
        self._conn.commit()

    def get_doc_state(self, file_path: str, repo: str) -> tuple[str, int] | None:
        return self._conn.execute(
            "SELECT hash, doc_id_version FROM file_hashes WHERE repo = ? AND file_path = ?",
            (repo, file_path),
        ).fetchone()

    def ensure_replacements(self) -> None:
        # Lazy creation keeps query-only clients compatible with legacy stores.
        self._conn.execute("""CREATE TABLE IF NOT EXISTS pending_replacements (
            kind TEXT, scope TEXT, source_key TEXT, previous TEXT, desired TEXT,
            PRIMARY KEY (kind, scope, source_key))""")

    def replacement_lock(self, identity):
        # Bound lock-file growth while serializing identical sources across processes.
        stripe = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:2]
        return FileLock(str(self._path.parent / f".replacement-{stripe}.lock"))

    def pending_keys(self, kind: str, scope: str) -> set[str]:
        self.ensure_replacements()
        return {row[0] for row in self._conn.execute(
            "SELECT source_key FROM pending_replacements WHERE kind=? AND scope=?", (kind, scope)
        )}

    @contextmanager
    def _write_transaction(self):
        # Don't share a commit boundary with MCP metrics or another indexing thread.
        with closing(sqlite3.connect(self._path, timeout=30)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn

    def stage_replacement(self, identity, previous, desired):
        self.ensure_replacements()
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT previous, desired FROM pending_replacements "
                "WHERE kind=? AND scope=? AND source_key=?", identity,
            ).fetchone()
            if row:
                # A prior attempt may have stopped between any two batches.
                for snapshot in row:
                    for name, ids in json.loads(snapshot).items():
                        previous[name] = sorted(set(previous.get(name, ())).union(ids))
            conn.execute("INSERT OR REPLACE INTO pending_replacements VALUES (?,?,?,?,?)",
                         (*identity, json.dumps(previous), json.dumps(desired)))
        return previous

    def finish_replacement(self, identity, commit):
        with self._write_transaction() as conn:
            commit(conn)
            conn.execute("DELETE FROM pending_replacements WHERE kind=? AND scope=? AND source_key=?",
                         identity)

    @staticmethod
    def write_file(conn, repo, path, digest, chunks, version):
        conn.execute("DELETE FROM chunk_sources WHERE repo=? AND file_path=?", (repo, path))
        if digest is None:
            conn.execute("DELETE FROM file_hashes WHERE repo=? AND file_path=?", (repo, path))
            return
        conn.executemany(
            "INSERT INTO chunk_sources (chunk_id, repo, file_path, line_start, line_end) "
            "VALUES (?, ?, ?, ?, ?)",
            [(c.id, repo, path, c.metadata.get("line_start", 0), c.metadata.get("line_end", 0))
             for c in chunks],
        )
        conn.execute(
            "INSERT OR REPLACE INTO file_hashes (repo, file_path, hash, doc_id_version) "
            "VALUES (?, ?, ?, ?)", (repo, path, digest, version),
        )

    def remove_file(self, file_path: str, repo: str = "") -> None:
        self._conn.execute(
            "DELETE FROM chunk_sources WHERE repo = ? AND file_path = ?", (repo, file_path)
        )
        self._conn.execute(
            "DELETE FROM file_hashes WHERE repo = ? AND file_path = ?", (repo, file_path)
        )
        self._conn.commit()

    def get_indexed_files_for_repo(self, repo: str = "") -> list[str]:
        rows = self._conn.execute(
            "SELECT file_path FROM file_hashes WHERE repo = ?", (repo,)
        ).fetchall()
        return [r[0] for r in rows]

    def get_all_indexed_files(self) -> list[str]:
        rows = self._conn.execute("SELECT file_path FROM file_hashes").fetchall()
        return [r[0] for r in rows]

    def set_chunk_source(self, chunk_id: str, file_path: str, line_start: int, line_end: int, repo: str = "") -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO chunk_sources (chunk_id, repo, file_path, line_start, line_end) VALUES (?, ?, ?, ?, ?)",
            (chunk_id, repo, file_path, line_start, line_end),
        )
        self._conn.commit()

    def get_chunks_for_file(self, file_path: str, repo: str = "") -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunk_sources WHERE repo = ? AND file_path = ?", (repo, file_path)
        ).fetchall()
        return [r[0] for r in rows]

    def get_pr_sync_cursor(self, repo: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM pr_sync_cursors WHERE repo = ?", (repo,)
        ).fetchone()
        return row[0] if row else None

    def set_pr_sync_cursor(self, repo: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO pr_sync_cursors (repo, last_synced) VALUES (?, ?)",
            (repo, last_synced),
        )
        self._conn.commit()

    def set_pr_chunk_source(self, chunk_id: str, repo: str, pr_number: int) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO pr_chunk_sources (chunk_id, repo, pr_number) VALUES (?, ?, ?)",
            (chunk_id, repo, pr_number),
        )
        self._conn.commit()

    def set_pr_chunk_sources_batch(self, chunk_sources: list[tuple[str, str, int]]) -> None:
        """Insert multiple (chunk_id, repo, pr_number) tuples in a single transaction."""
        if not chunk_sources:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO pr_chunk_sources (chunk_id, repo, pr_number) VALUES (?, ?, ?)",
            chunk_sources,
        )
        self._conn.commit()

    def get_chunks_for_pr(self, repo: str, pr_number: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM pr_chunk_sources WHERE repo = ? AND pr_number = ?",
            (repo, pr_number),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_chunks_for_pr(self, repo: str, pr_number: int) -> None:
        chunk_ids = self.get_chunks_for_pr(repo, pr_number)
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            self._conn.execute(
                f"DELETE FROM pr_chunk_sources WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            self._conn.commit()

    def get_issue_sync_cursor(self, repo: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM issue_sync_cursors WHERE repo = ?", (repo,)
        ).fetchone()
        return row[0] if row else None

    def set_issue_sync_cursor(self, repo: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO issue_sync_cursors (repo, last_synced) VALUES (?, ?)",
            (repo, last_synced),
        )
        self._conn.commit()

    def set_issue_chunk_source(self, chunk_id: str, repo: str, issue_number: int) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO issue_chunk_sources (chunk_id, repo, issue_number) VALUES (?, ?, ?)",
            (chunk_id, repo, issue_number),
        )
        self._conn.commit()

    def set_issue_chunk_sources_batch(self, chunk_sources: list[tuple[str, str, int]]) -> None:
        """Insert multiple (chunk_id, repo, issue_number) tuples in a single transaction."""
        if not chunk_sources:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO issue_chunk_sources (chunk_id, repo, issue_number) VALUES (?, ?, ?)",
            chunk_sources,
        )
        self._conn.commit()

    def get_chunks_for_issue(self, repo: str, issue_number: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM issue_chunk_sources WHERE repo = ? AND issue_number = ?",
            (repo, issue_number),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_chunks_for_issue(self, repo: str, issue_number: int) -> None:
        chunk_ids = self.get_chunks_for_issue(repo, issue_number)
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            self._conn.execute(
                f"DELETE FROM issue_chunk_sources WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            self._conn.commit()

    def get_jira_sync_cursor(self, cursor_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM jira_sync_cursors WHERE cursor_key = ?", (cursor_key,)
        ).fetchone()
        return row[0] if row else None

    def set_jira_sync_cursor(self, cursor_key: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO jira_sync_cursors (cursor_key, last_synced) VALUES (?, ?)",
            (cursor_key, last_synced),
        )
        self._conn.commit()

    def set_jira_chunk_source(self, chunk_id: str, instance_url: str, ticket_key: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO jira_chunk_sources (chunk_id, instance_url, ticket_key) VALUES (?, ?, ?)",
            (chunk_id, instance_url, ticket_key),
        )
        self._conn.commit()

    def set_jira_chunk_sources_batch(self, chunk_sources: list[tuple[str, str, str]]) -> None:
        """Insert multiple (chunk_id, instance_url, ticket_key) tuples in a single transaction."""
        if not chunk_sources:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO jira_chunk_sources (chunk_id, instance_url, ticket_key) VALUES (?, ?, ?)",
            chunk_sources,
        )
        self._conn.commit()

    def get_chunks_for_jira_ticket(self, instance_url: str, ticket_key: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM jira_chunk_sources WHERE instance_url = ? AND ticket_key = ?",
            (instance_url, ticket_key),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_chunks_for_jira_ticket(self, instance_url: str, ticket_key: str) -> None:
        chunk_ids = self.get_chunks_for_jira_ticket(instance_url, ticket_key)
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            self._conn.execute(
                f"DELETE FROM jira_chunk_sources WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            self._conn.commit()

    def get_slite_sync_cursor(self, workspace_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM slite_sync_cursors WHERE workspace_id = ?", (workspace_id,)
        ).fetchone()
        return row[0] if row else None

    def set_slite_sync_cursor(self, workspace_id: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO slite_sync_cursors (workspace_id, last_synced) VALUES (?, ?)",
            (workspace_id, last_synced),
        )
        self._conn.commit()

    def set_slite_chunk_source(self, chunk_id: str, workspace_id: str, page_id: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO slite_chunk_sources (chunk_id, workspace_id, page_id) VALUES (?, ?, ?)",
            (chunk_id, workspace_id, page_id),
        )
        self._conn.commit()

    def get_chunks_for_slite_page(self, workspace_id: str, page_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM slite_chunk_sources WHERE workspace_id = ? AND page_id = ?",
            (workspace_id, page_id),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_chunks_for_slite_page(self, workspace_id: str, page_id: str) -> None:
        chunk_ids = self.get_chunks_for_slite_page(workspace_id, page_id)
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            self._conn.execute(
                f"DELETE FROM slite_chunk_sources WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            self._conn.commit()

    def get_slack_sync_cursor(self, channel_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM slack_sync_cursors WHERE channel_id = ?", (channel_id,)
        ).fetchone()
        return row[0] if row else None

    def set_slack_sync_cursor(self, channel_id: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO slack_sync_cursors (channel_id, last_synced) VALUES (?, ?)",
            (channel_id, last_synced),
        )
        self._conn.commit()

    def set_slack_chunk_source(self, chunk_id: str, channel_id: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO slack_chunk_sources (chunk_id, channel_id) VALUES (?, ?)",
            (chunk_id, channel_id),
        )
        self._conn.commit()

    def set_slack_chunk_sources_batch(self, chunk_sources: list[tuple[str, str]]) -> None:
        """Insert multiple (chunk_id, channel_id) tuples in a single transaction."""
        if not chunk_sources:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO slack_chunk_sources (chunk_id, channel_id) VALUES (?, ?)",
            chunk_sources,
        )
        self._conn.commit()

    def get_chunks_for_slack_channel(self, channel_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM slack_chunk_sources WHERE channel_id = ?", (channel_id,)
        ).fetchall()
        return [r[0] for r in rows]

    def delete_slack_chunk_sources(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        placeholders = ",".join("?" for _ in chunk_ids)
        self._conn.execute(
            f"DELETE FROM slack_chunk_sources WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        self._conn.commit()

    def get_source_breakdown(self, source: str) -> dict[str, tuple[int, int]]:
        """Per sync key of *source*: ``(items, chunks)`` from its chunk mappings."""
        table, key, item = _SOURCE_TABLES[source][:3]
        items = f"COUNT(DISTINCT {item})" if item else "0"
        rows = self._conn.execute(
            f"SELECT {key}, {items}, COUNT(*) FROM {table} GROUP BY {key}")
        return {r[0]: (r[1], r[2]) for r in rows}

    def get_sync_cursors(self, source: str) -> dict[str, str]:
        table, key = _SOURCE_TABLES[source][3:]
        return dict(self._conn.execute(f"SELECT {key}, last_synced FROM {table}"))

    def sessions_at(self, mtime: float) -> set[str]:
        return {row[0] for row in self._conn.execute(
            "SELECT session_id FROM session_mtimes WHERE mtime=?", (mtime,))}

    def get_session_sync_cursor(self, cursor_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT last_synced FROM session_sync_cursors WHERE cursor_key = ?", (cursor_key,)
        ).fetchone()
        return row[0] if row else None

    def set_session_sync_cursor(self, cursor_key: str, last_synced: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO session_sync_cursors (cursor_key, last_synced) VALUES (?, ?)",
            (cursor_key, last_synced),
        )
        self._conn.commit()

    def set_session_chunk_source(self, chunk_id: str, cursor_key: str, session_id: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO session_chunk_sources (chunk_id, cursor_key, session_id) VALUES (?, ?, ?)",
            (chunk_id, cursor_key, session_id),
        )
        self._conn.commit()

    def set_session_chunk_sources_batch(self, chunk_sources: list[tuple[str, str, str]]) -> None:
        """Insert multiple (chunk_id, cursor_key, session_id) tuples in a single transaction."""
        if not chunk_sources:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO session_chunk_sources (chunk_id, cursor_key, session_id) VALUES (?, ?, ?)",
            chunk_sources,
        )
        self._conn.commit()

    def get_chunks_for_session(self, cursor_key: str, session_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM session_chunk_sources WHERE cursor_key = ? AND session_id = ?",
            (cursor_key, session_id),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_session_chunk_sources(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        placeholders = ",".join("?" for _ in chunk_ids)
        self._conn.execute(
            f"DELETE FROM session_chunk_sources WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        self._conn.commit()

    def log_query_metric(self, query: str, collections: list[str], vector_ms: float,
                         bm25_ms: float, rerank_ms: float, total_ms: float,
                         result_count: int, classification: str) -> None:
        with self._write_transaction() as conn:
            conn.execute(
                "INSERT INTO query_metrics (query, collections, vector_ms, bm25_ms, rerank_ms, total_ms, result_count, classification) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (query, ",".join(collections), vector_ms, bm25_ms, rerank_ms, total_ms, result_count, classification),
            )

    def get_query_metrics(self, limit: int = 100) -> list[dict]:
        rows = self._conn.execute(
            "SELECT query, collections, vector_ms, bm25_ms, rerank_ms, total_ms, result_count, classification, timestamp "
            "FROM query_metrics ORDER BY timestamp DESC LIMIT ?", (limit,),
        ).fetchall()
        return [{"query": r[0], "collections": r[1], "vector_ms": r[2], "bm25_ms": r[3],
                 "rerank_ms": r[4], "total_ms": r[5], "result_count": r[6],
                 "classification": r[7], "timestamp": r[8]} for r in rows]

    def get_query_stats(self) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*), AVG(total_ms), AVG(result_count), AVG(vector_ms), AVG(bm25_ms), AVG(rerank_ms) "
            "FROM query_metrics"
        ).fetchone()
        return {"total_queries": row[0], "avg_total_ms": row[1] or 0.0,
                "avg_result_count": row[2] or 0.0, "avg_vector_ms": row[3] or 0.0,
                "avg_bm25_ms": row[4] or 0.0, "avg_rerank_ms": row[5] or 0.0}

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def write_remote(conn, identity, ids):
        kind, scope, key = identity
        table, owner, item = {
            "pr": ("pr_chunk_sources", "repo", "pr_number"),
            "jira": ("jira_chunk_sources", "instance_url", "ticket_key"),
            "issue": ("issue_chunk_sources", "repo", "issue_number"),
        }[kind]
        conn.execute(f"DELETE FROM {table} WHERE {owner}=? AND {item}=?", (scope, key))
        conn.executemany(
            f"INSERT INTO {table} (chunk_id, {owner}, {item}) VALUES (?, ?, ?)",
            [(chunk_id, scope, key) for chunk_id in ids],
        )
