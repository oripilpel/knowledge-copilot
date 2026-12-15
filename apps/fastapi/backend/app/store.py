import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .chunking import chunk_document
from .metrics import summarize
from .schemas import ChunkRef, DocumentInfo, EvalResult, EvalRun, LlmMode, Run
from .text import query_terms, to_fts_query

PRUNE_MIN_PASSAGES = 2_000
PRUNE_SHARE = 0.2

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  char_count INTEGER NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  heading TEXT NOT NULL,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id, idx);
-- Keyword index (BM25) with English stemming. rowid = chunks.id.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(heading, text, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  status TEXT NOT NULL,
  model TEXT NOT NULL,
  llm_mode TEXT NOT NULL,
  judge TEXT NOT NULL,
  total INTEGER NOT NULL,
  error TEXT,
  created_at TEXT NOT NULL,
  finished_at TEXT
);
CREATE TABLE IF NOT EXISTS eval_results (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  eval_run_id INTEGER NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS eval_results_run ON eval_results(eval_run_id, id);
"""

CHUNK_COLUMNS = "c.id AS chunk_id, c.doc_id AS doc_id, d.name AS doc_name, c.heading AS heading, c.text AS text"


class Store:
    """All persistence for the app: documents, passages, the keyword index, runs and eval runs."""

    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # One connection is shared by the event loop and FastAPI's threadpool, so every use takes the lock.
        # It is re-entrant because a write (upsert) reads back through the public methods.
        self._lock = threading.RLock()
        self._term_counts: dict[str, int] = {}
        self._term_counts_at = 0
        # isolation_level=None: autocommit, with explicit BEGIN/COMMIT around multi-statement writes.
        self._db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        # An eval run is driven by an in-process task, so one still "running" at startup can never finish.
        self._db.execute(
            "UPDATE eval_runs SET status = 'failed', error = ?, finished_at = ? WHERE status = 'running'",
            ("Interrupted by a server restart.", _now()),
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    def _insert(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._lock:
            return int(self._db.execute(sql, params).lastrowid or 0)

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                yield
                self._db.execute("COMMIT")
            except BaseException:
                # Covers a failed COMMIT too, so the shared connection is never left inside a transaction.
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    # ---- documents -------------------------------------------------------

    def list_documents(self) -> list[DocumentInfo]:
        rows = self._all(
            """SELECT d.id, d.name, d.char_count, d.created_at,
                      (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count
               FROM documents d ORDER BY d.name"""
        )
        return [DocumentInfo(**dict(row)) for row in rows]

    def upsert_document(self, name: str, content: str) -> DocumentInfo:
        """Add a document, or replace the one with the same name, and index its passages."""
        chunks = chunk_document(content)
        with self._transaction():
            existing = self._one("SELECT id FROM documents WHERE name = ?", (name,))
            if existing:
                self._remove_document(int(existing["id"]))
            created_at = _now()
            doc_id = self._insert(
                "INSERT INTO documents (name, char_count, created_at) VALUES (?, ?, ?)",
                (name, len(content), created_at),
            )
            for idx, chunk in enumerate(chunks):
                chunk_id = self._insert(
                    "INSERT INTO chunks (doc_id, idx, heading, text) VALUES (?, ?, ?, ?)",
                    (doc_id, idx, chunk.heading, chunk.text),
                )
                self._insert(
                    "INSERT INTO chunks_fts (rowid, heading, text) VALUES (?, ?, ?)",
                    (chunk_id, chunk.heading, chunk.text),
                )
        # Built from what was just written: re-listing every document here would make each upload slower than the last.
        return DocumentInfo(
            id=doc_id, name=name, chunk_count=len(chunks), char_count=len(content), created_at=created_at
        )

    def delete_document(self, doc_id: int) -> bool:
        with self._lock:
            if not self._one("SELECT id FROM documents WHERE id = ?", (doc_id,)):
                return False
            with self._transaction():
                self._remove_document(doc_id)
            return True

    def _remove_document(self, doc_id: int) -> None:
        self._db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
        self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # ---- retrieval -------------------------------------------------------

    def _selective_terms(self, terms: list[str]) -> list[str]:
        """
        On a large knowledge base, drop query words that appear in a large share of all passages ("office" in a
        corpus of office guides). They cannot tell passages apart, yet each one forces the ranking to score every
        passage that contains it. Rarer words decide the ranking either way. Small knowledge bases are left alone.
        """
        with self._lock:
            row = self._one("SELECT count(*) AS n FROM chunks")
            total = int(row["n"]) if row else 0
            if total < PRUNE_MIN_PASSAGES:
                return terms
            # Counts are cached and thrown away once the knowledge base has grown or shrunk by a tenth.
            if abs(total - self._term_counts_at) > self._term_counts_at * 0.1:
                self._term_counts.clear()
                self._term_counts_at = total
            rare = []
            for term in terms:
                n = self._term_counts.get(term)
                if n is None:
                    counted = self._one("SELECT count(*) AS n FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{term}"',))
                    n = self._term_counts[term] = int(counted["n"]) if counted else 0
                if n <= total * PRUNE_SHARE:
                    rare.append(term)
            return rare or terms

    def search(self, query: str, limit: int = 5) -> list[ChunkRef]:
        """BM25 keyword search over passages. Headings weigh double."""
        terms = query_terms(query)
        if not terms:
            return []
        fts = to_fts_query(self._selective_terms(terms))
        rows = self._all(
            f"""SELECT {CHUNK_COLUMNS}
                FROM chunks_fts f
                JOIN chunks c ON c.id = f.rowid
                JOIN documents d ON d.id = c.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 2.0, 1.0)
                LIMIT ?""",
            (fts, limit),
        )
        return [_to_chunk(row) for row in rows]

    def get_chunks(self, ids: list[int]) -> list[ChunkRef]:
        if not ids:
            return []
        rows = self._all(
            f"""SELECT {CHUNK_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.id IN ({",".join("?" for _ in ids)})""",
            tuple(ids),
        )
        by_id = {row["chunk_id"]: _to_chunk(row) for row in rows}
        return [by_id[i] for i in ids if i in by_id]

    def neighbours(self, chunk_id: int, radius: int = 1) -> list[ChunkRef]:
        """A passage with the passages just before and after it in the same document."""
        target = self._one("SELECT doc_id, idx FROM chunks WHERE id = ?", (chunk_id,))
        if not target:
            return []
        idx = int(target["idx"])
        rows = self._all(
            f"""SELECT {CHUNK_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.doc_id = ? AND c.idx BETWEEN ? AND ? ORDER BY c.idx""",
            (int(target["doc_id"]), idx - radius, idx + radius),
        )
        return [_to_chunk(row) for row in rows]

    # ---- runs ------------------------------------------------------------

    def insert_run(self, run: Run) -> Run:
        """Store a run (its `id` is ignored) and return it with the id the database assigned."""
        data = run.model_dump_json(exclude={"id"})
        run_id = self._insert("INSERT INTO runs (created_at, data) VALUES (?, ?)", (run.created_at, data))
        return run.model_copy(update={"id": run_id})

    def get_run(self, run_id: int) -> Run | None:
        row = self._one("SELECT id, data FROM runs WHERE id = ?", (run_id,))
        return _to_run(row) if row else None

    def list_runs(self, limit: int = 30) -> list[Run]:
        return [_to_run(row) for row in self._all("SELECT id, data FROM runs ORDER BY id DESC LIMIT ?", (limit,))]

    # ---- eval runs -------------------------------------------------------

    def create_eval_run(self, *, model: str, llm_mode: LlmMode, judge: str, total: int) -> EvalRun:
        run_id = self._insert(
            "INSERT INTO eval_runs (status, model, llm_mode, judge, total, created_at) "
            "VALUES ('running', ?, ?, ?, ?, ?)",
            (model, llm_mode, judge, total, _now()),
        )
        run = self.get_eval_run(run_id, with_results=False)
        assert run is not None
        return run

    def add_eval_result(self, eval_run_id: int, result: EvalResult) -> None:
        self._insert(
            "INSERT INTO eval_results (eval_run_id, data) VALUES (?, ?)", (eval_run_id, result.model_dump_json())
        )

    def finish_eval_run(self, run_id: int, status: Literal["completed", "failed"], error: str | None = None) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE eval_runs SET status = ?, error = ?, finished_at = ? WHERE id = ?",
                (status, error, _now(), run_id),
            )

    def get_eval_run(self, run_id: int, with_results: bool = True) -> EvalRun | None:
        with self._lock:
            row = self._one("SELECT * FROM eval_runs WHERE id = ?", (run_id,))
            return self._to_eval_run(row, with_results) if row else None

    def has_documents(self) -> bool:
        return self._one("SELECT 1 FROM documents LIMIT 1") is not None

    def has_running_eval_run(self) -> bool:
        return self._one("SELECT 1 FROM eval_runs WHERE status = 'running' LIMIT 1") is not None

    def list_eval_runs(self, limit: int = 20) -> list[EvalRun]:
        with self._lock:
            rows = self._all("SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,))
            return [self._to_eval_run(row, False) for row in rows]

    def _to_eval_run(self, row: sqlite3.Row, with_results: bool) -> EvalRun:
        stored = self._all("SELECT data FROM eval_results WHERE eval_run_id = ? ORDER BY id", (row["id"],))
        results = [EvalResult.model_validate_json(r["data"]) for r in stored]
        run = EvalRun(
            id=row["id"],
            status=row["status"],
            model=row["model"],
            llm_mode=row["llm_mode"],
            judge=row["judge"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            error=row["error"],
            summary=summarize(results, row["total"]),
        )
        # Assigned only when wanted, so `results` stays unset and is left out of the list endpoint's JSON.
        if with_results:
            run.results = results
        return run


def _to_chunk(row: sqlite3.Row) -> ChunkRef:
    return ChunkRef(**dict(row))


def _to_run(row: sqlite3.Row) -> Run:
    return Run(**json.loads(row["data"]), id=int(row["id"]))


def _now() -> str:
    """UTC timestamp in the same format as JavaScript's Date.toISOString()."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
