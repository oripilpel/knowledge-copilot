import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ChunkRef, DocumentInfo, EvalResult, EvalRun, LlmMode, Run } from "@copilot/ui/types";
import { chunkDocument } from "./chunking";
import { summarize } from "./metrics";
import { queryTerms, toFtsQuery } from "./text";

const SCHEMA = `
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
`;

const CHUNK_COLUMNS = `c.id AS chunk_id, c.doc_id AS doc_id, d.name AS doc_name, c.heading AS heading, c.text AS text`;

type Row = Record<string, unknown>;

interface EvalRunRow {
  id: number;
  status: EvalRun["status"];
  model: string;
  llm_mode: LlmMode;
  judge: string;
  total: number;
  error: string | null;
  created_at: string;
  finished_at: string | null;
}

const PRUNE_MIN_PASSAGES = 2_000;
const PRUNE_SHARE = 0.2;

/** All persistence for the app: documents, passages, the keyword index, runs and eval runs. */
export class Store {
  private db: DatabaseSync;
  private termCounts = new Map<string, number>();
  private termCountsAt = 0;

  constructor(dbPath: string) {
    if (dbPath !== ":memory:") fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    this.db = new DatabaseSync(dbPath);
    this.db.exec("PRAGMA foreign_keys = ON;");
    this.db.exec(SCHEMA);
    // An eval run is driven by an in-process task, so one still "running" at startup can never finish.
    this.db
      .prepare(`UPDATE eval_runs SET status = 'failed', error = ?, finished_at = ? WHERE status = 'running'`)
      .run("Interrupted by a server restart.", now());
  }

  close(): void {
    this.db.close();
  }

  // ---- documents -------------------------------------------------------

  listDocuments(): DocumentInfo[] {
    return this.db
      .prepare(
        `SELECT d.id, d.name, d.char_count, d.created_at,
                (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count
         FROM documents d ORDER BY d.name`,
      )
      .all() as unknown as DocumentInfo[];
  }

  /** Add a document, or replace the one with the same name, and index its passages. */
  upsertDocument(name: string, content: string): DocumentInfo {
    const chunks = chunkDocument(content);
    this.db.exec("BEGIN");
    try {
      const existing = this.db.prepare(`SELECT id FROM documents WHERE name = ?`).get(name) as Row | undefined;
      if (existing) this.removeDocument(Number(existing.id));
      const createdAt = now();
      const inserted = this.db
        .prepare(`INSERT INTO documents (name, char_count, created_at) VALUES (?, ?, ?)`)
        .run(name, content.length, createdAt);
      const docId = Number(inserted.lastInsertRowid);
      const insertChunk = this.db.prepare(`INSERT INTO chunks (doc_id, idx, heading, text) VALUES (?, ?, ?, ?)`);
      const insertFts = this.db.prepare(`INSERT INTO chunks_fts (rowid, heading, text) VALUES (?, ?, ?)`);
      chunks.forEach((chunk, idx) => {
        const row = insertChunk.run(docId, idx, chunk.heading, chunk.text);
        insertFts.run(Number(row.lastInsertRowid), chunk.heading, chunk.text);
      });
      this.db.exec("COMMIT");
      // Built from what was just written: re-listing every document here would make each upload slower than the last.
      return { id: docId, name, chunk_count: chunks.length, char_count: content.length, created_at: createdAt };
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }

  deleteDocument(id: number): boolean {
    const existing = this.db.prepare(`SELECT id FROM documents WHERE id = ?`).get(id);
    if (!existing) return false;
    this.db.exec("BEGIN");
    try {
      this.removeDocument(id);
      this.db.exec("COMMIT");
      return true;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }

  private removeDocument(id: number): void {
    this.db.prepare(`DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)`).run(id);
    this.db.prepare(`DELETE FROM chunks WHERE doc_id = ?`).run(id);
    this.db.prepare(`DELETE FROM documents WHERE id = ?`).run(id);
  }

  // ---- retrieval -------------------------------------------------------

  /** BM25 keyword search over passages. Headings weigh double. */
  /**
   * On a large knowledge base, drop query words that appear in a large share of all passages ("office" in a
   * corpus of office guides). They cannot tell passages apart, yet each one forces the ranking to score every
   * passage that contains it. Rarer words decide the ranking either way. Small knowledge bases are left alone.
   */
  private selectiveTerms(terms: string[]): string[] {
    const total = (this.db.prepare(`SELECT count(*) AS n FROM chunks`).get() as Row).n as number;
    if (total < PRUNE_MIN_PASSAGES) return terms;
    // Counts are cached and thrown away once the knowledge base has grown or shrunk by a tenth.
    if (Math.abs(total - this.termCountsAt) > this.termCountsAt * 0.1) {
      this.termCounts.clear();
      this.termCountsAt = total;
    }
    const count = this.db.prepare(`SELECT count(*) AS n FROM chunks_fts WHERE chunks_fts MATCH ?`);
    const rare = terms.filter((term) => {
      let n = this.termCounts.get(term);
      if (n === undefined) {
        n = (count.get(`"${term}"`) as Row).n as number;
        this.termCounts.set(term, n);
      }
      return n <= total * PRUNE_SHARE;
    });
    return rare.length > 0 ? rare : terms;
  }

  search(query: string, limit = 5): ChunkRef[] {
    const terms = queryTerms(query);
    if (terms.length === 0) return [];
    const fts = toFtsQuery(this.selectiveTerms(terms));
    return this.db
      .prepare(
        `SELECT ${CHUNK_COLUMNS}
         FROM chunks_fts f
         JOIN chunks c ON c.id = f.rowid
         JOIN documents d ON d.id = c.doc_id
         WHERE chunks_fts MATCH ?
         ORDER BY bm25(chunks_fts, 2.0, 1.0)
         LIMIT ?`,
      )
      .all(fts, limit) as unknown as ChunkRef[];
  }

  getChunks(ids: number[]): ChunkRef[] {
    if (ids.length === 0) return [];
    const rows = this.db
      .prepare(
        `SELECT ${CHUNK_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.doc_id
         WHERE c.id IN (${ids.map(() => "?").join(",")})`,
      )
      .all(...ids) as unknown as ChunkRef[];
    const byId = new Map(rows.map((r) => [r.chunk_id, r]));
    return ids.flatMap((id) => byId.get(id) ?? []);
  }

  /** A passage with the passages just before and after it in the same document. */
  neighbours(chunkId: number, radius = 1): ChunkRef[] {
    const target = this.db.prepare(`SELECT doc_id, idx FROM chunks WHERE id = ?`).get(chunkId) as Row | undefined;
    if (!target) return [];
    const idx = Number(target.idx);
    return this.db
      .prepare(
        `SELECT ${CHUNK_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.doc_id
         WHERE c.doc_id = ? AND c.idx BETWEEN ? AND ? ORDER BY c.idx`,
      )
      .all(Number(target.doc_id), idx - radius, idx + radius) as unknown as ChunkRef[];
  }

  // ---- runs ------------------------------------------------------------

  insertRun(run: Omit<Run, "id">): Run {
    const row = this.db
      .prepare(`INSERT INTO runs (created_at, data) VALUES (?, ?)`)
      .run(run.created_at, JSON.stringify(run));
    return { ...run, id: Number(row.lastInsertRowid) };
  }

  getRun(id: number): Run | undefined {
    const row = this.db.prepare(`SELECT id, data FROM runs WHERE id = ?`).get(id) as Row | undefined;
    return row ? toRun(row) : undefined;
  }

  listRuns(limit = 30): Run[] {
    return (this.db.prepare(`SELECT id, data FROM runs ORDER BY id DESC LIMIT ?`).all(limit) as Row[]).map(toRun);
  }

  // ---- eval runs -------------------------------------------------------

  createEvalRun(meta: { model: string; llm_mode: LlmMode; judge: string; total: number }): EvalRun {
    const row = this.db
      .prepare(
        `INSERT INTO eval_runs (status, model, llm_mode, judge, total, created_at) VALUES ('running', ?, ?, ?, ?, ?)`,
      )
      .run(meta.model, meta.llm_mode, meta.judge, meta.total, now());
    return this.getEvalRun(Number(row.lastInsertRowid), false)!;
  }

  addEvalResult(evalRunId: number, result: EvalResult): void {
    this.db.prepare(`INSERT INTO eval_results (eval_run_id, data) VALUES (?, ?)`).run(evalRunId, JSON.stringify(result));
  }

  finishEvalRun(id: number, status: "completed" | "failed", error: string | null = null): void {
    this.db
      .prepare(`UPDATE eval_runs SET status = ?, error = ?, finished_at = ? WHERE id = ?`)
      .run(status, error, now(), id);
  }

  getEvalRun(id: number, withResults = true): EvalRun | undefined {
    const row = this.db.prepare(`SELECT * FROM eval_runs WHERE id = ?`).get(id) as unknown as EvalRunRow | undefined;
    return row ? this.toEvalRun(row, withResults) : undefined;
  }

  hasDocuments(): boolean {
    return this.db.prepare(`SELECT 1 FROM documents LIMIT 1`).get() !== undefined;
  }

  hasRunningEvalRun(): boolean {
    return this.db.prepare(`SELECT 1 FROM eval_runs WHERE status = 'running' LIMIT 1`).get() !== undefined;
  }

  listEvalRuns(limit = 20): EvalRun[] {
    const rows = this.db
      .prepare(`SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?`)
      .all(limit) as unknown as EvalRunRow[];
    return rows.map((row) => this.toEvalRun(row, false));
  }

  private toEvalRun(row: EvalRunRow, withResults: boolean): EvalRun {
    const results = (
      this.db.prepare(`SELECT data FROM eval_results WHERE eval_run_id = ? ORDER BY id`).all(row.id) as Row[]
    ).map((r) => JSON.parse(String(r.data)) as EvalResult);
    const run: EvalRun = {
      id: row.id,
      status: row.status,
      model: row.model,
      llm_mode: row.llm_mode,
      judge: row.judge,
      created_at: row.created_at,
      finished_at: row.finished_at,
      error: row.error,
      summary: summarize(results, row.total),
    };
    if (withResults) run.results = results;
    return run;
  }
}

function toRun(row: Row): Run {
  return { ...(JSON.parse(String(row.data)) as Omit<Run, "id">), id: Number(row.id) };
}

function now(): string {
  return new Date().toISOString();
}
