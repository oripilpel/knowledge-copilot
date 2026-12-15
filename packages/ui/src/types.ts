/**
 * The HTTP contract shared by both backends (Next.js route handlers and FastAPI).
 * The UI in this package talks only to these shapes, so it runs unchanged on either.
 * Field names are snake_case on the wire in both implementations.
 */

export type LlmMode = "anthropic" | "mock" | "codex" | "claude-cli";

export interface Health {
  status: "ok";
  backend: string;
  model: string;
  llm_mode: LlmMode;
}

export interface DocumentInfo {
  id: number;
  name: string;
  chunk_count: number;
  char_count: number;
  created_at: string;
}

/** A passage of a document, as retrieved by the agent and shown as a citation. */
export interface ChunkRef {
  chunk_id: number;
  doc_id: number;
  doc_name: string;
  heading: string;
  text: string;
}

export interface RunStep {
  name: string;
  input: Record<string, unknown>;
  summary: string;
  chunk_ids: number[];
  is_error: boolean;
  duration_ms: number;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens: number;
  cache_creation_input_tokens: number;
}

/** One answered question, with everything needed to audit how the answer was produced. */
export interface Run {
  id: number;
  question: string;
  answer: string;
  /** Passages the answer cites that the agent really retrieved in this run. */
  citations: ChunkRef[];
  /** Cited ids that were never retrieved in this run: a hallucinated-citation signal. */
  invalid_citations: number[];
  retrieved_chunk_ids: number[];
  retrieved_docs: string[];
  /** True when the agent reported that the knowledge base does not hold the answer. */
  abstained: boolean;
  steps: RunStep[];
  usage: Usage;
  cost_usd: number;
  latency_ms: number;
  iterations: number;
  model: string;
  llm_mode: LlmMode;
  stop_reason: string;
  created_at: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  question: string;
  history?: ChatMessage[];
}

/** POST /api/chat answers with newline-delimited JSON, one ChatEvent per line. */
export type ChatEvent =
  | { type: "tool_call"; name: string; input: Record<string, unknown> }
  | { type: "tool_result"; name: string; summary: string; chunks: ChunkRef[]; is_error: boolean }
  | { type: "text"; delta: string }
  | { type: "done"; run: Run }
  | { type: "error"; message: string };

export interface EvalCase {
  id: string;
  question: string;
  expected_answer: string;
  expected_sources: string[];
  answerable: boolean;
}

export type Correctness = "correct" | "partial" | "incorrect";

export interface EvalResult {
  case_id: string;
  question: string;
  expected_answer: string;
  answerable: boolean;
  answer: string;
  run_id: number | null;
  correctness: Correctness;
  grounded: boolean;
  abstained: boolean;
  /** Null for unanswerable cases, where there is no source to find. */
  retrieval_hit: boolean | null;
  cited_expected: boolean | null;
  citation_valid: boolean;
  passed: boolean;
  judge_reasoning: string;
  latency_ms: number;
  cost_usd: number;
  error: string | null;
  /** True when the agent answered but the judge could not grade it. Such a case fails, but is left out of the quality rates. */
  judge_failed?: boolean;
}

export interface EvalSummary {
  total: number;
  completed: number;
  passed: number;
  pass_rate: number;
  accuracy: number;
  groundedness: number;
  retrieval_hit_rate: number;
  citation_validity: number;
  abstention_accuracy: number;
  /** Cases the judge could not grade; they are not counted in accuracy, groundedness or refusals. */
  judge_failures: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  total_cost_usd: number;
}

export interface EvalRun {
  id: number;
  status: "running" | "completed" | "failed";
  model: string;
  llm_mode: LlmMode;
  judge: string;
  created_at: string;
  finished_at: string | null;
  error: string | null;
  summary: EvalSummary;
  /** Present on GET /api/evals/runs/{id}; omitted from the list endpoint. */
  results?: EvalResult[];
}

export interface ApiError {
  error: string;
}
