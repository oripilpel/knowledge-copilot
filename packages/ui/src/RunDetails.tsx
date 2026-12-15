"use client";

import { Fragment, type ReactNode } from "react";
import { duration, money, plural } from "./format";
import type { Run } from "./types";

const MARKER = /\[c(\d+)\]/g;

/** Citation markers are hidden while an answer is still streaming, including a half-received one at the end. */
export function stripMarkers(text: string): string {
  return text.replace(MARKER, "").replace(/\s*\[c?\d*$/, "");
}

interface AnswerProps {
  run: Run;
  activeCitation: number | null;
  onCite: (chunkId: number) => void;
}

/** The answer text with each [c12] marker turned into a numbered link to its source passage. */
export function AnswerText({ run, activeCitation, onCite }: AnswerProps) {
  const numbers = new Map(run.citations.map((c, i) => [c.chunk_id, i + 1]));
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const match of run.answer.matchAll(MARKER)) {
    const id = Number(match[1]);
    // Drop the space before a marker so the number sits against the sentence it supports.
    parts.push(run.answer.slice(cursor, match.index).replace(/\s+$/, ""));
    const number = numbers.get(id);
    parts.push(
      number ? (
        <button
          key={match.index}
          type="button"
          className="cite"
          aria-pressed={activeCitation === id}
          aria-label={`Source ${number}`}
          onClick={() => onCite(id)}
        >
          {number}
        </button>
      ) : (
        <span key={match.index} className="cite cite-invalid" title="This citation matches no passage the agent retrieved.">
          ?
        </span>
      ),
    );
    cursor = match.index + match[0].length;
  }
  parts.push(run.answer.slice(cursor));
  return (
    <p className="answer-text">
      {parts.map((part, i) => (
        <Fragment key={i}>{part}</Fragment>
      ))}
    </p>
  );
}

interface EvidenceProps {
  run: Run;
  activeCitation: number | null;
  onCite: (chunkId: number) => void;
}

/** Everything behind one answer: the cited passages, the agent's steps, and what the run cost. */
export function Evidence({ run, activeCitation, onCite }: EvidenceProps) {
  const tokens = run.usage.input_tokens + run.usage.output_tokens + run.usage.cache_read_input_tokens + run.usage.cache_creation_input_tokens;
  return (
    <div className="evidence">
      <section>
        <h3>Sources</h3>
        {run.citations.length === 0 ? (
          run.abstained ? (
            <p className="muted">The agent searched and reported that the knowledge base does not cover this.</p>
          ) : (
            <p className="flag" role="alert">
              This answer cites no passages, so nothing in it has been checked against the documents.
            </p>
          )
        ) : (
          <ol className="sources">
            {run.citations.map((c) => (
              <li key={c.chunk_id} className="source" data-active={activeCitation === c.chunk_id || undefined}>
                <button type="button" className="source-head" onClick={() => onCite(c.chunk_id)}>
                  <span className="source-doc">{c.doc_name}</span>
                  {c.heading && <span className="source-heading">{c.heading}</span>}
                </button>
                <p className="source-text">{c.text}</p>
              </li>
            ))}
          </ol>
        )}
        {run.stop_reason === "max_tokens" && (
          <p className="flag" role="alert">
            The answer was cut off at the output limit and may be incomplete.
          </p>
        )}
        {run.invalid_citations.length > 0 && (
          <p className="flag" role="alert">
            {plural(run.invalid_citations.length, "citation")} in this answer could not be matched to a retrieved passage.
            Treat the answer as unverified.
          </p>
        )}
      </section>

      <section>
        <h3>How the agent got here</h3>
        <ol className="steps">
          {run.steps.map((step, i) => (
            <li key={i} data-error={step.is_error || undefined}>
              <span className="step-name">{STEP_LABELS[step.name] ?? step.name}</span>
              <span className="step-summary">{step.summary}</span>
            </li>
          ))}
          <li>
            <span className="step-name">
              {!run.abstained ? "Answered" : run.citations.length === 0 ? "Declined to answer" : "Reported a gap, with a cited pointer"}
            </span>
            <span className="step-summary">
              after {plural(run.iterations, "model turn")}
              {run.stop_reason !== "end_turn" && ` (stopped: ${run.stop_reason})`}
            </span>
          </li>
        </ol>
      </section>

      <dl className="run-stats">
        <div>
          <dt>Time</dt>
          <dd>{duration(run.latency_ms)}</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd>{tokens.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Cost</dt>
          <dd>{money(run.cost_usd)}</dd>
        </div>
        <div>
          <dt>Run</dt>
          <dd>#{run.id}</dd>
        </div>
      </dl>
    </div>
  );
}

const STEP_LABELS: Record<string, string> = {
  search_docs: "Searched",
  read_context: "Read around a passage",
  list_documents: "Listed documents",
  report_not_found: "Reported a gap",
};

/** Short present-tense description of a tool call, shown while the agent is still working. */
export function describeToolCall(name: string, input: Record<string, unknown>): string {
  if (name === "search_docs") return `Searching for "${String(input.query ?? "")}"`;
  if (name === "read_context") return `Reading around passage ${String(input.chunk_id ?? "")}`;
  if (name === "list_documents") return "Listing documents";
  if (name === "report_not_found") return "Nothing found in the knowledge base";
  return name;
}
