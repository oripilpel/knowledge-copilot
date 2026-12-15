"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { AnswerText, Evidence, describeToolCall, stripMarkers } from "./RunDetails";
import { RequestError, api } from "./api";
import type { ChatMessage, DocumentInfo, Run } from "./types";

interface Turn {
  id: number;
  question: string;
  streamed: string;
  activity: string | null;
  run: Run | null;
  error: string | null;
}

const EXAMPLES = [
  "How many unused PTO days can I carry over?",
  "What is the hotel limit when I travel to Tel Aviv?",
  "My work laptop was stolen. What do I do?",
  "Does Brightline reimburse gym memberships?",
];

interface Props {
  documents: DocumentInfo[] | null;
  onDocumentsChanged: () => Promise<void>;
}

export function AskView({ documents, onDocumentsChanged }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [activeCitation, setActiveCitation] = useState<number | null>(null);
  const [seeding, setSeeding] = useState(false);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  const patch = (id: number, change: Partial<Turn> | ((turn: Turn) => Partial<Turn>)): void =>
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...(typeof change === "function" ? change(t) : change) } : t)));

  async function ask(question: string): Promise<void> {
    const text = question.trim();
    if (!text || busy) return;
    const id = nextId.current++;
    // Earlier answered turns give the model the context for follow-up questions.
    const history: ChatMessage[] = turns
      .filter((t) => t.run)
      .slice(-6)
      .flatMap((t) => [
        { role: "user" as const, content: t.question },
        { role: "assistant" as const, content: t.run!.answer },
      ]);
    setTurns((all) => [...all, { id, question: text, streamed: "", activity: "Thinking", run: null, error: null }]);
    setDraft("");
    setBusy(true);
    setSelected(id);
    setActiveCitation(null);
    try {
      await api.chat({ question: text, history }, (event) => {
        if (event.type === "tool_call") {
          // Text written before a tool call was a preamble, not the answer.
          patch(id, { activity: describeToolCall(event.name, event.input), streamed: "" });
        } else if (event.type === "text") {
          patch(id, (t) => ({ streamed: t.streamed + event.delta, activity: null }));
        } else if (event.type === "done") {
          patch(id, { run: event.run, activity: null });
        } else if (event.type === "error") {
          patch(id, { error: event.message, activity: null });
        }
      });
      patch(id, (t) => (t.run || t.error ? {} : { error: "The answer stream ended early. Ask again.", activity: null }));
    } catch (error) {
      patch(id, { error: error instanceof RequestError ? error.message : "Something went wrong. Ask again.", activity: null });
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent): void {
    event.preventDefault();
    void ask(draft);
  }

  async function loadSamples(): Promise<void> {
    setSeeding(true);
    try {
      await api.seedDocuments();
      await onDocumentsChanged();
    } finally {
      setSeeding(false);
    }
  }

  const cite = (turnId: number, chunkId: number): void => {
    setSelected(turnId);
    setActiveCitation((current) => (current === chunkId && selected === turnId ? null : chunkId));
  };

  const selectedRun = turns.find((t) => t.id === selected)?.run ?? null;
  const empty = documents !== null && documents.length === 0;

  return (
    <div className="ask">
      <section className="conversation" aria-label="Conversation">
        {turns.length === 0 && (
          <div className="intro">
            <h2>Ask the company documents</h2>
            {empty ? (
              <>
                <p>The knowledge base is empty. Load the sample policies of a fictional company to try it out.</p>
                <button type="button" className="button" onClick={() => void loadSamples()} disabled={seeding}>
                  {seeding ? "Loading sample documents" : "Load sample documents"}
                </button>
              </>
            ) : (
              <>
                <p>
                  Every answer cites passages the copilot retrieved from the documents, shown beside it so you can check
                  them. A citation shows where the answer came from; it does not prove the passage says so. When the
                  documents do not cover a question, the copilot says so.
                </p>
                <ul className="examples">
                  {EXAMPLES.map((example) => (
                    <li key={example}>
                      <button type="button" onClick={() => void ask(example)} disabled={busy}>
                        {example}
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}

        {turns.map((turn) => (
          <article key={turn.id} className="turn" data-selected={turn.id === selected || undefined}>
            <h3 className="question">{turn.question}</h3>
            {turn.run ? (
              <>
                {turn.run.abstained && (
                  <p className="tag">
                    {turn.run.citations.length === 0 ? "Not in the knowledge base" : "Partly not in the knowledge base"}
                  </p>
                )}
                <AnswerText
                  run={turn.run}
                  activeCitation={turn.id === selected ? activeCitation : null}
                  onCite={(chunkId) => cite(turn.id, chunkId)}
                />
                {turn.id !== selected && (
                  <button type="button" className="link" onClick={() => setSelected(turn.id)}>
                    Show sources
                  </button>
                )}
              </>
            ) : turn.error ? (
              <p className="flag" role="alert">
                {turn.error}
              </p>
            ) : (
              <>
                {turn.streamed && <p className="answer-text">{stripMarkers(turn.streamed)}</p>}
                {turn.activity && (
                  <p className="activity" role="status">
                    {turn.activity}
                  </p>
                )}
              </>
            )}
          </article>
        ))}
        <div ref={endRef} />

        <form className="composer" onSubmit={submit}>
          <label htmlFor="question" className="visually-hidden">
            Your question
          </label>
          <textarea
            id="question"
            rows={2}
            value={draft}
            placeholder="Ask about a policy, a process or the product"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void ask(draft);
              }
            }}
          />
          <button type="submit" className="button" disabled={busy || !draft.trim()}>
            {busy ? "Answering" : "Ask"}
          </button>
        </form>
      </section>

      <aside className="evidence-pane" aria-label="Sources for the selected answer">
        {selectedRun ? (
          <Evidence run={selectedRun} activeCitation={activeCitation} onCite={(chunkId) => cite(selected!, chunkId)} />
        ) : (
          <p className="muted">The passages behind an answer appear here, next to the steps the agent took to find them.</p>
        )}
      </aside>
    </div>
  );
}
