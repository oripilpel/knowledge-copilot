"use client";

import { useCallback, useEffect, useState } from "react";
import { AskView } from "./AskView";
import { DocumentsView } from "./DocumentsView";
import { EvalsView } from "./EvalsView";
import { RequestError, api } from "./api";
import type { DocumentInfo, Health } from "./types";

type Tab = "ask" | "documents" | "evals";

const TABS: { id: Tab; label: string }[] = [
  { id: "ask", label: "Ask" },
  { id: "documents", label: "Documents" },
  { id: "evals", label: "Evals" },
];

/**
 * The whole application UI. It only talks to the HTTP contract in types.ts,
 * so the Next.js app and the FastAPI app both render this same component.
 */
export function CopilotApp() {
  const [tab, setTab] = useState<Tab>("ask");
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshDocuments = useCallback(
    (): Promise<void> =>
      api
        .documents()
        .then((docs) => {
          setDocuments(docs);
          setLoadError(null);
        })
        .catch((error: unknown) => {
          setLoadError(error instanceof RequestError ? error.message : "Could not load the documents.");
        }),
    [],
  );

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    void refreshDocuments();
  }, [refreshDocuments]);

  return (
    <div className="app">
      <header className="topbar">
        <h1 className="brand">Knowledge Copilot</h1>
        <nav className="tabs" aria-label="Sections">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className="tab"
              aria-current={tab === t.id ? "page" : undefined}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
        {health && (
          <dl className="stack-info">
            <div>
              <dt>Backend</dt>
              <dd>{health.backend}</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>{health.model}</dd>
            </div>
          </dl>
        )}
      </header>

      {(health?.llm_mode === "codex" || health?.llm_mode === "claude-cli") && (
        <p className="notice" role="status">
          {health.llm_mode === "codex"
            ? "Answering through the Codex command line with a ChatGPT sign-in, not Claude."
            : "Answering through the Claude command line with a Claude subscription, not the Claude API."}{" "}
          Tool use is emulated and each step starts a new process, so answers take longer and arrive all at once.
        </p>
      )}
      {health?.llm_mode === "mock" && (
        <p className="notice" role="status">
          Running with the offline mock model. Answers are picked by keyword overlap, not written by Claude. Set
          ANTHROPIC_API_KEY and remove LLM_MODE=mock to use the real model.
        </p>
      )}
      {loadError && (
        <p className="notice notice-error" role="alert">
          {loadError}
        </p>
      )}

      {/* Views stay mounted so a conversation or a running eval survives a tab switch. */}
      <main>
        <div hidden={tab !== "ask"}>
          <AskView documents={documents} onDocumentsChanged={refreshDocuments} />
        </div>
        <div hidden={tab !== "documents"}>
          <DocumentsView documents={documents} onDocumentsChanged={refreshDocuments} />
        </div>
        <div hidden={tab !== "evals"}>
          <EvalsView active={tab === "evals"} hasDocuments={(documents?.length ?? 0) > 0} />
        </div>
      </main>
    </div>
  );
}
