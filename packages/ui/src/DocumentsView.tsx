"use client";

import { useRef, useState, type ChangeEvent } from "react";
import { RequestError, api } from "./api";
import { dateTime, plural } from "./format";
import type { DocumentInfo } from "./types";

const PAGE_SIZE = 100;

interface Props {
  documents: DocumentInfo[] | null;
  onDocumentsChanged: () => Promise<void>;
}

export function DocumentsView({ documents, onDocumentsChanged }: Props) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [filter, setFilter] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  // A large knowledge base is filtered by name and shown a page at a time, so the table stays quick to render.
  const matching = (documents ?? []).filter((doc) => doc.name.toLowerCase().includes(filter.trim().toLowerCase()));
  const shown = matching.slice(0, PAGE_SIZE);
  const passages = (documents ?? []).reduce((sum, doc) => sum + doc.chunk_count, 0);

  async function run(action: () => Promise<string>): Promise<void> {
    setBusy(true);
    setMessage(null);
    try {
      const text = await action();
      await onDocumentsChanged();
      setMessage({ kind: "ok", text });
    } catch (error) {
      // Earlier files of a multi-file upload may already be stored, so the list is refreshed either way.
      await onDocumentsChanged().catch(() => undefined);
      setMessage({ kind: "error", text: error instanceof RequestError ? error.message : "That did not work. Try again." });
    } finally {
      setBusy(false);
    }
  }

  function upload(event: ChangeEvent<HTMLInputElement>): void {
    const files = [...(event.target.files ?? [])];
    event.target.value = "";
    if (files.length === 0) return;
    void run(async () => {
      for (const file of files) await api.addDocument(file.name, await file.text());
      return `Added ${plural(files.length, "document")}.`;
    });
  }

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Documents</h2>
          <p className="muted">The copilot answers only from these. Each document is split into passages it can cite.</p>
        </div>
        <div className="actions">
          <button
            type="button"
            className="button button-quiet"
            disabled={busy}
            onClick={() => void run(async () => `Loaded ${plural((await api.seedDocuments()).length, "sample document")}.`)}
          >
            Load sample documents
          </button>
          <button type="button" className="button" disabled={busy} onClick={() => fileInput.current?.click()}>
            Add documents
          </button>
          <input ref={fileInput} type="file" accept=".md,.txt" multiple hidden onChange={upload} />
        </div>
      </div>

      {message && (
        <p className={message.kind === "error" ? "flag" : "confirm"} role={message.kind === "error" ? "alert" : "status"}>
          {message.text}
        </p>
      )}

      {documents === null ? (
        <p className="muted">Loading documents</p>
      ) : documents.length === 0 ? (
        <p className="empty">No documents yet. Add Markdown or text files, or load the sample documents.</p>
      ) : (
        <>
        <div className="list-tools">
          <p className="muted">
            {documents.length.toLocaleString()} {documents.length === 1 ? "document" : "documents"}, {passages.toLocaleString()} passages
            {matching.length > shown.length && `. Showing the first ${shown.length} of ${matching.length.toLocaleString()}; filter by name to narrow the list.`}
          </p>
          {documents.length > 10 && (
            <label className="filter">
              <span className="visually-hidden">Filter documents by name</span>
              <input type="search" value={filter} placeholder="Filter by name" onChange={(e) => setFilter(e.target.value)} />
            </label>
          )}
        </div>
        {matching.length === 0 && <p className="empty">No document name contains "{filter.trim()}".</p>}
        <table className="table" hidden={matching.length === 0}>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col" className="num">
                Passages
              </th>
              <th scope="col" className="num">
                Characters
              </th>
              <th scope="col">Added</th>
              <th scope="col">
                <span className="visually-hidden">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {shown.map((doc) => (
              <tr key={doc.id}>
                <th scope="row">{doc.name}</th>
                <td className="num">{doc.chunk_count}</td>
                <td className="num">{doc.char_count.toLocaleString()}</td>
                <td>{dateTime(doc.created_at)}</td>
                <td className="row-action">
                  <button
                    type="button"
                    className="link link-danger"
                    disabled={busy}
                    onClick={() => {
                      if (window.confirm(`Remove ${doc.name} from the knowledge base?`)) {
                        void run(async () => {
                          await api.deleteDocument(doc.id);
                          return `Removed ${doc.name}.`;
                        });
                      }
                    }}
                  >
                    Remove
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        </>
      )}
    </div>
  );
}
