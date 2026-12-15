import type { ApiError, ChatEvent, ChatRequest, DocumentInfo, EvalCase, EvalRun, Health, Run } from "./types";

/** Thrown for any failed request, with a message that can be shown to the user as is. */
export class RequestError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new RequestError("The server is not reachable. Check that the backend is running.");
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ApiError | null;
    throw new RequestError(body?.error ?? `The server answered with status ${response.status}.`);
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  documents: () => request<DocumentInfo[]>("/api/documents"),
  addDocument: (name: string, content: string) => request<DocumentInfo>("/api/documents", json("POST", { name, content })),
  deleteDocument: (id: number) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  seedDocuments: () => request<DocumentInfo[]>("/api/documents/seed", { method: "POST" }),
  run: (id: number) => request<Run>(`/api/runs/${id}`),
  evalDataset: () => request<EvalCase[]>("/api/evals/dataset"),
  evalRuns: () => request<EvalRun[]>("/api/evals/runs"),
  evalRun: (id: number) => request<EvalRun>(`/api/evals/runs/${id}`),
  startEvalRun: () => request<EvalRun>("/api/evals/runs", { method: "POST" }),

  /** Ask a question and receive the agent's progress as it happens. */
  async chat(body: ChatRequest, onEvent: (event: ChatEvent) => void, signal?: AbortSignal): Promise<void> {
    let response: Response;
    try {
      response = await fetch("/api/chat", { ...json("POST", body), signal });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new RequestError("The server is not reachable. Check that the backend is running.");
    }
    if (!response.ok || !response.body) {
      const failure = (await response.json().catch(() => null)) as ApiError | null;
      throw new RequestError(failure?.error ?? `The server answered with status ${response.status}.`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = done ? "" : (lines.pop() ?? "");
      for (const line of lines) if (line.trim()) onEvent(JSON.parse(line) as ChatEvent);
      if (done) return;
    }
  },
};
