# Knowledge Copilot

An internal copilot that answers employee questions from company documents, shows the passages each answer rests on, and says so when the documents do not cover a question. It ships with an evaluation dashboard that scores the agent against a fixed question set, so a change to a prompt, a tool or the documents can be measured before it goes out.

The same product is built twice, on two stacks, behind one HTTP contract and one shared React UI:

| | Version A | Version B |
|---|---|---|
| Stack | Next.js (App Router) + TypeScript | React (Vite) + Python FastAPI |
| Location | `apps/next` | `apps/fastapi` |
| Agent | `@anthropic-ai/sdk`, hand-written tool loop | `anthropic` Python SDK, same loop in asyncio |
| Storage | SQLite + FTS5 through `node:sqlite` | SQLite + FTS5 through `sqlite3` |
| UI | `packages/ui`, rendered unchanged by both | |

## What it does

- **Ask.** A Claude agent searches the knowledge base with tools, answers in a few sentences and cites the passages it used. Progress streams to the browser as it happens.
- **Verified citations.** The server checks every cited passage id against what the agent actually retrieved in that run. A citation that matches nothing is flagged in the UI and counted in the evals.
- **Honest gaps.** When the documents do not hold the answer, the agent calls a `report_not_found` tool instead of answering from general knowledge. That makes a refusal a recorded, measurable event rather than a phrase to pattern-match.
- **Full trace per answer.** Each run stores its tool calls, retrieved passages, token usage, cost and latency.
- **Evals.** 14 questions with expected answers and expected source documents; three are deliberately unanswerable. Each run reports accuracy, groundedness, whether the right source was retrieved, citation validity, correct refusals, latency and cost, with a per-question drill-down and a history of earlier runs.
- **Documents.** Upload Markdown or text files, or load the bundled sample policies of a fictional company.

## Run it

Requirements: Node 24+, and for version B Python 3.12+ with [uv](https://docs.astral.sh/uv/).

```bash
npm install
```

Credentials: set `ANTHROPIC_API_KEY` in the environment. Without credentials, set `LLM_MODE=mock` to run a scripted offline model, which is enough to click through every screen and run the evals (its answers are extractive and it deliberately gets a few eval questions wrong).

**Version A: Next.js**

```bash
cp apps/next/.env.example apps/next/.env.local   # then add the key, or LLM_MODE=mock
npm run dev:next                                  # http://localhost:3000
```

**Version B: FastAPI + React**

```bash
cd apps/fastapi/backend
uv sync
uv run uvicorn app.main:app --port 8000           # set ANTHROPIC_API_KEY or LLM_MODE=mock first
```

```bash
npm run dev:fastapi-web                           # http://localhost:5173, proxies /api to :8000
```

Configuration (both versions): `LLM_MODE`, `COPILOT_MODEL` (default `claude-opus-5-5`), `COPILOT_JUDGE_MODEL`, `COPILOT_EFFORT` (default `medium`), `COPILOT_DB`.

## Checks

```bash
npm test            # Next.js server tests (vitest)
npm run lint        # shared UI, Next.js app, Vite app
npm run typecheck
npm run build
cd apps/fastapi/backend && uv run pytest -q && uv run ruff check .
```

All tests run against the mock model and an in-memory database; none of them call the Claude API.

### Load test

`scripts/load-test.mjs` fills a running backend with synthetic office guides, each holding facts that exist in no other document, then asks questions whose answer lives in exactly one of them.

```bash
node scripts/load-test.mjs --url http://localhost:3000 --docs 1000 --questions 100
```

Measured on a laptop with the mock model, 1,005 documents and 5,030 passages loaded:

| | Next.js | FastAPI |
|---|---|---|
| Upload 1,000 documents | 14.9 s | 17.7 s |
| Right document retrieved and cited | 100 of 100 | 100 of 100 |
| Search step, 95th percentile | 11 ms | 13 ms |
| Whole request, 95th percentile | 25 ms | 34 ms |
| Unanswerable question declined | yes | yes |

The original 14-question eval set scores the same with the 1,000 extra documents present as without them. These numbers cover retrieval and the pipeline; with the real model, model latency dominates each request. The upload timings were taken before a fix this test prompted: each upload used to re-list every document, which made FastAPI uploads slow down as the knowledge base grew.

## How it is put together

```
shared/                 sample documents and the eval question set, used by both versions
packages/ui/            the React UI and types.ts, the HTTP contract both backends implement
apps/next/src/server/   chunking, store (SQLite + FTS5), agent loop, model client, evals
apps/next/src/app/api/  route handlers
apps/fastapi/backend/   the same modules in Python
apps/fastapi/web/       a small Vite shell that renders packages/ui
```

A question flows like this:

1. `POST /api/chat` starts the agent loop and streams newline-delimited JSON events.
2. The model calls `search_docs` (BM25 keyword search over passages), optionally `read_context` or `list_documents`, and either answers with `[c12]`-style citations or calls `report_not_found`.
3. The server validates each tool input, returns all results of a turn in one message, and enforces a step limit.
4. The final answer's citations are checked against the retrieved passages, and the run is stored with its trace, usage and cost.

An eval case reuses exactly that path, then adds a judge: a second model call with a structured-output schema that grades correctness against the expected answer and groundedness against the cited passages. Retrieval and citation checks are deterministic. A case passes only when the answer is correct, grounded, free of invalid citations, and (for unanswerable questions) a refusal.

## Design decisions

- **One contract, two backends.** `packages/ui/src/types.ts` defines every request and response. The UI depends only on it, which is why the same components run on both stacks and why the two backends can be compared like for like.
- **The model sits behind a small interface.** The agent loop and eval runner depend on `ModelClient` (`turn` and `judge`), not on the SDK. Tests drive the loop through exact scenarios (parallel tool calls, bad tool input, refusals, truncated tool calls, the step limit) with a scripted model, and the offline mock is just another implementation.
- **A hand-written tool loop rather than a hosted agent runtime.** The loop is where the product's guarantees live: per-step tracing, input validation, citation checks and cost accounting. Owning it keeps those visible and testable.
- **Keyword retrieval, used agentically.** BM25 through SQLite FTS5 needs no embedding service and no extra infrastructure, and the agent compensates for its limits by reformulating queries. The store is one module, so swapping in Postgres with pgvector or hybrid search is a contained change.
- **Reliability is measured, not asserted.** The refusal tool, citation validation and the eval set exist so that "is it accurate?" has a number attached, and so a regression shows up as a failed case with the judge's reasoning beside it.
- **Claude API details.** Streaming responses, strict tool schemas, a cached system prompt and tool prefix, explicit handling of refusal and truncation stop reasons, server-side fallback on a declined request, and structured outputs for the judge.

## Limits and next steps

- Eval runs execute inside the server process. That suits a single long-lived server; a serverless deployment would need a job queue.
- No authentication or per-user document permissions yet. In a real deployment retrieval must be filtered by what the asking user may read.
- Retrieval is lexical only. Hybrid search with embeddings would help with paraphrased questions; the eval set is the tool for proving it.
- `node:sqlite` is still marked experimental in Node 24 and prints a warning at startup.
- The eval set is small and written by hand. The next step is growing it from real questions, and adding adversarial cases such as documents that contain instructions aimed at the model.
