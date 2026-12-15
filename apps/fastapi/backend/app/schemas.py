"""
The HTTP contract shared by both backends (mirrors packages/ui/src/types.ts).
Field names are snake_case on the wire in both implementations.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

LlmMode = Literal["anthropic", "mock", "codex", "claude-cli"]
Correctness = Literal["correct", "partial", "incorrect"]
EvalStatus = Literal["running", "completed", "failed"]


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    backend: str
    model: str
    llm_mode: LlmMode


class DocumentInfo(BaseModel):
    id: int
    name: str
    chunk_count: int
    char_count: int
    created_at: str


class ChunkRef(BaseModel):
    """A passage of a document, as retrieved by the agent and shown as a citation."""

    chunk_id: int
    doc_id: int
    doc_name: str
    heading: str
    text: str


class RunStep(BaseModel):
    name: str
    input: dict[str, Any]
    summary: str
    chunk_ids: list[int]
    is_error: bool
    duration_ms: int


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class Run(BaseModel):
    """One answered question, with everything needed to audit how the answer was produced."""

    id: int = 0
    question: str
    answer: str
    citations: list[ChunkRef]
    invalid_citations: list[int]
    retrieved_chunk_ids: list[int]
    retrieved_docs: list[str]
    abstained: bool
    steps: list[RunStep]
    usage: Usage
    cost_usd: float
    latency_ms: int
    iterations: int
    model: str
    llm_mode: LlmMode
    stop_reason: str
    created_at: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strict=True, max_length=20000)]


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000)]
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


# POST /api/chat answers with newline-delimited JSON, one ChatEvent per line:
#   {"type": "tool_call", "name", "input"} | {"type": "tool_result", "name", "summary", "chunks", "is_error"}
#   | {"type": "text", "delta"} | {"type": "done", "run"} | {"type": "error", "message"}
ChatEvent = dict[str, Any]


class EvalCase(BaseModel):
    id: str
    question: str
    expected_answer: str
    expected_sources: list[str]
    answerable: bool


class EvalResult(BaseModel):
    case_id: str
    question: str
    expected_answer: str
    answerable: bool
    answer: str
    run_id: int | None
    correctness: Correctness
    grounded: bool
    abstained: bool
    # None for unanswerable cases, where there is no source to find.
    retrieval_hit: bool | None
    cited_expected: bool | None
    citation_valid: bool
    passed: bool
    judge_reasoning: str
    latency_ms: int
    cost_usd: float
    error: str | None
    # True when the agent answered but the judge could not grade it.
    # Such a case fails, but is left out of the quality rates.
    judge_failed: bool = False


class EvalSummary(BaseModel):
    total: int
    completed: int
    passed: int
    pass_rate: float
    accuracy: float
    groundedness: float
    retrieval_hit_rate: float
    citation_validity: float
    abstention_accuracy: float
    # Cases the judge could not grade; they are not counted in accuracy, groundedness or refusals.
    judge_failures: int = 0
    avg_latency_ms: int
    p95_latency_ms: int
    total_cost_usd: float


class EvalRun(BaseModel):
    id: int
    status: EvalStatus
    model: str
    llm_mode: LlmMode
    judge: str
    created_at: str
    finished_at: str | None
    error: str | None
    summary: EvalSummary
    # Set on GET /api/evals/runs/{id}; left unset (and so omitted from the JSON) by the list endpoint.
    results: list[EvalResult] | None = None


class ApiError(BaseModel):
    error: str
