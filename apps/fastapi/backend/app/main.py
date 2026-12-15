import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anthropic
import pydantic
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .agent import AgentDeps, answer_question
from .config import BACKEND_NAME, Config, load_config
from .documents import ValidationError, add_document, seed_sample_documents
from .evals import load_dataset, start_eval_run
from .llm import ModelClient, create_model_client
from .schemas import ApiError, ChatEvent, ChatRequest, DocumentInfo, EvalCase, EvalRun, Health, Run
from .store import Store

WEB_ORIGIN = "http://localhost:5173"  # the Vite dev server; it normally proxies /api, so this is a fallback

_OFFLINE_HINT = "Set ANTHROPIC_API_KEY, or start the server with LLM_MODE=mock to run offline."
_CREDENTIALS = re.compile(r"api[_ ]?key|auth(entication)?[_ ]?token|credentials", re.IGNORECASE)
_INTEGER = re.compile(r"-?[0-9]+")
_NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ApiError}}

# A chat run keeps going after its client disconnects (the run is still stored), so its task is held here.
_chat_tasks: set[asyncio.Task[None]] = set()


def describe_error(error: BaseException) -> tuple[int, str]:
    """Map an error to a status and a message that is safe and useful to show in the UI."""
    if isinstance(error, ValidationError):
        return 400, str(error)
    if isinstance(error, anthropic.AuthenticationError):
        return 502, f"Claude rejected the credentials. {_OFFLINE_HINT}"
    if isinstance(error, anthropic.RateLimitError):
        return 502, "Claude is rate limiting requests. Try again in a moment."
    if isinstance(error, anthropic.APIStatusError):
        return 502, f"Claude API error {error.status_code}: {error.message}"
    if isinstance(error, anthropic.APIConnectionError):
        return 502, "Could not reach the Claude API. Check the network connection."
    if isinstance(error, anthropic.APIError):
        return 502, f"Claude API error: {error.message}"
    # With nothing configured the SDK raises CredentialsError or, on the first request, a plain TypeError
    # ("Could not resolve authentication method. Expected one of api_key, auth_token, ...").
    if isinstance(error, anthropic.CredentialsError) or _CREDENTIALS.search(str(error)):
        return 502, f"No Claude credentials found. {_OFFLINE_HINT}"
    return 500, str(error) or "Unexpected server error."


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _deps(request: Request) -> AgentDeps:
    return request.app.state.deps


def _parse_id(raw: str) -> int | None:
    """Path ids are parsed by hand so a malformed one is a 404 like in the Next.js routes, not FastAPI's 422."""
    return int(raw) if _INTEGER.fullmatch(raw) else None


async def _read_json(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError:
        raise ValidationError("The request body is not valid JSON.") from None


def _ndjson(event: ChatEvent) -> bytes:
    return (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


router = APIRouter(prefix="/api")


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    model = _deps(request).model
    return Health(backend=BACKEND_NAME, model=model.model, llm_mode=model.mode)


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(request: Request) -> list[DocumentInfo]:
    return _deps(request).store.list_documents()


@router.post("/documents", response_model=DocumentInfo, status_code=201, responses={400: {"model": ApiError}})
async def upload_document(request: Request) -> DocumentInfo:
    body = await _read_json(request)
    fields = body if isinstance(body, dict) else {}
    return add_document(_deps(request).store, fields.get("name"), fields.get("content"))


@router.post("/documents/seed", response_model=list[DocumentInfo])
def seed_documents(request: Request) -> list[DocumentInfo]:
    return seed_sample_documents(_deps(request).store, request.app.state.config.shared_dir)


@router.delete("/documents/{doc_id}", status_code=204, responses=_NOT_FOUND)
def delete_document(doc_id: str, request: Request) -> Response:
    parsed = _parse_id(doc_id)
    if parsed is None or not _deps(request).store.delete_document(parsed):
        return _error(404, "Document not found.")
    return Response(status_code=204)


@router.post("/chat", responses={400: {"model": ApiError}})
async def chat(request: Request) -> Response:
    """Streams the agent's progress as newline-delimited JSON (one ChatEvent per line)."""
    try:
        body = ChatRequest.model_validate(await _read_json(request))
    except (ValidationError, pydantic.ValidationError):
        return _error(400, "Send a JSON body with a non-empty 'question'.")
    deps = _deps(request)
    # The agent reports progress through a sync callback; the queue hands those events to the response stream.
    events: asyncio.Queue[ChatEvent | None] = asyncio.Queue()

    async def run() -> None:
        try:
            await answer_question(deps, body.question, history=body.history, on_event=events.put_nowait)
        except Exception as error:
            events.put_nowait({"type": "error", "message": describe_error(error)[1]})
        finally:
            events.put_nowait(None)

    task = asyncio.create_task(run())
    _chat_tasks.add(task)
    task.add_done_callback(_chat_tasks.discard)

    async def lines() -> AsyncIterator[bytes]:
        while (event := await events.get()) is not None:
            yield _ndjson(event)

    return StreamingResponse(
        lines(), media_type="application/x-ndjson; charset=utf-8", headers={"Cache-Control": "no-store"}
    )


@router.get("/runs", response_model=list[Run])
def list_runs(request: Request) -> list[Run]:
    return _deps(request).store.list_runs(30)


@router.get("/runs/{run_id}", response_model=Run, responses=_NOT_FOUND)
def get_run(run_id: str, request: Request) -> Run | JSONResponse:
    parsed = _parse_id(run_id)
    run = _deps(request).store.get_run(parsed) if parsed is not None else None
    return run or _error(404, "Run not found.")


@router.get("/evals/dataset", response_model=list[EvalCase])
def eval_dataset(request: Request) -> list[EvalCase]:
    return load_dataset(request.app.state.config.shared_dir)


@router.get("/evals/runs", response_model=list[EvalRun], response_model_exclude_unset=True)
def list_eval_runs(request: Request) -> list[EvalRun]:
    return _deps(request).store.list_eval_runs(20)


@router.post(
    "/evals/runs",
    response_model=EvalRun,
    response_model_exclude_unset=True,
    status_code=202,
    responses={409: {"model": ApiError}},
)
async def start_eval(request: Request) -> EvalRun | JSONResponse:
    """Starts an eval run in the background and returns it at once; the UI polls for progress."""
    deps = _deps(request)
    config: Config = request.app.state.config
    if not deps.store.list_documents():
        return _error(409, "The knowledge base is empty. Load the sample documents first.")
    run, _done = start_eval_run(deps, load_dataset(config.shared_dir), config.eval_concurrency)
    return run


@router.get("/evals/runs/{run_id}", response_model=EvalRun, response_model_exclude_unset=True, responses=_NOT_FOUND)
def get_eval_run(run_id: str, request: Request) -> EvalRun | JSONResponse:
    parsed = _parse_id(run_id)
    run = _deps(request).store.get_eval_run(parsed, with_results=True) if parsed is not None else None
    return run or _error(404, "Eval run not found.")


def create_app(config: Config | None = None, model: ModelClient | None = None) -> FastAPI:
    """Build the app. Tests pass a config (temp or in-memory database) and a model; uvicorn uses the defaults."""
    config = config or load_config()
    model = model or create_model_client(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The database is opened at startup, not at import, so importing this module has no side effects.
        store = Store(config.db_path)
        app.state.deps = AgentDeps(store=store, model=model, max_iterations=config.max_iterations)
        yield
        store.close()

    app = FastAPI(title="Knowledge Copilot API", lifespan=lifespan)
    app.state.config = config
    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"]
    )

    @app.exception_handler(Exception)
    async def on_error(_request: Request, error: Exception) -> JSONResponse:
        return _error(*describe_error(error))

    # Registered separately so a bad upload is an ordinary 400, not logged as an unhandled server error.
    app.add_exception_handler(ValidationError, on_error)
    app.include_router(router)
    return app


app = create_app()
