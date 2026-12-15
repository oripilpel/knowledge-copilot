import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

import pydantic
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .agent import AgentDeps, answer_question
from .config import BACKEND_NAME, Config, load_config
from .documents import ValidationError, add_document, seed_sample_documents
from .errors import HttpError, describe_error
from .evals import load_dataset, start_eval_run
from .llm import ModelClient, create_model_client
from .schemas import ApiError, ChatEvent, ChatRequest, DocumentInfo, EvalCase, EvalRun, Health, Run
from .store import Store

WEB_ORIGIN = "http://localhost:5173"  # the Vite dev server; it normally proxies /api, so this is a fallback

_INTEGER = re.compile(r"[0-9]{1,15}")
_NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ApiError}}

# A chat run keeps going after its client disconnects (the run is still stored), so its task is held here.
_chat_tasks: set[asyncio.Task[None]] = set()


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _deps(request: Request) -> AgentDeps:
    return request.app.state.deps


def _parse_id(raw: str) -> int | None:
    """Path ids are parsed by hand so a malformed one is a 404 like in the Next.js routes, not FastAPI's 422."""
    return int(raw) if _INTEGER.fullmatch(raw) else None


# A 500,000-character document can take up to about 2 MB as UTF-8 JSON; nothing legitimate is larger.
MAX_BODY_BYTES = 3_000_000


def _assert_same_origin(request: Request) -> None:
    """
    Refuse a state-changing request that a page on another site made from someone's browser.
    Browsers attach Origin to such requests; command-line clients and same-origin pages pass.
    With no sign-in yet this is the only thing standing between a hostile web page and the API.
    """
    origin = request.headers.get("origin")
    if not origin or origin == WEB_ORIGIN:
        return
    hosts = (request.headers.get("host"), request.headers.get("x-forwarded-host"))
    if urlsplit(origin).netloc not in hosts:
        raise HttpError(403, "Cross-origin requests are not allowed.")


async def _read_json(request: Request) -> Any:
    """
    Read a JSON body without trusting its size: the declared length is checked first, then the bytes are
    counted as they arrive, so an oversized or lying request is cut off instead of being buffered whole.
    """
    # Requiring JSON also means a plain HTML form on another site cannot post here.
    if "application/json" not in request.headers.get("content-type", "").lower():
        raise HttpError(415, "Send the request body as application/json.")
    too_large = HttpError(413, f"The request body is larger than {MAX_BODY_BYTES // 1_000_000} MB.")
    declared = request.headers.get("content-length", "0")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise too_large
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY_BYTES:
            raise too_large
    try:
        return json.loads(body)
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
    state = request.app.state
    if state.active_chats >= state.config.max_concurrent_chats:
        return _error(429, "The copilot is busy answering other questions. Try again in a moment.")
    state.active_chats += 1
    # The agent reports progress through a sync callback; the queue hands those events to the response stream.
    events: asyncio.Queue[ChatEvent | None] = asyncio.Queue()

    async def run() -> None:
        try:
            await answer_question(deps, body.question, history=body.history, on_event=events.put_nowait)
        except Exception as error:
            events.put_nowait({"type": "error", "message": describe_error(error)[1]})
        finally:
            state.active_chats -= 1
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
    if not deps.store.has_documents():
        return _error(409, "The knowledge base is empty. Load the sample documents first.")
    # One run at a time: each run makes dozens of model calls, so overlapping runs would multiply the spend.
    if deps.store.has_running_eval_run():
        return _error(409, "An eval run is already in progress. Wait for it to finish.")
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
    app.state.active_chats = 0

    @app.middleware("http")
    async def refuse_cross_origin_writes(request: Request, call_next: Any) -> Any:
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            try:
                _assert_same_origin(request)
            except HttpError as error:
                return _error(error.status, str(error))
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"]
    )

    @app.exception_handler(Exception)
    async def on_error(_request: Request, error: Exception) -> JSONResponse:
        return _error(*describe_error(error))

    # Registered separately so a bad upload is an ordinary 400, not logged as an unhandled server error.
    app.add_exception_handler(ValidationError, on_error)
    app.add_exception_handler(HttpError, on_error)
    app.include_router(router)
    return app


app = create_app()
