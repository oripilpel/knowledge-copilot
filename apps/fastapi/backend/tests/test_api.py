import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Config
from app.llm import MockModel
from app.main import create_app

from .helpers import SHARED_DIR

QUESTION = "What is the hotel cap per night in Tel Aviv?"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    config = Config(
        llm_mode="mock",
        model="claude-opus-5-5",
        judge_model="claude-opus-5-5",
        effort="medium",
        db_path=str(tmp_path / "api.db"),
        shared_dir=SHARED_DIR,
    )
    # The context manager runs the lifespan (opens the database) and keeps one event loop for background tasks.
    with TestClient(create_app(config, MockModel())) as test_client:
        yield test_client


def chat_events(client: TestClient, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream("POST", "/api/chat", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-ndjson; charset=utf-8"
        assert response.headers["cache-control"] == "no-store"
        return [json.loads(line) for line in response.iter_lines() if line]


def wait_for_eval(client: TestClient, run_id: int) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run = client.get(f"/api/evals/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.05)
    raise AssertionError("The eval run did not finish in time.")


def test_health_reports_the_backend_and_the_model_in_use(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "backend": "FastAPI + Python",
        "model": "mock-extractive",
        "llm_mode": "mock",
    }


def test_seed_loads_the_sample_documents_and_is_safe_to_repeat(client: TestClient) -> None:
    assert client.get("/api/documents").json() == []
    seeded = client.post("/api/documents/seed")
    assert seeded.status_code == 200
    assert [d["name"] for d in seeded.json()] == [
        "employee-handbook.md",
        "expense-policy.md",
        "it-security.md",
        "product-faq.md",
        "support-escalation.md",
        "travel-tips.md",
    ]
    assert set(seeded.json()[0]) == {"id", "name", "chunk_count", "char_count", "created_at"}
    client.post("/api/documents/seed")
    assert len(client.get("/api/documents").json()) == 6


def test_uploads_lists_and_deletes_a_document(client: TestClient) -> None:
    created = client.post("/api/documents", json={"name": "C:\\docs\\notes.md", "content": "## A\nThe zebra policy."})
    assert created.status_code == 201
    doc = created.json()
    assert (doc["name"], doc["chunk_count"], doc["char_count"]) == ("notes.md", 1, 22)
    assert client.get("/api/documents").json() == [doc]

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    for missing in (str(doc["id"]), "abc", "1.5"):
        gone = client.delete(f"/api/documents/{missing}")
        assert gone.status_code == 404
        assert gone.json() == {"error": "Document not found."}


@pytest.mark.parametrize(
    ("request_kwargs", "message"),
    [
        ({"json": {"name": "report.pdf", "content": "x"}}, "Only .md and .txt documents are supported."),
        ({"json": {"name": "empty.md", "content": "   "}}, "The document is empty."),
        ({"json": {"name": 5, "content": "x"}}, "Send a JSON body with string fields 'name' and 'content'."),
        ({"json": ["not", "an", "object"]}, "Send a JSON body with string fields 'name' and 'content'."),
        (
            {"content": b"{not json", "headers": {"Content-Type": "application/json"}},
            "The request body is not valid JSON.",
        ),
    ],
)
def test_rejects_invalid_uploads_with_a_400(client: TestClient, request_kwargs: dict[str, Any], message: str) -> None:
    response = client.post("/api/documents", **request_kwargs)
    assert response.status_code == 400
    assert response.json() == {"error": message}


def test_chat_streams_ndjson_events_and_stores_the_run(client: TestClient) -> None:
    client.post("/api/documents/seed")
    events = chat_events(client, {"question": QUESTION})

    assert [e["type"] for e in events if e["type"] != "text"] == ["tool_call", "tool_result", "done"]
    assert events[0] == {"type": "tool_call", "name": "search_docs", "input": {"query": QUESTION}}
    assert events[1]["is_error"] is False
    assert set(events[1]["chunks"][0]) == {"chunk_id", "doc_id", "doc_name", "heading", "text"}
    run = events[-1]["run"]
    assert "300 USD" in run["answer"]
    assert "".join(e["delta"] for e in events if e["type"] == "text") == run["answer"]
    assert [c["doc_name"] for c in run["citations"]] == ["expense-policy.md"]
    assert (run["llm_mode"], run["model"], run["stop_reason"]) == ("mock", "mock-extractive", "end_turn")

    assert client.get(f"/api/runs/{run['id']}").json() == run
    assert client.get("/api/runs").json() == [run]


def test_chat_accepts_history_and_abstains_on_an_empty_knowledge_base(client: TestClient) -> None:
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
    events = chat_events(client, {"question": f"  {QUESTION}  ", "history": history})
    run = events[-1]["run"]
    assert run["question"] == QUESTION
    assert run["abstained"] is True
    assert [s["name"] for s in run["steps"]] == ["search_docs", "report_not_found"]


def test_chat_turns_a_failure_during_the_run_into_a_final_error_line(tmp_path: Path) -> None:
    async def failing_turn(_request: Any) -> Any:
        raise RuntimeError("upstream unavailable")

    model = MockModel()
    model.turn = failing_turn  # type: ignore[method-assign]
    config = Config("mock", "m", "m", "medium", str(tmp_path / "api.db"), SHARED_DIR)
    with TestClient(create_app(config, model)) as client:
        assert chat_events(client, {"question": QUESTION}) == [
            {"type": "error", "message": "Something went wrong on the server. The details are in the server log."}
        ]


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"json": {}},
        {"json": {"question": "   "}},
        {"json": {"question": 5}},
        {"json": {"question": "x" * 4001}},
        {"json": {"question": "Hi", "history": [{"role": "system", "content": "x"}]}},
        {"json": {"question": "Hi", "history": [{"role": "user", "content": "x"}] * 21}},
        {"json": {"question": "Hi", "history": None}},
        {"content": b"null", "headers": {"Content-Type": "application/json"}},
        {"content": b"{not json", "headers": {"Content-Type": "application/json"}},
    ],
)
def test_chat_rejects_an_invalid_body_with_a_400(client: TestClient, request_kwargs: dict[str, Any]) -> None:
    response = client.post("/api/chat", **request_kwargs)
    assert response.status_code == 400
    assert response.json() == {"error": "Send a JSON body with a non-empty 'question'."}


def test_runs_are_listed_newest_first_capped_at_30_and_unknown_ids_are_404(client: TestClient) -> None:
    assert client.get("/api/runs").json() == []
    for _ in range(32):
        chat_events(client, {"question": QUESTION})
    ids = [r["id"] for r in client.get("/api/runs").json()]
    assert ids == list(range(32, 2, -1))

    for missing in ("999", "abc"):
        response = client.get(f"/api/runs/{missing}")
        assert response.status_code == 404
        assert response.json() == {"error": "Run not found."}


def test_evals_dataset_returns_the_shared_cases(client: TestClient) -> None:
    dataset = client.get("/api/evals/dataset").json()
    assert len(dataset) >= 12
    assert set(dataset[0]) == {"id", "question", "expected_answer", "expected_sources", "answerable"}


def test_eval_run_refuses_to_start_on_an_empty_knowledge_base(client: TestClient) -> None:
    response = client.post("/api/evals/runs")
    assert response.status_code == 409
    assert response.json() == {"error": "The knowledge base is empty. Load the sample documents first."}
    assert client.get("/api/evals/runs").json() == []


def test_eval_run_starts_in_the_background_and_completes_with_a_summary(client: TestClient) -> None:
    client.post("/api/documents/seed")
    total = len(client.get("/api/evals/dataset").json())

    started = client.post("/api/evals/runs")
    assert started.status_code == 202
    run = started.json()
    assert (run["status"], run["llm_mode"], run["judge"]) == ("running", "mock", "heuristic-overlap")
    assert run["summary"]["total"] == total
    assert "results" not in run

    finished = wait_for_eval(client, run["id"])
    assert (finished["status"], finished["error"]) == ("completed", None)
    assert finished["finished_at"] is not None
    assert len(finished["results"]) == total
    assert finished["summary"]["completed"] == total
    assert finished["summary"]["citation_validity"] == 1
    assert finished["summary"]["passed"] == sum(1 for r in finished["results"] if r["passed"])
    assert all(r["run_id"] is not None and r["error"] is None for r in finished["results"])

    listed = client.get("/api/evals/runs").json()
    assert [r["id"] for r in listed] == [run["id"]]
    assert "results" not in listed[0]
    assert listed[0]["summary"] == finished["summary"]

    for missing in ("999", "abc"):
        response = client.get(f"/api/evals/runs/{missing}")
        assert response.status_code == 404
        assert response.json() == {"error": "Eval run not found."}


def test_path_ids_must_be_plain_decimal_digits(client: TestClient) -> None:
    doc = client.post("/api/documents", json={"name": "a.md", "content": "Some text."}).json()
    for bad in ("1.0", "1e0", "-1", "9" * 30):
        assert client.delete(f"/api/documents/{bad}").status_code == 404
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204


def test_refuses_bodies_that_are_not_json_or_too_large(client: TestClient) -> None:
    form = client.post("/api/documents", content=b"name=a.md&content=x", headers={"Content-Type": "text/plain"})
    assert form.status_code == 415
    huge = client.post("/api/documents", json={"name": "big.md", "content": "x" * 3_100_000})
    assert huge.status_code == 413
    assert client.get("/api/documents").json() == []


def test_refuses_state_changing_requests_from_another_site(client: TestClient) -> None:
    hostile = {"Origin": "https://evil.example"}
    assert client.post("/api/documents/seed", headers=hostile).status_code == 403
    assert client.post("/api/evals/runs", headers=hostile).status_code == 403
    assert client.delete("/api/documents/1", headers=hostile).status_code == 403
    assert client.get("/api/documents", headers=hostile).status_code == 200
    # The app's own pages, and the Vite dev server, are allowed.
    assert client.post("/api/documents/seed", headers={"Origin": "http://testserver"}).status_code == 200
    assert client.post("/api/documents/seed", headers={"Origin": "http://localhost:5173"}).status_code == 200


def test_chat_is_refused_with_429_once_the_concurrency_cap_is_reached(client: TestClient) -> None:
    client.app.state.active_chats = client.app.state.config.max_concurrent_chats  # type: ignore[attr-defined]
    assert client.post("/api/chat", json={"question": QUESTION}).status_code == 429
    client.app.state.active_chats = 0  # type: ignore[attr-defined]
    assert chat_events(client, {"question": QUESTION})[-1]["type"] == "done"
    assert client.app.state.active_chats == 0  # type: ignore[attr-defined]
