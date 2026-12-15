import asyncio
import copy
import json
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from app.agent import answer_question
from app.llm import JudgeInput, JudgeVerdict, ToolCall, TurnRequest, TurnResult
from app.pricing import cost_usd
from app.schemas import ChatEvent, ChatMessage, Usage

from .helpers import make_deps

USAGE = Usage(input_tokens=100, output_tokens=20)


class Scripted:
    """A model that replays a fixed list of turns, to drive the loop through exact scenarios."""

    mode = "mock"
    model = "claude-opus-5-5"
    judge_name = "none"

    def __init__(self, turns: list[Callable[[TurnRequest], TurnResult]]) -> None:
        self.turns = turns
        self.requests: list[TurnRequest] = []

    async def turn(self, request: TurnRequest) -> TurnResult:
        self.requests.append(replace(request, messages=copy.copy(request.messages)))
        return self.turns[min(len(self.requests), len(self.turns)) - 1](request)

    async def judge(self, input: JudgeInput) -> JudgeVerdict:
        return JudgeVerdict(correctness="correct", grounded=True, reasoning="")


def tool_turn(calls: list[tuple[str, str, Any]], stop_reason: str = "tool_use") -> TurnResult:
    return TurnResult(
        content=[{"type": "tool_use", "id": i, "name": name, "input": input} for i, name, input in calls],
        tool_calls=[ToolCall(id=i, name=name, input=input) for i, name, input in calls],
        text="",
        stop_reason=stop_reason,
        usage=USAGE,
    )


def text_turn(text: str, stop_reason: str = "end_turn") -> TurnResult:
    return TurnResult(
        content=[{"type": "text", "text": text}], tool_calls=[], text=text, stop_reason=stop_reason, usage=USAGE
    )


def search_pto(_request: TurnRequest) -> TurnResult:
    return tool_turn([("x", "search_docs", {"query": "pto"})])


def test_answers_from_a_retrieved_passage_with_a_verified_citation_mock_model_end_to_end() -> None:
    deps = make_deps()
    events: list[ChatEvent] = []
    run = asyncio.run(answer_question(deps, "What is the hotel cap per night in Tel Aviv?", on_event=events.append))

    assert "300 USD" in run.answer
    assert len(run.citations) == 1
    assert run.citations[0].doc_name == "expense-policy.md"
    assert run.invalid_citations == []
    assert run.abstained is False
    assert [s.name for s in run.steps] == ["search_docs"]
    assert [e["type"] for e in events if e["type"] != "text"] == ["tool_call", "tool_result", "done"]
    assert "".join(e["delta"] for e in events if e["type"] == "text") == run.answer
    assert events[-1]["run"] == run.model_dump()
    assert deps.store.get_run(run.id) == run


def test_abstains_through_report_not_found_when_the_knowledge_base_has_no_answer() -> None:
    run = asyncio.run(answer_question(make_deps(), "How many stock options do new engineers receive?"))
    assert run.abstained is True
    assert run.citations == []
    assert [s.name for s in run.steps] == ["search_docs", "report_not_found"]


def test_flags_a_citation_the_agent_never_retrieved() -> None:
    def cite(request: TurnRequest) -> TurnResult:
        real = re.search(r"\[c(\d+)\]", json.dumps(request.messages)).group(1)
        return text_turn(f"Five days carry over [c{real}]. They pay double [c99999].")

    model = Scripted([lambda _: tool_turn([("t1", "search_docs", {"query": "PTO carry over"})]), cite])
    run = asyncio.run(answer_question(make_deps(model), "How many PTO days carry over?"))
    assert len(run.citations) == 1
    assert run.invalid_citations == [99999]


def test_returns_every_tool_result_in_one_user_message_and_reports_bad_input_as_an_error_result() -> None:
    model = Scripted(
        [
            lambda _: tool_turn(
                [
                    ("a", "search_docs", {"query": "sev 1 response"}),
                    ("b", "read_context", {"chunk_id": "not a number"}),
                    ("c", "delete_everything", {}),
                ]
            ),
            lambda _: text_turn("Done."),
        ]
    )
    run = asyncio.run(answer_question(make_deps(model), "Sev 1?"))
    tool_message = model.requests[1].messages[-1]
    assert tool_message["role"] == "user"
    assert [r["tool_use_id"] for r in tool_message["content"]] == ["a", "b", "c"]
    assert [s.is_error for s in run.steps] == [False, True, True]


def test_sends_earlier_turns_of_the_conversation_to_the_model() -> None:
    model = Scripted([lambda _: text_turn("Thursday too.")])
    history = [
        ChatMessage(role="user", content="Which days are anchor days?"),
        ChatMessage(role="assistant", content="Tuesday."),
    ]
    asyncio.run(answer_question(make_deps(model), "And the other day?", history=history))
    assert [m["role"] for m in model.requests[0].messages] == ["user", "assistant", "user"]


def test_stops_at_the_iteration_limit_instead_of_looping_forever() -> None:
    deps = replace(make_deps(Scripted([search_pto])), max_iterations=3)
    run = asyncio.run(answer_question(deps, "Loop?"))
    assert run.iterations == 3
    assert run.stop_reason == "max_iterations"
    assert "step limit" in run.answer


def test_never_executes_tools_from_a_refused_or_truncated_turn() -> None:
    refused = Scripted([lambda _: replace(search_pto(_), stop_reason="refusal")])
    run = asyncio.run(answer_question(make_deps(refused), "Q"))
    assert run.stop_reason == "refusal"
    assert run.steps == []

    truncated = Scripted([lambda _: replace(search_pto(_), stop_reason="max_tokens")])
    with pytest.raises(RuntimeError, match="cut off"):
        asyncio.run(answer_question(make_deps(truncated), "Q"))


def test_adds_up_token_usage_across_turns_and_prices_it() -> None:
    model = Scripted([search_pto, lambda _: text_turn("Answer.")])
    run = asyncio.run(answer_question(make_deps(model), "Q"))
    assert run.usage.input_tokens == 200
    assert run.usage.output_tokens == 40
    assert run.cost_usd == cost_usd("claude-opus-5-5", run.usage)
    assert run.cost_usd == pytest.approx((200 * 4 + 40 * 20) / 1e6, abs=1e-9)
