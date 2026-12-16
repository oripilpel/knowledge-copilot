import asyncio
import copy
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from app.agent import answer_question
from app.claude_cli import ClaudeCliModel, _first_reply, _read_events, create_claude_cli_runner
from app.cli import run_cli
from app.codex import CodexModel, create_codex_runner
from app.config import Config, load_config
from app.errors import CliError
from app.llm import JudgeInput, JudgeVerdict, ToolCall, TurnRequest, TurnResult
from app.pricing import cost_usd
from app.schemas import ChatEvent, ChatMessage, Usage

from .helpers import SHARED_DIR, make_deps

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


def test_codex_adapter_drives_the_same_loop_from_json_replies() -> None:
    prompts: list[str] = []

    async def runner(prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        prompts.append(prompt)
        if len(prompts) == 1:
            reply = {
                "tool_calls": [{"name": "search_docs", "arguments_json": '{"query":"PTO carry over"}'}],
                "answer": "",
            }
        else:
            found = re.search(r"\[c(\d+)\]", prompt.split('"from":"tool"')[1])
            assert found
            reply = {"tool_calls": [], "answer": f"Up to five days carry over [c{found.group(1)}]."}
        return json.dumps(reply), Usage(input_tokens=1, output_tokens=1)

    config = Config("codex", "m", "m", "medium", ":memory:", SHARED_DIR, codex_model="test-model")
    run = asyncio.run(
        answer_question(make_deps(CodexModel(config, runner)), "How many unused PTO days can I carry over?")
    )
    assert [s.name for s in run.steps] == ["search_docs"]
    assert len(run.citations) == 1 and run.invalid_citations == []
    assert (run.llm_mode, run.model, run.stop_reason) == ("codex", "codex:test-model", "end_turn")
    assert '{"from":"tool","call":"codex_1","error":false,"result":' in prompts[1]


def test_codex_adapter_turns_malformed_arguments_into_a_tool_error() -> None:
    turns = 0

    async def runner(_prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        nonlocal turns
        turns += 1
        if turns == 1:
            return json.dumps(
                {"tool_calls": [{"name": "search_docs", "arguments_json": "not json"}], "answer": ""}
            ), Usage()
        return json.dumps({"tool_calls": [], "answer": "I could not find that."}), Usage()

    config = Config("codex", "m", "m", "medium", ":memory:", SHARED_DIR)
    run = asyncio.run(answer_question(make_deps(CodexModel(config, runner)), "Anything?"))
    assert run.steps[0].is_error is True
    assert run.answer == "I could not find that."


def test_codex_runner_refuses_names_that_are_not_plain_identifiers() -> None:
    with pytest.raises(ValueError, match="Invalid Codex model"):
        create_codex_runner("gpt & calc", "low")


def test_claude_cli_adapter_is_selected_by_mode_and_drives_the_same_loop() -> None:
    config = load_config({"LLM_MODE": "claude-cli", "COPILOT_CLAUDE_CLI_MODEL": "test-model", "COPILOT_DB": ":memory:"})
    assert config.llm_mode == "claude-cli"
    turns = 0

    async def runner(prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        nonlocal turns
        turns += 1
        if turns == 1:
            call = {"name": "search_docs", "arguments_json": '{"query":"PTO carry over"}'}
            return json.dumps({"tool_calls": [call], "answer": ""}), Usage()
        found = re.search(r"\[c(\d+)\]", prompt.split('"from":"tool"')[1])
        assert found
        assert '"call":"claude-cli_1"' in prompt
        return json.dumps({"tool_calls": [], "answer": f"Up to five days carry over [c{found.group(1)}]."}), Usage()

    run = asyncio.run(
        answer_question(make_deps(ClaudeCliModel(config, runner)), "How many unused PTO days can I carry over?")
    )
    assert (run.llm_mode, run.model, run.stop_reason) == ("claude-cli", "claude-cli:test-model", "end_turn")
    assert len(run.citations) == 1


def test_claude_cli_adapter_reports_a_reply_that_is_not_the_expected_json() -> None:
    async def runner(_prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        return "Paris", Usage()

    config = Config("claude-cli", "m", "m", "medium", ":memory:", SHARED_DIR)
    request = TurnRequest(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(CliError, match="Claude CLI returned a reply"):
        asyncio.run(ClaudeCliModel(config, runner).turn(request))


def test_claude_cli_runner_refuses_names_that_are_not_plain_identifiers() -> None:
    with pytest.raises(ValueError, match="Invalid Claude CLI model"):
        create_claude_cli_runner("opus --dangerously-skip-permissions")
    for name in ("--dangerously-skip-permissions", "mod\u00e8le"):
        with pytest.raises(ValueError, match="Invalid Claude CLI model"):
            create_claude_cli_runner(name)


def test_claude_cli_takes_the_first_step_from_the_events_and_ignores_what_follows() -> None:
    def assistant(*content: dict[str, Any]) -> str:
        return json.dumps({"type": "assistant", "message": {"content": list(content)}})

    first = {"tool_calls": [{"name": "search_docs", "arguments_json": '{"query":"hotel"}'}], "answer": ""}
    invented = {"tool_calls": [], "answer": "The cap is 999 USD [c1]."}
    lines = [
        json.dumps({"type": "system"}),
        assistant({"type": "thinking"}, {"type": "tool_use", "name": "StructuredOutput", "input": first}),
        assistant({"type": "tool_use", "name": "StructuredOutput", "input": invented}),
        json.dumps({"type": "result", "structured_output": invented}),
    ]
    assert _first_reply(_read_events("\n".join(lines))) == first
    assert _first_reply(_read_events("[" + ",".join(lines) + "]")) == first
    # A direct call to one of the app's tools is the same step in another form.
    direct = assistant({"type": "tool_use", "name": "search_docs", "input": {"query": "gym"}})
    assert _first_reply(_read_events(direct)) == {
        "tool_calls": [{"name": "search_docs", "arguments_json": '{"query": "gym"}'}],
        "answer": "",
    }
    assert _first_reply(_read_events("not json")) is None


def test_claude_cli_reads_a_message_sent_as_several_events_and_prefers_a_direct_tool_call() -> None:
    def assistant(message_id: str, content: Any) -> str:
        return json.dumps({"type": "assistant", "message": {"id": message_id, "content": content}})

    def call(query: str) -> dict[str, Any]:
        return {"type": "tool_use", "name": "search_docs", "input": {"query": query}}

    answer = {"type": "tool_use", "name": "StructuredOutput", "input": {"tool_calls": [], "answer": "999 USD."}}
    searches = {
        "tool_calls": [
            {"name": "search_docs", "arguments_json": '{"query": "a"}'},
            {"name": "search_docs", "arguments_json": '{"query": "b"}'},
        ],
        "answer": "",
    }
    # Two calls of one message arrive as two events; a later message is not part of the first step.
    split = [assistant("m1", [{"type": "text", "text": "Searching."}]), assistant("m1", [call("a")])]
    split += [assistant("m1", [call("b")]), assistant("m2", [call("c")])]
    assert _first_reply(_read_events("\n".join(split))) == searches
    # An answer sent beside a search would skip the search, so the search is taken.
    mixed = [assistant("m1", [call("a")]), assistant("m1", [call("b"), answer])]
    assert _first_reply(_read_events("\n".join(mixed))) == searches
    # Malformed content is skipped, and a line separator inside a string does not split an event.
    assert _first_reply(_read_events(assistant("m1", [None, "text", 7]))) is None
    assert _first_reply(_read_events(assistant("m1", "text"))) is None
    separator = json.dumps({"type": "assistant", "message": {"content": [call("a\u2028b")]}}, ensure_ascii=False)
    assert _first_reply(_read_events(separator))["tool_calls"][0]["name"] == "search_docs"


def test_run_cli_stops_a_tool_that_never_reads_its_prompt_at_the_deadline() -> None:
    started = time.monotonic()
    with pytest.raises(CliError, match="did not reply within 1 seconds"):
        run_cli("Test CLI", [sys.executable, "-c", "import time; time.sleep(60)"], "x" * 2_000_000, 1)
    assert time.monotonic() - started < 10


def test_run_cli_hides_the_listed_credentials_from_the_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COPILOT_TEST_SECRET", "secret")
    script = "import os; print(os.environ.get('COPILOT_TEST_SECRET', 'none'))"
    args = [sys.executable, "-c", script]
    stdout, _stderr, code = run_cli("Test CLI", args, "", 30, without_env=("COPILOT_TEST_SECRET",))
    assert (stdout.strip(), code) == ("none", 0)


def test_cli_process_limit_is_read_the_same_way_for_odd_values() -> None:
    values = ("0", "3", "-1", "2.5", "Infinity", "")
    limits = [load_config({"COPILOT_CLI_MAX_PROCESSES": v}).cli_max_processes for v in values]
    assert limits == [1, 3, 2, 2, 2, 2]


def test_a_cancelled_call_keeps_its_slot_until_its_process_has_finished() -> None:
    active = peak = 0

    async def runner(_prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.to_thread(time.sleep, 0.2)  # Like the real runner: a worker thread that cannot be cancelled.
        active -= 1
        return json.dumps({"tool_calls": [], "answer": "Done."}), Usage()

    async def scenario() -> None:
        config = Config("claude-cli", "m", "m", "medium", ":memory:", SHARED_DIR, cli_max_processes=1)
        model = ClaudeCliModel(config, runner)
        request = TurnRequest(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
        first = asyncio.create_task(model.turn(request))
        await asyncio.sleep(0.05)
        first.cancel()
        result = await model.turn(request)  # Must wait for the cancelled call's worker before it starts.
        assert result.text == "Done."

    asyncio.run(scenario())
    assert peak == 1


def test_cli_models_run_at_most_the_allowed_number_of_processes_at_once() -> None:
    active = peak = 0

    async def runner(_prompt: str, _schema: dict[str, Any]) -> tuple[str, Usage]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005)
        active -= 1
        return json.dumps({"tool_calls": [], "answer": "Done."}), Usage()

    async def burst() -> None:
        config = Config("claude-cli", "m", "m", "medium", ":memory:", SHARED_DIR, cli_max_processes=2)
        model = ClaudeCliModel(config, runner)
        request = TurnRequest(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
        await asyncio.gather(*(model.turn(request) for _ in range(7)))

    asyncio.run(burst())
    assert peak == 2
