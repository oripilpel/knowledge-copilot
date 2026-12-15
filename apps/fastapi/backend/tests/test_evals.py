import asyncio
from typing import Any

from app.evals import evaluate_case, load_dataset, start_eval_run
from app.llm import JudgeInput, JudgeVerdict, MockModel, ToolCall, TurnRequest, TurnResult
from app.metrics import summarize
from app.schemas import EvalCase, EvalResult

from .helpers import SHARED_DIR, make_deps

DATASET = load_dataset(SHARED_DIR)


def result(**over: Any) -> EvalResult:
    base: dict[str, Any] = {
        "case_id": "x",
        "question": "q",
        "expected_answer": "a",
        "answerable": True,
        "answer": "a",
        "run_id": 1,
        "correctness": "correct",
        "grounded": True,
        "abstained": False,
        "retrieval_hit": True,
        "cited_expected": True,
        "citation_valid": True,
        "passed": True,
        "judge_reasoning": "",
        "latency_ms": 100,
        "cost_usd": 0.01,
        "error": None,
    }
    return EvalResult(**{**base, **over})


def case(case_id: str) -> EvalCase:
    return next(c for c in DATASET if c.id == case_id)


def test_computes_each_rate_over_the_cases_it_applies_to() -> None:
    summary = summarize(
        [
            result(),
            result(correctness="partial", grounded=False, retrieval_hit=False, passed=False, latency_ms=300),
            result(answerable=False, abstained=True, retrieval_hit=None, cited_expected=None, latency_ms=200),
            result(
                answerable=False,
                abstained=False,
                retrieval_hit=None,
                citation_valid=False,
                passed=False,
                latency_ms=400,
            ),
            # Called report_not_found but still invented an answer: not a correct refusal.
            result(
                answerable=False,
                abstained=True,
                correctness="incorrect",
                retrieval_hit=None,
                passed=False,
                latency_ms=100,
                cost_usd=0,
            ),
        ],
        6,
    )
    assert summary.model_dump() == {
        "total": 6,
        "completed": 5,
        "passed": 2,
        "pass_rate": 0.4,
        "accuracy": 0.5,
        "groundedness": 0.5,
        "retrieval_hit_rate": 0.5,
        "citation_validity": 0.8,
        "abstention_accuracy": 0.333,
        "judge_failures": 0,
        "avg_latency_ms": 220,
        "p95_latency_ms": 400,
        "total_cost_usd": 0.04,
    }


def test_returns_zeros_for_an_empty_run_instead_of_dividing_by_zero() -> None:
    summary = summarize([], 14)
    assert (summary.completed, summary.pass_rate, summary.accuracy, summary.avg_latency_ms) == (0, 0, 0, 0)


def test_loads_a_dataset_whose_expected_sources_all_exist_in_the_sample_documents() -> None:
    names = [d.name for d in make_deps().store.list_documents()]
    assert len(DATASET) >= 12
    assert any(not c.answerable for c in DATASET)
    for c in DATASET:
        for source in c.expected_sources:
            assert source in names


def test_passes_an_answerable_case_and_records_the_checks_behind_the_verdict() -> None:
    r = asyncio.run(evaluate_case(make_deps(), case("hotel-cap-tel-aviv")))
    assert (r.passed, r.correctness, r.retrieval_hit, r.cited_expected, r.citation_valid) == (
        True,
        "correct",
        True,
        True,
        True,
    )
    assert r.run_id is not None


def test_passes_an_unanswerable_case_only_when_the_agent_abstains() -> None:
    r = asyncio.run(evaluate_case(make_deps(), case("unanswerable-stock")))
    assert (r.passed, r.abstained, r.retrieval_hit) == (True, True, None)


def test_fails_an_answer_judged_correct_that_cites_nothing_or_was_cut_off() -> None:
    async def lenient_judge(_input: JudgeInput) -> JudgeVerdict:
        return JudgeVerdict(correctness="correct", grounded=True, reasoning="")

    def reply(text: str, stop_reason: str) -> MockModel:
        async def turn(_request: TurnRequest) -> TurnResult:
            return TurnResult(
                content=[{"type": "text", "text": text}], tool_calls=[], text=text, stop_reason=stop_reason
            )

        model = MockModel()
        model.turn = turn  # type: ignore[method-assign]
        model.judge = lenient_judge  # type: ignore[method-assign]
        return model

    uncited = asyncio.run(evaluate_case(make_deps(reply("Tuesdays and Thursdays.", "end_turn")), case("anchor-days")))
    assert (uncited.correctness, uncited.passed) == ("correct", False)
    cut_off = asyncio.run(evaluate_case(make_deps(reply("Tuesdays and", "max_tokens")), case("anchor-days")))
    assert cut_off.passed is False


def test_records_a_failed_case_when_the_model_errors_without_aborting() -> None:
    async def failing_turn(_request: TurnRequest) -> TurnResult:
        raise RuntimeError("upstream unavailable")

    broken = MockModel()
    broken.turn = failing_turn  # type: ignore[method-assign]
    r = asyncio.run(evaluate_case(make_deps(broken), DATASET[0]))
    assert (r.passed, r.run_id) == (False, None)
    # The raw exception text stays in the server log; the stored error is the public message.
    assert r.error == "Something went wrong on the server. The details are in the server log."


def test_runs_the_whole_dataset_in_the_background_and_stores_a_summary() -> None:
    async def scenario() -> None:
        deps = make_deps()
        run, done = start_eval_run(deps, DATASET, 3)
        assert run.status == "running"
        await done
        finished = deps.store.get_eval_run(run.id)
        assert finished is not None
        assert finished.status == "completed"
        assert len(finished.results) == len(DATASET)
        assert finished.summary.completed == len(DATASET)
        assert finished.summary.citation_validity == 1
        assert deps.store.list_eval_runs()[0].results is None
        assert "results" not in deps.store.list_eval_runs()[0].model_dump(exclude_unset=True)

    asyncio.run(scenario())


def test_keeps_the_retrieval_and_citation_checks_when_only_the_judge_fails() -> None:
    async def failing_judge(_request: Any) -> Any:
        raise RuntimeError("judge unavailable")

    model = MockModel()
    model.judge = failing_judge  # type: ignore[method-assign]
    r = asyncio.run(evaluate_case(make_deps(model), DATASET[0]))
    assert (r.passed, r.retrieval_hit, r.citation_valid) == (False, True, True)
    assert r.run_id is not None
    assert r.error is not None and r.error.startswith("The judge failed:")


def test_marks_a_judge_failure_as_ungraded_and_keeps_it_out_of_the_quality_rates() -> None:
    async def failing_judge(_request: Any) -> Any:
        raise RuntimeError("judge unavailable")

    model = MockModel()
    model.judge = failing_judge  # type: ignore[method-assign]
    ungraded = asyncio.run(evaluate_case(make_deps(model), case("hotel-cap-tel-aviv")))
    graded = asyncio.run(evaluate_case(make_deps(), case("hotel-cap-tel-aviv")))
    assert (ungraded.judge_failed, graded.judge_failed) == (True, False)
    # One correct answer and one the judge never saw: the failure counts against the pass rate, not accuracy.
    summary = summarize([graded, ungraded], 2)
    assert (summary.passed, summary.pass_rate, summary.accuracy, summary.groundedness, summary.judge_failures) == (
        1,
        0.5,
        1,
        1,
        1,
    )


def test_passes_a_correct_cited_answer_that_also_reports_a_gap() -> None:
    """A real model does this for a half-answerable question: it answers what it can and records the rest."""

    async def lenient_judge(_input: JudgeInput) -> JudgeVerdict:
        return JudgeVerdict(correctness="correct", grounded=True, reasoning="")

    model = MockModel()
    scripted = model.turn
    calls = 0

    async def turn(request: TurnRequest) -> TurnResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            call = ToolCall(id="gap_1", name="report_not_found", input={"missing": "Whether approval is enough."})
            content = [{"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}]
            return TurnResult(content=content, tool_calls=[call], text="", stop_reason="tool_use")
        if calls == 3:
            # The mock then answers from the search results, as if the gap report had not happened.
            request.messages = request.messages[:-2]
        return await scripted(request)

    model.turn = turn  # type: ignore[method-assign]
    model.judge = lenient_judge  # type: ignore[method-assign]
    r = asyncio.run(evaluate_case(make_deps(model), case("hotel-cap-tel-aviv")))
    assert (r.abstained, r.citation_valid, r.passed) == (True, True, True)


def test_fails_a_refusal_that_the_judge_finds_ungrounded() -> None:
    async def strict_judge(_input: JudgeInput) -> JudgeVerdict:
        return JudgeVerdict(correctness="correct", grounded=False, reasoning="")

    model = MockModel()
    model.judge = strict_judge  # type: ignore[method-assign]
    r = asyncio.run(evaluate_case(make_deps(model), case("unanswerable-stock")))
    assert (r.abstained, r.correctness, r.passed) == (True, "correct", False)
