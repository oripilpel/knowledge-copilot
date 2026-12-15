import asyncio
import json
from collections import deque
from pathlib import Path

from pydantic import TypeAdapter

from .agent import AgentDeps, answer_question, format_passages
from .llm import JudgeInput
from .schemas import EvalCase, EvalResult, EvalRun, Run

_DATASET = TypeAdapter(list[EvalCase])

# asyncio keeps only weak references to tasks, so a background eval run is held here until it finishes.
_background_runs: set[asyncio.Task[None]] = set()


def load_dataset(shared_dir: str) -> list[EvalCase]:
    raw = (Path(shared_dir) / "eval" / "dataset.json").read_text(encoding="utf-8")
    return _DATASET.validate_python(json.loads(raw), strict=True)


async def evaluate_case(deps: AgentDeps, case: EvalCase) -> EvalResult:
    """
    Score one case. Retrieval and citation checks are deterministic; correctness
    and groundedness come from the judge. A case passes only when the answer is
    right for the right reasons: correct, supported by its citations, and with
    no citation the agent did not actually retrieve.
    """
    base = {
        "case_id": case.id,
        "question": case.question,
        "expected_answer": case.expected_answer,
        "answerable": case.answerable,
    }
    run: Run | None = None
    try:
        run = await answer_question(deps, case.question)
        verdict = await deps.model.judge(
            JudgeInput(
                question=case.question,
                expected_answer=case.expected_answer,
                answerable=case.answerable,
                answer=run.answer,
                cited_passages=[format_passages([c]) for c in run.citations],
            )
        )

        cited_docs = {c.doc_name for c in run.citations}
        citation_valid = not run.invalid_citations
        correct = verdict.correctness == "correct"
        # retrieval_hit and cited_expected are diagnostics that explain a failure; the verdict rests on the answer.
        complete = run.stop_reason == "end_turn"
        if case.answerable:
            retrieval_hit = all(s in run.retrieved_docs for s in case.expected_sources)
            cited_expected = all(s in cited_docs for s in case.expected_sources)
            passed = (
                correct
                and verdict.grounded
                and citation_valid
                and len(run.citations) > 0
                and complete
                and not run.abstained
            )
        else:
            retrieval_hit = cited_expected = None
            passed = run.abstained and correct and citation_valid and complete

        return EvalResult(
            **base,
            answer=run.answer,
            run_id=run.id,
            correctness=verdict.correctness,
            grounded=verdict.grounded,
            abstained=run.abstained,
            retrieval_hit=retrieval_hit,
            cited_expected=cited_expected,
            citation_valid=citation_valid,
            passed=passed,
            judge_reasoning=verdict.reasoning,
            latency_ms=run.latency_ms,
            cost_usd=run.cost_usd,
            error=None,
        )
    except Exception as error:
        # A case that errors is recorded as a failure, so one bad case cannot hide behind the others.
        return EvalResult(
            **base,
            answer=run.answer if run else "",
            run_id=run.id if run else None,
            correctness="incorrect",
            grounded=False,
            abstained=run.abstained if run else False,
            retrieval_hit=False if case.answerable else None,
            cited_expected=False if case.answerable else None,
            citation_valid=False,
            passed=False,
            judge_reasoning="",
            latency_ms=run.latency_ms if run else 0,
            cost_usd=run.cost_usd if run else 0,
            error=str(error),
        )


def start_eval_run(deps: AgentDeps, cases: list[EvalCase], concurrency: int) -> tuple[EvalRun, asyncio.Task[None]]:
    """
    Create an eval run and return it at once; the task finishes when every case has been scored.
    Must be called from a running event loop.
    """
    store, model = deps.store, deps.model
    run = store.create_eval_run(model=model.model, llm_mode=model.mode, judge=model.judge_name, total=len(cases))

    queue = deque(cases)

    async def worker() -> None:
        while queue:
            store.add_eval_result(run.id, await evaluate_case(deps, queue.popleft()))

    async def drive() -> None:
        try:
            await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
            store.finish_eval_run(run.id, "completed")
        except Exception as error:
            store.finish_eval_run(run.id, "failed", str(error))

    done = asyncio.create_task(drive())
    _background_runs.add(done)
    done.add_done_callback(_background_runs.discard)
    return run, done
