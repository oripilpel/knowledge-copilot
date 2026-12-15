import math

from .pricing import round_half_up
from .schemas import EvalResult, EvalSummary


def _ratio(hits: int, total: int) -> float:
    return 0 if total == 0 else round_half_up(hits / total * 1000) / 1000


def summarize(results: list[EvalResult], total: int) -> EvalSummary:
    """
    Aggregate per-case results into the dashboard numbers.
    Each rate is computed only over the cases it applies to (for example,
    retrieval is measured on answerable cases, abstention on unanswerable ones).
    """
    answerable = [r for r in results if r.answerable]
    # A judge outage says nothing about the answer, so ungraded cases stay out of the rates the judge decides.
    graded = [r for r in results if not r.judge_failed]
    graded_answerable = [r for r in graded if r.answerable]
    unanswerable = [r for r in graded if not r.answerable]
    latencies = sorted(r.latency_ms for r in results)
    p95_index = max(0, math.ceil(len(latencies) * 0.95) - 1)
    passed = sum(1 for r in results if r.passed)

    return EvalSummary(
        total=total,
        completed=len(results),
        passed=passed,
        pass_rate=_ratio(passed, len(results)),
        accuracy=_ratio(sum(1 for r in graded_answerable if r.correctness == "correct"), len(graded_answerable)),
        groundedness=_ratio(sum(1 for r in graded_answerable if r.grounded), len(graded_answerable)),
        retrieval_hit_rate=_ratio(sum(1 for r in answerable if r.retrieval_hit), len(answerable)),
        citation_validity=_ratio(sum(1 for r in results if r.citation_valid), len(results)),
        # A refusal that still slips in an invented answer is graded incorrect by the judge and does not count.
        abstention_accuracy=_ratio(
            sum(1 for r in unanswerable if r.abstained and r.correctness == "correct"), len(unanswerable)
        ),
        judge_failures=len(results) - len(graded),
        avg_latency_ms=round_half_up(sum(latencies) / len(latencies)) if latencies else 0,
        p95_latency_ms=latencies[p95_index] if latencies else 0,
        total_cost_usd=round_half_up(sum(r.cost_usd for r in results) * 1e6) / 1e6,
    )
