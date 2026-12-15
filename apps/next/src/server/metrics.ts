import type { EvalResult, EvalSummary } from "@copilot/ui/types";

const ratio = (hits: number, total: number): number => (total === 0 ? 0 : Math.round((hits / total) * 1000) / 1000);

/**
 * Aggregate per-case results into the dashboard numbers.
 * Each rate is computed only over the cases it applies to (for example,
 * retrieval is measured on answerable cases, abstention on unanswerable ones).
 */
export function summarize(results: EvalResult[], total: number): EvalSummary {
  const answerable = results.filter((r) => r.answerable);
  // A judge outage says nothing about the answer, so ungraded cases stay out of the rates the judge decides.
  const graded = results.filter((r) => !r.judge_failed);
  const gradedAnswerable = graded.filter((r) => r.answerable);
  const unanswerable = graded.filter((r) => !r.answerable);
  const latencies = results.map((r) => r.latency_ms).sort((a, b) => a - b);
  const p95Index = Math.max(0, Math.ceil(latencies.length * 0.95) - 1);

  return {
    total,
    completed: results.length,
    passed: results.filter((r) => r.passed).length,
    pass_rate: ratio(results.filter((r) => r.passed).length, results.length),
    accuracy: ratio(gradedAnswerable.filter((r) => r.correctness === "correct").length, gradedAnswerable.length),
    groundedness: ratio(gradedAnswerable.filter((r) => r.grounded).length, gradedAnswerable.length),
    retrieval_hit_rate: ratio(answerable.filter((r) => r.retrieval_hit).length, answerable.length),
    citation_validity: ratio(results.filter((r) => r.citation_valid).length, results.length),
    // A refusal that still slips in an invented answer is graded incorrect by the judge and does not count.
    abstention_accuracy: ratio(
      unanswerable.filter((r) => r.abstained && r.correctness === "correct").length,
      unanswerable.length,
    ),
    judge_failures: results.length - graded.length,
    avg_latency_ms: latencies.length ? Math.round(latencies.reduce((a, b) => a + b, 0) / latencies.length) : 0,
    p95_latency_ms: latencies.length ? latencies[p95Index] : 0,
    total_cost_usd: Math.round(results.reduce((sum, r) => sum + r.cost_usd, 0) * 1e6) / 1e6,
  };
}
