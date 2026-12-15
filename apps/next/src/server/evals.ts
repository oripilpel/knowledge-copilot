import fs from "node:fs";
import path from "node:path";
import { z } from "zod";
import type { EvalCase, EvalResult, EvalRun, Run } from "@copilot/ui/types";
import { answerQuestion, formatPassages, type AgentDeps } from "./agent";
import { describeError } from "./container";
import type { JudgeVerdict } from "./llm";

const CaseSchema = z.object({
  id: z.string(),
  question: z.string(),
  expected_answer: z.string(),
  expected_sources: z.array(z.string()),
  answerable: z.boolean(),
});

export function loadDataset(sharedDir: string): EvalCase[] {
  const raw = fs.readFileSync(path.join(sharedDir, "eval", "dataset.json"), "utf8");
  return z.array(CaseSchema).parse(JSON.parse(raw));
}

/**
 * Score one case. Retrieval and citation checks are deterministic; correctness
 * and groundedness come from the judge. A case passes only when the answer is
 * right for the right reasons: correct, supported by its citations, and with
 * no citation the agent did not actually retrieve.
 */
export async function evaluateCase(deps: AgentDeps, testCase: EvalCase): Promise<EvalResult> {
  const base = {
    case_id: testCase.id,
    question: testCase.question,
    expected_answer: testCase.expected_answer,
    answerable: testCase.answerable,
  };
  const failed = { correctness: "incorrect" as const, grounded: false, passed: false, judge_reasoning: "" };

  let run: Run;
  try {
    run = await answerQuestion(deps, testCase.question);
  } catch (error) {
    // A case that errors is recorded as a failure, so one bad case cannot hide behind the others.
    return {
      ...base,
      ...failed,
      answer: "",
      run_id: null,
      abstained: false,
      retrieval_hit: testCase.answerable ? false : null,
      cited_expected: testCase.answerable ? false : null,
      citation_valid: false,
      latency_ms: 0,
      cost_usd: 0,
      error: describeError(error).message,
    };
  }

  // Checked from the run itself, before the judge is called, so a judge outage cannot look like a retrieval regression.
  const citedDocs = new Set(run.citations.map((c) => c.doc_name));
  const measured = {
    answer: run.answer,
    run_id: run.id,
    abstained: run.abstained,
    retrieval_hit: testCase.answerable ? testCase.expected_sources.every((s) => run.retrieved_docs.includes(s)) : null,
    cited_expected: testCase.answerable ? testCase.expected_sources.every((s) => citedDocs.has(s)) : null,
    citation_valid: run.invalid_citations.length === 0,
    latency_ms: run.latency_ms,
    cost_usd: run.cost_usd,
  };

  let verdict: JudgeVerdict;
  try {
    verdict = await deps.model.judge({
      question: testCase.question,
      expectedAnswer: testCase.expected_answer,
      answerable: testCase.answerable,
      answer: run.answer,
      citedPassages: run.citations.map((c) => formatPassages([c])),
    });
  } catch (error) {
    return { ...base, ...failed, ...measured, judge_failed: true, error: `The judge failed: ${describeError(error).message}` };
  }

  // retrieval_hit and cited_expected are diagnostics that explain a failure; the verdict rests on the answer.
  const complete = run.stop_reason === "end_turn";
  const correct = verdict.correctness === "correct";
  const passed = testCase.answerable
    ? // A correct answer may also report a gap (run.abstained) for a part the documents leave open; that is not a failure.
      correct && verdict.grounded && measured.citation_valid && run.citations.length > 0 && complete
    : run.abstained && correct && verdict.grounded && measured.citation_valid && complete;

  return {
    ...base,
    ...measured,
    correctness: verdict.correctness,
    grounded: verdict.grounded,
    passed,
    judge_reasoning: verdict.reasoning,
    error: null,
  };
}

/** Create an eval run and return it at once; `done` resolves when every case has been scored. */
export function startEvalRun(
  deps: AgentDeps,
  cases: EvalCase[],
  concurrency: number,
): { run: EvalRun; done: Promise<void> } {
  const { store, model } = deps;
  const run = store.createEvalRun({ model: model.model, llm_mode: model.mode, judge: model.judgeName, total: cases.length });

  const queue = [...cases];
  const worker = async (): Promise<void> => {
    for (let next = queue.shift(); next; next = queue.shift()) {
      store.addEvalResult(run.id, await evaluateCase(deps, next));
    }
  };
  const done = Promise.all(Array.from({ length: Math.max(1, concurrency) }, worker))
    .then(() => store.finishEvalRun(run.id, "completed"))
    .catch((error: unknown) => {
      store.finishEvalRun(run.id, "failed", describeError(error).message);
    });
  return { run, done };
}
