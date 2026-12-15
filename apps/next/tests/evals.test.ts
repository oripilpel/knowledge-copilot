import { describe, expect, it } from "vitest";
import type { EvalResult } from "@copilot/ui/types";
import { evaluateCase, loadDataset, startEvalRun } from "@/server/evals";
import { MockModel } from "@/server/llm";
import { summarize } from "@/server/metrics";
import { SHARED_DIR, makeDeps } from "./helpers";

const result = (over: Partial<EvalResult>): EvalResult => ({
  case_id: "x",
  question: "q",
  expected_answer: "a",
  answerable: true,
  answer: "a",
  run_id: 1,
  correctness: "correct",
  grounded: true,
  abstained: false,
  retrieval_hit: true,
  cited_expected: true,
  citation_valid: true,
  passed: true,
  judge_reasoning: "",
  latency_ms: 100,
  cost_usd: 0.01,
  error: null,
  ...over,
});

describe("summarize", () => {
  it("computes each rate over the cases it applies to", () => {
    const summary = summarize(
      [
        result({}),
        result({ correctness: "partial", grounded: false, retrieval_hit: false, passed: false, latency_ms: 300 }),
        result({ answerable: false, abstained: true, retrieval_hit: null, cited_expected: null, latency_ms: 200 }),
        result({ answerable: false, abstained: false, retrieval_hit: null, citation_valid: false, passed: false, latency_ms: 400 }),
        // Called report_not_found but still invented an answer: not a correct refusal.
        result({ answerable: false, abstained: true, correctness: "incorrect", retrieval_hit: null, passed: false, latency_ms: 100, cost_usd: 0 }),
      ],
      6,
    );
    expect(summary).toMatchObject({
      total: 6,
      completed: 5,
      passed: 2,
      pass_rate: 0.4,
      accuracy: 0.5,
      groundedness: 0.5,
      retrieval_hit_rate: 0.5,
      citation_validity: 0.8,
      abstention_accuracy: 0.333,
      avg_latency_ms: 220,
      p95_latency_ms: 400,
      total_cost_usd: 0.04,
    });
  });

  it("returns zeros for an empty run instead of dividing by zero", () => {
    expect(summarize([], 14)).toMatchObject({ completed: 0, pass_rate: 0, accuracy: 0, avg_latency_ms: 0 });
  });
});

describe("eval runs", () => {
  const dataset = loadDataset(SHARED_DIR);

  it("loads a dataset whose expected sources all exist in the sample documents", () => {
    const names = makeDeps().store.listDocuments().map((d) => d.name);
    expect(dataset.length).toBeGreaterThanOrEqual(12);
    expect(dataset.some((c) => !c.answerable)).toBe(true);
    for (const c of dataset) for (const source of c.expected_sources) expect(names).toContain(source);
  });

  it("passes an answerable case and records the checks behind the verdict", async () => {
    const r = await evaluateCase(makeDeps(), dataset.find((c) => c.id === "hotel-cap-tel-aviv")!);
    expect(r).toMatchObject({ passed: true, correctness: "correct", retrieval_hit: true, cited_expected: true, citation_valid: true });
    expect(r.run_id).not.toBeNull();
  });

  it("passes an unanswerable case only when the agent abstains", async () => {
    const r = await evaluateCase(makeDeps(), dataset.find((c) => c.id === "unanswerable-stock")!);
    expect(r).toMatchObject({ passed: true, abstained: true, retrieval_hit: null });
  });

  it("fails an answer that is judged correct but cites nothing or was cut off", async () => {
    const testCase = dataset.find((c) => c.id === "anchor-days")!;
    const lenientJudge = async () => ({ correctness: "correct" as const, grounded: true, reasoning: "" });
    const reply = (text: string, stopReason: string) => {
      const model = new MockModel();
      model.judge = lenientJudge;
      model.turn = async () => ({
        content: [{ type: "text" as const, text }],
        toolCalls: [],
        text,
        stopReason,
        usage: { input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 },
      });
      return model;
    };
    const uncited = await evaluateCase(makeDeps(reply("Tuesdays and Thursdays.", "end_turn")), testCase);
    expect(uncited).toMatchObject({ correctness: "correct", passed: false });
    const cutOff = await evaluateCase(makeDeps(reply("Tuesdays and", "max_tokens")), testCase);
    expect(cutOff.passed).toBe(false);
  });

  it("records a failed case when the model errors, without aborting", async () => {
    const broken = new MockModel();
    broken.turn = async () => {
      throw new Error("upstream unavailable");
    };
    const r = await evaluateCase(makeDeps(broken), dataset[0]);
    // The raw exception text stays in the server log; the stored error is the public message.
    expect(r).toMatchObject({ passed: false, run_id: null });
    expect(r.error).toBe("Something went wrong on the server. The details are in the server log.");
  });

  it("keeps the retrieval and citation checks when only the judge fails", async () => {
    const model = new MockModel();
    model.judge = async () => {
      throw new Error("judge unavailable");
    };
    const r = await evaluateCase(makeDeps(model), dataset[0]);
    expect(r).toMatchObject({ passed: false, retrieval_hit: true, citation_valid: true });
    expect(r.run_id).not.toBeNull();
    expect(r.error).toMatch(/^The judge failed:/);
  });

  it("runs the whole dataset in the background and stores a summary", async () => {
    const deps = makeDeps();
    const { run, done } = startEvalRun(deps, dataset, 3);
    expect(run.status).toBe("running");
    await done;
    const finished = deps.store.getEvalRun(run.id)!;
    expect(finished.status).toBe("completed");
    expect(finished.results).toHaveLength(dataset.length);
    expect(finished.summary.completed).toBe(dataset.length);
    expect(finished.summary.citation_validity).toBe(1);
    expect(deps.store.listEvalRuns()[0].results).toBeUndefined();
  });
});
