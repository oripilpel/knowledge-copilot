import { describe, expect, it } from "vitest";
import type { ChatEvent } from "@copilot/ui/types";
import { answerQuestion } from "@/server/agent";
import { CodexModel, createCodexRunner, renderConversation } from "@/server/codex";
import { loadConfig } from "@/server/config";
import type { JudgeVerdict, ModelClient, TurnRequest, TurnResult } from "@/server/llm";
import { costUsd } from "@/server/pricing";
import { makeDeps } from "./helpers";

const usage = { input_tokens: 100, output_tokens: 20, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };

/** A model that replays a fixed list of turns, to drive the loop through exact scenarios. */
function scripted(turns: ((request: TurnRequest) => TurnResult)[]): ModelClient & { requests: TurnRequest[] } {
  const requests: TurnRequest[] = [];
  let i = 0;
  return {
    mode: "mock",
    model: "claude-opus-5-5",
    judgeName: "none",
    requests,
    async turn(request) {
      requests.push({ ...request, messages: [...request.messages] });
      return turns[Math.min(i++, turns.length - 1)](request);
    },
    async judge(): Promise<JudgeVerdict> {
      return { correctness: "correct", grounded: true, reasoning: "" };
    },
  };
}

const toolTurn = (calls: { id: string; name: string; input: unknown }[]): TurnResult => ({
  content: calls.map((c) => ({ type: "tool_use" as const, id: c.id, name: c.name, input: c.input })),
  toolCalls: calls,
  text: "",
  stopReason: "tool_use",
  usage,
});
const textTurn = (text: string, stopReason = "end_turn"): TurnResult => ({
  content: [{ type: "text", text }],
  toolCalls: [],
  text,
  stopReason,
  usage,
});

describe("answerQuestion", () => {
  it("answers from a retrieved passage with a verified citation (mock model end to end)", async () => {
    const deps = makeDeps();
    const events: ChatEvent[] = [];
    const run = await answerQuestion(deps, "What is the hotel cap per night in Tel Aviv?", {
      onEvent: (e) => events.push(e),
    });

    expect(run.answer).toContain("300 USD");
    expect(run.citations).toHaveLength(1);
    expect(run.citations[0].doc_name).toBe("expense-policy.md");
    expect(run.invalid_citations).toEqual([]);
    expect(run.abstained).toBe(false);
    expect(run.steps.map((s) => s.name)).toEqual(["search_docs"]);
    expect(events.map((e) => e.type).filter((t) => t !== "text")).toEqual(["tool_call", "tool_result", "done"]);
    expect(events.filter((e) => e.type === "text").map((e) => (e.type === "text" ? e.delta : "")).join("")).toBe(run.answer);
    expect(deps.store.getRun(run.id)).toEqual(run);
  });

  it("abstains through report_not_found when the knowledge base has no answer", async () => {
    const run = await answerQuestion(makeDeps(), "How many stock options do new engineers receive?");
    expect(run.abstained).toBe(true);
    expect(run.citations).toEqual([]);
    expect(run.steps.map((s) => s.name)).toEqual(["search_docs", "report_not_found"]);
  });

  it("flags a citation the agent never retrieved", async () => {
    const model = scripted([
      () => toolTurn([{ id: "t1", name: "search_docs", input: { query: "PTO carry over" } }]),
      (request) => {
        const real = /\[c(\d+)\]/.exec(JSON.stringify(request.messages))![1];
        return textTurn(`Five days carry over [c${real}]. They pay double [c99999].`);
      },
    ]);
    const run = await answerQuestion(makeDeps(model), "How many PTO days carry over?");
    expect(run.citations).toHaveLength(1);
    expect(run.invalid_citations).toEqual([99999]);
  });

  it("returns every tool result of a turn in one user message and reports bad input as an error result", async () => {
    const model = scripted([
      () =>
        toolTurn([
          { id: "a", name: "search_docs", input: { query: "sev 1 response" } },
          { id: "b", name: "read_context", input: { chunk_id: "not a number" } },
          { id: "c", name: "delete_everything", input: {} },
        ]),
      () => textTurn("Done."),
    ]);
    const run = await answerQuestion(makeDeps(model), "Sev 1?");
    const toolMessage = model.requests[1].messages.at(-1)!;
    expect(toolMessage.role).toBe("user");
    expect(toolMessage.content).toHaveLength(3);
    expect(run.steps.map((s) => s.is_error)).toEqual([false, true, true]);
  });

  it("sends earlier turns of the conversation to the model", async () => {
    const model = scripted([() => textTurn("Thursday too.")]);
    await answerQuestion(makeDeps(model), "And the other day?", {
      history: [
        { role: "user", content: "Which days are anchor days?" },
        { role: "assistant", content: "Tuesday." },
      ],
    });
    expect(model.requests[0].messages.map((m) => m.role)).toEqual(["user", "assistant", "user"]);
  });

  it("stops at the iteration limit instead of looping forever", async () => {
    const model = scripted([() => toolTurn([{ id: "x", name: "search_docs", input: { query: "pto" } }])]);
    const deps = { ...makeDeps(model), maxIterations: 3 };
    const run = await answerQuestion(deps, "Loop?");
    expect(run.iterations).toBe(3);
    expect(run.stop_reason).toBe("max_iterations");
    expect(run.answer).toMatch(/step limit/);
  });

  it("never executes tools from a refused or truncated turn", async () => {
    const refused = scripted([
      () => ({ ...toolTurn([{ id: "x", name: "search_docs", input: { query: "pto" } }]), stopReason: "refusal" }),
    ]);
    const run = await answerQuestion(makeDeps(refused), "Q");
    expect(run.stop_reason).toBe("refusal");
    expect(run.steps).toEqual([]);

    const truncated = scripted([
      () => ({ ...toolTurn([{ id: "x", name: "search_docs", input: { query: "pto" } }]), stopReason: "max_tokens" }),
    ]);
    await expect(answerQuestion(makeDeps(truncated), "Q")).rejects.toThrow(/cut off/);
  });

  it("adds up token usage across turns and prices it", async () => {
    const model = scripted([
      () => toolTurn([{ id: "x", name: "search_docs", input: { query: "pto" } }]),
      () => textTurn("Answer."),
    ]);
    const run = await answerQuestion(makeDeps(model), "Q");
    expect(run.usage.input_tokens).toBe(200);
    expect(run.usage.output_tokens).toBe(40);
    expect(run.cost_usd).toBe(costUsd("claude-opus-5-5", run.usage));
    expect(run.cost_usd).toBeCloseTo((200 * 4 + 40 * 20) / 1e6, 9);
  });
});

describe("Codex model adapter", () => {
  const config = { ...loadConfig({ ...process.env, LLM_MODE: "codex" }), codexModel: "test-model" };

  it("drives the same agent loop from JSON replies: search, then a cited answer", async () => {
    const prompts: string[] = [];
    const replies = [
      { tool_calls: [{ name: "search_docs", arguments_json: '{"query":"PTO carry over"}' }], answer: "" },
      null, // filled in once the passage id is known
    ];
    const model = new CodexModel(config, async (prompt) => {
      prompts.push(prompt);
      const id = /\[c(\d+)\]/.exec(prompt.split('"from":"tool"')[1] ?? "")?.[1];
      const reply = replies[prompts.length - 1] ?? { tool_calls: [], answer: `Up to five days carry over [c${id}].` };
      return { text: JSON.stringify(reply), usage };
    });
    const run = await answerQuestion(makeDeps(model), "How many unused PTO days can I carry over?");
    expect(run.steps.map((s) => s.name)).toEqual(["search_docs"]);
    expect(run.citations).toHaveLength(1);
    expect(run.invalid_citations).toEqual([]);
    expect(run).toMatchObject({ llm_mode: "codex", model: "codex:test-model", stop_reason: "end_turn" });
    expect(prompts[1]).toContain('{"from":"tool","call":"codex_1","error":false,"result":');
    expect(renderConversation({ system: "s", tools: [], messages: [{ role: "user", content: "hi" }] })).toContain('{"from":"employee","text":"hi"}');
  });

  it("turns malformed tool arguments into a tool error the model can recover from", async () => {
    let turn = 0;
    const model = new CodexModel(config, async () => {
      turn += 1;
      const reply =
        turn === 1
          ? { tool_calls: [{ name: "search_docs", arguments_json: "not json" }], answer: "" }
          : { tool_calls: [], answer: "I could not find that." };
      return { text: JSON.stringify(reply), usage };
    });
    const run = await answerQuestion(makeDeps(model), "Anything?");
    expect(run.steps[0].is_error).toBe(true);
    expect(run.answer).toBe("I could not find that.");
  });

  it("refuses model names that are not plain identifiers", () => {
    expect(() => createCodexRunner("gpt & calc", "low")).toThrow(/Invalid Codex model/);
  });
});
