import { describe, expect, it } from "vitest";
import type { ChatEvent } from "@copilot/ui/types";
import { answerQuestion } from "@/server/agent";
import { ClaudeCliModel, createClaudeCliRunner, firstReply } from "@/server/claude-cli";
import { CliError, limitConcurrency, renderConversation, runCli } from "@/server/cli";
import { CodexModel, createCodexRunner } from "@/server/codex";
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

describe("Claude CLI model adapter", () => {
  it("is selected by LLM_MODE=claude-cli and drives the same loop under its own name", async () => {
    const config = loadConfig({ ...process.env, LLM_MODE: "claude-cli", COPILOT_CLAUDE_CLI_MODEL: "test-model" });
    expect(config.llmMode).toBe("claude-cli");
    let turn = 0;
    const model = new ClaudeCliModel(config, async (prompt) => {
      turn += 1;
      const id = /\[c(\d+)\]/.exec(prompt.split('"from":"tool"')[1] ?? "")?.[1];
      const reply =
        turn === 1
          ? { tool_calls: [{ name: "search_docs", arguments_json: '{"query":"PTO carry over"}' }], answer: "" }
          : { tool_calls: [], answer: `Up to five days carry over [c${id}].` };
      return { text: JSON.stringify(reply), usage };
    });
    const run = await answerQuestion(makeDeps(model), "How many unused PTO days can I carry over?");
    expect(run).toMatchObject({ llm_mode: "claude-cli", model: "claude-cli:test-model", stop_reason: "end_turn" });
    expect(run.citations).toHaveLength(1);
  });

  it("takes the model's first step from the CLI events and ignores what it adds afterwards", () => {
    const assistant = (content: object[]) => JSON.stringify({ type: "assistant", message: { content } });
    const first = { tool_calls: [{ name: "search_docs", arguments_json: '{"query":"hotel"}' }], answer: "" };
    const invented = { tool_calls: [], answer: "The cap is 999 USD [c1]." };
    const lines = [
      JSON.stringify({ type: "system" }),
      assistant([{ type: "thinking" }, { type: "tool_use", name: "StructuredOutput", input: first }]),
      assistant([{ type: "tool_use", name: "StructuredOutput", input: invented }]),
      JSON.stringify({ type: "result", structured_output: invented }),
    ];
    expect(firstReply(lines.join("\n"))).toEqual(first);
    expect(firstReply(`[${lines.join(",")}]`)).toEqual(first);
    // A direct call to one of the app's tools is the same step in another form.
    const direct = assistant([{ type: "tool_use", name: "search_docs", input: { query: "gym" } }]);
    expect(firstReply(direct)).toEqual({ tool_calls: [{ name: "search_docs", arguments_json: '{"query":"gym"}' }], answer: "" });
    expect(firstReply("not json")).toBeUndefined();
  });

  it("reads one message sent as several events, and lets a direct tool call win over an answer sent with it", () => {
    const assistant = (id: string, content: unknown) => JSON.stringify({ type: "assistant", message: { id, content } });
    const call = (query: string) => ({ type: "tool_use", name: "search_docs", input: { query } });
    const answer = { type: "tool_use", name: "StructuredOutput", input: { tool_calls: [], answer: "The cap is 999 USD." } };
    const searches = { tool_calls: [{ name: "search_docs", arguments_json: '{"query":"a"}' }, { name: "search_docs", arguments_json: '{"query":"b"}' }], answer: "" };
    // Two calls of one message arrive as two events; a later message is not part of the first step.
    const split = [assistant("m1", [{ type: "text", text: "Searching." }]), assistant("m1", [call("a")]), assistant("m1", [call("b")]), assistant("m2", [call("c")])];
    expect(firstReply(split.join("\n"))).toEqual(searches);
    // An answer sent beside a search would skip the search, so the search is taken.
    expect(firstReply([assistant("m1", [call("a")]), assistant("m1", [call("b"), answer])].join("\n"))).toEqual(searches);
    // Malformed content is skipped, never thrown on.
    expect(firstReply(assistant("m1", [null, "text", 7]))).toBeUndefined();
    expect(firstReply(assistant("m1", "text"))).toBeUndefined();
  });

  it("stops a tool that never reads its prompt at the deadline", async () => {
    const cli = { label: "Test CLI", command: process.execPath, args: ["-e", "setTimeout(() => {}, 60000)"], describeFailure: () => "failed" };
    const started = Date.now();
    await expect(runCli(cli, "x".repeat(2_000_000), 500)).rejects.toThrow(CliError);
    expect(Date.now() - started).toBeLessThan(8_000);
  }, 15_000);

  it("keeps split characters whole and hides the listed credentials from the tool", async () => {
    const script = 'const b = Buffer.from("caf\u00e9 " + (process.env.COPILOT_TEST_SECRET ?? "none")); process.stdout.write(b.subarray(0, 4)); setTimeout(() => process.stdout.write(b.subarray(4)), 50);';
    const cli = { label: "Test CLI", command: process.execPath, args: ["-e", script], withoutEnv: ["COPILOT_TEST_SECRET"], describeFailure: () => "failed" };
    process.env.COPILOT_TEST_SECRET = "secret";
    try {
      expect(await runCli(cli, "", 10_000)).toBe("caf\u00e9 none");
    } finally {
      delete process.env.COPILOT_TEST_SECRET;
    }
  }, 15_000);

  it("reads the process limit the same way for odd values", () => {
    const limit = (value: string) => loadConfig({ ...process.env, COPILOT_CLI_MAX_PROCESSES: value }).cliMaxProcesses;
    expect(["0", "3", "-1", "2.5", "Infinity", ""].map(limit)).toEqual([1, 3, 2, 2, 2, 2]);
  });

  it("reports a reply that is not the expected JSON as a Claude CLI error", async () => {
    const config = loadConfig({ ...process.env, LLM_MODE: "claude-cli" });
    const model = new ClaudeCliModel(config, async () => ({ text: "Paris", usage }));
    await expect(model.turn({ system: "s", tools: [], messages: [{ role: "user", content: "hi" }] })).rejects.toThrow(/Claude CLI returned a reply/);
  });

  it("runs at most the allowed number of CLI processes at once", async () => {
    let active = 0;
    let peak = 0;
    const run = limitConcurrency(async () => {
      active += 1;
      peak = Math.max(peak, active);
      await new Promise((resolve) => setTimeout(resolve, 5));
      active -= 1;
      return { text: "{}", usage };
    }, 2);
    const replies = await Promise.all(Array.from({ length: 7 }, () => run("p", {})));
    expect(replies).toHaveLength(7);
    expect(peak).toBe(2);
  });

  it("refuses model names that are not plain identifiers", () => {
    expect(() => createClaudeCliRunner("opus --dangerously-skip-permissions")).toThrow(/Invalid Claude CLI model/);
    expect(() => createClaudeCliRunner("--dangerously-skip-permissions")).toThrow(/Invalid Claude CLI model/);
  });
});
