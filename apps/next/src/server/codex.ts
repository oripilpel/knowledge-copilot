import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";
import type { Usage } from "@copilot/ui/types";
import type { Config } from "./config";
import {
  JUDGE_SYSTEM,
  VerdictSchema,
  judgePrompt,
  type JudgeInput,
  type JudgeVerdict,
  type ModelClient,
  type ToolCall,
  type TurnRequest,
  type TurnResult,
} from "./llm";

/**
 * A ModelClient that answers through the Codex command-line tool, signed in with a ChatGPT account.
 * It exists so the agent loop and the evals can run against a real model on a machine with no Claude
 * credentials. Codex has no function-calling interface for callers, so tool use is emulated: each turn
 * sends the conversation as text and asks for one JSON object naming the tools to call or the answer.
 * Every turn starts a new process, so this is slow (several seconds a turn) and is not a production path.
 */

const TURN_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["tool_calls", "answer"],
  properties: {
    tool_calls: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["name", "arguments_json"],
        properties: { name: { type: "string" }, arguments_json: { type: "string" } },
      },
    },
    answer: { type: "string" },
  },
};

const VERDICT_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["reasoning", "correctness", "grounded"],
  properties: {
    reasoning: { type: "string" },
    correctness: { type: "string", enum: ["correct", "partial", "incorrect"] },
    grounded: { type: "boolean" },
  },
};

const TurnReply = z.object({
  tool_calls: z.array(z.object({ name: z.string(), arguments_json: z.string() })),
  answer: z.string(),
});

const PROTOCOL = `You are being called as a function-calling model inside another program. Do not run shell commands, read files or browse; you have no workspace. Reply with exactly one JSON object.

To call tools, list them in "tool_calls" (each with the tool "name" and its arguments as a JSON string in "arguments_json") and leave "answer" empty. You will be called again with the results.
To give the final reply to the employee, put it in "answer" and leave "tool_calls" empty.
Never do both in one reply.`;

export interface CodexResult {
  text: string;
  usage: Usage;
}

export type CodexRunner = (prompt: string, schema: object) => Promise<CodexResult>;

const SAFE_NAME = /^[\w.-]+$/;

/** The Codex CLI could not produce a reply. The message is safe to show in the UI. */
export class CodexError extends Error {}

/** Run `codex exec` once in an empty temporary folder and return its final message. */
export function createCodexRunner(model: string, effort: string, timeoutMs = 180_000): CodexRunner {
  if (!SAFE_NAME.test(model) || !SAFE_NAME.test(effort)) throw new Error("Invalid Codex model or effort name.");
  return (prompt, schema) =>
    new Promise((resolve, reject) => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "copilot-codex-"));
      const schemaFile = path.join(dir, "schema.json");
      const outFile = path.join(dir, "reply.json");
      const workDir = path.join(dir, "empty");
      fs.mkdirSync(workDir);
      fs.writeFileSync(schemaFile, JSON.stringify(schema));
      const cleanUp = () => fs.rmSync(dir, { recursive: true, force: true });

      // The prompt goes in on stdin, never on the command line, so the fixed arguments are the only shell input.
      const args = [
        "exec", "-m", model, "-c", `model_reasoning_effort=${effort}`, "-s", "read-only",
        "--skip-git-repo-check", "--ephemeral", "--ignore-rules", "--json",
        "-C", workDir, "--output-schema", schemaFile, "-o", outFile, "-",
      ];
      // On Windows the CLI is a .cmd shim, which needs a shell to start. Every argument is fixed, validated above,
      // or a path this function created, and each is quoted, so nothing from a request reaches the shell.
      const options = { windowsHide: true, stdio: ["pipe", "pipe", "pipe"] as ["pipe", "pipe", "pipe"] };
      const child =
        process.platform === "win32"
          ? spawn(`codex ${args.map((a) => `"${a}"`).join(" ")}`, { ...options, shell: true })
          : spawn("codex", args, options);
      let stdout = "";
      let stderr = "";
      const timer = setTimeout(() => child.kill(), timeoutMs);
      child.stdout.on("data", (d: Buffer) => (stdout += d.toString()));
      child.stderr.on("data", (d: Buffer) => (stderr += d.toString()));
      child.on("error", (error) => {
        clearTimeout(timer);
        cleanUp();
        console.error("Codex CLI failed to start:", error);
        reject(new CodexError("Could not start the Codex CLI. Is it installed and on the PATH?"));
      });
      child.on("close", (code) => {
        clearTimeout(timer);
        try {
          if (code !== 0 || !fs.existsSync(outFile)) {
            console.error(`Codex CLI failed (exit ${code}): ${stderr.trim().split("\n").pop() ?? ""}`);
            throw new CodexError(`The Codex CLI exited with code ${code}. Is it signed in?`);
          }
          resolve({ text: fs.readFileSync(outFile, "utf8"), usage: readUsage(stdout) });
        } catch (error) {
          reject(error);
        } finally {
          cleanUp();
        }
      });
      child.stdin.end(prompt);
    });
}

function readUsage(events: string): Usage {
  const usage: Usage = { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
  for (const line of events.split("\n")) {
    if (!line.includes('"turn.completed"')) continue;
    try {
      const u = (JSON.parse(line) as { usage?: Record<string, number> }).usage ?? {};
      const cached = u.cached_input_tokens ?? 0;
      usage.input_tokens += (u.input_tokens ?? 0) - cached;
      usage.cache_read_input_tokens += cached;
      usage.output_tokens += u.output_tokens ?? 0;
    } catch {
      // A malformed event line only loses token counts.
    }
  }
  return usage;
}

function parseReply<T>(raw: string, schema: z.ZodType<T>): T {
  try {
    return schema.parse(JSON.parse(raw));
  } catch {
    throw new CodexError("The Codex CLI returned a reply that was not the expected JSON.");
  }
}

/** The conversation as plain text. Tool results are labelled with the call they answer. */
export function renderConversation(request: TurnRequest): string {
  const lines: string[] = [];
  for (const message of request.messages) {
    if (typeof message.content === "string") {
      lines.push(`${message.role === "user" ? "EMPLOYEE" : "ASSISTANT"}: ${message.content}`);
      continue;
    }
    for (const block of message.content ?? []) {
      if (block.type === "text") lines.push(`${message.role === "user" ? "EMPLOYEE" : "ASSISTANT"}: ${block.text}`);
      else if (block.type === "tool_use") lines.push(`ASSISTANT CALLED ${block.name} ${JSON.stringify(block.input)} (call ${block.id})`);
      else if (block.type === "tool_result") {
        const content =
          typeof block.content === "string"
            ? block.content
            : (block.content ?? []).map((part) => (part.type === "text" ? part.text : "")).join("\n");
        lines.push(`TOOL RESULT${block.is_error ? " (error)" : ""} for call ${block.tool_use_id}:\n${content}`);
      }
    }
  }
  const tools = request.tools.map((t) => `- ${t.name}: ${t.description ?? ""}\n  arguments schema: ${JSON.stringify(t.input_schema)}`);
  return [
    PROTOCOL,
    `<instructions>\n${request.system}\n</instructions>`,
    `<tools>\n${tools.join("\n")}\n</tools>`,
    `<conversation>\n${lines.join("\n\n")}\n</conversation>`,
    "Reply with the JSON object for your next step.",
  ].join("\n\n");
}

export class CodexModel implements ModelClient {
  readonly mode = "codex" as const;
  readonly model: string;
  readonly judgeName: string;
  private run: CodexRunner;
  private calls = 0;

  constructor(config: Config, runner?: CodexRunner) {
    this.model = `codex:${config.codexModel}`;
    this.judgeName = `llm-judge:codex:${config.codexModel}`;
    this.run = runner ?? createCodexRunner(config.codexModel, config.codexEffort);
  }

  async turn(request: TurnRequest): Promise<TurnResult> {
    const { text: raw, usage } = await this.run(renderConversation(request), TURN_SCHEMA);
    const reply = parseReply(raw, TurnReply);
    const known = new Set(request.tools.map((t) => t.name));

    const toolCalls: ToolCall[] = reply.tool_calls.map((call) => {
      let input: unknown;
      try {
        input = JSON.parse(call.arguments_json);
      } catch {
        input = {}; // The agent loop validates inputs and tells the model what was wrong.
      }
      // An unknown tool name is passed through: the agent loop answers it with an error result.
      return { id: `codex_${(this.calls += 1)}`, name: known.has(call.name) ? call.name : call.name.slice(0, 64), input };
    });

    if (toolCalls.length > 0) {
      return {
        content: toolCalls.map((c) => ({ type: "tool_use" as const, id: c.id, name: c.name, input: c.input })),
        toolCalls,
        text: "",
        stopReason: "tool_use",
        usage,
      };
    }
    // The CLI returns the whole reply at once, so the answer arrives as a single piece of text.
    request.onText?.(reply.answer);
    return { content: [{ type: "text", text: reply.answer }], toolCalls: [], text: reply.answer, stopReason: "end_turn", usage };
  }

  async judge(input: JudgeInput): Promise<JudgeVerdict> {
    const prompt = [
      "You are being called as a grading function inside another program. Do not run commands or read files. Reply with exactly one JSON object.",
      `<instructions>\n${JUDGE_SYSTEM}\n</instructions>`,
      judgePrompt(input),
    ].join("\n\n");
    const { text } = await this.run(prompt, VERDICT_SCHEMA);
    return parseReply(text, VerdictSchema);
  }
}
