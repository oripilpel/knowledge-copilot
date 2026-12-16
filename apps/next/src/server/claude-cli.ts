import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { Usage } from "@copilot/ui/types";
import { CliError, CliModel, SAFE_NAME, runCli, type CliRunner } from "./cli";
import type { Config } from "./config";

/**
 * Claude through the Claude Code command-line tool (`claude -p`), signed in with a Claude subscription.
 * See cli.ts for how tool use is emulated. The CLI runs with its own tools, settings, skills and MCP
 * servers switched off, in an empty folder, so it only acts as a model. For real use, prefer
 * LLM_MODE=anthropic with an API key: that path has native tool use, streaming and prompt caching.
 */

const LABEL = "Claude CLI";
const SYSTEM = "You are being called as a function inside another program. Follow the instructions in the message and reply only by providing the structured output.";

interface CliEvent {
  type?: string;
  is_error?: boolean;
  result?: unknown;
  structured_output?: unknown;
  usage?: Record<string, unknown>;
  message?: { id?: string; content?: unknown };
}

/** The CLI's events: one JSON object per line, or a single JSON array in some setups. */
function readEvents(stdout: string): CliEvent[] {
  const parse = (text: string): CliEvent[] => {
    try {
      const parsed = JSON.parse(text) as CliEvent | CliEvent[];
      return (Array.isArray(parsed) ? parsed : [parsed]).filter((e) => typeof e === "object" && e !== null);
    } catch {
      return [];
    }
  };
  const whole = parse(stdout);
  return whole.length > 0 ? whole : stdout.split("\n").flatMap((line) => (line.trim() ? parse(line) : []));
}

const readResult = (stdout: string): CliEvent | undefined => readEvents(stdout).findLast((e) => e.type === "result");

/**
 * The model's first reply. The CLI is stopped after one turn, because left to run it treats its own reply as a
 * finished tool call and carries on, inventing the search results it was supposed to wait for.
 *
 * Once the conversation shows earlier tool calls, the model often calls the app's tool directly instead of
 * listing it in the structured reply. The CLI has no such tool, but the intent is exact, so it is taken as the call.
 */
export function firstReply(stdout: string): unknown {
  const events = readEvents(stdout).filter((e) => e.type === "assistant");
  const first = events.find((e) => toolUses(e).length > 0);
  if (first) {
    // The CLI can send one message as several events, a block each, under the same message id.
    const id = first.message?.id;
    const calls = (id === undefined ? [first] : events.filter((e) => e.message?.id === id)).flatMap(toolUses);
    const native = calls.filter((c) => c.name !== "StructuredOutput");
    // A direct tool call wins over a structured reply sent with it: acting on a premature answer would skip the search.
    if (native.length > 0) {
      return { tool_calls: native.map((c) => ({ name: String(c.name), arguments_json: JSON.stringify(c.input ?? {}) })), answer: "" };
    }
    return calls[0].input;
  }
  return readResult(stdout)?.structured_output;
}

interface ToolUse {
  name?: unknown;
  input?: unknown;
}

function toolUses(event: CliEvent): ToolUse[] {
  const content = event.message?.content;
  if (!Array.isArray(content)) return [];
  return content.filter((block): block is ToolUse => typeof block === "object" && block !== null && (block as { type?: unknown }).type === "tool_use");
}

/** A message that is safe to show: the CLI's own text can contain account details, so only known cases are named. */
function failureMessage(reason: string, code: number | null): string {
  console.error(`Claude CLI failed (exit ${code}): ${reason.slice(0, 500)}`);
  if (/usage limit|rate limit|limit reached|hit your limit/i.test(reason)) {
    return "The Claude subscription behind the Claude CLI has reached its usage limit. Try again later.";
  }
  if (/\/login|log ?in|not authenticated|invalid api key|unauthor|401/i.test(reason)) {
    return "The Claude CLI is not signed in. Run `claude` on the server and sign in.";
  }
  return `The Claude CLI failed (exit code ${code}). The details are in the server log.`;
}

function describeFailure(stdout: string, stderr: string, code: number | null): string {
  const result = readResult(stdout);
  return failureMessage(typeof result?.result === "string" ? result.result : stderr.trim().split("\n").pop() ?? "", code);
}

/**
 * The CLI must start without a shell, because the reply schema is passed as an argument. On Windows that
 * needs the native claude.exe; an npm .cmd shim cannot be started this way.
 */
function findExecutable(): string {
  if (process.platform !== "win32") return "claude";
  for (const dir of (process.env.PATH ?? "").split(path.delimiter)) {
    const candidate = path.join(dir, "claude.exe");
    if (dir && fs.existsSync(candidate)) return candidate;
  }
  throw new CliError("Could not find claude.exe on the PATH. Install the native Claude Code CLI on the server.");
}

/** With one of these set, the CLI would bill the API instead of using the subscription sign-in this mode promises. */
const API_CREDENTIALS = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"];

let workDir: string | undefined;

/**
 * One empty working folder for the life of the server, with a random name so nothing else on the machine can
 * prepare it. It is shared between calls because on Windows the CLI can still hold its working folder for a
 * moment after it exits, so a folder per call could not be cleaned up. It is removed when the server stops normally; a killed server leaves one empty folder.
 */
function emptyFolder(): string {
  if (workDir === undefined || !fs.existsSync(workDir)) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "copilot-claude-"));
    workDir = dir;
    process.once("exit", () => {
      try {
        fs.rmSync(dir, { recursive: true, force: true });
      } catch {
        // A leftover empty folder in the temp directory is harmless.
      }
    });
  }
  return workDir;
}

const count = (value: unknown): number => (typeof value === "number" ? value : 0);

/** Run `claude -p` once in an empty temporary folder and return its structured reply. */
export function createClaudeCliRunner(model: string, timeoutMs = 180_000): CliRunner {
  if (!SAFE_NAME.test(model)) throw new Error("Invalid Claude CLI model name.");
  return async (prompt, schema) => {
    const dir = emptyFolder();
    // The prompt goes in on stdin. The empty values switch off the CLI's own tools and every settings file.
    const args = [
      "-p", "--output-format", "stream-json", "--verbose", "--max-turns", "1", "--model", model, "--tools", "", "--setting-sources", "",
      "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
      "--system-prompt", SYSTEM, "--json-schema", JSON.stringify(schema),
    ];
    const hasReply = (out: string) => firstReply(out) !== undefined;
    const stdout = await runCli({ label: LABEL, command: findExecutable(), args, cwd: dir, withoutEnv: API_CREDENTIALS, describeFailure, hasReply }, prompt, timeoutMs);
    const result = readResult(stdout);
    const reply = firstReply(stdout);
    if (reply === undefined && result?.is_error) throw new CliError(failureMessage(String(result.result ?? ""), 0));
    if (reply === undefined && typeof result?.result !== "string") throw new CliError("The Claude CLI finished without a reply.");
    const u = result?.usage ?? {};
    const usage: Usage = {
      input_tokens: count(u.input_tokens),
      output_tokens: count(u.output_tokens),
      cache_read_input_tokens: count(u.cache_read_input_tokens),
      cache_creation_input_tokens: count(u.cache_creation_input_tokens),
    };
    // Without a structured reply, the text itself may still be the JSON object; the caller validates it either way.
    const text = reply !== undefined ? JSON.stringify(reply) : String(result?.result ?? "");
    return { text, usage };
  };
}

export class ClaudeCliModel extends CliModel {
  constructor(config: Config, runner?: CliRunner) {
    super("claude-cli", "claude-cli", LABEL, config.claudeCliModel, runner ?? createClaudeCliRunner(config.claudeCliModel), config.cliMaxProcesses);
  }
}
