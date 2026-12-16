import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { Usage } from "@copilot/ui/types";
import { CliError, CliModel, SAFE_NAME, runCli, type CliRunner } from "./cli";
import type { Config } from "./config";

/**
 * ChatGPT through the Codex command-line tool, signed in with a ChatGPT account. See cli.ts for how
 * tool use is emulated. It exists so the agent loop and the evals can run against a real model on a
 * machine with no API credentials.
 */

const LABEL = "Codex CLI";

/** The CLI reports why a turn failed as an "error" event on stdout; stderr only carries startup warnings. */
function reportedError(events: string): string {
  let message = "";
  for (const line of events.split("\n")) {
    if (!line.includes('"type":"error"')) continue;
    try {
      message = String((JSON.parse(line) as { message?: unknown }).message ?? "");
    } catch {
      // Not an event line.
    }
  }
  return message;
}

/** A message that is safe to show: the CLI's own text can contain account details, so only known cases are named. */
function describeFailure(stdout: string, stderr: string, code: number | null): string {
  const reason = reportedError(stdout);
  console.error(`Codex CLI failed (exit ${code}): ${reason || (stderr.trim().split("\n").pop() ?? "")}`);
  if (/usage limit|rate limit/i.test(reason)) {
    return "The ChatGPT account behind the Codex CLI has reached its usage limit. Try again later.";
  }
  if (/sign in|log ?in|unauthor|401/i.test(reason)) return "The Codex CLI is not signed in. Run `codex login` on the server.";
  return `The Codex CLI failed (exit code ${code}). The details are in the server log.`;
}

/** With one of these set, the CLI would bill the API instead of using the ChatGPT sign-in this mode promises. */
const API_CREDENTIALS = ["OPENAI_API_KEY", "CODEX_API_KEY"];

/** Run `codex exec` once in an empty temporary folder and return its final message. */
export function createCodexRunner(model: string, effort: string, timeoutMs = 180_000): CliRunner {
  if (!SAFE_NAME.test(model) || !SAFE_NAME.test(effort)) throw new Error("Invalid Codex model or effort name.");
  return async (prompt, schema) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "copilot-codex-"));
    try {
      const schemaFile = path.join(dir, "schema.json");
      const outFile = path.join(dir, "reply.json");
      const workDir = path.join(dir, "empty");
      fs.mkdirSync(workDir);
      fs.writeFileSync(schemaFile, JSON.stringify(schema));
      // The prompt goes in on stdin, never on the command line, so the fixed arguments are the only shell input.
      const args = [
        "exec", "-m", model, "-c", `model_reasoning_effort=${effort}`, "-s", "read-only",
        "--skip-git-repo-check", "--ephemeral", "--ignore-rules", "--json",
        "-C", workDir, "--output-schema", schemaFile, "-o", outFile, "-",
      ];
      // On Windows the CLI is a .cmd shim, which needs a shell to start. Every argument is fixed, validated
      // above, or a path created here, and each is quoted, so nothing from a request reaches the shell.
      const shell = process.platform === "win32";
      const events = await runCli({ label: LABEL, command: "codex", args, shell, withoutEnv: API_CREDENTIALS, describeFailure }, prompt, timeoutMs);
      if (!fs.existsSync(outFile)) throw new CliError("The Codex CLI finished without writing a reply.");
      return { text: fs.readFileSync(outFile, "utf8"), usage: readUsage(events) };
    } finally {
      try {
        fs.rmSync(dir, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 });
      } catch (error) {
        console.error("Could not remove a Codex temporary folder:", error); // Never worth failing a request over.
      }
    }
  };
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

export class CodexModel extends CliModel {
  constructor(config: Config, runner?: CliRunner) {
    super("codex", "codex", LABEL, config.codexModel, runner ?? createCodexRunner(config.codexModel, config.codexEffort), config.cliMaxProcesses);
  }
}
