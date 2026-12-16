import path from "node:path";
import type { LlmMode } from "@copilot/ui/types";

export const BACKEND_NAME = "Next.js + TypeScript";

export interface Config {
  llmMode: LlmMode;
  model: string;
  judgeModel: string;
  effort: "low" | "medium" | "high" | "xhigh" | "max";
  codexModel: string;
  codexEffort: string;
  claudeCliModel: string;
  cliMaxProcesses: number;
  dbPath: string;
  sharedDir: string;
  maxIterations: number;
  evalConcurrency: number;
  maxConcurrentChats: number;
}

const MODES: LlmMode[] = ["mock", "codex", "claude-cli"];
const EFFORTS = ["low", "medium", "high", "xhigh", "max"] as const;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const model = env.COPILOT_MODEL || "claude-opus-5-5";
  const effort = EFFORTS.find((e) => e === env.COPILOT_EFFORT) ?? "medium";
  return {
    // "mock" runs a scripted stand-in model so the app, tests and evals work with no credentials.
    // "codex" answers through the Codex command-line tool and a ChatGPT sign-in; see server/codex.ts.
    // "claude-cli" answers through the Claude Code command-line tool and a Claude subscription; see server/claude-cli.ts.
    llmMode: MODES.find((m) => m === env.LLM_MODE) ?? "anthropic",
    codexModel: env.COPILOT_CODEX_MODEL || "gpt-6.2-sol",
    codexEffort: env.COPILOT_CODEX_EFFORT || "low",
    // An alias such as "opus" or "sonnet" picks the newest model of that line that the installed CLI knows.
    claudeCliModel: env.COPILOT_CLAUDE_CLI_MODEL || "opus",
    // Command-line tool processes allowed at once in the codex and claude-cli modes; further calls wait.
    cliMaxProcesses: /^\d{1,3}$/.test(env.COPILOT_CLI_MAX_PROCESSES ?? "") ? Math.max(1, Number(env.COPILOT_CLI_MAX_PROCESSES)) : 2,
    model,
    judgeModel: env.COPILOT_JUDGE_MODEL || model,
    effort,
    dbPath: env.COPILOT_DB || path.join(process.cwd(), "data", "copilot.db"),
    // The sample documents and eval set live at the repo root and are shared with the FastAPI version.
    sharedDir: env.COPILOT_SHARED_DIR || path.resolve(process.cwd(), "..", "..", "shared"),
    maxIterations: 8,
    evalConcurrency: 3,
    // Each chat is a multi-step model run that costs money, so the number in flight is capped.
    maxConcurrentChats: Math.max(1, Number(env.COPILOT_MAX_CONCURRENT_CHATS) || 64),
  };
}
