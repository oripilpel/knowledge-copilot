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
  dbPath: string;
  sharedDir: string;
  maxIterations: number;
  evalConcurrency: number;
  maxConcurrentChats: number;
}

const EFFORTS = ["low", "medium", "high", "xhigh", "max"] as const;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const model = env.COPILOT_MODEL || "claude-opus-5-5";
  const effort = EFFORTS.find((e) => e === env.COPILOT_EFFORT) ?? "medium";
  return {
    // "mock" runs a scripted stand-in model so the app, tests and evals work with no credentials.
    // "codex" answers through the Codex command-line tool and a ChatGPT sign-in; see server/codex.ts.
    llmMode: env.LLM_MODE === "mock" ? "mock" : env.LLM_MODE === "codex" ? "codex" : "anthropic",
    codexModel: env.COPILOT_CODEX_MODEL || "gpt-6.2-sol",
    codexEffort: env.COPILOT_CODEX_EFFORT || "low",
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
