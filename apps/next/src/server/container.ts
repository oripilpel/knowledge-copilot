import Anthropic from "@anthropic-ai/sdk";
import type { AgentDeps } from "./agent";
import { loadConfig, type Config } from "./config";
import { ValidationError } from "./documents";
import { ClaudeCliModel } from "./claude-cli";
import { CliError } from "./cli";
import { CodexModel } from "./codex";
import { HttpError } from "./http";
import { AnthropicModel, MockModel, type ModelClient } from "./llm";
import { Store } from "./store";

export interface App extends AgentDeps {
  config: Config;
  /** Chats in flight, for the concurrency cap. */
  activeChats: number;
}

export function createModelClient(config: Config): ModelClient {
  if (config.llmMode === "mock") return new MockModel();
  if (config.llmMode === "codex") return new CodexModel(config);
  return config.llmMode === "claude-cli" ? new ClaudeCliModel(config) : new AnthropicModel(config);
}

// Kept on globalThis so Next.js dev-mode module reloads reuse one database connection.
const globalRef = globalThis as typeof globalThis & { __copilotApp?: App };

export function getApp(): App {
  if (!globalRef.__copilotApp) {
    const config = loadConfig();
    globalRef.__copilotApp = {
      config,
      store: new Store(config.dbPath),
      model: createModelClient(config),
      maxIterations: config.maxIterations,
      activeChats: 0,
    };
  }
  return globalRef.__copilotApp;
}

/** Map an error to a message that is safe and useful to show in the UI. */
export function describeError(error: unknown): { status: number; message: string } {
  if (error instanceof ValidationError) return { status: 400, message: error.message };
  if (error instanceof HttpError) return { status: error.status, message: error.message };
  if (error instanceof CliError) return { status: 502, message: error.message };
  if (error instanceof Anthropic.AuthenticationError) {
    return {
      status: 502,
      message: "Claude rejected the credentials. Set ANTHROPIC_API_KEY, or start the server with LLM_MODE=mock to run offline.",
    };
  }
  if (error instanceof Anthropic.RateLimitError) {
    return { status: 502, message: "Claude is rate limiting requests. Try again in a moment." };
  }
  if (error instanceof Anthropic.APIConnectionError) {
    return { status: 502, message: "Could not reach the Claude API. Check the network connection." };
  }
  if (error instanceof Anthropic.APIError) {
    // The provider's own message can echo parts of the request, so only the status goes to the client.
    console.error("Claude API error:", error);
    return { status: 502, message: `The Claude API returned an error${error.status ? ` (status ${error.status})` : ""}. The details are in the server log.` };
  }
  if (error instanceof Error && /api[_ ]?key|auth(entication)?[_ ]?token|credentials/i.test(error.message)) {
    return {
      status: 502,
      message: "No Claude credentials found. Set ANTHROPIC_API_KEY, or start the server with LLM_MODE=mock to run offline.",
    };
  }
  // Anything unrecognised may carry file paths or SQL, so the detail goes to the server log, not the client.
  console.error("Unhandled server error:", error);
  return { status: 500, message: "Something went wrong on the server. The details are in the server log." };
}

/** Path ids are plain decimal digits, the same rule as the FastAPI backend. */
export function parseId(raw: string): number | null {
  return /^[0-9]{1,15}$/.test(raw) ? Number(raw) : null;
}

export function jsonError(error: unknown): Response {
  const { status, message } = describeError(error);
  return Response.json({ error: message }, { status });
}
