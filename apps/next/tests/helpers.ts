import path from "node:path";
import type { AgentDeps } from "@/server/agent";
import { seedSampleDocuments } from "@/server/documents";
import { MockModel, type ModelClient } from "@/server/llm";
import { Store } from "@/server/store";

export const SHARED_DIR = path.resolve(import.meta.dirname, "..", "..", "..", "shared");

export function makeDeps(model: ModelClient = new MockModel()): AgentDeps {
  const store = new Store(":memory:");
  seedSampleDocuments(store, SHARED_DIR);
  return { store, model, maxIterations: 8 };
}
