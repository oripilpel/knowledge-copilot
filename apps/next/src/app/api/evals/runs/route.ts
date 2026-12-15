import { getApp, jsonError } from "@/server/container";
import { loadDataset, startEvalRun } from "@/server/evals";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  return Response.json(getApp().store.listEvalRuns(20));
}

/** Starts an eval run in the background and returns it at once; the UI polls for progress. */
export function POST(): Response {
  try {
    const app = getApp();
    if (app.store.listDocuments().length === 0) {
      return Response.json({ error: "The knowledge base is empty. Load the sample documents first." }, { status: 409 });
    }
    const { run } = startEvalRun(app, loadDataset(app.config.sharedDir), app.config.evalConcurrency);
    return Response.json(run, { status: 202 });
  } catch (error) {
    return jsonError(error);
  }
}
