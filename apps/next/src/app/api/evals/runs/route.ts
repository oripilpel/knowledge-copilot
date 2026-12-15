import { getApp, jsonError } from "@/server/container";
import { loadDataset, startEvalRun } from "@/server/evals";
import { assertSameOrigin } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  return Response.json(getApp().store.listEvalRuns(20));
}

/** Starts an eval run in the background and returns it at once; the UI polls for progress. */
export function POST(request: Request): Response {
  try {
    assertSameOrigin(request);
    const app = getApp();
    if (!app.store.hasDocuments()) {
      return Response.json({ error: "The knowledge base is empty. Load the sample documents first." }, { status: 409 });
    }
    // One run at a time: each run makes dozens of model calls, so overlapping runs would multiply the spend.
    if (app.store.hasRunningEvalRun()) {
      return Response.json({ error: "An eval run is already in progress. Wait for it to finish." }, { status: 409 });
    }
    const { run } = startEvalRun(app, loadDataset(app.config.sharedDir), app.config.evalConcurrency);
    return Response.json(run, { status: 202 });
  } catch (error) {
    return jsonError(error);
  }
}
