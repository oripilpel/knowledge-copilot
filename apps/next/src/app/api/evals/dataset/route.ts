import { getApp, jsonError } from "@/server/container";
import { loadDataset } from "@/server/evals";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  try {
    return Response.json(loadDataset(getApp().config.sharedDir));
  } catch (error) {
    return jsonError(error);
  }
}
