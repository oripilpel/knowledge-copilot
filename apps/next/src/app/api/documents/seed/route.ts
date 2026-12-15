import { getApp, jsonError } from "@/server/container";
import { seedSampleDocuments } from "@/server/documents";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function POST(): Response {
  try {
    const { store, config } = getApp();
    return Response.json(seedSampleDocuments(store, config.sharedDir));
  } catch (error) {
    return jsonError(error);
  }
}
