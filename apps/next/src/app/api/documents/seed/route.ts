import { getApp, jsonError } from "@/server/container";
import { seedSampleDocuments } from "@/server/documents";
import { assertSameOrigin } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function POST(request: Request): Response {
  try {
    assertSameOrigin(request);
    const { store, config } = getApp();
    return Response.json(seedSampleDocuments(store, config.sharedDir));
  } catch (error) {
    return jsonError(error);
  }
}
