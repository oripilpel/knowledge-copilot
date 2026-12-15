import { getApp, jsonError } from "@/server/container";
import { addDocument } from "@/server/documents";
import { readJson } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  return Response.json(getApp().store.listDocuments());
}

export async function POST(request: Request): Promise<Response> {
  try {
    const body = (await readJson(request)) as { name?: unknown; content?: unknown } | null;
    return Response.json(addDocument(getApp().store, body?.name, body?.content), { status: 201 });
  } catch (error) {
    return jsonError(error);
  }
}
