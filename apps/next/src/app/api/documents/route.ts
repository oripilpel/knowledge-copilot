import { getApp, jsonError } from "@/server/container";
import { ValidationError, addDocument } from "@/server/documents";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  return Response.json(getApp().store.listDocuments());
}

export async function POST(request: Request): Promise<Response> {
  try {
    const body = (await request.json().catch(() => {
      throw new ValidationError("The request body is not valid JSON.");
    })) as { name?: unknown; content?: unknown } | null;
    return Response.json(addDocument(getApp().store, body?.name, body?.content), { status: 201 });
  } catch (error) {
    return jsonError(error);
  }
}
