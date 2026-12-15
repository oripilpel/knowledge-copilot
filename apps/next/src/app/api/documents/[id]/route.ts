import { getApp, jsonError, parseId } from "@/server/container";
import { assertSameOrigin } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function DELETE(request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  try {
    assertSameOrigin(request);
  } catch (error) {
    return jsonError(error);
  }
  const id = parseId((await context.params).id);
  if (id === null || !getApp().store.deleteDocument(id)) {
    return Response.json({ error: "Document not found." }, { status: 404 });
  }
  return new Response(null, { status: 204 });
}
