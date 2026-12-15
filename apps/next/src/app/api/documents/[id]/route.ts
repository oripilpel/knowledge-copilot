import { getApp } from "@/server/container";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function DELETE(_request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  const id = Number((await context.params).id);
  if (!Number.isInteger(id) || !getApp().store.deleteDocument(id)) {
    return Response.json({ error: "Document not found." }, { status: 404 });
  }
  return new Response(null, { status: 204 });
}
