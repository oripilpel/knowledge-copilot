import { getApp, parseId } from "@/server/container";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  const id = parseId((await context.params).id);
  const run = id === null ? undefined : getApp().store.getEvalRun(id, true);
  return run ? Response.json(run) : Response.json({ error: "Eval run not found." }, { status: 404 });
}
