import { getApp } from "@/server/container";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }): Promise<Response> {
  const id = Number((await context.params).id);
  const run = Number.isInteger(id) ? getApp().store.getEvalRun(id, true) : undefined;
  return run ? Response.json(run) : Response.json({ error: "Eval run not found." }, { status: 404 });
}
