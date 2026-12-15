import { getApp } from "@/server/container";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  return Response.json(getApp().store.listRuns(30));
}
