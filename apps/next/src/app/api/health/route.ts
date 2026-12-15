import type { Health } from "@copilot/ui/types";
import { BACKEND_NAME } from "@/server/config";
import { getApp } from "@/server/container";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Response {
  const { model } = getApp();
  const body: Health = { status: "ok", backend: BACKEND_NAME, model: model.model, llm_mode: model.mode };
  return Response.json(body);
}
