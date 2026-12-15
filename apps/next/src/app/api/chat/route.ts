import { z } from "zod";
import type { ChatEvent } from "@copilot/ui/types";
import { answerQuestion } from "@/server/agent";
import { describeError, getApp, jsonError } from "@/server/container";
import { HttpError, readJson } from "@/server/http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const Body = z.object({
  question: z.string().trim().min(1).max(4000),
  history: z
    .array(z.object({ role: z.enum(["user", "assistant"]), content: z.string().max(20000) }))
    .max(20)
    .optional(),
});

/** Streams the agent's progress as newline-delimited JSON (one ChatEvent per line). */
export async function POST(request: Request): Promise<Response> {
  let body: unknown;
  try {
    body = await readJson(request);
  } catch (error) {
    // Invalid JSON gets the same hint as a missing question; size, type and origin problems keep their own status.
    if (!(error instanceof HttpError) || error.status !== 400) return jsonError(error);
    body = null;
  }
  const parsed = Body.safeParse(body);
  if (!parsed.success) {
    return Response.json({ error: "Send a JSON body with a non-empty 'question'." }, { status: 400 });
  }
  const app = getApp();
  if (app.activeChats >= app.config.maxConcurrentChats) {
    return Response.json({ error: "The copilot is busy answering other questions. Try again in a moment." }, { status: 429 });
  }
  app.activeChats += 1;
  const encoder = new TextEncoder();

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      let open = true;
      const send = (event: ChatEvent): void => {
        if (!open) return;
        try {
          controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
        } catch {
          open = false; // the client went away; the run still completes and is stored
        }
      };
      try {
        await answerQuestion(app, parsed.data.question, { history: parsed.data.history, onEvent: send });
      } catch (error) {
        send({ type: "error", message: describeError(error).message });
      } finally {
        app.activeChats -= 1;
        if (open) controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
  });
}
