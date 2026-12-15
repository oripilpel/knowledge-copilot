import { describe, expect, it } from "vitest";
import { HttpError, assertSameOrigin, readJson } from "@/server/http";

const post = (body: BodyInit, headers: Record<string, string> = {}) =>
  new Request("http://app.test/api/documents", { method: "POST", body, headers: { host: "app.test", ...headers } });

async function status(work: () => unknown): Promise<number> {
  try {
    await work();
    return 200;
  } catch (error) {
    return error instanceof HttpError ? error.status : 500;
  }
}

describe("request guards", () => {
  it("reads a JSON body and rejects other content types and broken JSON", async () => {
    expect(await readJson(post('{"a":1}', { "content-type": "application/json" }))).toEqual({ a: 1 });
    expect(await status(() => readJson(post("a=1", { "content-type": "text/plain" })))).toBe(415);
    expect(await status(() => readJson(post("{not json", { "content-type": "application/json" })))).toBe(400);
  });

  it("cuts off a body that is larger than the limit, whatever length it declares", async () => {
    const json = { "content-type": "application/json" };
    expect(await status(() => readJson(post(JSON.stringify({ x: "y".repeat(200) }), json), 100))).toBe(413);
    expect(await status(() => readJson(post("{}", { ...json, "content-length": "999999999" }), 100))).toBe(413);
  });

  it("refuses requests a page on another site made, and allows the app's own", async () => {
    const from = (origin?: string) => new Request("http://app.test/api/x", { method: "POST", headers: { host: "app.test", ...(origin ? { origin } : {}) } });
    expect(await status(() => assertSameOrigin(from("https://evil.example")))).toBe(403);
    expect(await status(() => assertSameOrigin(from("not a url")))).toBe(403);
    expect(await status(() => assertSameOrigin(from("http://app.test")))).toBe(200);
    expect(await status(() => assertSameOrigin(from()))).toBe(200);
  });
});
