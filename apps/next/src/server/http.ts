/** Request guards shared by the route handlers. */

// A 500,000-character document can take up to about 2 MB as UTF-8 JSON; nothing legitimate is larger.
export const MAX_BODY_BYTES = 3_000_000;

export class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/**
 * Refuse a state-changing request that a page on another site made from someone's browser.
 * Browsers attach Origin to such requests; command-line clients and same-origin pages pass.
 * With no sign-in yet this is the only thing standing between a hostile web page and the API.
 */
export function assertSameOrigin(request: Request): void {
  const origin = request.headers.get("origin");
  if (!origin) return;
  let originHost: string;
  try {
    originHost = new URL(origin).host;
  } catch {
    throw new HttpError(403, "Cross-origin requests are not allowed.");
  }
  const hosts = [request.headers.get("host"), request.headers.get("x-forwarded-host")];
  if (!hosts.includes(originHost)) throw new HttpError(403, "Cross-origin requests are not allowed.");
}

/**
 * Read a JSON body without trusting its size: the declared length is checked first, then the bytes are
 * counted as they arrive, so an oversized or lying request is cut off instead of being buffered whole.
 */
export async function readJson(request: Request, maxBytes = MAX_BODY_BYTES): Promise<unknown> {
  assertSameOrigin(request);
  // Requiring JSON also means a plain HTML form on another site cannot post here.
  if (!(request.headers.get("content-type") ?? "").toLowerCase().includes("application/json")) {
    throw new HttpError(415, "Send the request body as application/json.");
  }
  const tooLarge = new HttpError(413, `The request body is larger than ${Math.round(maxBytes / 1_000_000)} MB.`);
  if (Number(request.headers.get("content-length") ?? 0) > maxBytes) throw tooLarge;
  if (!request.body) return null;

  const reader = request.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBytes) {
      await reader.cancel();
      throw tooLarge;
    }
    parts.push(value);
  }
  try {
    return JSON.parse(Buffer.concat(parts).toString("utf8"));
  } catch {
    throw new HttpError(400, "The request body is not valid JSON.");
  }
}
