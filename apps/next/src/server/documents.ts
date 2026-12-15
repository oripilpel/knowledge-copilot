import fs from "node:fs";
import path from "node:path";
import type { DocumentInfo } from "@copilot/ui/types";
import { chunkDocument } from "./chunking";
import type { Store } from "./store";

export const MAX_DOCUMENT_CHARS = 500_000;
export const MAX_NAME_CHARS = 200;
export const MAX_PASSAGES = 2_000;
const ALLOWED_EXTENSIONS = [".md", ".txt"];

export class ValidationError extends Error {}

/** Validate an uploaded document and index it. The name is reduced to a bare file name. */
export function addDocument(store: Store, name: unknown, content: unknown): DocumentInfo {
  if (typeof name !== "string" || typeof content !== "string") {
    throw new ValidationError("Send a JSON body with string fields 'name' and 'content'.");
  }
  const cleanName = name.replace(/\\/g, "/").split("/").pop()!.trim();
  if (!cleanName || !ALLOWED_EXTENSIONS.some((ext) => cleanName.toLowerCase().endsWith(ext))) {
    throw new ValidationError("Only .md and .txt documents are supported.");
  }
  if (cleanName.length > MAX_NAME_CHARS) throw new ValidationError(`The file name is longer than ${MAX_NAME_CHARS} characters.`);
  if (!content.trim()) throw new ValidationError("The document is empty.");
  if (content.length > MAX_DOCUMENT_CHARS) {
    throw new ValidationError(`The document is longer than ${MAX_DOCUMENT_CHARS.toLocaleString("en-US")} characters.`);
  }
  const passages = chunkDocument(content).length;
  if (passages === 0) throw new ValidationError("The document has headings but no text to search.");
  if (passages > MAX_PASSAGES) {
    throw new ValidationError(`The document splits into more than ${MAX_PASSAGES.toLocaleString("en-US")} passages. Split it into smaller files.`);
  }
  return store.upsertDocument(cleanName, content);
}

/** Load the sample company documents. Re-running replaces them, so it is safe to call twice. */
export function seedSampleDocuments(store: Store, sharedDir: string): DocumentInfo[] {
  const dir = path.join(sharedDir, "sample-docs");
  return fs
    .readdirSync(dir)
    .filter((file) => file.endsWith(".md"))
    .sort()
    .map((file) => store.upsertDocument(file, fs.readFileSync(path.join(dir, file), "utf8")));
}
