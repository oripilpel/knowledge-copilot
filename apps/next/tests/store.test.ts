import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { ValidationError, addDocument } from "@/server/documents";
import { parseId } from "@/server/container";
import { Store } from "@/server/store";
import { buildFtsQuery } from "@/server/text";
import { makeDeps } from "./helpers";

describe("Store", () => {
  it("indexes the sample documents and finds the right passage by keyword", () => {
    const { store } = makeDeps();
    expect(store.listDocuments().map((d) => d.name)).toEqual([
      "employee-handbook.md",
      "expense-policy.md",
      "it-security.md",
      "product-faq.md",
      "support-escalation.md",
      "travel-tips.md",
    ]);
    const top = store.search("hotel cap per night Tel Aviv")[0];
    expect(top.doc_name).toBe("expense-policy.md");
    expect(top.text).toContain("300 USD");
  });

  it("matches word variants through stemming", () => {
    const { store } = makeDeps();
    expect(store.search("reimbursing expenses")[0].doc_name).toBe("expense-policy.md");
  });

  it("survives queries made only of FTS5 syntax or stopwords", () => {
    const { store } = makeDeps();
    expect(store.search('" OR * ) (')).toEqual([]);
    expect(store.search("the of and")).toEqual([]);
  });

  it("replaces a document with the same name and removes its old passages from the index", () => {
    const store = new Store(":memory:");
    addDocument(store, "notes.md", "## A\nThe zebra policy applies.");
    addDocument(store, "notes.md", "## A\nThe giraffe policy applies.");
    expect(store.listDocuments()).toHaveLength(1);
    expect(store.search("zebra")).toEqual([]);
    expect(store.search("giraffe")).toHaveLength(1);
  });

  it("deletes a document together with its passages", () => {
    const store = new Store(":memory:");
    const doc = addDocument(store, "notes.txt", "The zebra policy applies.");
    expect(store.deleteDocument(doc.id)).toBe(true);
    expect(store.deleteDocument(doc.id)).toBe(false);
    expect(store.search("zebra")).toEqual([]);
  });

  it("returns a passage with its neighbours in document order", () => {
    const { store } = makeDeps();
    const hit = store.search("sick leave doctor's note")[0];
    const around = store.neighbours(hit.chunk_id, 1);
    expect(around.map((c) => c.chunk_id)).toContain(hit.chunk_id);
    expect(around.every((c) => c.doc_id === hit.doc_id)).toBe(true);
    expect(around.length).toBeGreaterThan(1);
  });

  it("rejects unsupported, empty and path-like uploads", () => {
    const store = new Store(":memory:");
    expect(() => addDocument(store, "report.pdf", "x")).toThrow(ValidationError);
    expect(() => addDocument(store, "empty.md", "   ")).toThrow(ValidationError);
    expect(() => addDocument(store, 5, "x")).toThrow(ValidationError);
    expect(addDocument(store, "..\\..\\secrets/plan.md", "Plan text.").name).toBe("plan.md");
  });

  it("marks eval runs left running by a previous process as failed", () => {
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "copilot-")), "test.db");
    const first = new Store(file);
    const run = first.createEvalRun({ model: "m", llm_mode: "mock", judge: "j", total: 3 });
    expect(first.getEvalRun(run.id)?.status).toBe("running");
    first.close();

    const reopened = new Store(file);
    expect(reopened.getEvalRun(run.id)).toMatchObject({ status: "failed", error: "Interrupted by a server restart." });
    reopened.close();
  });
});

describe("Store at scale", () => {
  it("returns the stored document's own details from an upload, matching the listing", () => {
    const store = new Store(":memory:");
    for (let i = 0; i < 50; i += 1) addDocument(store, `filler-${i}.md`, `## Filler ${i}\nNothing of note here.`);
    const doc = addDocument(store, "needle.md", "## A\nFirst part.\n\n## B\nSecond part.");
    expect(doc).toMatchObject({ name: "needle.md", chunk_count: 2 });
    expect(store.listDocuments().find((d) => d.id === doc.id)).toEqual(doc);
  });

  it("finds the one document holding a fact among a thousand look-alikes", () => {
    const store = new Store(":memory:");
    for (let i = 1; i <= 1000; i += 1) {
      const id = String(i).padStart(4, "0");
      addDocument(store, `office-${id}.md`, `# Office ${id} Guide\n\n## Network\nThe visitor wifi password at Office ${id} is code-${i * 7}.`);
    }
    const top = store.search("What is the visitor wifi password at Office 0427?")[0];
    expect(top.doc_name).toBe("office-0427.md");
    expect(top.text).toContain("code-2989");
  });
});

describe("review hardening", () => {
  it("tells Sev 1 from Sev 2 by keeping single digits in the search query", () => {
    expect(buildFtsQuery("Sev 1 response")).not.toBe(buildFtsQuery("Sev 2 response"));
    expect(buildFtsQuery("a b 7")).toBe('"7"');
  });

  it("rejects a document with headings but no text, an overlong name, and caps repeated headings", () => {
    const store = new Store(":memory:");
    expect(() => addDocument(store, "empty.md", "# Title\n\n## Section")).toThrow(/no text to search/);
    expect(() => addDocument(store, `${"n".repeat(300)}.md`, "text")).toThrow(/file name is longer/);
    addDocument(store, "long.md", `# ${"T".repeat(5000)}\n\n## A\nBody one.\n\n## B\nBody two.`);
    expect(store.search("body").every((c) => c.heading.length <= 250)).toBe(true);
  });

  it("accepts only plain decimal path ids", () => {
    expect(["7", "1.0", "1e0", "-1", "", "9".repeat(30)].map(parseId)).toEqual([7, null, null, null, null, null]);
  });

  it("knows whether an eval run is in progress", () => {
    const store = new Store(":memory:");
    expect(store.hasDocuments()).toBe(false);
    expect(store.hasRunningEvalRun()).toBe(false);
    const run = store.createEvalRun({ model: "m", llm_mode: "mock", judge: "j", total: 1 });
    expect(store.hasRunningEvalRun()).toBe(true);
    store.finishEvalRun(run.id, "completed");
    expect(store.hasRunningEvalRun()).toBe(false);
  });
});

describe("search on a large knowledge base", () => {
  it("still ranks the right passage first after dropping words nearly every passage contains", () => {
    const store = new Store(":memory:");
    for (let i = 1; i <= 2500; i += 1) {
      const id = String(i).padStart(4, "0");
      addDocument(store, `office-${id}.md`, `# Office ${id} Guide\n\n## Network\nThe visitor wifi password at Office ${id} is code-${i * 7}.`);
    }
    // "office", "visitor", "wifi" and "password" are in all 2,500 passages; only the id tells them apart.
    const hits = store.search("What is the visitor wifi password at Office 2311?");
    expect(hits[0].doc_name).toBe("office-2311.md");
    // A question made only of common words must still return something rather than an empty query.
    expect(store.search("visitor wifi password office").length).toBeGreaterThan(0);
  });
});
