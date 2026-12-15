import { describe, expect, it } from "vitest";
import { chunkDocument } from "@/server/chunking";
import { buildFtsQuery, extractCitationIds } from "@/server/text";

describe("chunkDocument", () => {
  it("splits on headings and prefixes sections with the document title", () => {
    const chunks = chunkDocument("# Handbook\n\nIntro.\n\n## Leave\nTwenty days.\n\n## Hours\nTen to four.");
    expect(chunks).toEqual([
      { heading: "Handbook", text: "Intro." },
      { heading: "Handbook > Leave", text: "Twenty days." },
      { heading: "Handbook > Hours", text: "Ten to four." },
    ]);
  });

  it("keeps every chunk within the size limit, even for one very long paragraph", () => {
    const long = Array.from({ length: 80 }, (_, i) => `Sentence number ${i} about the policy.`).join(" ");
    const chunks = chunkDocument(`## Big\n${long}\n\n${"x".repeat(2500)}`, 300);
    expect(chunks.length).toBeGreaterThan(5);
    expect(Math.max(...chunks.map((c) => c.text.length))).toBeLessThanOrEqual(300);
  });

  it("handles plain text without headings and Windows line endings", () => {
    expect(chunkDocument("First paragraph.\r\n\r\nSecond paragraph.")).toEqual([
      { heading: "", text: "First paragraph.\n\nSecond paragraph." },
    ]);
  });
});

describe("text helpers", () => {
  it("builds a quoted OR query so user text cannot inject FTS5 syntax", () => {
    expect(buildFtsQuery('What is the "hotel" cap NEAR(Tel Aviv)?')).toBe('"hotel" OR "cap" OR "near" OR "tel" OR "aviv"');
    expect(buildFtsQuery("?? the of")).toBe("");
  });

  it("extracts cited chunk ids once each, in order", () => {
    expect(extractCitationIds("Five days [c12]. Expire in March [c3][c12].")).toEqual([12, 3]);
  });
});
