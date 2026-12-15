export interface Chunk {
  heading: string;
  text: string;
}

export const MAX_CHUNK_CHARS = 900;
// A heading is copied onto every passage beneath it, so an unbounded one would multiply the stored text.
export const MAX_HEADING_CHARS = 120;

/**
 * Split a markdown or plain-text document into passages.
 * Sections follow markdown headings; a long section is split on paragraph
 * boundaries so every passage stays small enough to cite precisely.
 */
export function chunkDocument(content: string, maxChars = MAX_CHUNK_CHARS): Chunk[] {
  const lines = content.replace(/\r\n?/g, "\n").split("\n");
  const sections: { heading: string; lines: string[] }[] = [];
  let title = "";
  let current = { heading: "", lines: [] as string[] };

  for (const line of lines) {
    const match = /^(#{1,6})\s+(.*)$/.exec(line);
    if (!match) {
      current.lines.push(line);
      continue;
    }
    sections.push(current);
    const text = match[2].trim().slice(0, MAX_HEADING_CHARS);
    if (match[1].length === 1) {
      title = text;
      current = { heading: text, lines: [] };
    } else {
      current = { heading: title ? `${title} > ${text}` : text, lines: [] };
    }
  }
  sections.push(current);

  const chunks: Chunk[] = [];
  for (const section of sections) {
    const paragraphs = section.lines
      .join("\n")
      .split(/\n\s*\n/)
      .map((p) => p.trim())
      .filter(Boolean)
      .flatMap((p) => splitLong(p, maxChars));

    let buffer = "";
    for (const paragraph of paragraphs) {
      if (buffer && buffer.length + paragraph.length + 2 > maxChars) {
        chunks.push({ heading: section.heading, text: buffer });
        buffer = paragraph;
      } else {
        buffer = buffer ? `${buffer}\n\n${paragraph}` : paragraph;
      }
    }
    if (buffer) chunks.push({ heading: section.heading, text: buffer });
  }
  return chunks;
}

/** A single paragraph longer than the limit is cut at sentence ends, then hard-cut as a last resort. */
function splitLong(paragraph: string, maxChars: number): string[] {
  if (paragraph.length <= maxChars) return [paragraph];
  const parts: string[] = [];
  let buffer = "";
  for (const sentence of paragraph.split(/(?<=[.!?])\s+/)) {
    if (buffer && buffer.length + sentence.length + 1 > maxChars) {
      parts.push(buffer);
      buffer = "";
    }
    let rest = sentence;
    while (rest.length > maxChars) {
      parts.push(rest.slice(0, maxChars));
      rest = rest.slice(maxChars);
    }
    buffer = buffer ? `${buffer} ${rest}` : rest;
  }
  if (buffer) parts.push(buffer);
  return parts;
}
