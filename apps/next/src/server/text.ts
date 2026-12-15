const STOPWORDS = new Set(
  (
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its " +
    "me my of on or our should so than that the their them then there these they this to was we were what when " +
    "where which who whom why will with would you your am any get need want much many long often"
  ).split(" "),
);

/** Lowercased word tokens (letters and digits of any script), without stopwords. Single digits stay: "Sev 1" is not "Sev 2". */
export function contentTokens(text: string): string[] {
  const tokens = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return tokens.filter((t) => (t.length > 1 || /^\p{N}$/u.test(t)) && !STOPWORDS.has(t));
}

/** Crude stem used only by the mock model and mock judge: enough to match "days" with "day". */
export function stem(token: string): string {
  return token.length > 4 ? token.replace(/(ing|ed|es|s)$/u, "") : token;
}

/**
 * Turn free text into a safe FTS5 query: quoted terms joined with OR.
 * Quoting keeps user or model text from being parsed as FTS5 syntax.
 */
export function buildFtsQuery(text: string, maxTerms = 16): string {
  return toFtsQuery(queryTerms(text, maxTerms));
}

/** The distinct search terms of a question, capped. */
export function queryTerms(text: string, maxTerms = 16): string[] {
  return [...new Set(contentTokens(text))].slice(0, maxTerms);
}

export function toFtsQuery(terms: string[]): string {
  return terms.map((t) => `"${t}"`).join(" OR ");
}

const CITATION = /\[c(\d+)\]/g;

/** Chunk ids cited in an answer as [c12], in order of first appearance. */
export function extractCitationIds(answer: string): number[] {
  const ids: number[] = [];
  for (const match of answer.matchAll(CITATION)) {
    const id = Number(match[1]);
    if (!ids.includes(id)) ids.push(id);
  }
  return ids;
}
