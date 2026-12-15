import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 900
# A heading is copied onto every passage beneath it, so an unbounded one would multiply the stored text.
MAX_HEADING_CHARS = 120

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    heading: str
    text: str


def chunk_document(content: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """
    Split a markdown or plain-text document into passages.
    Sections follow markdown headings; a long section is split on paragraph
    boundaries so every passage stays small enough to cite precisely.
    """
    sections: list[tuple[str, list[str]]] = []
    title = ""
    heading: str = ""
    lines: list[str] = []

    for line in re.sub(r"\r\n?", "\n", content).split("\n"):
        match = _HEADING.match(line)
        if not match:
            lines.append(line)
            continue
        sections.append((heading, lines))
        text = match.group(2).strip()[:MAX_HEADING_CHARS]
        if len(match.group(1)) == 1:
            title = text
            heading = text
        else:
            heading = f"{title} > {text}" if title else text
        lines = []
    sections.append((heading, lines))

    chunks: list[Chunk] = []
    for section_heading, section_lines in sections:
        buffer = ""
        for paragraph in _paragraphs("\n".join(section_lines), max_chars):
            if buffer and len(buffer) + len(paragraph) + 2 > max_chars:
                chunks.append(Chunk(section_heading, buffer))
                buffer = paragraph
            else:
                buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if buffer:
            chunks.append(Chunk(section_heading, buffer))
    return chunks


def _paragraphs(text: str, max_chars: int) -> list[str]:
    stripped = (p.strip() for p in _PARAGRAPH_BREAK.split(text))
    return [part for p in stripped if p for part in _split_long(p, max_chars)]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """A single paragraph longer than the limit is cut at sentence ends, then hard-cut as a last resort."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    parts: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_END.split(paragraph):
        if buffer and len(buffer) + len(sentence) + 1 > max_chars:
            parts.append(buffer)
            buffer = ""
        rest = sentence
        while len(rest) > max_chars:
            parts.append(rest[:max_chars])
            rest = rest[max_chars:]
        buffer = f"{buffer} {rest}" if buffer else rest
    if buffer:
        parts.append(buffer)
    return parts
