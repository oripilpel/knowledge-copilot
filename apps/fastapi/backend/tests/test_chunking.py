from app.chunking import Chunk, chunk_document
from app.text import build_fts_query, extract_citation_ids


def test_splits_on_headings_and_prefixes_sections_with_the_document_title() -> None:
    chunks = chunk_document("# Handbook\n\nIntro.\n\n## Leave\nTwenty days.\n\n## Hours\nTen to four.")
    assert chunks == [
        Chunk("Handbook", "Intro."),
        Chunk("Handbook > Leave", "Twenty days."),
        Chunk("Handbook > Hours", "Ten to four."),
    ]


def test_keeps_every_chunk_within_the_size_limit_even_for_one_very_long_paragraph() -> None:
    long = " ".join(f"Sentence number {i} about the policy." for i in range(80))
    chunks = chunk_document(f"## Big\n{long}\n\n{'x' * 2500}", 300)
    assert len(chunks) > 5
    assert max(len(c.text) for c in chunks) <= 300


def test_handles_plain_text_without_headings_and_windows_line_endings() -> None:
    assert chunk_document("First paragraph.\r\n\r\nSecond paragraph.") == [
        Chunk("", "First paragraph.\n\nSecond paragraph.")
    ]


def test_builds_a_quoted_or_query_so_user_text_cannot_inject_fts5_syntax() -> None:
    assert build_fts_query('What is the "hotel" cap NEAR(Tel Aviv)?') == '"hotel" OR "cap" OR "near" OR "tel" OR "aviv"'
    assert build_fts_query("?? the of") == ""


def test_extracts_cited_chunk_ids_once_each_in_order() -> None:
    assert extract_citation_ids("Five days [c12]. Expire in March [c3][c12].") == [12, 3]
