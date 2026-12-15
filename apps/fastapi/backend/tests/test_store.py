from pathlib import Path

import pytest

from app.documents import ValidationError, add_document
from app.store import Store
from app.text import build_fts_query

from .helpers import make_deps


def test_indexes_the_sample_documents_and_finds_the_right_passage_by_keyword() -> None:
    store = make_deps().store
    assert [d.name for d in store.list_documents()] == [
        "employee-handbook.md",
        "expense-policy.md",
        "it-security.md",
        "product-faq.md",
        "support-escalation.md",
        "travel-tips.md",
    ]
    top = store.search("hotel cap per night Tel Aviv")[0]
    assert top.doc_name == "expense-policy.md"
    assert "300 USD" in top.text


def test_matches_word_variants_through_stemming() -> None:
    assert make_deps().store.search("reimbursing expenses")[0].doc_name == "expense-policy.md"


def test_survives_queries_made_only_of_fts5_syntax_or_stopwords() -> None:
    store = make_deps().store
    assert store.search('" OR * ) (') == []
    assert store.search("the of and") == []


def test_replaces_a_document_with_the_same_name_and_removes_its_old_passages_from_the_index() -> None:
    store = Store(":memory:")
    add_document(store, "notes.md", "## A\nThe zebra policy applies.")
    add_document(store, "notes.md", "## A\nThe giraffe policy applies.")
    assert len(store.list_documents()) == 1
    assert store.search("zebra") == []
    assert len(store.search("giraffe")) == 1


def test_deletes_a_document_together_with_its_passages() -> None:
    store = Store(":memory:")
    doc = add_document(store, "notes.txt", "The zebra policy applies.")
    assert store.delete_document(doc.id) is True
    assert store.delete_document(doc.id) is False
    assert store.search("zebra") == []


def test_returns_a_passage_with_its_neighbours_in_document_order() -> None:
    store = make_deps().store
    hit = store.search("sick leave doctor's note")[0]
    around = store.neighbours(hit.chunk_id, 1)
    assert hit.chunk_id in [c.chunk_id for c in around]
    assert all(c.doc_id == hit.doc_id for c in around)
    assert len(around) > 1
    assert store.get_chunks([around[-1].chunk_id, 99999, around[0].chunk_id]) == [around[-1], around[0]]


def test_rejects_unsupported_empty_and_path_like_uploads() -> None:
    store = Store(":memory:")
    with pytest.raises(ValidationError):
        add_document(store, "report.pdf", "x")
    with pytest.raises(ValidationError):
        add_document(store, "empty.md", "   ")
    with pytest.raises(ValidationError):
        add_document(store, 5, "x")
    assert add_document(store, "..\\..\\secrets/plan.md", "Plan text.").name == "plan.md"


def test_marks_eval_runs_left_running_by_a_previous_process_as_failed(tmp_path: Path) -> None:
    file = str(tmp_path / "nested" / "test.db")
    first = Store(file)
    run = first.create_eval_run(model="m", llm_mode="mock", judge="j", total=3)
    assert first.get_eval_run(run.id).status == "running"
    first.close()

    reopened = Store(file)
    after = reopened.get_eval_run(run.id)
    assert (after.status, after.error) == ("failed", "Interrupted by a server restart.")
    assert after.finished_at is not None
    reopened.close()


def test_upload_returns_the_documents_own_details_matching_the_listing() -> None:
    store = Store(":memory:")
    for i in range(50):
        add_document(store, f"filler-{i}.md", f"## Filler {i}\nNothing of note here.")
    doc = add_document(store, "needle.md", "## A\nFirst part.\n\n## B\nSecond part.")
    assert (doc.name, doc.chunk_count) == ("needle.md", 2)
    assert next(d for d in store.list_documents() if d.id == doc.id) == doc


def test_finds_the_one_document_holding_a_fact_among_a_thousand_look_alikes() -> None:
    store = Store(":memory:")
    for i in range(1, 1001):
        add_document(
            store,
            f"office-{i:04d}.md",
            f"# Office {i:04d} Guide\n\n## Network\nThe visitor wifi password at Office {i:04d} is code-{i * 7}.",
        )
    top = store.search("What is the visitor wifi password at Office 0427?")[0]
    assert top.doc_name == "office-0427.md"
    assert "code-2989" in top.text


def test_keeps_single_digits_in_the_search_query() -> None:
    assert build_fts_query("Sev 1 response") != build_fts_query("Sev 2 response")
    assert build_fts_query("a b 7") == '"7"'


def test_rejects_heading_only_documents_and_overlong_names_and_caps_headings() -> None:
    store = Store(":memory:")
    with pytest.raises(ValidationError, match="no text to search"):
        add_document(store, "empty.md", "# Title\n\n## Section")
    with pytest.raises(ValidationError, match="file name is longer"):
        add_document(store, "n" * 300 + ".md", "text")
    add_document(store, "long.md", "# " + "T" * 5000 + "\n\n## A\nBody one.\n\n## B\nBody two.")
    assert all(len(c.heading) <= 250 for c in store.search("body"))


def test_a_failed_commit_leaves_the_connection_usable() -> None:
    store = Store(":memory:")
    with pytest.raises(RuntimeError), store._transaction():
        store._insert("INSERT INTO documents (name, char_count, created_at) VALUES ('x.md', 1, 'now')")
        raise RuntimeError("boom")
    assert not store._db.in_transaction
    assert store.has_documents() is False
    assert add_document(store, "ok.md", "Some text.").chunk_count == 1


def test_knows_whether_an_eval_run_is_in_progress() -> None:
    store = Store(":memory:")
    assert store.has_running_eval_run() is False
    run = store.create_eval_run(model="m", llm_mode="mock", judge="j", total=1)
    assert store.has_running_eval_run() is True
    store.finish_eval_run(run.id, "completed")
    assert store.has_running_eval_run() is False


def test_large_knowledge_base_search_drops_common_words_and_still_ranks_the_right_passage_first() -> None:
    store = Store(":memory:")
    for i in range(1, 2501):
        add_document(
            store,
            f"office-{i:04d}.md",
            f"# Office {i:04d} Guide\n\n## Network\nThe visitor wifi password at Office {i:04d} is code-{i * 7}.",
        )
    # "office", "visitor", "wifi" and "password" are in all 2,500 passages; only the id tells them apart.
    assert store.search("What is the visitor wifi password at Office 2311?")[0].doc_name == "office-2311.md"
    # A question made only of common words must still return something rather than an empty query.
    assert len(store.search("visitor wifi password office")) > 0
