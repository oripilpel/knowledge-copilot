from pathlib import Path

from .chunking import chunk_document
from .schemas import DocumentInfo
from .store import Store

MAX_DOCUMENT_CHARS = 500_000
MAX_NAME_CHARS = 200
MAX_PASSAGES = 2_000
ALLOWED_EXTENSIONS = (".md", ".txt")


class ValidationError(Exception):
    pass


def add_document(store: Store, name: object, content: object) -> DocumentInfo:
    """Validate an uploaded document and index it. The name is reduced to a bare file name."""
    if not isinstance(name, str) or not isinstance(content, str):
        raise ValidationError("Send a JSON body with string fields 'name' and 'content'.")
    clean_name = name.replace("\\", "/").split("/")[-1].strip()
    if not clean_name or not clean_name.lower().endswith(ALLOWED_EXTENSIONS):
        raise ValidationError("Only .md and .txt documents are supported.")
    if len(clean_name) > MAX_NAME_CHARS:
        raise ValidationError(f"The file name is longer than {MAX_NAME_CHARS} characters.")
    if not content.strip():
        raise ValidationError("The document is empty.")
    if len(content) > MAX_DOCUMENT_CHARS:
        raise ValidationError(f"The document is longer than {MAX_DOCUMENT_CHARS:,} characters.")
    passages = len(chunk_document(content))
    if passages == 0:
        raise ValidationError("The document has headings but no text to search.")
    if passages > MAX_PASSAGES:
        raise ValidationError(
            f"The document splits into more than {MAX_PASSAGES:,} passages. Split it into smaller files."
        )
    return store.upsert_document(clean_name, content)


def seed_sample_documents(store: Store, shared_dir: str) -> list[DocumentInfo]:
    """Load the sample company documents. Re-running replaces them, so it is safe to call twice."""
    directory = Path(shared_dir) / "sample-docs"
    names = sorted(p.name for p in directory.iterdir() if p.name.endswith(".md"))
    return [store.upsert_document(name, _read_text(directory / name)) for name in names]


def _read_text(path: Path) -> str:
    # newline="" keeps line endings as they are on disk, like Node's readFileSync, so char counts match.
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()
