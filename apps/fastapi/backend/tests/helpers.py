from pathlib import Path

from app.agent import AgentDeps
from app.documents import seed_sample_documents
from app.llm import MockModel, ModelClient
from app.store import Store

SHARED_DIR = str(Path(__file__).resolve().parents[4] / "shared")


def make_deps(model: ModelClient | None = None) -> AgentDeps:
    store = Store(":memory:")
    seed_sample_documents(store, SHARED_DIR)
    return AgentDeps(store=store, model=model or MockModel(), max_iterations=8)
