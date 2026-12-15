import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .schemas import LlmMode

BACKEND_NAME = "FastAPI + Python"

Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")

# apps/fastapi/backend/app/config.py -> the repo root is four levels above the package.
REPO_SHARED_DIR = Path(__file__).resolve().parents[4] / "shared"


@dataclass(frozen=True)
class Config:
    llm_mode: LlmMode
    model: str
    judge_model: str
    effort: Effort
    db_path: str
    shared_dir: str
    max_iterations: int = 8
    eval_concurrency: int = 3


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    model = env.get("COPILOT_MODEL") or "claude-opus-5-5"
    effort = next((e for e in EFFORTS if e == env.get("COPILOT_EFFORT")), "medium")
    return Config(
        # "mock" runs a scripted stand-in model so the app, tests and evals work with no credentials.
        llm_mode="mock" if env.get("LLM_MODE") == "mock" else "anthropic",
        model=model,
        judge_model=env.get("COPILOT_JUDGE_MODEL") or model,
        effort=effort,
        db_path=env.get("COPILOT_DB") or str(Path.cwd() / "data" / "copilot.db"),
        # The sample documents and eval set live at the repo root and are shared with the Next.js version.
        shared_dir=env.get("COPILOT_SHARED_DIR") or str(REPO_SHARED_DIR),
    )
