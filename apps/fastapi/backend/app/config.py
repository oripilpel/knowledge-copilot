import os
import re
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
    codex_model: str = "gpt-6.2-sol"
    codex_effort: str = "low"
    # An alias such as "opus" or "sonnet" picks the newest model of that line that the installed CLI knows.
    claude_cli_model: str = "opus"
    # Command-line tool processes allowed at once in the codex and claude-cli modes; further calls wait.
    cli_max_processes: int = 2
    # Each chat is a multi-step model run that costs money, so the number in flight is capped.
    max_concurrent_chats: int = 64


def _count(raw: str, default: int) -> int:
    """A whole number of at least 1 written in plain digits, or the default."""
    return max(1, int(raw)) if re.fullmatch(r"[0-9]{1,3}", raw) else default


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    model = env.get("COPILOT_MODEL") or "claude-opus-5-5"
    effort = next((e for e in EFFORTS if e == env.get("COPILOT_EFFORT")), "medium")
    return Config(
        # "mock" runs a scripted stand-in model so the app, tests and evals work with no credentials.
        # "codex" answers through the Codex command-line tool and a ChatGPT sign-in; see codex.py.
        # "claude-cli" answers through the Claude Code command-line tool and a Claude subscription; see claude_cli.py.
        llm_mode=mode if (mode := env.get("LLM_MODE")) in ("mock", "codex", "claude-cli") else "anthropic",  # type: ignore[arg-type]
        claude_cli_model=env.get("COPILOT_CLAUDE_CLI_MODEL") or "opus",
        cli_max_processes=_count(env.get("COPILOT_CLI_MAX_PROCESSES", ""), 2),
        codex_model=env.get("COPILOT_CODEX_MODEL") or "gpt-6.2-sol",
        codex_effort=env.get("COPILOT_CODEX_EFFORT") or "low",
        max_concurrent_chats=max(1, int(raw)) if (raw := env.get("COPILOT_MAX_CONCURRENT_CHATS", "")).isdigit() else 64,
        model=model,
        judge_model=env.get("COPILOT_JUDGE_MODEL") or model,
        effort=effort,
        db_path=env.get("COPILOT_DB") or str(Path.cwd() / "data" / "copilot.db"),
        # The sample documents and eval set live at the repo root and are shared with the Next.js version.
        shared_dir=env.get("COPILOT_SHARED_DIR") or str(REPO_SHARED_DIR),
    )
