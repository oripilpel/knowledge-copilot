import atexit
import json
import logging
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from .cli import SAFE_NAME, CliModel, CliRunner, in_thread, run_cli
from .config import Config
from .errors import CliError
from .schemas import Usage

# Claude through the Claude Code command-line tool (`claude -p`), signed in with a Claude subscription.
# See cli.py for how tool use is emulated. The CLI runs with its own tools, settings, skills and MCP
# servers switched off, in an empty folder, so it only acts as a model. For real use, prefer
# LLM_MODE=anthropic with an API key: that path has native tool use, streaming and prompt caching.

LABEL = "Claude CLI"
SYSTEM = (
    "You are being called as a function inside another program. Follow the instructions in the message "
    "and reply only by providing the structured output."
)
logger = logging.getLogger("copilot")


def _parse(text: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(text)
    except ValueError:
        return []
    return [e for e in (parsed if isinstance(parsed, list) else [parsed]) if isinstance(e, dict)]


def _read_events(stdout: str) -> list[dict[str, Any]]:
    """The CLI's events: one JSON object per line, or a single JSON array in some setups."""
    # Split on the newline only: other line separators may appear inside a JSON string.
    return _parse(stdout) or [e for line in stdout.split("\n") if line.strip() for e in _parse(line)]


def _read_result(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((e for e in reversed(events) if e.get("type") == "result"), None)


def _first_reply(events: list[dict[str, Any]]) -> Any:
    """
    The model's first reply. The CLI is stopped after one turn, because left to run it treats its own reply as a
    finished tool call and carries on, inventing the search results it was supposed to wait for.

    Once the conversation shows earlier tool calls, the model often calls the app's tool directly instead of
    listing it in the structured reply. The CLI has no such tool, but the intent is exact, so it is taken as the call.
    """
    messages = [e for e in events if e.get("type") == "assistant"]
    first = next((e for e in messages if _tool_uses(e)), None)
    if first is not None:
        # The CLI can send one message as several events, a block each, under the same message id.
        message_id = _message(first).get("id")
        same = [first] if message_id is None else [e for e in messages if _message(e).get("id") == message_id]
        calls = [c for e in same for c in _tool_uses(e)]
        native = [c for c in calls if c.get("name") != "StructuredOutput"]
        # A direct tool call wins over a structured reply sent with it: a premature answer would skip the search.
        if native:
            listed = [{"name": str(c.get("name")), "arguments_json": json.dumps(c.get("input") or {})} for c in native]
            return {"tool_calls": listed, "answer": ""}
        return calls[0].get("input")
    result = _read_result(events)
    return result.get("structured_output") if result else None


def _message(event: dict[str, Any]) -> dict[str, Any]:
    message = event.get("message")
    return message if isinstance(message, dict) else {}


def _tool_uses(event: dict[str, Any]) -> list[dict[str, Any]]:
    content = _message(event).get("content")
    blocks = content if isinstance(content, list) else []
    return [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]


# With one of these set, the CLI would bill the API instead of using the subscription sign-in this mode promises.
API_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

_work_dir: Path | None = None
_work_dir_lock = threading.Lock()


def _empty_folder() -> Path:
    """
    One empty working folder for the life of the server, with a random name so nothing else on the machine can
    prepare it. It is shared between calls because on Windows the CLI can still hold its working folder for a
    moment after it exits, so a folder per call could not be cleaned up. It is removed when the server
    stops normally; a killed server leaves one empty folder.
    """
    global _work_dir
    with _work_dir_lock:
        if _work_dir is None or not _work_dir.exists():
            _work_dir = Path(tempfile.mkdtemp(prefix="copilot-claude-"))
            atexit.register(shutil.rmtree, _work_dir, ignore_errors=True)
        return _work_dir


def _failure_message(reason: str, code: int) -> str:
    """A message that is safe to show: the CLI's own text can hold account details, so only known cases are named."""
    logger.error("Claude CLI failed (exit %s): %s", code, reason[:500])
    if re.search(r"usage limit|rate limit|limit reached|hit your limit", reason, re.IGNORECASE):
        return "The Claude subscription behind the Claude CLI has reached its usage limit. Try again later."
    if re.search(r"/login|log ?in|not authenticated|invalid api key|unauthor|401", reason, re.IGNORECASE):
        return "The Claude CLI is not signed in. Run `claude` on the server and sign in."
    return f"The Claude CLI failed (exit code {code}). The details are in the server log."


def _count(value: Any) -> int:
    return value if isinstance(value, int) else 0


def create_claude_cli_runner(model: str, timeout_s: float = 180) -> CliRunner:
    """Run `claude -p` once in an empty temporary folder and return its structured reply and token usage."""
    if not SAFE_NAME.fullmatch(model):
        raise ValueError("Invalid Claude CLI model name.")

    def run_once(prompt: str, schema: dict[str, Any]) -> tuple[str, Usage]:
        # The reply schema is passed as an argument, so the CLI is started directly and never through a shell.
        # On Windows that needs the native claude.exe; an npm .cmd shim cannot take the schema safely.
        executable = shutil.which("claude.exe") or shutil.which("claude")
        if not executable or executable.lower().endswith((".cmd", ".bat")):
            raise CliError("Could not find the native Claude Code CLI on the PATH. Install it on the server.")
        tmp = _empty_folder()
        # The prompt goes in on stdin. The empty values switch off the CLI's own tools and every settings file.
        args = [executable, "-p", "--output-format", "stream-json", "--verbose", "--max-turns", "1"]
        args += ["--model", model, "--tools", ""]
        args += ["--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands"]
        args += ["--no-session-persistence", "--system-prompt", SYSTEM, "--json-schema", json.dumps(schema)]
        stdout, stderr, code = run_cli(LABEL, args, prompt, timeout_s, cwd=str(tmp), without_env=API_CREDENTIALS)
        events = _read_events(stdout)
        result = _read_result(events) or {}
        reply = _first_reply(events)
        if reply is None and (code != 0 or result.get("is_error")):
            reason = result.get("result")
            last = (stderr.strip().splitlines() or [""])[-1]
            raise CliError(_failure_message(reason if isinstance(reason, str) else last, code))
        if reply is None and not isinstance(result.get("result"), str):
            raise CliError("The Claude CLI finished without a reply.")
        u = result.get("usage") or {}
        usage = Usage(
            input_tokens=_count(u.get("input_tokens")),
            output_tokens=_count(u.get("output_tokens")),
            cache_read_input_tokens=_count(u.get("cache_read_input_tokens")),
            cache_creation_input_tokens=_count(u.get("cache_creation_input_tokens")),
        )
        # Without a structured reply, the text itself may still be the JSON object; the caller validates it.
        text = json.dumps(reply) if reply is not None else str(result.get("result") or "")
        return text, usage

    return in_thread(run_once)


class ClaudeCliModel(CliModel):
    def __init__(self, config: Config, runner: CliRunner | None = None) -> None:
        runner = runner or create_claude_cli_runner(config.claude_cli_model)
        super().__init__("claude-cli", "claude-cli", LABEL, config.claude_cli_model, runner, config.cli_max_processes)
