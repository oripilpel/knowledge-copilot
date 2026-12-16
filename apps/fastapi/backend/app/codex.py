import json
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .cli import SAFE_NAME, CliModel, CliRunner, in_thread, run_cli
from .config import Config
from .errors import CliError
from .schemas import Usage

# ChatGPT through the Codex command-line tool, signed in with a ChatGPT account. See cli.py for how tool
# use is emulated. It exists so the agent loop and the evals can run against a real model on a machine
# with no API credentials.

LABEL = "Codex CLI"
logger = logging.getLogger("copilot")


def _reported_error(events: str) -> str:
    """The CLI reports why a turn failed as an "error" event on stdout; stderr only carries startup warnings."""
    message = ""
    for line in events.splitlines():
        if '"type":"error"' not in line:
            continue
        try:
            message = str(json.loads(line).get("message") or "")
        except (ValueError, AttributeError):
            continue  # Not an event line.
    return message


def _failure_message(reason: str, code: int) -> str:
    """A message that is safe to show: the CLI's own text can hold account details, so only known cases are named."""
    if re.search(r"usage limit|rate limit", reason, re.IGNORECASE):
        return "The ChatGPT account behind the Codex CLI has reached its usage limit. Try again later."
    if re.search(r"sign in|log ?in|unauthor|401", reason, re.IGNORECASE):
        return "The Codex CLI is not signed in. Run `codex login` on the server."
    return f"The Codex CLI failed (exit code {code}). The details are in the server log."


# With one of these set, the CLI would bill the API instead of using the ChatGPT sign-in this mode promises.
API_CREDENTIALS = ("OPENAI_API_KEY", "CODEX_API_KEY")


def create_codex_runner(model: str, effort: str, timeout_s: float = 180) -> CliRunner:
    """Run `codex exec` once in an empty temporary folder and return its final message and token usage."""
    if not SAFE_NAME.fullmatch(model) or not SAFE_NAME.fullmatch(effort):
        raise ValueError("Invalid Codex model or effort name.")

    def run_once(prompt: str, schema: dict[str, Any]) -> tuple[str, Usage]:
        # On Windows npm installs a .cmd shim next to an extensionless script that cannot be started directly.
        executable = shutil.which("codex.cmd") or shutil.which("codex.exe") or shutil.which("codex")
        if not executable:
            raise CliError("Could not start the Codex CLI: it is not on the PATH.")
        with tempfile.TemporaryDirectory(prefix="copilot-codex-", ignore_cleanup_errors=True) as tmp:
            schema_file, out_file, work_dir = Path(tmp) / "schema.json", Path(tmp) / "reply.json", Path(tmp) / "empty"
            work_dir.mkdir()
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            # The prompt goes in on stdin, never on the command line.
            args = [executable, "exec", "-m", model, "-c", f"model_reasoning_effort={effort}", "-s", "read-only"]
            args += ["--skip-git-repo-check", "--ephemeral", "--ignore-rules", "--json", "-C", str(work_dir)]
            args += ["--output-schema", str(schema_file), "-o", str(out_file), "-"]
            stdout, stderr, code = run_cli(LABEL, args, prompt, timeout_s, without_env=API_CREDENTIALS)
            if code != 0:
                reason = _reported_error(stdout)
                logger.error(
                    "Codex CLI failed (exit %s): %s", code, reason or (stderr.strip().splitlines() or [""])[-1]
                )
                raise CliError(_failure_message(reason, code))
            if not out_file.exists():
                raise CliError("The Codex CLI finished without writing a reply.")
            return out_file.read_text(encoding="utf-8"), _read_usage(stdout)

    return in_thread(run_once)


def _read_usage(events: str) -> Usage:
    usage = Usage()
    for line in events.splitlines():
        if '"turn.completed"' not in line:
            continue
        try:
            u = json.loads(line).get("usage") or {}
        except ValueError:
            continue  # A malformed event line only loses token counts.
        cached = int(u.get("cached_input_tokens") or 0)
        usage.input_tokens += int(u.get("input_tokens") or 0) - cached
        usage.cache_read_input_tokens += cached
        usage.output_tokens += int(u.get("output_tokens") or 0)
    return usage


class CodexModel(CliModel):
    def __init__(self, config: Config, runner: CliRunner | None = None) -> None:
        runner = runner or create_codex_runner(config.codex_model, config.codex_effort)
        super().__init__("codex", "codex", LABEL, config.codex_model, runner, config.cli_max_processes)
