import asyncio
import json
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .config import Config
from .llm import JUDGE_SYSTEM, JudgeInput, JudgeVerdict, ToolCall, TurnRequest, TurnResult, Verdict, judge_prompt
from .schemas import LlmMode, Usage

# A ModelClient that answers through the Codex command-line tool, signed in with a ChatGPT account.
# It exists so the agent loop and the evals can run against a real model on a machine with no Claude
# credentials. Codex has no function-calling interface for callers, so tool use is emulated: each turn
# sends the conversation as text and asks for one JSON object naming the tools to call or the answer.
# Every turn starts a new process, so this is slow (several seconds a turn) and is not a production path.

TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tool_calls", "answer"],
    "properties": {
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "arguments_json"],
                "properties": {"name": {"type": "string"}, "arguments_json": {"type": "string"}},
            },
        },
        "answer": {"type": "string"},
    },
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reasoning", "correctness", "grounded"],
    "properties": {
        "reasoning": {"type": "string"},
        "correctness": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
        "grounded": {"type": "boolean"},
    },
}

PROTOCOL = """You are being called as a function-calling model inside another program. Do not run shell commands, read files or browse; you have no workspace. Reply with exactly one JSON object.

To call tools, list them in "tool_calls" (each with the tool "name" and its arguments as a JSON string in "arguments_json") and leave "answer" empty. You will be called again with the results.
To give the final reply to the employee, put it in "answer" and leave "tool_calls" empty.
Never do both in one reply."""  # noqa: E501

_SAFE_NAME = re.compile(r"[\w.-]+")
logger = logging.getLogger("copilot")


class CodexError(Exception):
    """The Codex CLI could not produce a reply. The message is safe to show in the UI."""


class _Call(BaseModel):
    name: str
    arguments_json: str


class _TurnReply(BaseModel):
    tool_calls: list[_Call]
    answer: str


CodexRunner = Callable[[str, dict[str, Any]], Awaitable[tuple[str, Usage]]]


def create_codex_runner(model: str, effort: str, timeout_s: float = 180) -> CodexRunner:
    """Run `codex exec` once in an empty temporary folder and return its final message and token usage."""
    if not _SAFE_NAME.fullmatch(model) or not _SAFE_NAME.fullmatch(effort):
        raise ValueError("Invalid Codex model or effort name.")

    def run_once(prompt: str, schema: dict[str, Any]) -> tuple[str, Usage]:
        # On Windows npm installs a .cmd shim next to an extensionless script that cannot be started directly.
        executable = shutil.which("codex.cmd") or shutil.which("codex.exe") or shutil.which("codex")
        if not executable:
            raise CodexError("Could not start the Codex CLI: it is not on the PATH.")
        with tempfile.TemporaryDirectory(prefix="copilot-codex-") as tmp:
            schema_file, out_file, work_dir = Path(tmp) / "schema.json", Path(tmp) / "reply.json", Path(tmp) / "empty"
            work_dir.mkdir()
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            # The prompt goes in on stdin, never on the command line.
            args = [executable, "exec", "-m", model, "-c", f"model_reasoning_effort={effort}", "-s", "read-only"]
            args += ["--skip-git-repo-check", "--ephemeral", "--ignore-rules", "--json", "-C", str(work_dir)]
            args += ["--output-schema", str(schema_file), "-o", str(out_file), "-"]
            try:
                done = subprocess.run(  # noqa: S603 - fixed arguments; model and effort are validated above
                    args, input=prompt.encode("utf-8"), capture_output=True, timeout=timeout_s, check=False
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise CodexError(f"The Codex CLI did not complete: {type(error).__name__}.") from error
            if done.returncode != 0 or not out_file.exists():
                last = (done.stderr.decode("utf-8", "replace").strip().splitlines() or [""])[-1]
                logger.error("Codex CLI failed (exit %s): %s", done.returncode, last)
                raise CodexError(f"The Codex CLI exited with code {done.returncode}. Is it signed in?")
            return out_file.read_text(encoding="utf-8"), _read_usage(done.stdout.decode("utf-8", "replace"))

    async def runner(prompt: str, schema: dict[str, Any]) -> tuple[str, Usage]:
        # Run in a worker thread: it blocks for seconds, and Windows event loops differ in subprocess support.
        return await asyncio.to_thread(run_once, prompt, schema)

    return runner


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


def _field(block: Any, name: str) -> Any:
    return block.get(name) if isinstance(block, dict) else getattr(block, name, None)


def render_conversation(request: TurnRequest) -> str:
    """The conversation as plain text. Tool results are labelled with the call they answer."""
    lines: list[str] = []
    for message in request.messages:
        speaker = "EMPLOYEE" if message["role"] == "user" else "ASSISTANT"
        content = message["content"]
        if isinstance(content, str):
            lines.append(f"{speaker}: {content}")
            continue
        for block in content:
            kind = _field(block, "type")
            if kind == "text":
                lines.append(f"{speaker}: {_field(block, 'text')}")
            elif kind == "tool_use":
                arguments = json.dumps(_field(block, "input"), ensure_ascii=False, separators=(",", ":"))
                lines.append(f"ASSISTANT CALLED {_field(block, 'name')} {arguments} (call {_field(block, 'id')})")
            elif kind == "tool_result":
                body = _field(block, "content")
                if not isinstance(body, str):
                    body = "\n".join(str(_field(p, "text") or "") for p in body or [])
                error = " (error)" if _field(block, "is_error") else ""
                lines.append(f"TOOL RESULT{error} for call {_field(block, 'tool_use_id')}:\n{body}")
    tools = [
        f"- {t['name']}: {t.get('description', '')}\n  arguments schema: "
        f"{json.dumps(t.get('input_schema'), ensure_ascii=False, separators=(',', ':'))}"
        for t in request.tools
    ]
    return "\n\n".join(
        [
            PROTOCOL,
            f"<instructions>\n{request.system}\n</instructions>",
            "<tools>\n" + "\n".join(tools) + "\n</tools>",
            "<conversation>\n" + "\n\n".join(lines) + "\n</conversation>",
            "Reply with the JSON object for your next step.",
        ]
    )


class CodexModel:
    mode: LlmMode = "codex"

    def __init__(self, config: Config, runner: CodexRunner | None = None) -> None:
        self.model = f"codex:{config.codex_model}"
        self.judge_name = f"llm-judge:codex:{config.codex_model}"
        self._run = runner or create_codex_runner(config.codex_model, config.codex_effort)
        self._calls = 0

    async def turn(self, request: TurnRequest) -> TurnResult:
        raw, usage = await self._run(render_conversation(request), TURN_SCHEMA)
        try:
            reply = _TurnReply.model_validate_json(raw)
        except ValueError as error:
            raise CodexError("The Codex CLI returned a reply that was not the expected JSON.") from error

        tool_calls: list[ToolCall] = []
        for call in reply.tool_calls:
            try:
                arguments = json.loads(call.arguments_json)
            except ValueError:
                arguments = {}  # The agent loop validates inputs and tells the model what was wrong.
            self._calls += 1
            # An unknown tool name is passed through: the agent loop answers it with an error result.
            tool_calls.append(ToolCall(id=f"codex_{self._calls}", name=call.name[:64], input=arguments))

        if tool_calls:
            content = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tool_calls]
            return TurnResult(content=content, tool_calls=tool_calls, text="", stop_reason="tool_use", usage=usage)
        # The CLI returns the whole reply at once, so the answer arrives as a single piece of text.
        if request.on_text:
            request.on_text(reply.answer)
        return TurnResult(
            content=[{"type": "text", "text": reply.answer}],
            tool_calls=[],
            text=reply.answer,
            stop_reason="end_turn",
            usage=usage,
        )

    async def judge(self, input: JudgeInput) -> JudgeVerdict:
        prompt = "\n\n".join(
            [
                "You are being called as a grading function inside another program. Do not run commands or read "
                "files. Reply with exactly one JSON object.",
                f"<instructions>\n{JUDGE_SYSTEM}\n</instructions>",
                judge_prompt(input),
            ]
        )
        raw, _usage = await self._run(prompt, VERDICT_SCHEMA)
        try:
            verdict = Verdict.model_validate_json(raw)
        except ValueError as error:
            raise CodexError("The Codex CLI returned a verdict that was not the expected JSON.") from error
        return JudgeVerdict(correctness=verdict.correctness, grounded=verdict.grounded, reasoning=verdict.reasoning)
