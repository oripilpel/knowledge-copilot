import logging
import re

import anthropic

from .documents import ValidationError

logger = logging.getLogger("copilot")


class CliError(Exception):
    """A command-line model tool (cli.py) could not produce a reply. The message is safe to show in the UI."""


class HttpError(Exception):
    """A request refused before it reaches the app logic: wrong origin, wrong type or too large."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


_OFFLINE_HINT = "Set ANTHROPIC_API_KEY, or start the server with LLM_MODE=mock to run offline."
_CREDENTIALS = re.compile(r"api[_ ]?key|auth(entication)?[_ ]?token|credentials", re.IGNORECASE)


def describe_error(error: BaseException) -> tuple[int, str]:
    """Map an error to a status and a message that is safe and useful to show in the UI."""
    if isinstance(error, ValidationError):
        return 400, str(error)
    if isinstance(error, HttpError):
        return error.status, str(error)
    if isinstance(error, CliError):
        return 502, str(error)
    if isinstance(error, anthropic.AuthenticationError):
        return 502, f"Claude rejected the credentials. {_OFFLINE_HINT}"
    if isinstance(error, anthropic.RateLimitError):
        return 502, "Claude is rate limiting requests. Try again in a moment."
    if isinstance(error, anthropic.APIStatusError):
        # The provider's own message can echo parts of the request, so only the status goes to the client.
        logger.error("Claude API error", exc_info=error)
        return 502, f"The Claude API returned an error (status {error.status_code}). The details are in the server log."
    if isinstance(error, anthropic.APIConnectionError):
        return 502, "Could not reach the Claude API. Check the network connection."
    if isinstance(error, anthropic.APIError):
        logger.error("Claude API error", exc_info=error)
        return 502, "The Claude API returned an error. The details are in the server log."
    # With nothing configured the SDK raises CredentialsError or, on the first request, a plain TypeError
    # ("Could not resolve authentication method. Expected one of api_key, auth_token, ...").
    if isinstance(error, anthropic.CredentialsError) or _CREDENTIALS.search(str(error)):
        return 502, f"No Claude credentials found. {_OFFLINE_HINT}"
    # Anything unrecognised may carry file paths or SQL, so the detail goes to the server log, not the client.
    logger.error("Unhandled server error", exc_info=error)
    return 500, "Something went wrong on the server. The details are in the server log."
