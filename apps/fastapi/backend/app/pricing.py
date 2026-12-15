import math
from dataclasses import dataclass

from .schemas import Usage


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


# USD per million tokens. Cache writes use the 5-minute rate (1.25x input).
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4, output=20, cache_read=0.2, cache_write=5),
    "claude-sonnet-5-5": Price(input=2, output=10, cache_read=0.1, cache_write=2.5),
    "claude-haiku-5-5": Price(input=0.1, output=0.5, cache_read=0.01, cache_write=0.125),
    "claude-fable-5-2": Price(input=8, output=40, cache_read=0.2, cache_write=10),
}


def round_half_up(value: float) -> int:
    """JavaScript's Math.round. Python's round() rounds halves to even, which would drift from the TS backend."""
    return math.floor(value + 0.5)


def add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cache_read_input_tokens=a.cache_read_input_tokens + b.cache_read_input_tokens,
        cache_creation_input_tokens=a.cache_creation_input_tokens + b.cache_creation_input_tokens,
    )


def cost_usd(model: str, usage: Usage) -> float:
    """Cost of a run. Unknown models (and the mock model) cost 0 rather than a guess."""
    price = PRICES.get(model)
    if price is None:
        return 0
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_input_tokens * price.cache_read
        + usage.cache_creation_input_tokens * price.cache_write
    )
    return round_half_up(total / 1_000_000 * 1e6) / 1e6
