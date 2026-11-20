from __future__ import annotations

from .schemas import BudgetConfig, BudgetPreset, ContextItem
from .text import clip_to_tokens, estimate_tokens

__all__ = [
    "estimate_tokens",
    "resolve_input_budget",
    "resolve_output_budget",
    "sort_and_trim_items",
    "trim_ranked_items",
    "trim_text_to_budget",
]


PRESET_OUTPUT_TOKENS: dict[BudgetPreset, int] = {
    BudgetPreset.SMALL: 220,
    BudgetPreset.MEDIUM: 420,
    BudgetPreset.LARGE: 800,
}

# Input budget = how much ranked material the compressor reads; the output budget bounds what it emits.
# Sentence-level evidence makes reading more material cheap (a few ms), so these are ~2x the output-era values.
PRESET_INPUT_TOKENS: dict[BudgetPreset, int] = {
    BudgetPreset.SMALL: 2000,
    BudgetPreset.MEDIUM: 4400,
    BudgetPreset.LARGE: 8000,
}


def resolve_input_budget(budget: BudgetConfig) -> int:
    if budget.max_input_tokens is not None:
        return budget.max_input_tokens
    return PRESET_INPUT_TOKENS[budget.preset]


def resolve_output_budget(budget: BudgetConfig) -> int:
    if budget.max_output_tokens is not None:
        return budget.max_output_tokens
    return PRESET_OUTPUT_TOKENS[budget.preset]


def sort_and_trim_items(items: list[ContextItem], max_tokens: int) -> tuple[list[ContextItem], list[ContextItem]]:
    annotated = list(enumerate(items))
    ordered = sorted(
        annotated,
        key=lambda pair: (-pair[1].priority, pair[0]),
    )
    kept: list[tuple[int, ContextItem]] = []
    dropped: list[ContextItem] = []
    total = 0

    for index, item in ordered:
        size = item.token_estimate or estimate_tokens(item.content)
        if kept and total + size > max_tokens:
            dropped.append(item)
            continue
        total += size
        kept.append((index, item))

    kept.sort(key=lambda pair: pair[0])
    return [item for _, item in kept], dropped


def trim_ranked_items(items: list[ContextItem], max_tokens: int) -> tuple[list[ContextItem], list[ContextItem]]:
    """Keep items in the given (best-first) order until ``max_tokens`` is used up.

    The first item is always kept. Items that do not fit are skipped, so a later,
    shorter item may still be kept. Both lists keep the input order.
    """
    kept: list[ContextItem] = []
    dropped: list[ContextItem] = []
    total = 0
    for item in items:
        size = item.token_estimate or estimate_tokens(item.content)
        if kept and total + size > max_tokens:
            dropped.append(item)
            continue
        total += size
        kept.append(item)
    return kept, dropped


TRUNCATION_MARKER = "\n...[truncated to fit budget]"


def trim_text_to_budget(text: str, max_tokens: int) -> str:
    """Clip ``text`` so the result, including the truncation marker, fits ``max_tokens``."""
    if estimate_tokens(text) <= max_tokens:
        return text
    room = max(max_tokens - estimate_tokens(TRUNCATION_MARKER), 0)
    clipped = clip_to_tokens(text, room).rstrip()
    # Rounding in estimate_tokens can still push the joined text one token over; shrink until it fits.
    while clipped and estimate_tokens(clipped + TRUNCATION_MARKER) > max_tokens:
        clipped = clipped[:-1].rstrip()
    return clipped + TRUNCATION_MARKER
