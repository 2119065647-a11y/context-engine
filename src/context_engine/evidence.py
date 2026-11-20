"""Sentence-level evidence extraction for ``rag`` mode.

Whole chunks are often longer than the output budget (a 300-token chunk vs a
420-token budget), so pasting them in rank order lets one or two chunks use up
the whole budget. Instead, each evidence chunk is split into sentences, the
sentences are scored against the question, and the budget is shared out
round-robin: first the best sentence of every chunk in rank order, then the
second-best, and so on, until the budget is used up.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .bm25 import bm25_scores
from .text import clip_to_tokens, estimate_tokens

# Split after CJK/ASCII sentence punctuation, on newlines and on HTML line breaks.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[。！？!?；;])|(?<=[.!?])\s+|\n+|<br\s*/?>", re.IGNORECASE)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]\s+|\d{1,3}[.、)）]\s*|[（(]\d{1,3}[)）]\s*)\S")
ELLIPSIS = " … "
CLIP_MARK = "…"
MIN_SENTENCE_TOKENS = 4
# Tables and lists longer than this are split into rows/items so they cannot use up the budget alone.
MAX_BLOCK_TOKENS = 260


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_BREAK_RE.split(text) if part and part.strip()]


def split_units(text: str) -> list[str]:
    """Split text into selectable units: sentences, plus whole Markdown tables and lists.

    Table rows such as ``| A | 75–84.99 |`` and list items such as ``2. 综合分 ≥ 85`` rarely
    contain the question's words on their own; kept together with their header line they
    match the question and stay readable. Blocks longer than ``MAX_BLOCK_TOKENS`` fall back
    to one unit per row/item.
    """
    units: list[str] = []
    block: list[str] = []
    block_kind = ""
    prose: list[str] = []

    def flush_prose() -> None:
        if prose:
            units.extend(split_sentences("\n".join(prose)))
            prose.clear()

    def flush_block() -> None:
        nonlocal block_kind
        if block:
            if len(block) > 1 and estimate_tokens("\n".join(block)) <= MAX_BLOCK_TOKENS:
                units.append("\n".join(block))
            else:
                units.extend(line.strip() for line in block)
            block.clear()
        block_kind = ""

    for raw in re.split(r"\n|<br\s*/?>", text, flags=re.IGNORECASE):
        line = raw.rstrip()
        if not line.strip():
            flush_block()
            flush_prose()
            continue
        kind = "table" if _TABLE_ROW_RE.match(line) else "list" if _LIST_ITEM_RE.match(line) else ""
        if kind and kind == block_kind:
            block.append(line.strip())
            continue
        flush_block()
        if kind:
            # Attach a short lead-in line ("3. 等级分数区间", "S 级必须同时满足") as the block heading.
            heading = prose.pop() if prose and estimate_tokens(prose[-1]) <= 40 else None
            flush_prose()
            block_kind = kind
            block.extend(([heading.strip()] if heading else []) + [line.strip()])
        else:
            prose.append(line)
    flush_block()
    flush_prose()
    return [unit for unit in units if unit.strip()]


@dataclass
class ChunkEvidence:
    sentences: list[str]
    scores: list[float]
    picked: dict[int, str] = field(default_factory=dict)  # sentence index -> (possibly clipped) text

    def ranked_unpicked(self) -> list[int]:
        order = sorted(range(len(self.sentences)), key=lambda i: (-self.scores[i], i))
        return [i for i in order if i not in self.picked]

    def render(self) -> str:
        """Join picked sentences in their original order; mark skipped text with an ellipsis."""
        rendered = ""
        previous = -2
        for index in sorted(self.picked):
            if rendered:
                rendered += ELLIPSIS if index != previous + 1 else _joiner(rendered)
            rendered += self.picked[index]
            previous = index
        return rendered


def _joiner(text: str) -> str:
    # Keep table rows and list items on their own lines; CJK sentences need no space, ASCII ones do.
    if "\n" in text.rsplit(ELLIPSIS, 1)[-1] or text.rstrip().endswith("|"):
        return "\n"
    return "" if text and not text[-1].isascii() else " "


def select_evidence(
    question_terms: set[str],
    chunk_texts: Sequence[str],
    budget_tokens: int,
    term_list: Callable[[str], list[str]],
    *,
    header_tokens: Sequence[int] = (),
) -> list[str]:
    """Return one evidence string per chunk ('' if nothing fit), within ``budget_tokens``.

    ``header_tokens[i]`` is the cost of the label line printed before chunk ``i``; a
    chunk's header is charged when its first sentence is picked.
    """
    chunks: list[ChunkEvidence] = []
    all_sentences: list[list[str]] = []
    seen: set[str] = set()
    for text in chunk_texts:
        sentences: list[str] = []
        duplicate_only = False
        for sentence in split_units(text):
            key = " ".join(sentence.split())
            # Skip sentences already offered by a higher-ranked chunk, and fragments like "( 1.".
            if key in seen:
                duplicate_only = True
                continue
            if estimate_tokens(sentence) < MIN_SENTENCE_TOKENS:
                continue
            seen.add(key)
            sentences.append(sentence)
        if not sentences and not duplicate_only:
            # Very short chunk: keep it whole instead of dropping it.
            sentences = [text.strip()]
            seen.add(" ".join(text.split()))
        all_sentences.append(sentences)
    # Score sentences against the question with BM25 across every candidate sentence,
    # so words common to most sentences count for little.
    flat = [term_list(sentence) for sentences in all_sentences for sentence in sentences]
    flat_scores = bm25_scores(question_terms, flat) if flat else []
    cursor = 0
    for sentences in all_sentences:
        scores = flat_scores[cursor : cursor + len(sentences)]
        cursor += len(sentences)
        chunks.append(ChunkEvidence(sentences=sentences, scores=list(scores)))

    remaining = budget_tokens
    progress = True
    while progress and remaining > 0:
        progress = False
        for position, chunk in enumerate(chunks):
            candidates = chunk.ranked_unpicked()
            if not candidates:
                continue
            first_pick = not chunk.picked
            # After a chunk's first sentence, only add sentences that match the question.
            if not first_pick and chunk.scores[candidates[0]] <= 0:
                continue
            index = candidates[0]
            sentence = chunk.sentences[index]
            cost = estimate_tokens(sentence) + 1
            if first_pick:
                cost += header_tokens[position] if position < len(header_tokens) else 0
            if cost <= remaining:
                chunk.picked[index] = sentence
                remaining -= cost
                progress = True
            elif first_pick and not any(c.picked for c in chunks):
                # Nothing selected yet: clip the single best sentence rather than return nothing.
                room = remaining - (cost - estimate_tokens(sentence))
                if room > 8:
                    chunk.picked[index] = clip_to_tokens(sentence, room - 1).rstrip() + CLIP_MARK
                    remaining = 0
                    break
    return [chunk.render() for chunk in chunks]
