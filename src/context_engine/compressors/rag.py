from __future__ import annotations

from typing import Any

from ..bm25 import bm25_scores
from ..budget import (
    estimate_tokens,
    resolve_input_budget,
    resolve_output_budget,
    trim_ranked_items,
    trim_text_to_budget,
)
from ..schemas import CompressionRequest, CompressionResult, ContextItem, RagScoringConfig, SourceType
from ..evidence import select_evidence
from ..text import count_term_hits, extract_term_list
from ._config import load_scoring_config


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "how",
    "into",
    "its",
    "that",
    "the",
    "their",
    "this",
    "was",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
    "users",
}


def _term_list(text: str) -> list[str]:
    return extract_term_list(text, min_ascii_len=3, stopwords=STOPWORDS)


def _keywords(text: str) -> set[str]:
    return set(_term_list(text))


def _retrieval_score(item: ContextItem) -> float | None:
    raw = item.metadata.get("score")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _lexical_scores(items: list[ContextItem], question_terms: set[str], config: RagScoringConfig) -> list[float]:
    term_lists = [_term_list(item.content) for item in items]
    if config.term_weighting == "count":
        return [float(len(set(terms) & question_terms)) for terms in term_lists]
    return bm25_scores(question_terms, term_lists, k1=config.bm25_k1, b=config.bm25_b)


def _score_chunk(
    item: ContextItem,
    question_terms: set[str],
    lexical_score: float,
    config: RagScoringConfig,
) -> tuple[float, int, int]:
    overlap = len(_keywords(item.content) & question_terms)
    source_score = _retrieval_score(item) or 0.0
    boost_hits = count_term_hits(item.content, config.boost_terms)
    penalty_hits = count_term_hits(item.content, config.penalty_terms)
    total = (
        lexical_score * config.overlap_weight
        + source_score * config.retrieval_weight
        + item.priority * config.priority_weight
        + boost_hits * config.boost_weight
        - penalty_hits * config.penalty_weight
    )
    return total, overlap, penalty_hits


def _label_for_item(item: ContextItem) -> str:
    source = item.metadata.get("source") or item.metadata.get("path") or "unknown-source"
    score = item.metadata.get("score")
    if score is None:
        return str(source)
    return f"{source} (score={score})"


Row = tuple[float, int, int, ContextItem]


def _chunk_evidence(high: list[Row], support: list[Row], low: list[Row]) -> tuple[list[str], list[str]]:
    """Original layout: up to 3 HIGH + 2 SUPPORT whole chunks, then up to 3 LOW whole chunks."""
    evidence_lines: list[str] = []
    for bucket_name, bucket in (("HIGH", high[:3]), ("SUPPORT", support[:2])):
        for _, overlap, _, item in bucket:
            evidence_lines.append(f"- {bucket_name} | {_label_for_item(item)} | overlap={overlap}")
            evidence_lines.append(item.content.strip())
    lower_lines: list[str] = []
    for _, overlap, _, item in low[:3]:
        lower_lines.append(f"- {_label_for_item(item)} | overlap={overlap}")
        lower_lines.append(item.content.strip())
    return evidence_lines, lower_lines


def _fixed_sections(question: str, low_lines: list[str]) -> str:
    return "\n".join(["[QUESTION]", question, "", "[HIGH SIGNAL EVIDENCE]", "", "[LOWER SIGNAL EVIDENCE]", *low_lines])


def _sentence_evidence(
    question: str,
    question_terms: set[str],
    high: list[Row],
    support: list[Row],
    low: list[Row],
    output_budget: int,
    config: RagScoringConfig,
) -> tuple[list[str], list[str], int]:
    """Share the output budget across evidence chunks by their most relevant sentences.

    LOW chunks are listed by label only, so they no longer use up the budget.
    """
    tagged = [("HIGH", row) for row in high] + [("SUPPORT", row) for row in support]
    tagged = tagged[: config.max_evidence_chunks]
    headers = [f"- {name} | {_label_for_item(row[3])} | overlap={row[1]}" for name, row in tagged]
    low_lines = [f"- {_label_for_item(item)} | overlap={overlap}" for _, overlap, _, item in low]
    # Reserve room for the fixed sections; drop LOW labels if they would crowd out evidence.
    while low_lines and estimate_tokens(_fixed_sections(question, low_lines)) > output_budget // 4:
        low_lines.pop()
    available = output_budget - estimate_tokens(_fixed_sections(question, low_lines)) - 2
    picked = select_evidence(
        question_terms,
        [row[3].content for _, row in tagged],
        max(available, 0),
        _term_list,
        header_tokens=[estimate_tokens(header) + 1 for header in headers],
    )
    evidence_lines: list[str] = []
    used = 0
    for header, text in zip(headers, picked):
        if text:
            evidence_lines.extend([header, text])
            used += 1
    return evidence_lines, low_lines, used


def _edge_order(evidence_lines: list[str]) -> list[str]:
    """Reorder (header, text) evidence pairs: best first, second best last, weaker ones in the middle."""
    pairs = [evidence_lines[i : i + 2] for i in range(0, len(evidence_lines), 2)]
    front = pairs[0::2]
    back = pairs[1::2][::-1]
    return [line for pair in front + back for line in pair]


def compress_rag(
    request: CompressionRequest,
    items: list[ContextItem],
    pipeline_stats: dict[str, Any],
) -> CompressionResult:
    question = str(request.metadata.get("question", "")).strip() or "No question provided."
    question_terms = _keywords(question)
    config = load_scoring_config(RagScoringConfig, request.metadata.get("scoring"))

    lexical_scores = _lexical_scores(items, question_terms, config)

    ranked: list[tuple[float, int, int, ContextItem]] = []
    for item, lexical_score in zip(items, lexical_scores):
        score, overlap, negative_count = _score_chunk(item, question_terms, lexical_score, config)
        ranked.append((score, overlap, negative_count, item))

    ranked.sort(key=lambda row: (row[0], row[1], -row[2], row[3].priority), reverse=True)

    # Apply the input budget to the ranked list so the least relevant chunks are the ones dropped.
    kept_items, budget_dropped = trim_ranked_items([row[3] for row in ranked], resolve_input_budget(request.budget))
    kept_ids = {id(item) for item in kept_items}
    ranked = [row for row in ranked if id(row[3]) in kept_ids]

    high_signal: list[tuple[float, int, int, ContextItem]] = []
    supportive_signal: list[tuple[float, int, int, ContextItem]] = []
    low_signal: list[tuple[float, int, int, ContextItem]] = []
    for index, row in enumerate(ranked):
        score, overlap, negative_count, item = row
        retrieval_score = _retrieval_score(item)
        source_score = retrieval_score or 0.0
        if negative_count >= 2 and source_score < 0.7:
            low_signal.append(row)
        elif retrieval_score is not None and retrieval_score < config.min_retrieval_score:
            low_signal.append(row)
        elif overlap >= 2 or score >= 4.0:
            high_signal.append(row)
        elif (overlap > 0 and negative_count == 0) or source_score >= 0.82 or (index == 0 and negative_count == 0):
            supportive_signal.append(row)
        else:
            low_signal.append(row)

    top_sources = [_label_for_item(item) for _, _, _, item in (high_signal + supportive_signal)[:3]]
    output_budget = resolve_output_budget(request.budget)
    if config.evidence == "sentences":
        evidence_lines, lower_signal_lines, evidence_chunks = _sentence_evidence(
            question, question_terms, high_signal, supportive_signal, low_signal, output_budget, config
        )
    else:
        evidence_lines, lower_signal_lines = _chunk_evidence(high_signal, supportive_signal, low_signal)
        evidence_chunks = min(len(high_signal), 3) + min(len(supportive_signal), 2)

    if config.evidence_order == "edges":
        evidence_lines = _edge_order(evidence_lines)

    selected_count = len(high_signal) + len(supportive_signal)
    summary = (
        f"Selected {selected_count} useful chunks out of {len(items)} retrieved chunks "
        f"for question '{question}'."
    )
    key_facts = [
        f"Question: {question}",
        f"Retrieved chunks: {len(items)}",
        f"High-signal chunks: {len(high_signal)}",
        f"Supportive chunks: {len(supportive_signal)}",
        f"Top sources: {', '.join(top_sources) if top_sources else 'none'}",
    ]
    dropped_noise = [f"Low-signal chunk: {_label_for_item(item)}" for _, _, _, item in low_signal]
    dropped_noise.extend(f"Over input budget: {_label_for_item(item)}" for item in budget_dropped)

    sections = [
        "[QUESTION]",
        question,
        "",
        "[HIGH SIGNAL EVIDENCE]",
        *evidence_lines,
    ]
    if lower_signal_lines:
        sections.extend(["", "[LOWER SIGNAL EVIDENCE]", *lower_signal_lines])

    llm_ready_context = trim_text_to_budget("\n".join(sections), output_budget)

    stats = dict(pipeline_stats)
    stats.update(
        {
            "budget_dropped_items": stats.get("budget_dropped_items", 0) + len(budget_dropped),
            "estimated_input_tokens": sum(item.token_estimate or 0 for item in kept_items),
            "question_terms": len(question_terms),
            "high_signal_chunks": len(high_signal),
            "supportive_chunks": len(supportive_signal),
            "low_signal_chunks": len(low_signal),
            "term_weighting": config.term_weighting,
            "evidence_mode": config.evidence,
            "evidence_order": config.evidence_order,
            "evidence_chunks": evidence_chunks,
            "boost_terms": len(config.boost_terms),
            "penalty_terms": len(config.penalty_terms),
        }
    )

    return CompressionResult(
        mode=SourceType.RAG,
        summary=summary,
        key_facts=key_facts,
        dropped_noise=dropped_noise,
        llm_ready_context=llm_ready_context,
        normalized_items=[item for item in items if id(item) in kept_ids],
        stats=stats,
    )