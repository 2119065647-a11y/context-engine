from __future__ import annotations

from typing import Any

from ..budget import resolve_input_budget, resolve_output_budget, trim_ranked_items, trim_text_to_budget
from ..schemas import CodeScoringConfig, CompressionRequest, CompressionResult, ContextItem, SourceType
from ..text import extract_terms
from ._config import load_scoring_config


def _keywords(text: str) -> set[str]:
    return extract_terms(text, min_ascii_len=3)


def _path_matches(path: str, terms: list[str]) -> bool:
    lowered = path.lower()
    return any(term.strip().lower() in lowered for term in terms if term.strip())


def _score_item(
    item: ContextItem,
    issue_terms: set[str],
    failure_terms: set[str],
    config: CodeScoringConfig,
) -> tuple[float, int]:
    content_terms = _keywords(item.content)
    path_text = str(item.metadata.get("path", ""))
    symbol_text = str(item.metadata.get("symbol", ""))
    meta_terms = _keywords(path_text + " " + symbol_text)
    overlap = len((content_terms | meta_terms) & issue_terms)
    failure_overlap = len((content_terms | meta_terms) & failure_terms)
    path_bonus = config.hot_path_weight if _path_matches(path_text, config.hot_path_terms) else 0.0
    raise_bonus = 1.5 if "raise " in item.content or "throw " in item.content else 0.0
    assert_bonus = 1.0 if "assert " in item.content else 0.0
    low_signal_penalty = config.cold_path_weight if _path_matches(path_text, config.cold_path_terms) else 0.0
    total = (overlap * 2.5) + (failure_overlap * 1.7) + (item.priority * 0.2) + path_bonus + raise_bonus + assert_bonus - low_signal_penalty
    return total, overlap + failure_overlap


def _item_label(item: ContextItem) -> str:
    path = item.metadata.get("path") or "unknown-path"
    symbol = item.metadata.get("symbol")
    if symbol:
        return f"{path}::{symbol}"
    return str(path)


def compress_code(
    request: CompressionRequest,
    items: list[ContextItem],
    pipeline_stats: dict[str, Any],
) -> CompressionResult:
    issue = str(request.metadata.get("issue", "")).strip() or "No issue description provided."
    test_output = str(request.metadata.get("test_output", "")).strip()
    issue_terms = _keywords(issue)
    failure_terms = _keywords(test_output)
    config = load_scoring_config(CodeScoringConfig, request.metadata.get("scoring"))

    ranked: list[tuple[float, int, ContextItem]] = []
    for item in items:
        score, overlap = _score_item(item, issue_terms, failure_terms, config)
        ranked.append((score, overlap, item))

    ranked.sort(key=lambda row: (row[0], row[1], row[2].priority), reverse=True)

    # Apply the input budget to the ranked list so the least relevant files are the ones dropped.
    kept_items, budget_dropped = trim_ranked_items([row[2] for row in ranked], resolve_input_budget(request.budget))
    kept_ids = {id(item) for item in kept_items}
    ranked = [row for row in ranked if id(row[2]) in kept_ids]
    hot_items = ranked[: min(2, len(ranked))]
    supporting_items = ranked[min(2, len(ranked)) : min(3, len(ranked))]
    cold_items = ranked[min(3, len(ranked)) :]

    summary_target = _item_label(hot_items[0][2]) if hot_items else "no file context"
    summary = (
        f"Ranked {len(items)} code context items for issue '{issue}'. "
        f"Most likely hotspot is {summary_target}."
    )
    key_facts = [
        f"Issue: {issue}",
        f"Context files: {len(items)}",
        f"Likely hotspot: {summary_target}",
        f"Supporting files: {len(supporting_items)}",
    ]
    if test_output:
        key_facts.append(f"Failure signal captured: {test_output.splitlines()[0]}")

    dropped_noise = [f"Lower-priority context: {_item_label(item)}" for _, _, item in cold_items]
    dropped_noise.extend(f"Over input budget: {_item_label(item)}" for item in budget_dropped)

    context_lines = [
        "[ISSUE]",
        issue,
    ]
    if test_output:
        context_lines.extend(["", "[TEST OUTPUT]", test_output])

    context_lines.extend(["", "[LIKELY HOTSPOT FILES]"])
    for score, overlap, item in hot_items:
        context_lines.append(f"- {_item_label(item)} | score={score:.2f} | overlap={overlap}")

    if supporting_items:
        context_lines.extend(["", "[SUPPORTING FILES]"])
        for score, overlap, item in supporting_items:
            context_lines.append(f"- {_item_label(item)} | score={score:.2f} | overlap={overlap}")

    context_lines.extend(["", "[MINIMAL FIX CONTEXT]"])
    for _, _, item in hot_items + supporting_items:
        context_lines.append(f"## {_item_label(item)}")
        context_lines.append(item.content.strip())

    llm_ready_context = trim_text_to_budget("\n".join(context_lines), resolve_output_budget(request.budget))

    stats = dict(pipeline_stats)
    stats.update(
        {
            "budget_dropped_items": stats.get("budget_dropped_items", 0) + len(budget_dropped),
            "estimated_input_tokens": sum(item.token_estimate or 0 for item in kept_items),
            "hot_items": len(hot_items),
            "supporting_items": len(supporting_items),
            "cold_items": len(cold_items),
            "has_test_output": bool(test_output),
        }
    )

    return CompressionResult(
        mode=SourceType.CODE,
        summary=summary,
        key_facts=key_facts,
        dropped_noise=dropped_noise,
        llm_ready_context=llm_ready_context,
        normalized_items=[item for item in items if id(item) in kept_ids],
        stats=stats,
    )