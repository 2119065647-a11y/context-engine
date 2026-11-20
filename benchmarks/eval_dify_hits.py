"""Compare context-engine against pasting Dify retrieval results directly, on your own knowledge base.

Inputs (JSON files you produce from your own Dify; they are not committed):

* ``--hits``: a list of ``{"q": question, "records": [{"content", "score", "doc", "pos"}, ...]}``,
  one entry per question, with records in the order Dify's hit-testing returned them
  (``POST /console/api/datasets/<id>/hit-testing`` -> ``records[].segment``).
* ``--questions``: a list of ``{"q": question, "keys": [answer phrase, ...]}``. Each key must be a
  verbatim phrase from the knowledge base that answers the question.

A setup "answers" a question when one of its key phrases (whitespace ignored) appears in the text
it would hand to the model. Every setup gets the same Dify records and the same token budget:

* ``context-engine``: ``llm_ready_context`` evidence (before the low-signal list).
* ``dify_concat``: Dify records pasted in Dify's order, cut at the budget.
* ``dify_whole``: whole Dify records in order while they fit.

Usage:
    python benchmarks/eval_dify_hits.py --hits hits.json --questions questions.json --budget medium
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from context_engine.api import compress_from_inputs
from context_engine.budget import PRESET_OUTPUT_TOKENS, clip_to_tokens, estimate_tokens
from context_engine.schemas import BudgetPreset


def _flat(text: str) -> str:
    return "".join(text.split())


def _answers(text: str, keys: list[str]) -> bool:
    flat = _flat(text)
    return any(_flat(key) in flat for key in keys)


def _dify_concat(records: list[dict], budget: int) -> str:
    return clip_to_tokens("\n\n".join(r["content"].strip() for r in records), budget)


def _dify_whole(records: list[dict], budget: int) -> str:
    kept: list[str] = []
    used = 0
    for record in records:
        cost = estimate_tokens(record["content"]) + 1
        if kept and used + cost > budget:
            break
        kept.append(record["content"].strip())
        used += cost
    return "\n\n".join(kept)


def evaluate(hits: list[dict], keys_by_question: dict[str, list[str]], budget: str, with_scores: bool) -> dict:
    tokens = PRESET_OUTPUT_TOKENS[BudgetPreset(budget)]
    rows = []
    for hit in hits:
        keys = keys_by_question[hit["q"]]
        records = hit["records"]
        chunks = []
        for record in records:
            chunk = {"content": record["content"], "source": f"{record.get('doc', '?')}#{record.get('pos', '?')}"}
            if with_scores and record.get("score") is not None:
                chunk["score"] = round(float(record["score"]), 4)
            chunks.append(chunk)
        result = compress_from_inputs(mode="rag", budget=budget, payload={"question": hit["q"], "chunks": chunks})
        context = result["llm_ready_context"]
        rows.append(
            {
                "q": hit["q"],
                "retrievable": any(_answers(r["content"], keys) for r in records),
                "context_engine": _answers(context.split("[LOWER SIGNAL EVIDENCE]")[0], keys),
                "dify_concat": _answers(_dify_concat(records, tokens), keys),
                "dify_whole": _answers(_dify_whole(records, tokens), keys),
                "raw_tokens": estimate_tokens("\n\n".join(r["content"] for r in records)),
                "output_tokens": estimate_tokens(context),
            }
        )
    count = lambda key: sum(row[key] for row in rows)  # noqa: E731
    return {
        "budget": budget,
        "output_budget_tokens": tokens,
        "retriever_scores": with_scores,
        "questions": len(rows),
        "answer_in_retrieval": count("retrievable"),
        "answered_context_engine": count("context_engine"),
        "answered_dify_concat": count("dify_concat"),
        "answered_dify_whole": count("dify_whole"),
        "raw_tokens_median": statistics.median(row["raw_tokens"] for row in rows),
        "output_tokens_median": statistics.median(row["output_tokens"] for row in rows),
        "over_budget": sum(row["output_tokens"] > tokens for row in rows),
        "per_question": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--budget", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--no-scores", action="store_true", help="Do not pass Dify's scores to context-engine.")
    parser.add_argument("--per-question", action="store_true", help="Include per-question results.")
    args = parser.parse_args()

    hits = json.loads(args.hits.read_text(encoding="utf-8"))
    questions = {item["q"]: item["keys"] for item in json.loads(args.questions.read_text(encoding="utf-8"))}
    summary = evaluate(hits, questions, args.budget, with_scores=not args.no_scores)
    if not args.per_question:
        summary.pop("per_question")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
