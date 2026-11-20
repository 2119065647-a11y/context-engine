"""Evaluate rag mode on C-MTEB T2Reranking (Chinese queries with human-labelled passages).

Downloads the first N rows of the dev split from the Hugging Face datasets server
(cached next to this script, not committed), then for each query shuffles its labelled
passages with a fixed seed, keeps the first K, and runs them through
``compress_from_inputs``. No retriever scores are supplied: the dataset has none, so this
measures context-engine's own ranking and evidence selection only.

Usage:
    python benchmarks/eval_t2reranking.py --chunks 10 --budget medium
    python benchmarks/eval_t2reranking.py --chunks 10 --budget medium --scoring '{"term_weighting": "count"}'

Metrics:
    first_evidence_relevant   share of queries whose first listed evidence chunk is relevant
    relevant_in_output        share of relevant chunks with at least one full sentence in llm_ready_context
    queries_with_relevant     share of queries whose output contains any relevant evidence
    input_order_p_at_1        share of queries whose first input chunk is relevant (no re-ranking)
    raw_tokens / output_tokens  median estimated tokens of the chunks joined as-is vs. the output
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

from context_engine.api import compress_from_inputs
from context_engine.budget import estimate_tokens

DATASET_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=C-MTEB/T2Reranking"
    "&config=default&split=dev&offset={offset}&length={length}"
)
CACHE = Path(__file__).parent / ".cache"
SENTENCE_RE = re.compile(r"(?<=[。！？!?；;])|\n+|<br\s*/?>", re.IGNORECASE)
EVIDENCE_HEADER_RE = re.compile(r"^- (?:HIGH|SUPPORT) \| (c\d+)[^\n]*\n", re.MULTILINE)


def load_rows(count: int) -> list[dict]:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"t2reranking_dev_{count}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for offset in range(0, count, 100):
        url = DATASET_URL.format(offset=offset, length=min(100, count - offset))
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    rows += [item["row"] for item in json.load(response)["rows"]]
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(3)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_RE.split(text) if part and len(part.strip()) >= 6]


def evaluate(rows: list[dict], chunks: int, budget: str, scoring: dict | None) -> dict:
    queries = relevant_total = relevant_shown = first_relevant = with_relevant = input_first = 0
    raw_tokens: list[int] = []
    output_tokens: list[int] = []
    for index, row in enumerate(rows):
        labelled = [(text, 1) for text in row["positive"] if text.strip()]
        labelled += [(text, 0) for text in row["negative"] if text.strip()]
        random.Random(index).shuffle(labelled)
        labelled = labelled[:chunks]
        if not any(label for _, label in labelled) or all(label for _, label in labelled):
            continue
        queries += 1
        texts = {f"c{j}": text for j, (text, _) in enumerate(labelled)}
        labels = {f"c{j}": label for j, (_, label) in enumerate(labelled)}
        payload: dict = {"question": row["query"], "chunks": [{"content": t, "source": s} for s, t in texts.items()]}
        if scoring:
            payload["scoring"] = scoring
        result = compress_from_inputs(mode="rag", budget=budget, payload=payload)
        context = result["llm_ready_context"]

        raw_tokens.append(estimate_tokens("\n\n".join(texts.values())))
        output_tokens.append(estimate_tokens(context))
        input_first += labels["c0"]

        evidence = context.split("[LOWER SIGNAL EVIDENCE]")[0]
        parts = EVIDENCE_HEADER_RE.split(evidence)
        shown = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
        if shown:
            first_relevant += labels[next(iter(shown))]
        any_relevant = False
        for source, label in labels.items():
            if not label:
                continue
            relevant_total += 1
            block = shown.get(source, "")
            if block and any(sentence in block for sentence in sentences(texts[source])):
                relevant_shown += 1
                any_relevant = True
        with_relevant += any_relevant

    return {
        "chunks": chunks,
        "budget": budget,
        "scoring": scoring,
        "queries": queries,
        "first_evidence_relevant": round(first_relevant / queries, 3),
        "relevant_in_output": round(relevant_shown / relevant_total, 3),
        "queries_with_relevant": round(with_relevant / queries, 3),
        "input_order_p_at_1": round(input_first / queries, 3),
        "raw_tokens_median": statistics.median(raw_tokens),
        "output_tokens_median": statistics.median(output_tokens),
        "token_reduction": round(1 - sum(output_tokens) / sum(raw_tokens), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=600, help="Dev rows to download (default 600).")
    parser.add_argument("--chunks", type=int, default=10, help="Passages per query (default 10, max 64).")
    parser.add_argument("--budget", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--scoring", type=json.loads, default=None, help="JSON object passed as payload.scoring.")
    args = parser.parse_args()
    print(json.dumps(evaluate(load_rows(args.rows), min(args.chunks, 64), args.budget, args.scoring), ensure_ascii=False))


if __name__ == "__main__":
    main()
