"""End-to-end answer accuracy: does compressing / re-ordering the context change the final answer?

For each sampled C-MTEB T2Reranking query, an LLM answers from five kinds of context and a
second LLM call judges the answer against the human-labelled relevant passages.

    raw            the 10 shuffled passages joined as-is (no context-engine)
    ranked_medium  context-engine rag, evidence_order=ranked, budget=medium
    edges_medium   context-engine rag, evidence_order=edges,  budget=medium
    ranked_large   context-engine rag, evidence_order=ranked, budget=large
    edges_large    context-engine rag, evidence_order=edges,  budget=large

Needs a DeepSeek key (``DEEPSEEK_API_KEY`` in the environment or in --env-file). Every model
call is cached in --cache, so an interrupted run resumes and a repeat costs nothing.

    python benchmarks/eval_answer_accuracy.py --n 100 --env-file path/to/.env

Caveat: the judge is an LLM, not a human, and T2Reranking has no gold answers, only relevant
passages. Treat absolute numbers as indicative; compare groups on the same questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from context_engine.api import compress_from_inputs
from context_engine.budget import estimate_tokens

from eval_t2reranking import load_rows

API_URL = "https://api.deepseek.com/chat/completions"
GROUPS = ["raw", "ranked_medium", "edges_medium", "ranked_large", "edges_large"]
HERE = Path(__file__).parent
_lock = threading.Lock()
_usage = {"prompt": 0, "completion": 0, "calls": 0, "cache_hits": 0}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # api.deepseek.com is reachable directly


def load_key(env_file: str | None) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key and env_file:
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if line.startswith("DEEPSEEK_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not found (set it in the environment or pass --env-file).")
    return key


class Cache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.data[row["k"]] = row["v"]

    def put(self, key: str, value: str) -> None:
        with _lock:
            self.data[key] = value
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def chat(key: str, cache: Cache, model: str, system: str, user: str, max_tokens: int) -> str:
    cache_key = hashlib.sha256(json.dumps([model, system, user, max_tokens], ensure_ascii=False).encode()).hexdigest()
    if cache_key in cache.data:
        with _lock:
            _usage["cache_hits"] += 1
        return cache.data[cache_key]
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
    ).encode()
    for attempt in range(6):
        request = urllib.request.Request(
            API_URL, data=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        )
        try:
            with _OPENER.open(request, timeout=120) as response:
                payload = json.load(response)
            text = payload["choices"][0]["message"]["content"].strip()
            with _lock:
                _usage["prompt"] += payload["usage"]["prompt_tokens"]
                _usage["completion"] += payload["usage"]["completion_tokens"]
                _usage["calls"] += 1
            cache.put(cache_key, text)
            return text
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 402, 403):
                raise SystemExit(f"DeepSeek API rejected the request: HTTP {exc.code} (check key / balance).")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("DeepSeek API failed after retries")


ANSWER_SYSTEM = "你是问答助手。只根据用户提供的【资料】回答问题，回答要简洁完整。资料不足以回答时，直接说「资料中没有答案」。"
JUDGE_SYSTEM = (
    "你是严格的评分员。给你问题、参考资料（人工标注的相关内容）和一个待评答案。"
    "若待评答案对问题给出了与参考资料一致、实质有用的回答，输出 CORRECT；"
    "若答案说资料中没有答案、答非所问、或与参考资料矛盾，输出 INCORRECT。只输出一个单词。"
)


def build_contexts(row: dict, index: int, chunks: int) -> tuple[dict[str, str], list[str]] | None:
    labelled = [(t, 1) for t in row["positive"] if t.strip()] + [(t, 0) for t in row["negative"] if t.strip()]
    random.Random(index).shuffle(labelled)
    labelled = labelled[:chunks]
    if not any(label for _, label in labelled) or all(label for _, label in labelled):
        return None
    payload = {"question": row["query"], "chunks": [{"content": t, "source": f"c{j}"} for j, (t, _) in enumerate(labelled)]}
    contexts = {"raw": "\n\n".join(t for t, _ in labelled)}
    for group in GROUPS[1:]:
        _, order_budget = group.split("_", 1)[0], group.split("_", 1)[1]
        order = group.split("_", 1)[0]
        result = compress_from_inputs(
            mode="rag", budget=order_budget, payload={**payload, "scoring": {"evidence_order": order}}
        )
        contexts[group] = result["llm_ready_context"]
    return contexts, [t for t, label in labelled if label]


def run_one(key: str, cache: Cache, model: str, item: dict) -> dict:
    out = {"index": item["index"], "query": item["query"], "groups": {}}
    reference = "\n---\n".join(item["relevant"])[:6000]
    for group, context in item["contexts"].items():
        answer = chat(key, cache, model, ANSWER_SYSTEM, f"【资料】\n{context}\n\n【问题】\n{item['query']}", 400)
        verdict = chat(
            key,
            cache,
            model,
            JUDGE_SYSTEM,
            f"【问题】\n{item['query']}\n\n【参考资料】\n{reference}\n\n【待评答案】\n{answer}",
            5,
        )
        out["groups"][group] = {
            "correct": verdict.upper().startswith("CORRECT"),
            "context_tokens": estimate_tokens(context),
            "answer": answer[:300],
        }
    return out


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(results: list[dict]) -> dict:
    n = len(results)
    summary: dict = {"questions": n, "groups": {}, "paired": {}}
    for group in GROUPS:
        correct = sum(r["groups"][group]["correct"] for r in results)
        lo, hi = wilson(correct, n)
        tokens = sorted(r["groups"][group]["context_tokens"] for r in results)
        summary["groups"][group] = {
            "correct": correct,
            "accuracy": round(correct / n, 3),
            "ci95": [round(lo, 3), round(hi, 3)],
            "context_tokens_median": tokens[n // 2],
        }
    for a, b in [("edges_medium", "ranked_medium"), ("edges_large", "ranked_large"), ("ranked_large", "ranked_medium"),
                 ("ranked_medium", "raw"), ("edges_large", "raw")]:
        wins = sum(r["groups"][a]["correct"] and not r["groups"][b]["correct"] for r in results)
        losses = sum(r["groups"][b]["correct"] and not r["groups"][a]["correct"] for r in results)
        summary["paired"][f"{a} vs {b}"] = {"a_only_correct": wins, "b_only_correct": losses, "sign_test_p": round(sign_test_p(wins, losses), 4)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache" / "answer_accuracy_cache.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "answer_accuracy_results.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    key = load_key(args.env_file)
    args.cache.parent.mkdir(exist_ok=True)
    cache = Cache(args.cache)
    rows = load_rows(600)
    valid = []
    for index, row in enumerate(rows):
        built = build_contexts(row, index, args.chunks)
        if built:
            valid.append({"index": index, "query": row["query"], "contexts": built[0], "relevant": built[1]})
    picked = random.Random(42).sample(valid, min(args.n, len(valid)))
    print(f"valid queries: {len(valid)}, sampled: {len(picked)}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda item: run_one(key, cache, args.model, item), picked))

    summary = summarize(results)
    summary["usage_this_run"] = dict(_usage)
    args.out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
