"""Okapi BM25 scoring over the chunks of a single request.

The chunks returned for one question act as the corpus, so term rarity is
measured *within this result set*: a word that appears in almost every chunk
(e.g. "学生" in a school knowledge base) barely helps, while a word found in
only one or two chunks (e.g. "请假") counts for a lot.

Each term's contribution is::

    idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_chunk_len))

``idf`` is divided by the largest idf possible for this corpus size, so the
rarest term weighs 1.0 and a term seen once in an average-length chunk adds
about 1.0. That keeps scores on the same scale as plain matched-term counting,
which the bucketing thresholds in ``compressors/rag.py`` rely on.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def _idf(doc_count: int, doc_freq: int) -> float:
    # The "+1" variant (as used by Lucene) keeps idf positive even for terms in every chunk.
    return math.log(1.0 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))


def bm25_scores(
    query_terms: set[str],
    documents: Sequence[Sequence[str]],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    """Return one BM25 score per document for the given query terms."""
    if not documents:
        return []
    if not query_terms:
        return [0.0] * len(documents)

    doc_count = len(documents)
    doc_freq: Counter[str] = Counter()
    for doc in documents:
        doc_freq.update(set(doc) & query_terms)

    max_idf = _idf(doc_count, 1)
    idf = {term: _idf(doc_count, freq) / max_idf for term, freq in doc_freq.items()}
    avg_len = (sum(len(doc) for doc in documents) / doc_count) or 1.0

    scores: list[float] = []
    for doc in documents:
        term_freq = Counter(term for term in doc if term in idf)
        length_norm = k1 * (1.0 - b + b * len(doc) / avg_len)
        score = 0.0
        for term, tf in term_freq.items():
            score += idf[term] * tf * (k1 + 1.0) / (tf + length_norm)
        scores.append(score)
    return scores
