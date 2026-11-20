"""Language-aware term extraction and token estimation.

ASCII words keep the original behaviour (``[A-Za-z0-9_]+``, minimum length).
CJK text has no spaces between words, so it is split separately:

* if the optional ``jieba`` package is installed, its search-mode segmentation
  is used;
* otherwise overlapping character bigrams are used (``学生请假`` ->
  ``学生``, ``生请``, ``请假``), which needs no dependency and works well for
  keyword overlap scoring.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
# CJK Unified Ideographs (+ Extension A) and CJK Compatibility Ideographs.
CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
# Characters that tokenizers usually encode as roughly one token each:
# ideographs, kana, hangul, CJK punctuation and full-width forms.
WIDE_CHAR_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)

CJK_STOPWORDS = frozenset(
    {
        "什么",
        "怎么",
        "怎样",
        "如何",
        "为什么",
        "哪里",
        "哪些",
        "哪个",
        "需要",
        "是否",
        "可以",
        "能否",
        "是不",
        "不是",
        "我们",
        "你们",
        "他们",
        "这个",
        "那个",
        "一个",
        "一下",
        "以及",
        "或者",
        "还是",
        "的话",
        "时候",
    }
)

_jieba: Any = None
_jieba_checked = False


def _load_jieba() -> Any:
    global _jieba, _jieba_checked
    if not _jieba_checked:
        _jieba_checked = True
        try:
            import jieba  # type: ignore[import-not-found]
            import logging

            jieba.setLogLevel(logging.WARNING)
            _jieba = jieba
        except ImportError:
            _jieba = None
    return _jieba


def cjk_segmenter_name() -> str:
    """Return the CJK segmentation strategy in use: ``"jieba"`` or ``"bigram"``."""
    return "jieba" if _load_jieba() is not None else "bigram"


def _cjk_terms(run: str) -> list[str]:
    jieba = _load_jieba()
    if jieba is not None:
        return [word for word in jieba.lcut_for_search(run) if len(word) >= 2]
    if len(run) == 1:
        return []
    return [run[index : index + 2] for index in range(len(run) - 1)]


@lru_cache(maxsize=4096)
def _extract_terms_cached(text: str, min_ascii_len: int, stopwords: frozenset[str]) -> tuple[str, ...]:
    terms: list[str] = []
    for token in ASCII_WORD_RE.findall(text):
        lowered = token.lower()
        if len(lowered) >= min_ascii_len and lowered not in stopwords:
            terms.append(lowered)
    for run in CJK_RUN_RE.findall(text):
        for term in _cjk_terms(run):
            if term not in CJK_STOPWORDS and term not in stopwords:
                terms.append(term)
    return tuple(terms)


def extract_term_list(text: str, *, min_ascii_len: int = 3, stopwords: Iterable[str] = ()) -> list[str]:
    """Like :func:`extract_terms` but keeps repeats, for term-frequency scoring."""
    return list(_extract_terms_cached(text, min_ascii_len, frozenset(stopwords)))


def extract_terms(text: str, *, min_ascii_len: int = 3, stopwords: Iterable[str] = ()) -> set[str]:
    """Extract lowercase ASCII words and CJK terms used for overlap scoring."""
    return set(_extract_terms_cached(text, min_ascii_len, frozenset(stopwords)))


def count_term_hits(text: str, terms: Iterable[str]) -> int:
    """Count how many distinct ``terms`` occur in ``text`` (case-insensitive).

    ASCII terms must match a whole word (``ui`` does not match ``build``);
    other terms, such as Chinese words, match as substrings.
    """
    lowered = text.lower()
    hits = 0
    for term in {term.strip().lower() for term in terms if term and term.strip()}:
        if ASCII_WORD_RE.fullmatch(term):
            if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", lowered):
                hits += 1
        elif term in lowered:
            hits += 1
    return hits


def _char_cost(char: str) -> float:
    return 1.0 if WIDE_CHAR_RE.match(char) else 0.25


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~1 token per CJK char, ~4 other chars per token."""
    stripped = text.strip()
    if not stripped:
        return 0
    wide = len(WIDE_CHAR_RE.findall(stripped))
    narrow = len(stripped) - wide
    return max(1, wide + (narrow + 3) // 4)


def clip_to_tokens(text: str, max_tokens: int) -> str:
    """Return the longest prefix of ``text`` whose estimated cost fits ``max_tokens``."""
    used = 0.0
    for index, char in enumerate(text):
        used += _char_cost(char)
        if used > max_tokens:
            return text[:index]
    return text
