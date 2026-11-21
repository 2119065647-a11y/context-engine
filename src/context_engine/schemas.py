from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = "1.0"


class SourceType(str, Enum):
    LOGS = "logs"
    RAG = "rag"
    CODE = "code"


class BudgetPreset(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


# Allowed range for explicit budgets. Token counts are estimates (~1 per CJK char, ~4 ASCII chars each).
MIN_INPUT_TOKENS = 100
MAX_INPUT_TOKENS = 100_000
MIN_OUTPUT_TOKENS = 50
MAX_OUTPUT_TOKENS = 8_000


class BudgetConfig(BaseModel):
    """Budget preset plus optional explicit token limits that override the preset."""

    preset: BudgetPreset = BudgetPreset.MEDIUM
    max_input_tokens: int | None = Field(
        default=None,
        ge=MIN_INPUT_TOKENS,
        le=MAX_INPUT_TOKENS,
        strict=True,
        description="How much ranked material to read. Overrides the preset's input budget.",
    )
    max_output_tokens: int | None = Field(
        default=None,
        ge=MIN_OUTPUT_TOKENS,
        le=MAX_OUTPUT_TOKENS,
        strict=True,
        description="Longest `llm_ready_context` to return. Overrides the preset's output budget.",
    )


class ContextItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_type: SourceType
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    token_estimate: int | None = None


class RagScoringConfig(BaseModel):
    """Tunable ranking for ``rag`` mode. Every field is optional; defaults are domain-neutral."""

    model_config = ConfigDict(extra="forbid")

    boost_terms: list[str] = Field(default_factory=list, description="Terms that raise a chunk's score.")
    penalty_terms: list[str] = Field(default_factory=list, description="Terms that lower a chunk's score.")
    term_weighting: Literal["bm25", "count"] = Field(
        default="bm25",
        description="How question/chunk term matches are scored: `bm25` weighs rare terms higher and "
        "normalises for chunk length; `count` counts matched terms equally (pre-BM25 behaviour).",
    )
    bm25_k1: float = Field(default=1.2, ge=0, description="BM25 term-frequency saturation.")
    bm25_b: float = Field(default=0.75, ge=0, le=1, description="BM25 chunk-length normalisation strength.")
    overlap_weight: float = Field(
        default=2.4,
        ge=0,
        description="Multiplier for the lexical match score (BM25 score, or matched-term count).",
    )
    retrieval_weight: float = Field(default=3.0, ge=0, description="Multiplier for the retriever's `score`.")
    priority_weight: float = Field(default=0.2, ge=0, description="Multiplier for the chunk `priority`.")
    boost_weight: float = Field(default=0.5, ge=0, description="Points per matched boost term.")
    penalty_weight: float = Field(default=1.5, ge=0, description="Points removed per matched penalty term.")
    evidence: Literal["sentences", "chunk"] = Field(
        default="sentences",
        description="How evidence is written into the output: `sentences` shares the output budget across "
        "chunks by picking their most question-relevant sentences; `chunk` pastes whole chunks (pre-0.2 behaviour).",
    )
    evidence_order: Literal["ranked", "edges"] = Field(
        default="ranked",
        description="Order of evidence blocks in the output: `ranked` lists them best-first; `edges` puts the "
        "best block first and the second best last, weaker ones in between, because models use the start and "
        "end of a long context more reliably than the middle ('lost in the middle').",
    )
    max_evidence_chunks: int = Field(
        default=8,
        ge=1,
        le=64,
        description="Most HIGH/SUPPORT chunks that may contribute evidence in `sentences` mode.",
    )
    min_retrieval_score: float = Field(
        default=0.3,
        description="Chunks whose retriever `score` is below this are treated as low signal. "
        "Chunks without a `score` are never filtered by this rule.",
    )


class CodeScoringConfig(BaseModel):
    """Tunable ranking for ``code`` mode. Every field is optional; defaults are domain-neutral."""

    model_config = ConfigDict(extra="forbid")

    hot_path_terms: list[str] = Field(default_factory=list, description="Path substrings that raise a file's score.")
    cold_path_terms: list[str] = Field(default_factory=list, description="Path substrings that lower a file's score.")
    hot_path_weight: float = Field(default=1.2, ge=0)
    cold_path_weight: float = Field(default=1.6, ge=0)


class CompressionRequest(BaseModel):
    mode: SourceType
    items: list[ContextItem] = Field(min_length=1)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    metadata: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION


class CompressionResult(BaseModel):
    mode: SourceType
    summary: str
    key_facts: list[str] = Field(default_factory=list)
    dropped_noise: list[str] = Field(default_factory=list)
    llm_ready_context: str
    normalized_items: list[ContextItem] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION