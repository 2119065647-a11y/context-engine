# Changelog

## Unreleased

- Added optional `scoring.evidence_order` for `rag` (`ranked` default, `edges` puts the best block first and the second best last, aimed at the lost-in-the-middle effect). Default output is unchanged. In an end-to-end test (100 T2Reranking questions, deepseek-chat) `edges` did not improve answer accuracy, so it stays opt-in.
- Added `benchmarks/eval_answer_accuracy.py` and `plot_answer_accuracy.py`: end-to-end answer accuracy with a no-context-engine control; results and charts are in the README.
- Chinese (CJK) support for `rag` and `code` keyword scoring: CJK text is split into character bigrams, or with `jieba` when installed (`pip install -e .[zh]`).
- Token estimation now counts CJK characters as ~1 token each instead of 4 characters per token; budget trimming follows the same estimate.
- Added Chinese regression tests (`tests/test_chinese.py`).
- **Behaviour change:** removed the built-in domain word lists (`NEGATIVE_HINTS`, `SUPPORTIVE_HINTS`, `HOT_PATH_HINTS`, `LOW_SIGNAL_PATH_HINTS`). Pass them per request via the optional `scoring` payload field instead (`boost_terms` / `penalty_terms` for `rag`, `hot_path_terms` / `cold_path_terms` for `code`).
- `rag` keyword matching now uses BM25 over the request's chunks by default (rare terms weigh more, repeats saturate, long chunks are length-normalised). Set `scoring.term_weighting` to `"count"` for the previous matched-term counting; `bm25_k1` / `bm25_b` are tunable.
- Sentence evidence keeps Markdown tables and lists (with their heading line) as one unit, so answer rows such as `| A | 75–84.99 |` are no longer dropped for sharing no words with the question. Blocks over 260 tokens still split into rows/items.
- `trim_text_to_budget` now counts the truncation marker, so output never exceeds the budget (it could be 1–8 tokens over).
- Added `benchmarks/eval_dify_hits.py` to compare against pasting Dify retrieval results directly; README reports a real 24-question Dify knowledge-base run.
- Added `benchmarks/eval_t2reranking.py` (C-MTEB T2Reranking, Chinese) and a README section on what the tool does and does not do, with measured numbers and limits.
- Explicit token budgets: `compress_from_inputs`, the CLI (`--max-input-tokens`, `--max-output-tokens`) and the MCP tool accept optional `max_input_tokens` (100-100000) and `max_output_tokens` (50-8000) that override the chosen preset. Out-of-range or non-integer values return `invalid_budget`; `BudgetConfig` now enforces the same range. `stats.input_budget_tokens` reports the input budget used. Omitting both keeps the preset behaviour unchanged.
- **Behaviour change:** `rag` evidence is now picked sentence by sentence (`scoring.evidence = "sentences"`, default): the most question-relevant sentence of each ranked chunk is taken in turn until the output budget is used, skipped text is marked with ` … `, repeated sentences are dropped, and low-signal chunks are listed by label only. `"chunk"` restores whole-chunk pasting. On C-MTEB T2Reranking (10 chunks, `medium`) the share of relevant chunks that reach the output rose from 19.6% to 55.2%.
- **Behaviour change:** input budget presets doubled (`small` 2000, `medium` 4400, `large` 8000 tokens). They limit how much ranked material is read; the output budgets (220 / 420 / 800) are unchanged.
- **Behaviour change:** `rag` and `code` now apply the input budget after ranking, dropping the lowest-ranked items instead of the last items in input order. Dropped items are listed in `dropped_noise` as `Over input budget: ...`, `normalized_items` lists only the kept items, and `stats.budget_trim` reports `after_ranking`. `logs` keeps the input-order trim.
- `rag` scoring weights are configurable through `scoring`; the retriever `score` now weighs 3.0 (was 1.0), and chunks scored below `min_retrieval_score` (default 0.3) are treated as low signal.

## 0.1.0 - 2026-07-03

Initial public MVP release.

### Added

- unified compression support for `logs`, `rag`, and `code`
- CLI entrypoint for all three modes
- MCP server with one `compress_context` tool
- structured success and error envelopes for CLI and MCP
- benchmark cases and generated benchmark results
- regression fixtures for noisier logs, mixed RAG retrieval, and code-failure scenarios
- GitHub Actions CI for install and test verification

### Changed

- tightened `rag` heuristics to demote clearly off-topic chunks
- improved `logs` noise collapsing and root-cause extraction for mixed noisy traces
- improved `code` hotspot and supporting-file ranking

### Known Limits

- RAG ranking is still heuristic and not embedding-aware
- code-context scoring is still lexical
- benchmark coverage is still small and should expand before broader production rollout