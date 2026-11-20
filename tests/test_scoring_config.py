import json
from pathlib import Path

import pytest

from context_engine.api import compress_from_inputs
from context_engine.errors import InputValidationError
from context_engine.mcp_server import compress_context
from context_engine.text import count_term_hits

FIXTURES = Path(__file__).parent / "fixtures"


def _rag(question: str, chunks: list[dict], scoring: dict | None = None) -> dict:
    payload: dict = {"question": question, "chunks": chunks}
    if scoring is not None:
        payload["scoring"] = scoring
    return compress_from_inputs(mode="rag", budget="medium", payload=payload)


def test_default_rag_scoring_has_no_domain_word_lists() -> None:
    # Before the change, "dashboard/theme/color/ui/design/button" were always penalised,
    # so the right answer to this question was dropped as noise.
    result = _rag(
        "How to change the dashboard theme color?",
        [
            {"content": "Redis timeout incident review.", "source": "redis.md"},
            {"content": "Dashboard theme color can be changed in Settings > Appearance; click the design button.", "source": "ui.md"},
        ],
    )

    assert "Top sources: ui.md" in result["key_facts"]
    assert any("redis.md" in item for item in result["dropped_noise"])
    assert result["stats"]["boost_terms"] == 0
    assert result["stats"]["penalty_terms"] == 0


def test_low_retrieval_score_keeps_unrelated_chunk_out_without_word_lists() -> None:
    # design-note.md shares "login/enterprise" with the question but the retriever scored it 0.12.
    payload = json.loads((FIXTURES / "rag" / "incident_mixed.json").read_text(encoding="utf-8"))

    result = compress_from_inputs(mode="rag", budget="medium", payload=payload)

    dropped = " ".join(result["dropped_noise"])
    assert "design-note.md" in dropped
    assert "analytics.md" in dropped


def test_penalty_and_boost_terms_change_ranking() -> None:
    # The retriever prefers 食堂.md, so it wins by default; the word lists flip the order.
    chunks = [
        {"content": "请假申请提交后，食堂会同步停餐。", "source": "食堂.md", "score": 0.9},
        {"content": "请假申请由班主任审批。", "source": "审批.md", "score": 0.6},
    ]

    default = _rag("请假申请", chunks)
    tuned = _rag("请假申请", chunks, scoring={"boost_terms": ["审批"], "penalty_terms": ["食堂"]})

    assert default["key_facts"][-1].startswith("Top sources: 食堂.md")
    assert tuned["key_facts"][-1].startswith("Top sources: 审批.md")
    assert tuned["stats"]["boost_terms"] == 1
    assert tuned["stats"]["penalty_terms"] == 1


def test_retrieval_weight_controls_trust_in_retriever_scores() -> None:
    chunks = [
        {"content": "Refund policy for annual plans.", "source": "high-score.md", "score": 0.9},
        {"content": "Refund requests for monthly plans and refund timelines.", "source": "keyword.md", "score": 0.4},
    ]

    trust_retriever = _rag("monthly refund timelines", chunks, scoring={"retrieval_weight": 20})
    trust_keywords = _rag("monthly refund timelines", chunks, scoring={"retrieval_weight": 0})

    assert trust_retriever["key_facts"][-1].startswith("Top sources: high-score.md")
    assert trust_keywords["key_facts"][-1].startswith("Top sources: keyword.md")


def test_min_retrieval_score_is_configurable() -> None:
    chunks = [{"content": "Leave requests need advisor approval.", "source": "leave.md", "score": 0.2}]

    strict = _rag("leave requests approval", chunks)
    relaxed = _rag("leave requests approval", chunks, scoring={"min_retrieval_score": 0.0})

    assert strict["stats"]["low_signal_chunks"] == 1
    assert relaxed["stats"]["high_signal_chunks"] == 1


def test_code_path_terms_are_opt_in() -> None:
    payload = {
        "issue": "Button color is wrong on the settings page.",
        "files": [
            {"path": "src/ui/theme.py", "content": "def button_color():\n    return 'red'\n"},
            {"path": "src/service.py", "content": "def load():\n    return {}\n"},
        ],
    }

    default = compress_from_inputs(mode="code", budget="medium", payload=payload)
    tuned = compress_from_inputs(
        mode="code",
        budget="medium",
        payload={**payload, "scoring": {"cold_path_terms": ["ui/"], "cold_path_weight": 10}},
    )

    assert "Most likely hotspot is src/ui/theme.py" in default["summary"]
    assert "Most likely hotspot is src/service.py" in tuned["summary"]


def test_unknown_scoring_option_is_rejected() -> None:
    with pytest.raises(InputValidationError) as exc_info:
        _rag("question", [{"content": "chunk"}], scoring={"boost": ["typo"]})

    assert exc_info.value.error_code == "invalid_scoring"


def test_mcp_tool_passes_scoring_through() -> None:
    response = compress_context(
        mode="rag",
        payload={
            "question": "请假申请",
            "chunks": [
                {"content": "请假申请提交后，食堂会同步停餐。", "source": "食堂.md"},
                {"content": "请假申请由班主任审批。", "source": "审批.md"},
            ],
            "scoring": {"penalty_terms": ["食堂"]},
        },
    )

    assert response["ok"] is True
    assert response["result"]["key_facts"][-1].startswith("Top sources: 审批.md")


def test_count_term_hits_matches_ascii_whole_words_only() -> None:
    assert count_term_hits("Build the UI quickly", ["ui"]) == 1
    assert count_term_hits("build pipeline", ["ui"]) == 0
    assert count_term_hits("学生食堂停餐", ["食堂", "宿舍"]) == 1
