from collections.abc import Iterator

import pytest

from context_engine import text as text_module
from context_engine.api import compress_from_inputs
from context_engine.budget import estimate_tokens, trim_text_to_budget
from context_engine.text import extract_terms


@pytest.fixture
def bigram_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Force the dependency-free bigram segmenter so results are deterministic."""
    monkeypatch.setattr(text_module, "_jieba", None)
    monkeypatch.setattr(text_module, "_jieba_checked", True)
    text_module._extract_terms_cached.cache_clear()
    yield
    text_module._extract_terms_cached.cache_clear()


def _rag(question: str, chunks: list[dict]) -> dict:
    return compress_from_inputs(mode="rag", budget="medium", payload={"question": question, "chunks": chunks})


def test_extract_terms_handles_chinese(bigram_only: None) -> None:
    terms = extract_terms("学生请假需要走什么流程？")

    assert {"学生", "请假", "流程"} <= terms
    assert "什么" not in terms


def test_extract_terms_keeps_ascii_behaviour(bigram_only: None) -> None:
    terms = extract_terms("Dify 的 API Key 在哪里配置", min_ascii_len=3)

    assert {"dify", "api", "key", "配置"} <= terms
    assert "哪里" not in terms


def test_rag_ranks_chinese_chunks_without_retrieval_scores(bigram_only: None) -> None:
    # The relevant chunk is deliberately not first and no retriever score is provided,
    # so ranking must come from the question/chunk term overlap.
    result = _rag(
        "学生请假需要走什么流程？",
        [
            {"content": "食堂每天早上七点开门，午餐时间为十一点半到一点。", "source": "食堂.md"},
            {"content": "学生请假需先在系统提交请假申请，由班主任审批，超过三天需教务处审批。", "source": "请假.md"},
            {"content": "连续旷课三天将被记录处分，迟到三次算旷课一次。", "source": "考勤.md"},
            {"content": "宿舍晚上十一点熄灯，外宿需提前登记。", "source": "宿舍.md"},
        ],
    )

    assert result["stats"]["question_terms"] > 0
    assert result["stats"]["high_signal_chunks"] == 1
    assert "Top sources: 请假.md" in result["key_facts"]
    dropped = " ".join(result["dropped_noise"])
    for source in ("食堂.md", "考勤.md", "宿舍.md"):
        assert source in dropped
    assert result["llm_ready_context"].index("请假.md") < result["llm_ready_context"].index("食堂.md")


def test_rag_handles_mixed_chinese_and_english(bigram_only: None) -> None:
    result = _rag(
        "Dify 的 API Key 在哪里配置？",
        [
            {"content": "宿舍晚上十一点熄灯。", "source": "宿舍.md"},
            {"content": "在 Dify 设置页面的 API Key 一栏填写密钥。", "source": "dify.md"},
        ],
    )

    assert "Top sources: dify.md" in result["key_facts"]
    assert any("宿舍.md" in item for item in result["dropped_noise"])


def test_rag_deduplicates_identical_chinese_chunks(bigram_only: None) -> None:
    result = _rag(
        "请假流程",
        [
            {"content": "请假需班主任审批。", "source": "a.md"},
            {"content": "请假需班主任审批。", "source": "b.md"},
        ],
    )

    assert result["stats"]["duplicate_items_removed"] == 1


def test_code_mode_matches_chinese_issue_to_comments(bigram_only: None) -> None:
    result = compress_from_inputs(
        mode="code",
        budget="medium",
        payload={
            "issue": "考试成绩计算结果不对",
            "files": [
                {"content": "def leave_apply(days):\n    # 校验请假天数\n    return days\n", "path": "app/leave.py"},
                {"content": "def calc_score():\n    # 计算考试成绩\n    pass\n", "path": "app/score.py"},
            ],
        },
    )

    assert "Most likely hotspot is app/score.py" in result["summary"]


def test_estimate_tokens_counts_cjk_characters_individually() -> None:
    chinese = "学生请假需先在系统提交请假申请，由班主任审批。" * 20

    assert estimate_tokens(chinese) == len(chinese)
    assert estimate_tokens("a" * 100) == 25
    assert estimate_tokens("请假 leave") == 2 + 2


def test_trim_text_to_budget_respects_cjk_budget() -> None:
    trimmed = trim_text_to_budget("请假" * 3000, max_tokens=220)

    assert trimmed.endswith("...[truncated to fit budget]")
    # The marker counts toward the budget too.
    assert estimate_tokens(trimmed) <= 220
