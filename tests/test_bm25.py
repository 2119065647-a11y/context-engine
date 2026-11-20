import pytest

from context_engine.api import compress_from_inputs
from context_engine.bm25 import bm25_scores

SCHOOL_CHUNKS = [
    {"content": "学生应遵守学生守则，学生需按时返校。", "source": "学生守则.md"},
    {"content": "请假需先提交申请，由班主任审批。", "source": "请假.md"},
    {"content": "学生食堂每天七点开门。", "source": "食堂.md"},
    {"content": "学生宿舍晚上十一点熄灯。", "source": "宿舍.md"},
    {"content": "学生可在教务系统查询成绩。", "source": "成绩.md"},
    {"content": "学生每学期需在规定时间内选课。", "source": "选课.md"},
]


def _rag(question: str, chunks: list[dict], scoring: dict | None = None) -> dict:
    payload: dict = {"question": question, "chunks": chunks}
    if scoring is not None:
        payload["scoring"] = scoring
    return compress_from_inputs(mode="rag", budget="medium", payload=payload)


def test_rare_term_outweighs_term_found_in_most_chunks() -> None:
    # "学生" is in 5 of 6 chunks, "请假" in one: BM25 must favour the 请假 chunk,
    # while plain counting ties them and keeps input order.
    bm25 = _rag("学生请假流程", SCHOOL_CHUNKS)
    count = _rag("学生请假流程", SCHOOL_CHUNKS, scoring={"term_weighting": "count"})

    assert bm25["key_facts"][-1].startswith("Top sources: 请假.md")
    assert count["key_facts"][-1].startswith("Top sources: 学生守则.md")
    assert bm25["stats"]["term_weighting"] == "bm25"


def test_idf_scales_with_document_frequency() -> None:
    docs = [["common", "rare"], ["common"], ["common"], ["common"]]

    rare_doc, common_doc, *_ = bm25_scores({"common", "rare"}, docs)
    only_common = bm25_scores({"common"}, docs)

    assert rare_doc > common_doc
    assert only_common[0] < 0.5  # a term in every document carries little weight


def test_term_frequency_saturates() -> None:
    docs = [["leave"] * n + ["pad"] * (10 - n) for n in (1, 2, 5, 10)] + [["other"] * 10]

    scores = bm25_scores({"leave"}, docs)[:4]

    assert scores == sorted(scores)
    gains = [later - earlier for earlier, later in zip(scores, scores[1:])]
    assert gains[0] > gains[-1] / 5  # repeats keep helping, but with diminishing returns
    assert scores[-1] < scores[0] * (1.2 + 1)  # bounded by k1 + 1


def test_shorter_chunk_wins_for_same_match() -> None:
    long_chunk = "请假。" + "学校介绍：本校创办于一九五零年，校园环境优美，设施齐全。" * 8
    result = _rag(
        "请假怎么审批",
        [
            {"content": long_chunk, "source": "长介绍.md"},
            {"content": "请假由班主任审批。", "source": "请假.md"},
            {"content": "食堂每天七点开门。", "source": "食堂.md"},
        ],
    )

    assert result["key_facts"][-1].startswith("Top sources: 请假.md")


def test_bm25_cannot_judge_rarity_from_two_chunks() -> None:
    # Known limit: with two chunks each term appears in exactly one, so rarity is
    # indistinguishable and repetition decides. Documented rather than hidden.
    result = _rag(
        "学生请假流程",
        [
            {"content": "学生应遵守学生守则，学生需按时返校，学生宿舍晚上熄灯。", "source": "学生守则.md"},
            {"content": "请假需先提交申请，由班主任审批。", "source": "请假.md"},
        ],
    )

    assert result["key_facts"][-1].startswith("Top sources: 学生守则.md")


def test_bm25_edge_cases() -> None:
    assert bm25_scores({"x"}, []) == []
    assert bm25_scores(set(), [["x"], ["y"]]) == [0.0, 0.0]
    assert bm25_scores({"x"}, [[], []]) == [0.0, 0.0]


@pytest.mark.parametrize("option", [{"term_weighting": "tfidf"}, {"bm25_b": 2}])
def test_invalid_bm25_options_are_rejected(option: dict) -> None:
    from context_engine.errors import InputValidationError

    with pytest.raises(InputValidationError):
        _rag("q", [{"content": "chunk"}], scoring=option)
