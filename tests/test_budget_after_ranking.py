from context_engine.api import compress_from_inputs
from context_engine.budget import PRESET_INPUT_TOKENS, trim_ranked_items
from context_engine.schemas import BudgetPreset
from context_engine.schemas import ContextItem, SourceType

# ~200 CJK chars each, so the small input budget fits about ten chunks; 16 are sent.
FILLER = "学校介绍：本校创办于一九五零年，占地三百亩，校园环境优美，设施齐全，图书馆藏书丰富。" * 5


def _filler(index: int) -> dict:
    return {"content": f"第{index}段。{FILLER}", "source": f"filler-{index}.md"}


def test_relevant_chunk_at_the_end_survives_the_input_budget() -> None:
    # Before: the budget kept chunks in input order and dropped the relevant last one
    # before it was ever scored. It is as long as the fillers so it cannot slip into leftover space.
    chunks = [_filler(index) for index in range(16)]
    chunks.append({"content": "学生请假需先在系统提交请假申请，由班主任审批。" + FILLER, "source": "请假.md"})

    result = compress_from_inputs(
        mode="rag",
        budget="small",
        payload={"question": "学生请假需要走什么流程？", "chunks": chunks},
    )

    assert "Top sources: 请假.md" in result["key_facts"]
    assert "请假.md" in result["llm_ready_context"]
    assert result["stats"]["budget_trim"] == "after_ranking"
    assert result["stats"]["budget_dropped_items"] > 0
    assert result["stats"]["estimated_input_tokens"] <= PRESET_INPUT_TOKENS[BudgetPreset.SMALL]
    over_budget = [item for item in result["dropped_noise"] if item.startswith("Over input budget:")]
    assert len(over_budget) == result["stats"]["budget_dropped_items"]
    assert all("请假.md" not in item for item in over_budget)
    kept_sources = {item["metadata"]["source"] for item in result["normalized_items"]}
    assert "请假.md" in kept_sources
    assert len(kept_sources) == len(chunks) - result["stats"]["budget_dropped_items"]


def test_code_mode_keeps_the_hotspot_file_under_budget() -> None:
    files = [
        {"path": f"src/docs_{index}.py", "content": f"# {FILLER}\nVALUE_{index} = {index}\n"} for index in range(16)
    ]
    files.append(
        {
            "path": "src/leave.py",
            "content": f"# {FILLER}\ndef apply_leave(days):\n    # 校验请假天数\n    raise ValueError('请假天数非法')\n",
        }
    )

    result = compress_from_inputs(
        mode="code",
        budget="small",
        payload={"issue": "提交请假时报错：请假天数非法", "files": files},
    )

    assert "Most likely hotspot is src/leave.py" in result["summary"]
    assert result["stats"]["budget_dropped_items"] > 0
    assert any(item.startswith("Over input budget:") for item in result["dropped_noise"])


def test_trim_ranked_items_keeps_order_skips_oversized_and_always_keeps_first() -> None:
    def item(name: str, tokens: int) -> ContextItem:
        return ContextItem(source_type=SourceType.RAG, content=name, metadata={"source": name}, token_estimate=tokens)

    kept, dropped = trim_ranked_items([item("best", 600), item("big", 600), item("small", 300)], max_tokens=1000)

    assert [i.metadata["source"] for i in kept] == ["best", "small"]
    assert [i.metadata["source"] for i in dropped] == ["big"]

    kept, dropped = trim_ranked_items([item("huge", 5000), item("next", 10)], max_tokens=1000)

    assert [i.metadata["source"] for i in kept] == ["huge"]
    assert [i.metadata["source"] for i in dropped] == ["next"]
