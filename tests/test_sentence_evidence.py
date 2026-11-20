from context_engine.api import compress_from_inputs
from context_engine.budget import estimate_tokens
from context_engine.evidence import select_evidence, split_sentences

PADDING = "本校创办于一九五零年，校园环境优美，设施齐全，图书馆藏书丰富，师资力量雄厚。" * 6


def _relevant(index: int, fact: str) -> dict:
    # Long chunk whose only question-relevant sentence sits in the middle.
    return {"content": f"{PADDING}{fact}{PADDING}", "source": f"rel-{index}.md"}


QUESTION = "学生请假需要走什么流程？"
FACTS = [
    "学生请假需先在系统提交请假申请。",
    "请假超过三天需教务处审批。",
    "请假期间需每天向班主任报平安。",
    "请假返校后需在系统销假。",
]


def _run(budget: str = "medium", scoring: dict | None = None) -> dict:
    chunks = [_relevant(index, fact) for index, fact in enumerate(FACTS)]
    chunks += [{"content": "食堂每天七点开门。" + PADDING, "source": "食堂.md"}]
    payload: dict = {"question": QUESTION, "chunks": chunks}
    if scoring is not None:
        payload["scoring"] = scoring
    return compress_from_inputs(mode="rag", budget=budget, payload=payload)


def test_every_relevant_chunk_contributes_its_key_sentence() -> None:
    # Before: whole chunks were pasted, the first one used up the 420-token output budget
    # and the key sentences of the other chunks never reached the model.
    result = _run()
    context = result["llm_ready_context"]

    for fact in FACTS:
        assert fact in context
    assert result["stats"]["evidence_mode"] == "sentences"
    assert result["stats"]["evidence_chunks"] >= len(FACTS)
    assert estimate_tokens(context) <= 420
    assert "...[truncated to fit budget]" not in context


def test_low_signal_chunks_are_listed_by_label_only() -> None:
    context = _run()["llm_ready_context"]
    lower = context.split("[LOWER SIGNAL EVIDENCE]", 1)[1]

    assert "食堂.md" in lower
    assert "食堂每天七点开门" not in lower


def test_chunk_mode_keeps_the_previous_layout() -> None:
    result = _run(scoring={"evidence": "chunk"})

    assert result["stats"]["evidence_mode"] == "chunk"
    assert result["llm_ready_context"].endswith("...[truncated to fit budget]")


def test_skipped_text_is_marked_and_duplicates_are_not_repeated() -> None:
    sentence = "请假需班主任审批。"
    picked = select_evidence(
        {"请假", "审批"},
        [f"开头无关内容一。{sentence}结尾无关内容二。", f"另一段开头。{sentence}"],
        200,
        lambda text: [text[i : i + 2] for i in range(len(text) - 1)],
    )

    # Only the matching sentence is picked from the first chunk; the second chunk's copy is skipped.
    assert picked[0] == sentence
    assert picked[1] == "另一段开头。"
    assert sentence not in picked[1]

    # Non-adjacent picks are joined with an ellipsis, in original order.
    picked = select_evidence(
        {"请假", "销假"},
        ["请假需班主任审批。中间无关内容一。中间无关内容二。返校后需销假。"],
        200,
        lambda text: [text[i : i + 2] for i in range(len(text) - 1)],
    )
    assert picked[0] == "请假需班主任审批。 … 返校后需销假。"


def test_select_evidence_respects_budget_and_clips_only_when_nothing_fits() -> None:
    long_sentence = "请假" + "很长" * 400 + "。"
    picked = select_evidence({"请假"}, [long_sentence], 50, lambda text: ["请假"] if "请假" in text else [])

    assert picked[0].endswith("…")
    assert estimate_tokens(picked[0]) <= 50


def test_tables_and_lists_are_kept_with_their_heading() -> None:
    # From a real knowledge-base chunk: the answer rows ("| A | 75–84.99 |") share no words
    # with the question, so selecting row by row dropped them and kept only the heading.
    table_chunk = (
        "3. 等级分数区间\n| 等级 | 综合分 |\n|---|---|\n| S | 85–100 |\n| A | 75–84.99 |\n"
        "| B | 60–74.99 |\n| C | 0–59.99 |\n\n先按综合分落入区间，再与覆盖率上限取更低者。"
    )
    list_chunk = "4. S 级必须同时满足\n1. 覆盖率 ≥ 85%\n2. 综合分 ≥ 85\n3. 基本入学条件已核实\n\n缺任一项，不能评为 S。"
    filler = "本校创办于一九五零年，校园环境优美。" * 10

    table = compress_from_inputs(
        mode="rag",
        payload={"question": "A级对应的综合分区间是多少？", "chunks": [{"content": table_chunk, "source": "t.md"}, {"content": filler, "source": "f.md"}]},
    )["llm_ready_context"]
    listing = compress_from_inputs(
        mode="rag",
        payload={"question": "评为S级需要同时满足哪些条件？", "chunks": [{"content": list_chunk, "source": "l.md"}, {"content": filler, "source": "f.md"}]},
    )["llm_ready_context"]

    assert "| A | 75–84.99 |" in table
    assert "| 等级 | 综合分 |\n|---|---|" in table  # rows stay on their own lines
    assert "2. 综合分 ≥ 85" in listing
    assert "3. 基本入学条件已核实" in listing


def test_split_units_falls_back_to_rows_for_long_tables() -> None:
    from context_engine.evidence import MAX_BLOCK_TOKENS, split_units

    row = "| 维度 | " + "很长的说明" * 20 + " |"
    long_table = "\n".join([row] * (MAX_BLOCK_TOKENS // 50 + 2))
    short_table = "标题\n| a | b |\n| 1 | 2 |"

    assert len(split_units(long_table)) > 1
    assert split_units(short_table) == ["标题\n| a | b |\n| 1 | 2 |"]


def test_split_sentences_handles_cjk_ascii_and_html_breaks() -> None:
    assert split_sentences("第一句。第二句！Third one. Fourth?<br>第五句\n第六句") == [
        "第一句。",
        "第二句！",
        "Third one.",
        "Fourth?",
        "第五句",
        "第六句",
    ]
