from context_engine.api import compress_from_inputs
from context_engine.compressors.rag import _edge_order

QUESTION = "学生请假需要走什么流程？"
FACTS = [
    "学生请假需先在系统提交请假申请，这是请假流程的第一步。",
    "请假超过三天需教务处审批，审批通过后才算请假成功。",
    "请假期间需每天向班主任报平安，请假流程要求保持联系。",
    "请假返校后需在系统销假，请假流程到此结束。",
]


def _run(order: str | None) -> dict:
    chunks = [{"content": fact, "source": f"rel-{i}.md"} for i, fact in enumerate(FACTS)]
    payload: dict = {"question": QUESTION, "chunks": chunks}
    if order is not None:
        payload["scoring"] = {"evidence_order": order}
    return compress_from_inputs(mode="rag", budget="large", payload=payload)


def _sources(context: str) -> list[str]:
    evidence = context.split("[LOWER SIGNAL EVIDENCE]")[0]
    return [line.split(" | ")[1] for line in evidence.splitlines() if line.startswith("- ") and " | " in line]


def test_edge_order_puts_best_first_and_second_best_last() -> None:
    pairs = [["h1", "t1"], ["h2", "t2"], ["h3", "t3"], ["h4", "t4"], ["h5", "t5"]]
    flat = [line for pair in pairs for line in pair]
    assert _edge_order(flat) == ["h1", "t1", "h3", "t3", "h5", "t5", "h4", "t4", "h2", "t2"]


def test_edge_order_handles_short_lists() -> None:
    assert _edge_order([]) == []
    assert _edge_order(["h1", "t1"]) == ["h1", "t1"]
    assert _edge_order(["h1", "t1", "h2", "t2"]) == ["h1", "t1", "h2", "t2"]


def test_default_order_is_unchanged_ranked() -> None:
    assert _run(None)["llm_ready_context"] == _run("ranked")["llm_ready_context"]
    assert _run(None)["stats"]["evidence_order"] == "ranked"


def test_edges_keeps_same_evidence_and_same_first_block() -> None:
    ranked, edges = _run("ranked"), _run("edges")
    assert sorted(_sources(ranked["llm_ready_context"])) == sorted(_sources(edges["llm_ready_context"]))
    assert _sources(ranked["llm_ready_context"])[0] == _sources(edges["llm_ready_context"])[0]
    assert _sources(ranked["llm_ready_context"])[1] == _sources(edges["llm_ready_context"])[-1]
    assert edges["stats"]["evidence_order"] == "edges"
