import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from context_engine.api import compress_from_inputs
from context_engine.budget import PRESET_INPUT_TOKENS, PRESET_OUTPUT_TOKENS, estimate_tokens
from context_engine.cli import app
from context_engine.errors import InputValidationError
from context_engine.schemas import BudgetConfig, BudgetPreset

PADDING = "本校创办于一九五零年，校园环境优美，设施齐全，图书馆藏书丰富，师资力量雄厚。" * 6
FACTS = [
    "学生请假需先在系统提交请假申请。",
    "请假超过三天需教务处审批。",
    "请假期间需每天向班主任报平安。",
    "请假返校后需在系统销假。",
]
PAYLOAD = {
    "question": "学生请假需要走什么流程？",
    "chunks": [{"content": f"{PADDING}{fact}{PADDING}", "source": f"rel-{i}.md"} for i, fact in enumerate(FACTS)],
}


def _rag(**kwargs) -> dict:
    return compress_from_inputs(mode="rag", payload=PAYLOAD, **kwargs)


def test_output_override_changes_output_length() -> None:
    short = _rag(budget="medium", max_output_tokens=80)
    long = _rag(budget="medium", max_output_tokens=2000)

    assert short["stats"]["requested_output_tokens"] == 80
    assert long["stats"]["requested_output_tokens"] == 2000
    assert estimate_tokens(short["llm_ready_context"]) <= 80
    assert estimate_tokens(long["llm_ready_context"]) > estimate_tokens(short["llm_ready_context"])
    assert sum(fact in long["llm_ready_context"] for fact in FACTS) == len(FACTS)


def test_input_override_changes_how_much_is_read() -> None:
    narrow = _rag(budget="large", max_input_tokens=100)

    assert narrow["stats"]["input_budget_tokens"] == 100
    assert narrow["stats"]["budget_dropped_items"] == len(FACTS) - 1  # first item is always kept


def test_one_override_keeps_the_other_preset_value() -> None:
    result = _rag(budget="small", max_output_tokens=600)

    assert result["stats"]["requested_output_tokens"] == 600
    assert result["stats"]["input_budget_tokens"] == PRESET_INPUT_TOKENS[BudgetPreset.SMALL]


@pytest.mark.parametrize("preset", list(BudgetPreset))
def test_no_override_matches_preset(preset: BudgetPreset) -> None:
    default = _rag(budget=preset.value)
    explicit = _rag(
        budget=preset.value,
        max_input_tokens=PRESET_INPUT_TOKENS[preset],
        max_output_tokens=PRESET_OUTPUT_TOKENS[preset],
    )

    assert default["stats"]["input_budget_tokens"] == PRESET_INPUT_TOKENS[preset]
    assert default["stats"]["requested_output_tokens"] == PRESET_OUTPUT_TOKENS[preset]
    assert default["llm_ready_context"] == explicit["llm_ready_context"]


def test_budget_defaults_to_medium() -> None:
    result = compress_from_inputs(mode="rag", payload=PAYLOAD)

    assert result["stats"]["requested_output_tokens"] == PRESET_OUTPUT_TOKENS[BudgetPreset.MEDIUM]


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_output_tokens": 49},
        {"max_output_tokens": 8001},
        {"max_output_tokens": 0},
        {"max_output_tokens": -5},
        {"max_input_tokens": 99},
        {"max_input_tokens": 100_001},
        {"max_output_tokens": 420.5},
        {"max_output_tokens": "420"},
        {"max_output_tokens": True},
    ],
)
def test_out_of_range_or_non_integer_overrides_are_rejected(overrides: dict) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        _rag(budget="medium", **overrides)

    assert exc_info.value.error_code == "invalid_budget"
    assert "50 to 8000" in (exc_info.value.hint or "")


@pytest.mark.parametrize("value", [0, -1, 8001])
def test_budget_config_rejects_bad_values_directly(value: int) -> None:
    with pytest.raises(ValidationError):
        BudgetConfig(max_output_tokens=value)


def test_range_boundaries_are_accepted() -> None:
    low = _rag(max_input_tokens=100, max_output_tokens=50)
    high = _rag(max_input_tokens=100_000, max_output_tokens=8000)

    assert low["stats"]["requested_output_tokens"] == 50
    assert high["stats"]["input_budget_tokens"] == 100_000


def test_cli_accepts_token_overrides(tmp_path: Path) -> None:
    payload_file = tmp_path / "rag.json"
    payload_file.write_text(json.dumps(PAYLOAD, ensure_ascii=False), encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["--mode", "rag", "--input", str(payload_file), "--max-input-tokens", "3000", "--max-output-tokens", "600"],
    )

    assert result.exit_code == 0, result.stdout
    stats = json.loads(result.stdout)["result"]["stats"]
    assert stats["input_budget_tokens"] == 3000
    assert stats["requested_output_tokens"] == 600


def test_cli_rejects_out_of_range_override(tmp_path: Path) -> None:
    payload_file = tmp_path / "rag.json"
    payload_file.write_text(json.dumps(PAYLOAD, ensure_ascii=False), encoding="utf-8")

    result = CliRunner().invoke(app, ["--mode", "rag", "--input", str(payload_file), "--max-output-tokens", "10"])

    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["error_code"] == "invalid_budget"


def test_mcp_tool_accepts_token_overrides() -> None:
    pytest.importorskip("fastmcp")
    from context_engine.mcp_server import compress_context

    ok = compress_context(mode="rag", payload=PAYLOAD, max_output_tokens=600)
    bad = compress_context(mode="rag", payload=PAYLOAD, max_output_tokens=10)

    assert ok["ok"] is True
    assert ok["result"]["stats"]["requested_output_tokens"] == 600
    assert bad["ok"] is False
    assert bad["error"]["error_code"] == "invalid_budget"


def test_mcp_tool_schema_exposes_token_overrides() -> None:
    pytest.importorskip("fastmcp")
    import asyncio

    from context_engine.mcp_server import get_mcp_server

    tool = asyncio.run(get_mcp_server().get_tool("compress_context"))
    properties = tool.parameters["properties"]

    assert "max_input_tokens" in properties
    assert "max_output_tokens" in properties
    assert "max_input_tokens" not in tool.parameters.get("required", [])
