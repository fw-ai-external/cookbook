"""Top-level ``tools`` must reach the renderer on the DPO/ORPO preference path."""

from __future__ import annotations

import json

import pytest
import torch
from training.renderer import Message, ParseTermination, RenderContext, Renderer, TrainOnWhat
from training.renderer.base import RenderedMessage
from training.utils.data import load_preference_dataset, normalize_preference_row
from training.utils.errors import DatasetError
from training.utils.supervised import render_messages_to_datum, render_preference_pair

TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object"}},
    }
]


class ToolPrefixRenderer(Renderer):
    """Records the messages it is asked to render; declares tools as a system prefix."""

    def __init__(self):
        super().__init__(tokenizer=None)
        self.calls: list[list[dict]] = []

    def get_stop_sequences(self):
        return []

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        raise AssertionError("test uses build_supervised_example directly")

    def parse_response(self, response):
        return Message(role="assistant", content=""), ParseTermination.EOS

    def create_conversation_prefix_with_tools(self, tools, system_prompt: str = ""):
        prefix = [Message(role="system", content="TOOLS:" + ",".join(t["name"] for t in tools))]
        if system_prompt:
            prefix.append(Message(role="system", content=system_prompt))
        return prefix

    def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
        self.calls.append(list(messages))
        return (
            torch.tensor([10, 11, 12], dtype=torch.int64),
            torch.tensor([0, 1, 1], dtype=torch.float32),
        )


def _msgs(answer: str):
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": answer},
    ]


def _roles_and_content(call):
    return [(m["role"], m["content"]) for m in call]


# -- render_messages_to_datum -------------------------------------------------


def test_render_messages_to_datum_prefixes_tools():
    renderer = ToolPrefixRenderer()
    render_messages_to_datum(_msgs("a"), renderer=renderer, tools=TOOLS)
    assert _roles_and_content(renderer.calls[0])[:2] == [("system", "TOOLS:get_weather"), ("system", "sys")]


def test_render_messages_to_datum_without_tools_is_unchanged():
    renderer = ToolPrefixRenderer()
    render_messages_to_datum(_msgs("a"), renderer=renderer)
    assert [m["role"] for m in renderer.calls[0]] == ["system", "user", "assistant"]


# -- render_preference_pair ---------------------------------------------------


def test_render_preference_pair_applies_shared_tools_to_both_sides():
    renderer = ToolPrefixRenderer()
    pair = render_preference_pair(
        {"messages": _msgs("good")}, {"messages": _msgs("bad")}, renderer=renderer, tokenizer=None, tools=TOOLS
    )
    assert pair is not None
    assert len(renderer.calls) == 2
    for call in renderer.calls:
        assert call[0]["content"] == "TOOLS:get_weather"


def test_render_preference_pair_reads_tools_from_items():
    renderer = ToolPrefixRenderer()
    render_preference_pair(
        {"messages": _msgs("good"), "tools": TOOLS},
        {"messages": _msgs("bad"), "tools": TOOLS},
        renderer=renderer,
        tokenizer=None,
    )
    assert all(call[0]["content"] == "TOOLS:get_weather" for call in renderer.calls)


def test_render_preference_pair_rejects_mismatched_tools():
    other = [{"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}}]
    with pytest.raises(DatasetError, match="different `tools`"):
        render_preference_pair(
            {"messages": _msgs("good"), "tools": TOOLS},
            {"messages": _msgs("bad"), "tools": other},
            renderer=ToolPrefixRenderer(),
            tokenizer=None,
        )


def test_render_preference_pair_without_tools_is_unchanged():
    renderer = ToolPrefixRenderer()
    render_preference_pair({"messages": _msgs("g")}, {"messages": _msgs("b")}, renderer=renderer, tokenizer=None)
    assert all(len(call) == 3 for call in renderer.calls)


# -- normalize_preference_row / load_preference_dataset -----------------------


def test_normalize_chosen_rejected_row_keeps_top_level_tools():
    row = {"chosen": {"messages": _msgs("g")}, "rejected": {"messages": _msgs("b")}, "tools": TOOLS}
    assert normalize_preference_row(row)["tools"] == TOOLS


def test_normalize_samples_row_keeps_top_level_tools():
    row = {
        "tools": TOOLS,
        "samples": [{"messages": _msgs("g"), "score": 1.0}, {"messages": _msgs("b"), "score": 0.0}],
    }
    assert normalize_preference_row(row)["tools"] == TOOLS


@pytest.mark.parametrize("where", ["row", "input"])
def test_normalize_input_format_keeps_tools(where):
    row = {
        "input": {"messages": [{"role": "user", "content": "weather?"}]},
        "preferred_output": [{"role": "assistant", "content": "g"}],
        "non_preferred_output": [{"role": "assistant", "content": "b"}],
    }
    if where == "row":
        row["tools"] = TOOLS
    else:
        row["input"]["tools"] = TOOLS
    assert normalize_preference_row(row)["tools"] == TOOLS


def test_normalize_without_tools_adds_no_tools_key():
    row = {
        "input": "q",
        "preferred_output": "g",
        "non_preferred_output": "b",
    }
    assert "tools" not in normalize_preference_row(row)


def test_load_preference_dataset_keeps_tools_for_every_format(tmp_path):
    rows = [
        {"chosen": {"messages": _msgs("g")}, "rejected": {"messages": _msgs("b")}, "tools": TOOLS},
        {
            "tools": TOOLS,
            "samples": [{"messages": _msgs("g"), "score": 1.0}, {"messages": _msgs("b"), "score": 0.0}],
        },
        {
            "input": {"messages": [{"role": "user", "content": "q"}], "tools": TOOLS},
            "preferred_output": "g",
            "non_preferred_output": "b",
        },
    ]
    path = tmp_path / "prefs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    loaded = load_preference_dataset(str(path))
    assert [pair["tools"] for pair in loaded] == [TOOLS, TOOLS, TOOLS]


def test_explicit_empty_tools_do_not_inherit_shared_declarations() -> None:
    with pytest.raises(DatasetError, match="different `tools`"):
        render_preference_pair(
            {"messages": _msgs("good"), "tools": []},
            {"messages": _msgs("bad")},
            renderer=ToolPrefixRenderer(),
            tokenizer=None,
            tools=TOOLS,
        )


def test_tool_calls_survive_preference_rendering() -> None:
    renderer = ToolPrefixRenderer()

    def item(city: str) -> dict:
        messages = _msgs("")
        messages[-1]["tool_calls"] = [
            {
                "type": "function",
                "id": "call_1",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
            }
        ]
        return {"messages": messages}

    render_preference_pair(item("Paris"), item("Rome"), renderer=renderer, tokenizer=None, tools=TOOLS)
    assert len(renderer.calls) == 2
    for messages, city in zip(renderer.calls, ("Paris", "Rome"), strict=True):
        assert messages[0]["content"] == "TOOLS:get_weather"
        (call,) = messages[-1]["tool_calls"]
        assert call.function.name == "get_weather"
        assert json.loads(call.function.arguments) == {"city": city}


def test_null_tools_inherit_input_and_shared_declarations() -> None:
    pair = normalize_preference_row(
        {
            "tools": None,
            "input": {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS},
            "preferred_output": "Paris",
            "non_preferred_output": "Rome",
        }
    )
    assert pair is not None and pair["tools"] == TOOLS
    renderer = ToolPrefixRenderer()
    render_preference_pair(
        {**pair["chosen"], "tools": None},
        pair["rejected"],
        renderer=renderer,
        tokenizer=None,
        tools=pair["tools"],
    )
    assert [messages[0]["content"] for messages in renderer.calls] == ["TOOLS:get_weather"] * 2


def test_shared_tools_keep_the_first_system_declaration() -> None:
    messages = _msgs("answer")
    messages[0]["tools"] = [{"type": "function", "function": {"name": "other"}}]
    renderer = ToolPrefixRenderer()
    render_messages_to_datum(messages, renderer=renderer, tools=TOOLS)
    prefix, system, user, assistant = renderer.calls[0]
    assert prefix["content"] == "TOOLS:get_weather"
    assert system == messages[0]


def test_equal_schemas_render_in_one_key_order() -> None:
    class OrderedRenderer(ToolPrefixRenderer):
        def create_conversation_prefix_with_tools(self, tools: list[dict], system_prompt: str = "") -> list[Message]:
            return [Message(role="system", content=json.dumps(tools))]

    renderer = OrderedRenderer()
    reordered = [{"type": "function", "function": dict(reversed(list(TOOLS[0]["function"].items())))}]
    render_preference_pair(
        {"messages": _msgs("good"), "tools": TOOLS},
        {"messages": _msgs("bad"), "tools": reordered},
        renderer=renderer,
        tokenizer=None,
    )
    chosen, rejected = renderer.calls
    assert chosen[0]["content"] == rejected[0]["content"]
