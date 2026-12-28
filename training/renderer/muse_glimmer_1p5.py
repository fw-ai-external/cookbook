"""Training renderer for the Muse Glimmer 1.5 (30B) ATEM chat protocol.

This is a training port of the pinned ``chat_template.jinja`` from
``meta-models/Muse-Glimmer-1.5-30B`` (revision ``4bc2b405``). Like Muse Spark
1.2, Muse Glimmer 1.5 uses the structured ATEM v2 protocol (synthesized system
preamble, ``reasoning_effort`` budgets defaulting to ``xhigh``, ``commentary``
channel, and ``<|patch|>`` image placeholders), with Muse Glimmer 1.5's own
preamble, cutoff date (``2026-02-28``), tool schema rules
(``additionalProperties: false``, deferred/namespace tools, and tool-use
constraints), and NaViT image token counter (``patch_size=14``,
``merge_size=2``, ``max_image_tokens=4096``).

``muse_glimmer_1p5`` is the selectable name and pins ``xhigh``;
``muse_glimmer_1p5_<effort>`` pins one of ``low``, ``medium``, ``high``, or
``xhigh``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from jinja2.exceptions import TemplateError
from training.renderer import RendererError, register_renderer
from training.renderer.base import (
    Message,
    RenderContext,
    RenderedMessage,
    ToolCall,
    ToolSpec,
    image_to_chunk,
)
from training.renderer.message_weights import untrained_synthesized_context
from training.renderer.muse_glimmer import MuseGlimmerImageTokenCounter
from training.renderer.muse_spark import (
    _EOM,
    _EOT,
    _INITIAL_INSTRUCTIONS,
    _MESSAGE,
    _NEXT_SAME_ROLE,
    _REASONING_EFFORT_MAP,
    _RESERVED_RECIPIENTS,
    _RESOLVED_TOOL_NAME,
    _START,
    _SYNTHETIC_SYSTEM,
    _TOOLS_KEY,
    _TOOLS_ROLE,
    MuseSparkOptions,
    MuseSparkRenderer,
    _function,
    _json,
    _replace_reasoning_effort,
    _tool_arguments,
    _tool_id,
    _tool_name,
)
from training.renderer.plugins import register_renderer_image_capability
from training.renderer.reasoning_fields import (
    original_reasoning,
    original_reasoning_content,
)
from training.renderer.tokenizer import Tokenizer

_DEFAULT_CUTOFF_DATE = "2026-02-28"
_DEFAULT_SYSTEM_IDENTITY = (
    "You are an open source large language model trained by Meta Superintelligence Labs"
)
_DEFERRED_RENDER_MODES = frozenset({"tool_name_and_description", "tool_name_only"})


# TEMPORARY DUPLICATION: differs from training.renderer.muse_spark._escape/_render_atem
# by preserving <audio> (Muse Glimmer 1.5's chat_template.jinja does not escape <audio>);
# unify once Muse Spark 1.2 and Muse Glimmer 1.5 share a parameterized escape helper.
def _escape(value: Any) -> str:
    return (
        str(value)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _escape_header(value: Any) -> str:
    return _escape(value).replace("\r", " ").replace("\n", " ")


def _escape_attr(value: Any) -> str:
    return (
        _escape_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


@dataclass(frozen=True)
class MuseGlimmer1p5Options(MuseSparkOptions):
    """Template globals that select Muse Glimmer 1.5's text-generation mode."""

    cutoff_date: str = _DEFAULT_CUTOFF_DATE
    deferred_render_mode: str = "tool_name_and_description"
    response_format: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.deferred_render_mode not in _DEFERRED_RENDER_MODES:
            choices = ", ".join(sorted(_DEFERRED_RENDER_MODES))
            raise ValueError(
                f"Muse Glimmer 1.5 deferred_render_mode must be one of {choices}; "
                f"got {self.deferred_render_mode!r}"
            )


def _format_atem_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, Mapping) or (
        isinstance(value, Iterable) and not isinstance(value, (str, bytes))
    ):
        return _escape(_json(value))
    return _escape(value)


def _render_atem(tool_call: Any) -> str:
    name = _tool_name(tool_call)
    out = f'<atem:function_calls>\n<atem:invoke name="{_escape_attr(name)}">\n'
    for key, value in _tool_arguments(tool_call).items():
        out += (
            f'<atem:parameter name="{_escape_attr(key)}">'
            + _format_atem_value(value)
            + "</atem:parameter>\n"
        )
    return out + "</atem:invoke>\n</atem:function_calls>"


def _validate_tools(tools: Sequence[Mapping[str, Any]]) -> None:
    for tool in tools:
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name") or "")
            if not ns_name:
                raise RendererError("Muse Glimmer 1.5 namespace tool requires a non-empty name")
            for member in tool.get("tools") or []:
                mfn = _function(member)
                mname = str(mfn.get("name") or "")
                if not mname:
                    raise RendererError(
                        "Muse Glimmer 1.5 namespace member requires a non-empty function name"
                    )
            continue
        name = str(_function(tool).get("name") or "")
        if not name:
            raise RendererError("Muse Glimmer 1.5 tool declaration requires a non-empty function name")
        if name in _RESERVED_RECIPIENTS:
            raise RendererError(
                f"Muse Glimmer 1.5 tool name {name!r} conflicts with a reserved message recipient"
            )


def _fn_line(
    name: str,
    fn: Mapping[str, Any],
    deferred: bool,
    *,
    deferred_render_mode: str,
) -> str:
    desc = str(fn.get("description") or "")
    params = fn.get("parameters") if fn.get("parameters") else {}
    if deferred:
        deferred_desc = (
            "" if deferred_render_mode == "tool_name_only" else desc + " "
        ) + "[deferred: use tool_search to load full schema]"
        return (
            '\n{"name": '
            + _escape(_json(name))
            + ', "description": '
            + _escape(_json(deferred_desc))
            + ', "defer_loading": true}'
        )
    if isinstance(params, Mapping) and len(params) == 0:
        rendered_params = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(params, Mapping) and "additionalProperties" not in params:
        rendered_params = _json(params)[:-1] + ', "additionalProperties": false}'
    else:
        rendered_params = _json(params)
    return (
        '\n{"name": '
        + _escape(_json(name))
        + ', "description": '
        + _escape(_json(desc))
        + ', "parameters": '
        + _escape(rendered_params)
        + "}"
    )


def _render_tool_defs(
    tools: Sequence[Mapping[str, Any]],
    *,
    deferred_render_mode: str = "tool_name_and_description",
) -> str:
    _validate_tools(tools)
    out = (
        "In this environment you have access to a set of tools you can use to "
        "answer the user's question.\n\n"
        'You can invoke a function by writing a "<atem:function_calls>" block '
        "like the following:\n"
        '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE'
        "</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists "
        "and objects should use JSON format. Note that spaces for string values "
        "are not stripped. The output is not expected to be valid XML and is "
        "parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
    )
    meta = ""
    fns = ""
    loose = False
    for tool in tools:
        if tool.get("type") == "namespace":
            ns_deferred = bool(tool.get("defer_loading"))
            ns_desc = str(tool.get("description") or "")
            members = list(tool.get("tools") or [])
            has_t = False
            has_f = False
            for member in members:
                d = _function(member).get("defer_loading")
                has_t = has_t or (d is not False)
                has_f = has_f or (d is False)
            if ns_deferred:
                if deferred_render_mode == "tool_name_only":
                    ns_desc = "[deferred: use tool_search to load descriptions and schemas]"
                else:
                    ns_desc = (
                        (ns_desc + " " if ns_desc else "")
                        + "[deferred: use tool_search to discover functions]"
                    )
            meta += (
                '\n{"name": '
                + _escape(_json(tool.get("name") or ""))
                + ', "description": '
                + _escape(_json(ns_desc))
                + (', "has_deferred_functions": true}' if ns_deferred else "}")
            )
            for member in members:
                mfn = _function(member)
                eager = has_t and has_f and mfn.get("defer_loading") is False
                if not ns_deferred or eager or deferred_render_mode == "tool_name_only":
                    member_deferred = (
                        (not eager) if ns_deferred else bool(mfn.get("defer_loading"))
                    )
                    fns += _fn_line(
                        f"{tool.get('name') or ''}.{mfn.get('name') or ''}",
                        mfn,
                        member_deferred,
                        deferred_render_mode=deferred_render_mode,
                    )
        else:
            fn = _function(tool)
            if not loose:
                meta += '\n{"name": "", "description": ""}'
                loose = True
            fns += _fn_line(
                str(fn.get("name") or ""),
                fn,
                bool(fn.get("defer_loading")),
                deferred_render_mode=deferred_render_mode,
            )
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns
    out += (
        "\n\nHere are examples of how to call functions in the tool set. To make "
        "parallel tool calls, emit each call as its own message (one tool call "
        "per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly "
        "as `example_function_name_1` rather than "
        "`example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.'
        'example_function_name_1">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.'
        'example_function_name_2">\n'
        '<atem:parameter name="example_parameter_2">This is the value for the '
        'second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke "
        "multiple tools in parallel, emit them across separate messages in the "
        "same assistant turn, one per message."
    )
    return out


def _render_valid_recipients(tools: Sequence[Mapping[str, Any]]) -> str:
    recipients: list[str] = ['"self"']
    lines = ["Use the appropriate recipient for each message:\n"]
    lines.append('- "self": private reasoning and tool planning.')
    recipients.append('"commentary"')
    lines.append(
        '- "commentary": user-visible intermediate updates while the assistant '
        "will continue working, including messages sent to the user before or "
        "between tool calls."
    )
    if tools:
        first_func: str | None = None
        names: list[str] = []
        for tool in tools:
            if tool.get("type") == "namespace":
                names.append(f"{tool.get('name') or ''}.*")
            elif first_func is None:
                first_func = str(_function(tool).get("name") or "")
                names.append(f"[func_name] (e.g., {first_func})")
        for name in sorted(set(names)):
            recipients.append('"' + _escape_header(name) + '"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.')
    recipients.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed '
        "response or clarification question that waits for the user's reply; do "
        "not use for pre-tool updates or partial responses."
    )
    lines.append("\n# Valid recipients: " + ", ".join(recipients) + ".")
    return "\n".join(lines)


class MuseGlimmer1p5Renderer(MuseSparkRenderer):
    """Whole-conversation Muse Glimmer 1.5 renderer with ATEM loss boundaries."""

    _accepts_raw_tool_declarations = True
    options: MuseGlimmer1p5Options

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        image_processor: Any | None = None,
        options: MuseGlimmer1p5Options | None = None,
    ) -> None:
        super().__init__(
            tokenizer,
            image_processor=image_processor,
            options=options or MuseGlimmer1p5Options(),
        )

    def _content_pieces(
        self,
        content: Any,
        *,
        allow_images: bool = False,
        role: str = "assistant",
        text_transform=None,
    ) -> list[Any]:
        if text_transform is not None:
            raise TypeError("Muse Glimmer 1.5 content escaping is renderer-owned")
        if isinstance(content, str):
            text = _escape(content)
            return [text] if text else []
        if content is None:
            return []

        pieces: list[Any] = []
        for part in content:
            if not isinstance(part, Mapping):
                continue
            part_type = part.get("type", "")
            if role == "system" and part_type in {
                "image",
                "input_image",
                "image_url",
                "video",
                "input_video",
                "video_url",
            }:
                raise RendererError(
                    "Muse Glimmer 1.5 folded system/developer instructions support "
                    "text inputs only; media belongs only in user or tool messages"
                )
            if part_type in {"image", "input_image", "image_url"}:
                if not allow_images:
                    raise RendererError(
                        "Muse Glimmer 1.5 images are supported only in user or tool "
                        f"messages, not {role!r} messages"
                    )
                if self.image_processor is None:
                    raise RendererError(
                        "Muse Glimmer 1.5 image content requires an image processor; "
                        "build the renderer with image loading enabled."
                    )
                image = self._image_payload(part)
                if image is None:
                    raise RendererError("Muse Glimmer 1.5 image content is missing the image payload")
                pieces.append(image_to_chunk(image, self.image_processor))
            elif part_type in {"video", "input_video", "video_url"}:
                raise RendererError(f"Muse Glimmer 1.5 {part_type} content is not supported by training")
            elif part_type in {"text", "input_text", "output_text"}:
                self._append_text_piece(pieces, _escape(str(part.get("text", ""))))
        return pieces

    def _synthetic_system_text(
        self,
        *,
        instructions: Any,
        tools: list[Mapping[str, Any]],
    ) -> str:
        instruction_text = _replace_reasoning_effort(
            "".join(
                self._content_pieces(
                    instructions,
                    allow_images=False,
                    role="system",
                )
            )
        )
        parts = [
            _DEFAULT_SYSTEM_IDENTITY,
            "Knowledge cutoff: " + (self.options.cutoff_date or _DEFAULT_CUTOFF_DATE) + ".",
        ]
        if self.options.include_current_date:
            parts.append("Current date: " + (self.options.current_date or date.today().isoformat()) + ".")
        if instruction_text:
            parts.append(instruction_text)
        if tools:
            parts.append(
                _render_tool_defs(
                    tools,
                    deferred_render_mode=self.options.deferred_render_mode,
                ).strip()
            )
        rf = self.options.response_format
        if (
            isinstance(rf, Mapping)
            and rf.get("type") == "json_schema"
            and isinstance(rf.get("json_schema"), Mapping)
            and isinstance(rf["json_schema"].get("schema"), Mapping)
        ):
            parts.append(
                "In your final response to the user's latest message the output "
                "must adhere to the following json schema: "
                + _escape(_json(rf["json_schema"]["schema"]))
            )
        budget = _REASONING_EFFORT_MAP.get(self.options.reasoning_effort or "")
        if budget is not None and "reasoning strength:" not in instruction_text.lower():
            parts.append(f"Reasoning strength: {budget}.")
        parts.append(_render_valid_recipients(tools).strip())
        return "\n\n".join(parts)

    def create_conversation_prefix_with_tools(
        self,
        tools: list[ToolSpec] | Sequence[Mapping[str, Any]],
        system_prompt: str = "",
    ) -> list[Message]:
        _validate_tools(tools)
        prefix: list[Message] = [Message(role=_TOOLS_ROLE, content="", **{_TOOLS_KEY: list(tools)})]
        if system_prompt:
            prefix.append(Message(role="system", content=system_prompt))
        return prefix

    def _preprocess(self, messages: list[Message]) -> list[Message]:
        tools: list[Mapping[str, Any]] = []
        actual: list[Message] = []
        for message in messages:
            if message.get("role") == _TOOLS_ROLE:
                tools.extend(message.get(_TOOLS_KEY, []))
            else:
                actual.append(dict(message))
        _validate_tools(tools)
        if self.options.required_tool is not None:
            declared_names: set[str] = set()
            for tool in tools:
                if tool.get("type") == "namespace":
                    ns_name = str(tool.get("name") or "")
                    for member in tool.get("tools") or []:
                        declared_names.add(f"{ns_name}.{_function(member).get('name') or ''}")
                else:
                    declared_names.add(str(_function(tool).get("name") or ""))
            if self.options.required_tool not in declared_names:
                raise ValueError("required tool is not present in the conversation tools")

        instructions: Any = None
        if actual and actual[0].get("role") in {"system", "developer"}:
            instructions = actual.pop(0).get("content")

        synthetic = Message(
            role="system",
            content="",
            **{
                _SYNTHETIC_SYSTEM: True,
                _INITIAL_INSTRUCTIONS: instructions,
                _TOOLS_KEY: tools,
            },
        )
        rendered = [synthetic, *actual]

        for index, message in enumerate(rendered):
            message[_TOOLS_KEY] = tools
            if message.get("role") == "tool" and not message.get("name"):
                call_id = message.get("tool_call_id")
                resolved = str(call_id) if call_id else ""
                for candidate in rendered:
                    for call in candidate.get("tool_calls") or []:
                        if call_id is not None and _tool_id(call) == call_id:
                            resolved = _tool_name(call)
                if not resolved:
                    raise TemplateError("tool message has no name and no matching tool_call_id")
                message[_RESOLVED_TOOL_NAME] = resolved
            message[_NEXT_SAME_ROLE] = bool(
                index + 1 < len(rendered) and rendered[index + 1].get("role") == message.get("role")
            )
        return untrained_synthesized_context(rendered)

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        del ctx
        role = message.get("role")
        if role == "system" and message.get(_SYNTHETIC_SYSTEM):
            body = self._synthetic_system_text(
                instructions=message.get(_INITIAL_INSTRUCTIONS),
                tools=list(message.get(_TOOLS_KEY, [])),
            )
            return RenderedMessage(
                header=self._encode(_START + "system" + _MESSAGE),
                output=[self._encode(body + _EOT)],
            )
        if role in {"system", "developer"}:
            pieces = self._content_pieces(
                message.get("content"),
                allow_images=False,
                role=str(role),
            )
            self._append_text_piece(pieces, _EOT)
            return RenderedMessage(
                header=self._encode(_START + str(role) + _MESSAGE),
                output=self._encode_pieces(pieces),
            )
        if role == "user":
            prefix = ""
            if message.get("render_timestamp") and message.get("timestamp"):
                timestamp = message["timestamp"]
                if isinstance(timestamp, str):
                    prefix = "[" + _escape_header(timestamp) + "] "
                elif hasattr(timestamp, "strftime"):
                    prefix = "[" + timestamp.strftime("%a %Y-%m-%d %H:%M %Z").strip() + "] "
            pieces = [prefix] if prefix else []
            for piece in self._content_pieces(
                message.get("content"),
                allow_images=True,
                role="user",
            ):
                if isinstance(piece, str):
                    self._append_text_piece(pieces, piece)
                else:
                    pieces.append(piece)
            self._append_text_piece(pieces, _EOT)
            return RenderedMessage(
                header=self._encode(_START + "user" + _MESSAGE),
                output=self._encode_pieces(pieces),
            )
        if role == "tool":
            name = str(
                message.get("name")
                or message.get(_RESOLVED_TOOL_NAME)
                or message.get("tool_call_id")
                or ""
            )
            if not name:
                raise TemplateError("tool message has no name and no matching tool_call_id")
            pieces = [f'<tool_output name="{_escape_attr(name)}">\n']
            for piece in self._content_pieces(
                message.get("content"),
                allow_images=True,
                role="tool",
            ):
                if isinstance(piece, str):
                    self._append_text_piece(pieces, piece)
                else:
                    pieces.append(piece)
            self._append_text_piece(pieces, "\n</tool_output>" + _EOT)
            return RenderedMessage(
                header=self._encode(_START + "tool " + _escape_header(name) + _MESSAGE),
                output=self._encode_pieces(pieces),
            )
        if role == "assistant":
            has_reasoning_content, reasoning_content = original_reasoning_content(message)
            has_reasoning, fallback_reasoning = original_reasoning(message)
            if has_reasoning_content and reasoning_content:
                reasoning = reasoning_content
            elif has_reasoning and fallback_reasoning:
                reasoning = fallback_reasoning
            elif not has_reasoning_content and not has_reasoning and isinstance(message.get("content"), list):
                reasoning = "".join(
                    part["thinking"]
                    for part in message["content"]
                    if isinstance(part, Mapping)
                    and part.get("type") == "thinking"
                    and isinstance(part.get("thinking"), str)
                    and part["thinking"]
                )
            else:
                reasoning = ""
            reasoning = _escape(reasoning) if reasoning else ""
            tool_calls = message.get("tool_calls") or []
            body_pieces = self._content_pieces(
                message.get("content"),
                allow_images=False,
                role="assistant",
            )
            pieces: list[str] = []

            if reasoning:
                pieces.append(" to=self" + _MESSAGE + reasoning + _EOM)

            emits_followup = bool(tool_calls) or bool(body_pieces) or not reasoning
            if reasoning and emits_followup:
                pieces.append(_START + "assistant")

            if tool_calls:
                if body_pieces:
                    pieces.append(" to=commentary" + _MESSAGE)
                    for piece in body_pieces:
                        self._append_text_piece(pieces, piece)
                    self._append_text_piece(pieces, _EOM + _START + "assistant")
                for index, call in enumerate(tool_calls):
                    name = _tool_name(call)
                    ending = (
                        _EOM
                        if index < len(tool_calls) - 1 or message.get(_NEXT_SAME_ROLE)
                        else _EOT
                    )
                    pieces.append(
                        " to=" + _escape_header(name) + _MESSAGE + _render_atem(call) + ending
                    )
                    if index < len(tool_calls) - 1:
                        pieces.append(_START + "assistant")
            elif emits_followup:
                recipient = str(message.get("recipient") or "user")
                if recipient == "user":
                    end_turn = True
                elif recipient in {"self", "commentary"}:
                    end_turn = False
                elif message.get("end_turn") is not None:
                    end_turn = bool(message.get("end_turn"))
                else:
                    end_turn = False
                pieces.append(" to=" + _escape_header(recipient) + _MESSAGE)
                for piece in body_pieces:
                    self._append_text_piece(pieces, piece)
                self._append_text_piece(pieces, _EOT if end_turn else _EOM)
            return RenderedMessage(
                header=self._encode(_START + "assistant"),
                output=self._encode_pieces(pieces),
            )
        return RenderedMessage(header=None, output=[])


def _factory(
    reasoning_effort: str,
) -> Callable[[Tokenizer, Any], MuseGlimmer1p5Renderer]:
    def _build(tokenizer: Tokenizer, image_processor: Any = None) -> MuseGlimmer1p5Renderer:
        return MuseGlimmer1p5Renderer(
            tokenizer,
            image_processor=image_processor,
            options=MuseGlimmer1p5Options(reasoning_effort=reasoning_effort),
        )

    return _build


def _image_processor_factory(model_name: str, **_kwargs: Any) -> MuseGlimmerImageTokenCounter:
    return MuseGlimmerImageTokenCounter.from_pretrained(model_name)


register_renderer("muse_glimmer_1p5", _factory("xhigh"))
register_renderer_image_capability(
    "muse_glimmer_1p5",
    _image_processor_factory,
    supports_images=True,
    supports_tool_images=True,
)
for _effort in _REASONING_EFFORT_MAP:
    _name = f"muse_glimmer_1p5_{_effort}"
    register_renderer(_name, _factory(_effort))
    register_renderer_image_capability(
        _name,
        _image_processor_factory,
        supports_images=True,
        supports_tool_images=True,
    )
