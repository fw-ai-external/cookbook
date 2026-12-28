"""Certified Muse Glimmer 1.5 (30B) ATEM TITO renderer.

Production TITO certifies full-history rendering only against the pinned
``meta-models/Muse-Glimmer-1.5-30B`` tokenizer and ``chat_template.jinja``
(revision ``4bc2b405``). Prompt rendering pins ``reasoning_effort`` to the
selected certification tier and suppresses wall-clock ``current_date`` drift so
the prompt prefix stays bit-stable across multi-turn rollouts.
"""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fireworks.training.sdk import TITOChatRequest, TITOError, TITOParseError
from training.renderer.tito.muse_spark import (
    _ATEM_ARG_RE,
    _ATEM_CALL_RE,
    _EOM,
    _EOT,
    _IMAGE_PART_TYPES,
    _MESSAGE,
    _RESERVED_RECIPIENTS,
    _SEGMENT_SEPARATOR,
    _START,
    MuseSparkTITORenderer,
)
from training.renderer.tito.shared import (
    TITORendererCertification,
    _normalize_template_messages,
    _plain,
    validate_no_dynamic_template_fields,
)

MUSE_GLIMMER_1P5_RENDERER_NAME = "muse_glimmer_1p5"
MUSE_GLIMMER_1P5_EFFORT_RENDERERS = (
    "muse_glimmer_1p5_low",
    "muse_glimmer_1p5_medium",
    "muse_glimmer_1p5_high",
    "muse_glimmer_1p5_xhigh",
)
# Pinned against meta-models/Muse-Glimmer-1.5-30B revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
# loaded with trust_remote_code=False via TokenizersBackend.
MUSE_GLIMMER_1P5_TOKENIZER_FINGERPRINT = (
    "fa961984bca2e73e758c7052f565e36ee59cf695a1d25156e79edf1353894ec8"
)
_CERTIFICATION_PREFIX = "muse-glimmer-1p5-30b"
_CERTIFICATION_REVISION = "4bc2b405-v1"
_DEFAULT_EFFORT = "xhigh"
_EFFORTS = ("low", "medium", "high", "xhigh")


def _normalize_function_body(function: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": function.get("name"),
        "description": function.get("description"),
        "parameters": _plain(function.get("parameters") or {}),
    }
    if function.get("defer_loading") is not None:
        out["defer_loading"] = bool(function["defer_loading"])
    return out


def _normalize_glimmer_1p5_tools(
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw_tool in tools:
        tool = _plain(raw_tool)
        if tool.get("type") == "namespace":
            members = tool.get("tools")
            if isinstance(members, list):
                tool["tools"] = _normalize_glimmer_1p5_tools(members)
            normalized.append(tool)
            continue
        function = tool.get("function")
        if isinstance(function, dict):
            tool["function"] = _normalize_function_body(function)
            if tool.get("defer_loading") is not None and "defer_loading" not in tool["function"]:
                tool["function"]["defer_loading"] = bool(tool["defer_loading"])
            normalized.append(tool)
            continue
        normalized.append(tool)
    return normalized


def _declared_tool_schemas(
    tools: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    schemas: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name") or "")
            if not ns_name:
                continue
            for member in tool.get("tools") or ():
                if not isinstance(member, Mapping):
                    continue
                fn = member.get("function") if isinstance(member.get("function"), Mapping) else member
                member_name = str(fn.get("name") or "")
                if member_name:
                    schemas[f"{ns_name}.{member_name}"] = fn
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        name = str(fn.get("name") or "")
        if name:
            schemas[name] = fn
    return schemas


def _parse_schema_aware_argument(
    value: str,
    *,
    parameter_name: str,
    function_schema: Mapping[str, Any] | None,
) -> Any:
    if isinstance(function_schema, Mapping):
        parameters = function_schema.get("parameters") or {}
        if isinstance(parameters, Mapping):
            properties = parameters.get("properties") or {}
            prop_schema = properties.get(parameter_name) if isinstance(properties, Mapping) else None
            if isinstance(prop_schema, Mapping) and prop_schema.get("type") == "string":
                return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


class MuseGlimmer1p5TITORenderer(MuseSparkTITORenderer):
    """TITO renderer for the pinned Muse Glimmer 1.5 (30B) ATEM protocol."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        certification: TITORendererCertification,
        reasoning_effort: str = _DEFAULT_EFFORT,
    ) -> None:
        super().__init__(
            tokenizer,
            certification=certification,
            reasoning_effort=reasoning_effort,
        )
        self.renderer_id = (
            next(iter(certification.renderer_names))
            if len(certification.renderer_names) == 1
            else MUSE_GLIMMER_1P5_RENDERER_NAME
        )

    def _validate_request(self, request: TITOChatRequest) -> None:
        validate_no_dynamic_template_fields(request)
        for tool in request.tools:
            if tool.get("type") == "namespace":
                ns_name = str(tool.get("name") or "")
                if not ns_name:
                    raise TITOError(
                        "tito_invalid_request",
                        400,
                        "Muse Glimmer 1.5 namespace tool requires a non-empty name",
                    )
                for member in tool.get("tools") or ():
                    fn = member.get("function") if isinstance(member.get("function"), Mapping) else member
                    member_name = str(fn.get("name") or "")
                    if not member_name:
                        raise TITOError(
                            "tito_invalid_request",
                            400,
                            "Muse Glimmer 1.5 namespace member requires a non-empty function name",
                        )
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
            name = str(fn.get("name") or "")
            if name in _RESERVED_RECIPIENTS:
                raise TITOError(
                    "tito_invalid_request",
                    400,
                    f"Muse Glimmer 1.5 reserves the {name!r} recipient; a tool cannot use it as its function name",
                )
        for message in request.messages:
            content = message.get("content")
            if isinstance(content, str) or content is None:
                continue
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                part_type = str(part.get("type", ""))
                if part_type in _IMAGE_PART_TYPES:
                    raise TITOError(
                        "tito_invalid_request",
                        400,
                        "Muse Glimmer 1.5 TITO rollouts are text-only; media content "
                        "requires an out-of-band payload that an exact-token rollout does not carry",
                    )
                if part_type == "tool_reference":
                    raise TITOError(
                        "tito_invalid_request",
                        400,
                        "Muse Glimmer 1.5 TITO does not expand tool_reference content parts; "
                        "pass expanded tool schemas as text instead",
                    )

    def _template_inputs(
        self,
        request: TITOChatRequest,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        wire = request.wire_value()
        if wire is not None:
            messages = wire.get("messages") or ()
            tools = wire.get("tools") or ()
        else:
            messages = request.messages
            tools = request.tools
        return _normalize_template_messages(messages), _normalize_glimmer_1p5_tools(tools)

    def _parse_calls_with_schemas(
        self,
        payload: str,
        tool_schemas: Mapping[str, Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for match in _ATEM_CALL_RE.finditer(payload):
            name = html.unescape(match.group("name"))
            if not name:
                raise TITOParseError("Muse Glimmer 1.5 tool call is missing a name")
            fn_schema = tool_schemas.get(name)
            arguments = {
                html.unescape(item.group("name")): _parse_schema_aware_argument(
                    item.group("value"),
                    parameter_name=html.unescape(item.group("name")),
                    function_schema=fn_schema,
                )
                for item in _ATEM_ARG_RE.finditer(match.group("body"))
            }
            residue = _ATEM_ARG_RE.sub("", match.group("body")).strip()
            if residue:
                raise TITOParseError(f"unparsed Muse Glimmer 1.5 tool-call content: {residue!r}")
            calls.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
        return calls

    def _parse_message(
        self,
        request: TITOChatRequest,
        completion_ids: Sequence[int],
    ) -> tuple[dict[str, Any], bool]:
        text = str(self.tokenizer.decode([int(token) for token in completion_ids]))
        stop_at = text.find(_EOT)
        clean = stop_at >= 0
        if clean:
            text = text[:stop_at]
        text = text.removesuffix(_EOM)
        text = text.removeprefix(_START + "assistant")

        tool_schemas = _declared_tool_schemas(request.tools)
        kinds: list[str] = []
        reasoning_parts: list[str] = []
        visible_parts: list[str] = []
        calls: list[dict[str, Any]] = []
        visible_recipient: str | None = None
        for segment in text.split(_SEGMENT_SEPARATOR):
            if _MESSAGE not in segment:
                if segment.strip():
                    raise TITOParseError("Muse Glimmer 1.5 segment has no message boundary")
                continue
            recipient, payload = segment.split(_MESSAGE, 1)
            if not recipient.startswith(" to="):
                raise TITOParseError("Muse Glimmer 1.5 segment is missing its recipient")
            recipient = recipient[len(" to=") :]
            if recipient == "self":
                kinds.append("reasoning")
                reasoning_parts.append(payload)
                continue
            if recipient in {"commentary", "user"}:
                kinds.append("visible")
                visible_parts.append(payload)
                visible_recipient = recipient
                continue
            segment_calls = self._parse_calls_with_schemas(payload, tool_schemas)
            if not segment_calls:
                raise TITOParseError(f"unknown Muse Glimmer 1.5 recipient {recipient!r}")
            kinds.append("tool")
            calls.extend(segment_calls)
        self._reject_unrepresentable_shape(kinds, visible_recipient)

        if calls and (
            not tool_schemas
            or any(str(call["function"]["name"]) not in tool_schemas for call in calls)
        ):
            raise TITOParseError("Muse Glimmer 1.5 tool call names are absent from the request")

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(visible_parts),
        }
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if calls:
            message["tool_calls"] = calls
        elif visible_recipient == "commentary":
            message["recipient"] = "commentary"
        return message, clean


def _make_factory(
    effort: str,
) -> Callable[[Any, TITORendererCertification], MuseGlimmer1p5TITORenderer]:
    def _factory(
        tokenizer: Any,
        certification: TITORendererCertification,
    ) -> MuseGlimmer1p5TITORenderer:
        return MuseGlimmer1p5TITORenderer(
            tokenizer,
            certification=certification,
            reasoning_effort=effort,
        )

    return _factory


def muse_glimmer_1p5_certifications() -> tuple[TITORendererCertification, ...]:
    """Build the four pinned Muse Glimmer 1.5 effort certifications."""
    certifications: list[TITORendererCertification] = []
    for effort in _EFFORTS:
        names = {f"{MUSE_GLIMMER_1P5_RENDERER_NAME}_{effort}"}
        if effort == _DEFAULT_EFFORT:
            names.add(MUSE_GLIMMER_1P5_RENDERER_NAME)
        certifications.append(
            TITORendererCertification(
                certification_id=f"{_CERTIFICATION_PREFIX}-{effort}@{_CERTIFICATION_REVISION}",
                renderer_names=frozenset(names),
                tokenizer_fingerprint=MUSE_GLIMMER_1P5_TOKENIZER_FINGERPRINT,
                renderer_factory=_make_factory(effort),
            )
        )
    return tuple(certifications)
