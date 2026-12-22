"""Shared Qwen4 tool body parser for training and the lightweight TITO runtime."""

import json
import re
from collections.abc import Callable

from training.renderer.tito._errors import renderer_parse_error
from training.renderer.tito.shared import parse_xml_tool_argument


def _parse_function(body: str, tools: list[dict], *, allow_crlf: bool) -> dict[str, str] | None:
    """Strip just the protocol's framing newlines. Whitespace inside values is data."""
    # Infer framing from the opening line. An optional CR at the end of
    # every value would silently strip a literal CR from LF-framed data.
    nl = "\r\n" if allow_crlf and body.startswith("\r\n") else "\n"
    match = re.fullmatch(rf"{nl}<function=([^>\r\n]+)>{nl}(.*?)</function>{nl}", body, re.DOTALL)
    if not match:
        return None
    name, parameters = match.groups()
    parameter = re.compile(rf"<parameter=([^>\r\n]+)>{nl}(.*?){nl}</parameter>{nl}", re.DOTALL)
    args = {}
    pos = 0
    while pos < len(parameters):
        item = parameter.match(parameters, pos)
        if not item:
            return None
        key, value = item.groups()
        if key in args:
            return None
        args[key] = parse_xml_tool_argument(value, parameter_name=key, tool_name=name, tools=tools)
        pos = item.end()
    return {"name": name, "arguments": json.dumps(args)}


def parse_tool_calls(
    ids: list[int],
    open_id: int,
    close_id: int,
    decode: Callable[[list[int]], str],
    specs: list[dict] | None,
    *,
    allow_crlf: bool,
) -> list[dict[str, str]]:
    """Parse complete calls only. Standalone historical decoding has no schema."""
    tools = [spec if "function" in spec else {"function": spec} for spec in specs or []]
    allowed = {(tool.get("function") or {}).get("name") for tool in tools}
    calls = []
    start = 0
    while start < len(ids):
        try:
            end = ids.index(close_id, start + 1)
        except ValueError as exc:
            raise renderer_parse_error("Missing Qwen4 tool close", reason_code="tool_unparsed_boundary") from exc
        if ids[start] != open_id or open_id in ids[start + 1 : end]:
            raise renderer_parse_error("Invalid Qwen4 tool boundary", reason_code="tool_unparsed_boundary")
        function = _parse_function(decode(ids[start + 1 : end]), tools, allow_crlf=allow_crlf)
        if function is None:
            raise renderer_parse_error("Invalid Qwen4 tool body", reason_code="tool_unparsed_content")
        if specs is not None and function["name"] not in allowed:
            raise renderer_parse_error("Undeclared Qwen4 tool", reason_code="tool_unknown_name")
        calls.append(function)
        start = end + 1
        if start < len(ids) and ids[start] != open_id:
            next_call = ids.index(open_id, start) if open_id in ids[start:] else len(ids)
            if close_id in ids[start:next_call]:
                raise renderer_parse_error("Unexpected Qwen4 tool close", reason_code="tool_unparsed_boundary")
            if decode(ids[start:next_call]).strip():
                raise renderer_parse_error("Text after a Qwen4 tool call", reason_code="tool_unparsed_content")
            start = next_call
    return calls
