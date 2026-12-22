"""Qwen4 conversations using the model's native segmented tokenizer."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable

from fireworks.training import sdk

from training.renderer import register_renderer
from training.renderer.base import (
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    Role,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    image_to_chunk,
)
from training.renderer.errors import RendererError
from training.renderer.reasoning_fields import (
    original_reasoning,
    original_reasoning_content,
)
from training.renderer.tokenizer import Tokenizer
from training.renderer.tito.shared import parse_xml_tool_argument


@runtime_checkable
class _SegmentedTokenizer(Protocol):
    def tokenize_segment(self, text: str, *, allow_special: bool) -> list[int]: ...


class Qwen4Renderer(Renderer):
    """Keep reasoning history and score only the answer following the closing think token."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        super().__init__(tokenizer)
        if not isinstance(tokenizer, _SegmentedTokenizer):
            raise RendererError("Qwen4 requires the native Qwen4 tokenizer with tokenize_segment.")
        self._end = self._control("<|im_end|>")
        self._eos = (self._end, self._control("<|endoftext|>"))
        self._close = self._control("</think>")
        self._tool = self._control("<tool_call>")
        # The native default includes a reasoning-effort system message even
        # when the caller supplies no system message.
        self._preamble = self._template([], generate=False)

    def _control(self, marker: str) -> int:
        ids = self.tokenizer.tokenize_segment(marker, allow_special=True)
        if len(ids) != 1:
            raise RendererError(f"Expected one Qwen4 control token for {marker!r}.")
        return ids[0]

    def _template(self, messages: list[dict], *, generate: bool) -> list[int]:
        # Rendering to a string first would let literal markers in user text
        # become control IDs and would merge tokens across segment boundaries.
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=generate,
            preserve_thinking=True,
        )

    @property
    def has_extension_property(self) -> bool:
        return True

    def get_stop_sequences(self) -> list[int]:
        # Qwen4 serving stops on both native EOS IDs. The completions SDK
        # decodes extra stop IDs to text, which would also stop ordinary
        # BPE tokens spelling a literal marker inside the answer.
        return []

    def create_conversation_prefix_with_tools(self, tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
        if tools:
            raise RendererError("The Qwen4 text renderer does not support tools.")
        return [{"role": "system", "content": system_prompt}] if system_prompt else []

    def to_openai_message(self, message: Message) -> dict[str, Any]:
        if (
            message["role"] not in {"system", "developer", "user", "assistant"}
            or message.get("tools")
            or message.get("tool_calls")
            or message.get("unparsed_tool_calls")
        ):
            raise RendererError("The Qwen4 text renderer does not support tools.")
        content = message.get("content")
        thoughts = []
        if isinstance(content, list):
            # Native text parts may be strings or objects. Adjacent parts
            # must remain separate BPE segments.
            text_parts = []
            for part in content:
                if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text"):
                    text_parts.append(part)
                elif isinstance(part, dict) and part.get("type") == "thinking":
                    thoughts.append(part["thinking"])
                else:
                    raise RendererError("Qwen4 training supports text and reasoning only.")
            content = text_parts
        elif content is not None and not isinstance(content, str):
            raise RendererError("Qwen4 training supports text and reasoning only.")
        result = {"role": message["role"], "content": content}
        if message["role"] == "assistant":
            present, reasoning = original_reasoning_content(message)
            if not present:
                present, reasoning = original_reasoning(message)
            if not present:
                reasoning = "".join(thoughts)
            result["reasoning_content"] = reasoning
        return result

    def build_generation_prompt(
        self,
        messages: list[Message],
        role: Role = "assistant",
        prefill: str | None = None,
    ) -> sdk.ModelInput:
        if role != "assistant":
            raise RendererError("Qwen4 generation requires the assistant role.")
        ids = self._template([self.to_openai_message(m) for m in messages], generate=True)
        if prefill:
            ids.extend(self.tokenizer.tokenize_segment(prefill, allow_special=False))
        return sdk.ModelInput(chunks=[sdk.EncodedTextChunk(tokens=ids)])

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        # With preserved history, each turn has the same encoding alone and
        # in context. Keep the system preamble once. The newline after EOS
        # belongs to the next observation, never to the sampled action.
        raw = self.to_openai_message(message)
        ids = self._template([raw], generate=False)
        role = "system" if raw["role"] == "developer" else raw["role"]
        header = f"<|im_start|>{role}\n" + ("<think>" if role == "assistant" else "")
        prefix = self._preamble + self.tokenizer.tokenize_segment(header, allow_special=True)
        newline = [self._control("\n")]
        if ids[: len(prefix)] != prefix or ids[-2:] != [self._end, *newline]:
            raise RendererError("Unexpected Qwen4 turn boundaries.")
        start = newline + prefix[len(self._preamble) :] if ctx.idx else prefix
        return RenderedMessage(
            header=sdk.EncodedTextChunk(tokens=start),
            output=[sdk.EncodedTextChunk(tokens=ids[len(prefix) : -1])],
        )

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        # The prompt already contains the opening <think>. A truncated thought
        # must never leak into the answer passed to a reward function.
        end = next((i for i, token in enumerate(response) if token in self._eos), len(response))
        body = response[:end]
        closed = self._close in body
        split = body.index(self._close) if closed else len(body)
        message: Message = {"role": "assistant", "content": []}
        if split:
            message["content"].append({"type": "thinking", "thinking": self.tokenizer.decode(body[:split])})
        answer = body[split + 1 :]
        # Graders can ignore the termination status. Withhold the answer
        # for malformed control sequences, including data after the first
        # EOS. Ordinary BPE text that quotes these markers is unaffected.
        if self._tool in answer or self._close in answer or end < len(response) - 1:
            return message, ParseTermination.MALFORMED
        if answer:
            message["content"].append({"type": "text", "text": self.tokenizer.decode(answer)})
        if closed and end == len(response) - 1:
            return message, ParseTermination.STOP_SEQUENCE
        return message, ParseTermination.MALFORMED


def _factory(tokenizer: Tokenizer, image_processor: Any = None) -> Qwen4Renderer:
    return Qwen4Renderer(tokenizer)


register_renderer("qwen4", _factory)


def _parse_function(body: str, tools: list[dict]) -> ToolCall | None:
    """Strip just the protocol's framing newlines. Whitespace inside values is data."""
    match = re.fullmatch(r"\r?\n<function=([^>\r\n]+)>\r?\n(.*?)</function>\r?\n", body, re.DOTALL)
    if not match:
        return None
    name, parameters = match.groups()
    args = {}
    pos = 0
    while pos < len(parameters):
        item = _PARAMETER.match(parameters, pos)
        if not item:
            return None
        key, value = item.groups()
        if key in args:
            return None
        args[key] = parse_xml_tool_argument(value, parameter_name=key, tool_name=name, tools=tools)
        pos = item.end()
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)))


_PARAMETER = re.compile(r"<parameter=([^>\r\n]+)>\r?\n(.*?)\r?\n</parameter>\r?\n", re.DOTALL)


class Qwen4VLRenderer(Qwen4Renderer):
    """Opt-in image and tool turns with the canonical empty reasoning prefill."""

    _preserves_explicit_empty_system_with_tools = True

    def __init__(self, tokenizer: Tokenizer, image_processor: Any = None) -> None:
        super().__init__(tokenizer)
        self.image_processor = image_processor
        self.image_placeholder_token_id = self._control("<|image_pad|>")
        self._tool_end = self._control("</tool_call>")
        self._think = self._control("<think>")
        self._vision_start = self._control("<|vision_start|>")
        self._vision_end = self._control("<|vision_end|>")

    def _template(self, messages: list[dict], *, generate: bool, tools=None) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=generate,
            preserve_thinking=True,
            enable_thinking=False,
        )

    def create_conversation_prefix_with_tools(self, tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
        # Qwen4 places declarations in its synthetic effort turn, before the
        # caller's own system turn. Keep the schema on the message, never on
        # the renderer shared by concurrent episodes.
        prefix = [{"role": "system", "content": "", "tools": tools}] if tools else []
        if system_prompt:
            prefix.append({"role": "system", "content": system_prompt})
        return prefix

    def _chunks(self, ids: list[int], images: list) -> list[sdk.types.ModelInputChunk]:
        # Only control IDs are placeholders. Text spelling a marker is BPE data.
        slots = [i for i, token in enumerate(ids) if token == self.image_placeholder_token_id]
        if len(slots) != len(images):
            raise RendererError("Qwen4 image count differs from the native template.")
        if images and self.image_processor is None:
            raise RendererError("Qwen4 image input requires an image processor.")
        chunks = []
        start = 0
        for i, image in zip(slots, images, strict=True):
            if not i or ids[i - 1] != self._vision_start or ids[i + 1 : i + 2] != [self._vision_end]:
                raise RendererError("Unexpected Qwen4 image boundaries.")
            chunks.append(sdk.EncodedTextChunk(tokens=ids[start:i]))
            chunks.append(image_to_chunk(image, self.image_processor))
            start = i + 1
        if start < len(ids):
            chunks.append(sdk.EncodedTextChunk(tokens=ids[start:]))
        return chunks

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        if tools := message.get("tools"):
            if ctx.idx or message["role"] != "system" or message["content"]:
                raise RendererError("Qwen4 tool declarations require a leading tools prefix.")
            ids = self._template([], generate=False, tools=tools)
            return RenderedMessage(header=sdk.EncodedTextChunk(tokens=ids[:-1]), output=[])
        role = message["role"]
        content = message["content"]
        images = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    if role != "user" or "image" not in part:
                        raise RendererError("Qwen4 images require a user turn and image data.")
                    images.append(part["image"])
        if images:
            if any(part.get("type") not in ("image", "text") for part in content if isinstance(part, dict)):
                raise RendererError("Unsupported Qwen4 image content.")
            raw = {
                "role": role,
                "content": [
                    {"type": "image"} if isinstance(part, dict) and part["type"] == "image" else part
                    for part in content
                ],
            }
        elif role == "tool":
            if not isinstance(content, str) and not (
                isinstance(content, list)
                and all(isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text") for p in content)
            ):
                raise RendererError("Qwen4 tool results must be text.")
            raw = {"role": "tool", "content": content}
        else:
            raw = super().to_openai_message({**message, "tool_calls": []})
        if calls := message.get("tool_calls"):
            if role != "assistant":
                raise RendererError("Only Qwen4 assistant turns can call tools.")
            raw["tool_calls"] = [call if isinstance(call, dict) else call.model_dump(mode="json") for call in calls]
        ids = self._template([raw], generate=False)
        role = "system" if role == "developer" else role
        header = f"<|im_start|>{role}\n" + ("<think>" if role == "assistant" else "")
        prefix = self._preamble + self.tokenizer.tokenize_segment(header, allow_special=True)
        newline = [self._control("\n")]
        if role == "assistant" and ids[len(prefix) : len(prefix) + 1] == [self._close]:
            prefix.append(self._close)
        if ids[: len(prefix)] != prefix or ids[-2:] != [self._end, *newline]:
            raise RendererError("Unexpected Qwen4 turn boundaries.")
        start = newline + prefix[len(self._preamble) :] if ctx.idx else prefix
        return RenderedMessage(
            header=sdk.EncodedTextChunk(tokens=start), output=self._chunks(ids[len(prefix) : -1], images)
        )

    @staticmethod
    def _ordered(messages: list[Message]) -> list[Message]:
        # Native Qwen4 orders consecutive tool responses only if every ID
        # matches the preceding calls. Preserve unmatched runs verbatim.
        ordered = list(messages)
        positions = {}
        i = 0
        while i < len(ordered):
            current = ordered[i]
            if current["role"] == "assistant":
                positions = {}
                for j, call in enumerate(current.get("tool_calls") or []):
                    call_id = call.get("id") if isinstance(call, dict) else call.id
                    if call_id is not None:
                        positions.setdefault(str(call_id), j)
            if current["role"] != "tool":
                i += 1
                continue
            start = i
            while i < len(ordered) and ordered[i]["role"] == "tool":
                i += 1
            run = ordered[start:i]
            # Match the native encoder's JSON id fallback and first-match rule.
            ids = [item.get("tool_call_id", item.get("id")) for item in run]
            if all(key is not None and str(key) in positions for key in ids):
                indices = sorted(range(len(run)), key=lambda j: positions[str(ids[j])])
                ordered[start:i] = [run[j] for j in indices]
        return ordered

    def build_supervised_example(
        self, messages: list[Message], train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE
    ):
        return super().build_supervised_example(self._ordered(messages), train_on_what)

    def build_generation_prompt(
        self, messages: list[Message], role: Role = "assistant", prefill: str | None = None
    ) -> sdk.ModelInput:
        if role != "assistant":
            raise RendererError("Qwen4 generation requires the assistant role.")
        prompt = Renderer.build_generation_prompt(self, self._ordered(messages), role)
        if prefill:
            prompt.chunks.append(
                sdk.EncodedTextChunk(tokens=self.tokenizer.tokenize_segment(prefill, allow_special=False))
            )
        return prompt

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        return self.parse_response_with_messages(response, [])

    def parse_response_with_messages(
        self, response: list[int], messages: list[Message]
    ) -> tuple[Message, ParseTermination]:
        # Both think markers were prefilled. Only real control IDs open calls.
        malformed = (Message(role="assistant", content=[]), ParseTermination.MALFORMED)
        if not response:
            return malformed
        terminated = response[-1] in self._eos
        body = response[:-1] if terminated else response
        if any(token in (*self._eos, self._close, self._think) for token in body):
            return malformed
        index = body.index(self._tool) if self._tool in body else len(body)
        if self._tool_end in body[:index]:
            return malformed
        result = Message(role="assistant", content=self.tokenizer.decode(body[:index]))
        if not terminated:
            # Keep visible answer text for graders, never execute truncated calls.
            return result, ParseTermination.MALFORMED
        # The tool schema belongs to this conversation. A shared renderer
        # may be processing other requests with different parameter types.
        specs = messages[0].get("tools") if messages and messages[0].get("role") == "system" else None
        tools = [spec if "function" in spec else {"function": spec} for spec in specs or []]
        calls = []
        while index < len(body):
            if body[index] != self._tool or self._tool_end not in body[index + 1 :]:
                return malformed
            end = body.index(self._tool_end, index + 1)
            if self._tool in body[index + 1 : end]:
                return malformed
            call = _parse_function(self.tokenizer.decode(body[index + 1 : end]), tools)
            if call is None:
                return malformed
            calls.append(call)
            index = end + 1
            if index < len(body) and body[index] != self._tool:
                next_call = body.index(self._tool, index) if self._tool in body[index:] else len(body)
                if self.tokenizer.decode(body[index:next_call]).strip():
                    return malformed
                index = next_call
        if calls:
            result["tool_calls"] = calls
        return result, ParseTermination.STOP_SEQUENCE


register_renderer("qwen4_vl_disable_thinking", Qwen4VLRenderer)
