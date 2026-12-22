"""Qwen4 training with native or certified fast tokenization."""

from __future__ import annotations

from functools import partial
from typing import Any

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
from training.renderer.tito._qwen4 import Qwen4Chat
from training.tokenization.contracts import QWEN4_CONTRACT_SHA256
from training.tokenization.fingerprint import tokenizer_fingerprint
from training.tokenization.segmented import SegmentedFastTokenizer


def _training_chat(tokenizer: Tokenizer, *, thinking: bool) -> Qwen4Chat:
    if callable(getattr(tokenizer, "tokenize_segment", None)) and callable(
        getattr(tokenizer, "apply_chat_template", None)
    ):
        return Qwen4Chat(
            tokenizer,
            thinking=thinking,
            render_tokens=partial(tokenizer.apply_chat_template, tokenize=True, return_dict=False),
        )
    if not callable(getattr(getattr(tokenizer, "backend_tokenizer", None), "to_str", None)):
        raise ValueError("Qwen4 requires tokenize_segment or its certified fast tokenizer.")
    if tokenizer_fingerprint(tokenizer) != QWEN4_CONTRACT_SHA256:
        raise ValueError("Qwen4 fast tokenizer does not match the certified vocabulary.")
    return Qwen4Chat(SegmentedFastTokenizer(tokenizer), thinking=thinking)


class Qwen4Renderer(Renderer):
    """Keep reasoning history and score only the answer following the closing think token."""

    _separate_system_turn_with_tools = True
    _thinking = True

    def __init__(self, tokenizer: Tokenizer, image_processor: Any = None) -> None:
        super().__init__(tokenizer)
        self.image_processor = image_processor
        try:
            self._chat = _training_chat(tokenizer, thinking=self._thinking)
            self.image_placeholder_token_id = self._chat.control("<|image_pad|>")
            self._vision_start = self._chat.control("<|vision_start|>")
            self._vision_end = self._chat.control("<|vision_end|>")
            self._newline = self._chat.control("\n")
        except ValueError as exc:
            raise RendererError(str(exc)) from exc
        # The model inserts a reasoning-effort turn even without a system message.
        self._preamble = self._chat.render([], generate=False)

    @property
    def has_extension_property(self) -> bool:
        return True

    def get_stop_sequences(self) -> list[int]:
        # Qwen4 serving stops on both native EOS IDs. The completions SDK
        # decodes extra stop IDs to text, which would also stop ordinary
        # BPE tokens spelling a literal marker inside the answer.
        return []

    def to_openai_message(self, message: Message) -> dict[str, Any]:
        if message.get("response_format") is not None:
            raise RendererError("Qwen4 does not support message-level response_format.")
        if (
            message["role"] not in {"system", "developer", "user", "assistant", "tool"}
            or message.get("tools")
            or message.get("unparsed_tool_calls")
        ):
            raise RendererError("Unsupported Qwen4 role, tool declaration or unparsed tool call.")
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
        if calls := message.get("tool_calls"):
            if message["role"] != "assistant":
                raise RendererError("Only Qwen4 assistant turns can call tools.")
            result["tool_calls"] = [call if isinstance(call, dict) else call.model_dump(mode="json") for call in calls]
        return result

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
            ids = self._chat.render([], generate=False, tools=tools)
            return RenderedMessage(header=sdk.EncodedTextChunk(tokens=ids[:-1]), output=[])
        role = message["role"]
        content = message.get("content")
        images = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    if "image" not in part:
                        raise RendererError("Qwen4 requires image data alongside text and reasoning.")
                    if role != "user":
                        raise RendererError("Qwen4 images require a user turn and image data.")
                    images.append(part["image"])
        if role != "assistant" and (message.get("tool_calls") or message.get("unparsed_tool_calls")):
            raise RendererError("Only Qwen4 assistant turns can call tools.")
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
            raw = self.to_openai_message(message)
        ids = self._chat.render([raw], generate=False)
        role = "system" if role == "developer" else role
        header = f"<|im_start|>{role}\n" + ("<think>" if role == "assistant" else "")
        prefix = self._preamble + self._chat.segments.tokenize_segment(header, allow_special=True)
        newline = [self._newline]
        if not self._thinking and role == "assistant" and ids[len(prefix) : len(prefix) + 1] == [self._chat.close]:
            prefix.append(self._chat.close)
        if ids[: len(prefix)] != prefix or ids[-2:] != [self._chat.end, *newline]:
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
            # Image tools attach each observation in a user turn immediately
            # after its result. Keep that pair in place between parallel calls.
            if i == 0:
                raise RendererError("Qwen4 tools require a preceding assistant turn.")
            previous = ordered[i - 1]
            if previous["role"] != "assistant":
                parts = previous.get("content")
                if not (
                    i >= 2
                    and ordered[i - 2]["role"] == "tool"
                    and previous["role"] == "user"
                    and isinstance(parts, list)
                    and any(isinstance(p, dict) and p.get("type") == "image" for p in parts)
                ):
                    raise RendererError("Qwen4 tools require a preceding assistant turn.")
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
        example, weights = super().build_supervised_example(self._ordered(messages), train_on_what)
        # Image patches are context, even when the surrounding user text is trainable.
        offset = 0
        for chunk in example.chunks:
            if isinstance(chunk, sdk.types.ImageChunk):
                weights[offset : offset + chunk.length] = 0
            offset += chunk.length
        return example, weights

    def build_generation_prompt(
        self, messages: list[Message], role: Role = "assistant", prefill: str | None = None
    ) -> sdk.ModelInput:
        if role != "assistant":
            raise RendererError("Qwen4 generation requires the assistant role.")
        # Keep the single native encode for text histories. Encoding the
        # synthetic effort turn separately for every message is expensive.
        if all(
            m["role"] != "tool" and not m.get("tools") and not isinstance(m.get("content"), list) for m in messages
        ):
            ids = self._chat.render([self.to_openai_message(m) for m in messages], generate=True)
            if prefill:
                ids.extend(self._chat.segments.tokenize_segment(prefill, allow_special=False))
            return sdk.ModelInput.from_ints(ids)
        prompt = super().build_generation_prompt(self._ordered(messages), role)
        if prefill:
            prompt.chunks.append(
                sdk.EncodedTextChunk(tokens=self._chat.segments.tokenize_segment(prefill, allow_special=False))
            )
        return prompt

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        return self._parse_response(response, None)

    def parse_response_with_messages(
        self, response: list[int], messages: list[Message]
    ) -> tuple[Message, ParseTermination]:
        return self._parse_response(response, messages)

    def _parse_response(self, response: list[int], messages: list[Message] | None) -> tuple[Message, ParseTermination]:
        reasoning = []
        if not response:
            return Message(role="assistant", content=[]), ParseTermination.MALFORMED
        try:
            parsed = self._chat.split_reasoning(response)
            if parsed.reasoning:
                reasoning.append({"type": "thinking", "thinking": parsed.reasoning})
            answer, tool_ids = self._chat.split_answer(parsed)
            if self._thinking:
                parts = [*reasoning, {"type": "text", "text": answer}] if answer else reasoning
                result = Message(role="assistant", content=parts)
            else:
                result = Message(role="assistant", content=answer)
            if not parsed.terminated or parsed.reasoning_open:
                # Graders can see partial text. Never execute an incomplete action.
                return result, ParseTermination.MALFORMED
            if tool_ids:
                # Standalone historical decoding has no schema. Contextual decoding
                # only admits functions declared on this request.
                specs = messages[0].get("tools") if messages and messages[0].get("role") == "system" else None
                functions = self._chat.parse_calls(
                    tool_ids, None if messages is None else (specs or []), allow_crlf=True
                )
                result["tool_calls"] = [ToolCall(function=ToolCall.FunctionBody(**fn)) for fn in functions]
        except sdk.TITOParseError:
            return Message(role="assistant", content=reasoning), ParseTermination.MALFORMED
        return result, ParseTermination.STOP_SEQUENCE


class Qwen4DisableThinkingRenderer(Qwen4Renderer):
    """Image and tool turns with the canonical empty reasoning prefill."""

    _thinking = False


# Preserve the original public class name for callers constructing it directly.
Qwen4VLRenderer = Qwen4DisableThinkingRenderer

register_renderer("qwen4", Qwen4Renderer)
register_renderer("qwen4_vl", Qwen4Renderer)
register_renderer("qwen4_vl_disable_thinking", Qwen4DisableThinkingRenderer)
