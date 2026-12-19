"""Qwen4 text conversations using the model's native segmented tokenizer."""

from __future__ import annotations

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
    ToolSpec,
)
from training.renderer.errors import RendererError
from training.renderer.reasoning_fields import (
    original_reasoning,
    original_reasoning_content,
)
from training.renderer.tokenizer import Tokenizer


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
