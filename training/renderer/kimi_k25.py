"""Renderer for Moonshot AI's Kimi K2.5 models."""

from typing import cast

import torch
from fireworks.training import sdk
from fireworks.training.sdk.kimi.tools import encode_tools_to_typescript_style

from training.renderer._image_processing_utils import ImageProcessor
from training.renderer._tokenizer_utils import Tokenizer
from training.renderer.base import (
    ContentPart,
    ImageProcessorProtocol,
    Message,
    Role,
    ToolSpec,
    TrainOnWhat,
    ensure_list,
    image_to_chunk,
)
from training.renderer.errors import RendererError
from training.renderer.kimi_k2 import KimiK2Renderer
from training.renderer.message_weights import render_masked_example, untrained_synthesized_context


class KimiK25Renderer(KimiK2Renderer):
    """
    Renderer for Kimi K2.5 with thinking enabled (default).

    Key differences from KimiK2Renderer:
    1. Generation prompt prefill: Appends `<think>` (open tag) to enable thinking mode
    2. Tool declarations: Uses TypeScript-style format instead of JSON

    Format:
        <|im_system|>system<|im_middle|>You are Kimi...<|im_end|>
        <|im_user|>user<|im_middle|>Hello<|im_end|>
        <|im_assistant|>assistant<|im_middle|><think>

    Historical assistant messages use empty <think></think> blocks (inherited from K2),
    while the generation prompt adds an open <think> tag to enable thinking.
    """

    image_processor: ImageProcessor | None
    _think_open_token: int
    _think_close_token: int

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_processor: ImageProcessor | None = None,
        strip_thinking_from_history: bool = True,
    ):
        """Initialize the Kimi K2.5 renderer.

        Args:
            tokenizer (Tokenizer): The tokenizer to use for encoding.
            image_processor (ImageProcessor | None): Processor for converting images
                to model-compatible chunks. Required if messages contain image content.
            strip_thinking_from_history (bool): When True (default), replaces thinking
                content with empty ``<think></think>`` in historical assistant messages.
        """
        super().__init__(tokenizer, strip_thinking_from_history=strip_thinking_from_history)
        self.image_processor = image_processor
        (self._think_open_token,) = self.tokenizer.encode("<think>", add_special_tokens=False)
        (self._think_close_token,) = self.tokenizer.encode("</think>", add_special_tokens=False)

    def _encode_multipart_content(self, content: list[ContentPart]) -> list[sdk.ModelInputChunk]:
        chunks = []
        for part in content:
            if part["type"] == "text":
                chunks.append(sdk.types.EncodedTextChunk(tokens=self.tokenizer.encode(part["text"])))
            elif part["type"] == "image":
                assert (
                    self.image_processor is not None
                ), "KimiK25Renderer must be initialized with an image processor in order to support image content parts"
                chunks.append(sdk.types.EncodedTextChunk(tokens=self.tokenizer.encode(self._image_prefix)))
                chunks.append(image_to_chunk(part["image"], cast(ImageProcessorProtocol, self.image_processor)))
                chunks.append(sdk.types.EncodedTextChunk(tokens=self.tokenizer.encode(self._image_suffix)))
            else:
                raise RendererError(f"Unsupported content type: {part['type']}")
        return chunks

    @property
    def _image_prefix(self) -> str:
        return "<|media_begin|>image<|media_content|>"

    @property
    def _image_suffix(self) -> str:
        return "<|media_end|>\n"

    def build_generation_prompt(
        self, messages: list[Message], role: Role = "assistant", prefill: str | None = None
    ) -> sdk.ModelInput:
        """Build generation prompt with ``<think>`` prefill for thinking mode.

        Appends an open ``<think>`` tag as the default prefill to enable the model's
        thinking mode. A custom prefill overrides this default.

        Args:
            messages (list[Message]): The conversation messages.
            role (Role): The role for the generation prompt (default "assistant").
            prefill (str | None): Optional prefill text. If None, defaults to ``<think>``.

        Returns:
            sdk.ModelInput: The tokenized model input ready for sampling.
        """
        # If no prefill specified, use <think> to enable thinking
        if prefill is None:
            prefill = "<think>"
        return super().build_generation_prompt(messages, role=role, prefill=prefill)

    def _normalize_response_tokens(self, response: list[int]) -> list[int]:
        """Restore the synthetic <think> prefill before parsing sampled tokens."""
        if response and response[0] != self._think_open_token and self._think_close_token in response:
            return [self._think_open_token, *response]
        return response

    def create_conversation_prefix_with_tools(self, tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
        """Create system messages with TypeScript-style tool specifications.

        Per the HuggingFace chat template, Kimi K2.5 uses TypeScript-style tool
        declarations instead of JSON format. The tool_declare message comes BEFORE
        the regular system message.

        Args:
            tools (list[ToolSpec]): Tool specifications to encode in TypeScript style.
            system_prompt (str): Custom system prompt. If empty, uses the default
                Kimi system prompt.

        Returns:
            list[Message]: Messages to prepend to conversations (tool_declare + system).

        Reference: kimi-k2.5-hf-tokenizer/chat_template.jinja
        """
        messages: list[Message] = []

        # Tool declaration message comes first (per HF chat template)
        if tools:
            tools_payload = [{"type": "function", "function": tool} for tool in tools]
            tools_ts_str = encode_tools_to_typescript_style(tools_payload)
            messages.append(Message(role="tool_declare", content=tools_ts_str))

        # Regular system message second (use default if none provided)
        actual_system_prompt = system_prompt if system_prompt else self.DEFAULT_SYSTEM_PROMPT
        messages.append(Message(role="system", content=actual_system_prompt))

        return messages


class KimiK25DisableThinkingRenderer(KimiK25Renderer):
    """
    Renderer for Kimi K2.5 with thinking disabled.

    Uses `<think></think>` prefill instead of `<think>` to disable thinking mode.

    Format:
        <|im_system|>system<|im_middle|>You are Kimi...<|im_end|>
        <|im_user|>user<|im_middle|>Hello<|im_end|>
        <|im_assistant|>assistant<|im_middle|><think></think>
    """

    def _ensure_system_message(self, messages: list[Message]) -> list[Message]:
        rendered = super()._ensure_system_message(messages)
        # Only supply a missing flag for the template's own system message.
        # Leave incomplete caller flags for the base renderer to reject.
        if len(rendered) == len(messages) or not all("trainable" in message for message in messages):
            return rendered
        return untrained_synthesized_context(rendered)

    def build_supervised_examples(
        self, messages: list[Message], train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_TURN
    ) -> list[tuple[sdk.ModelInput, torch.Tensor]]:
        if train_on_what != TrainOnWhat.CUSTOMIZED:
            return super().build_supervised_examples(messages, train_on_what=train_on_what)
        return self.build_weighted_supervised_examples(messages, train_on_what)

    def build_weighted_supervised_examples(
        self, messages: list[Message], requested_train_on_what: TrainOnWhat
    ) -> list[tuple[sdk.ModelInput, torch.Tensor]]:
        if any("trainable" not in message for message in messages):
            raise RendererError("CUSTOMIZED training requires a trainable flag on every input message.")

        reference = requested_train_on_what
        if reference == TrainOnWhat.ALL_ASSISTANT_MESSAGES:
            reference = TrainOnWhat.LAST_ASSISTANT_TURN

        # Keep Kimi's user boundaries. Earlier messages are context even when
        # a tool call left the previous assistant turn open.
        users = [i for i, message in enumerate(messages) if message["role"] == "user"]
        ends = {*users[1:], len(messages)}
        if reference == TrainOnWhat.CUSTOMIZED and self.strip_thinking_from_history:
            # Only split when a completed reply would otherwise lose selected
            # reasoning. Plain replies must share their turn's mean reduction.
            has_reasoning = target_uses_reasoning = False
            for i, message in enumerate(messages):
                if i in ends:
                    has_reasoning = target_uses_reasoning = False
                # A masked tool call can still supply context to a trained reply.
                if message["role"] == "assistant" and any(
                    part["type"] == "thinking" and part["thinking"] for part in ensure_list(message["content"])
                ):
                    has_reasoning = True
                if has_reasoning and message["trainable"]:
                    target_uses_reasoning = True
                if message["role"] == "assistant" and not message.get("tool_calls"):
                    if target_uses_reasoning:
                        ends.add(i + 1)
                    has_reasoning = target_uses_reasoning = False
        examples = []
        start = 0
        for end in sorted(ends):
            turn = messages[start:end]
            if any(message["trainable"] for message in turn):
                prefix = [{**message, "trainable": False} for message in messages[:start]] + turn
                if reference == TrainOnWhat.CUSTOMIZED:
                    example = self.build_supervised_example(prefix, train_on_what=TrainOnWhat.CUSTOMIZED)
                else:
                    example = render_masked_example(self, prefix, default_train_on_what=reference)
                if example[1].any():
                    examples.append(example)
            start = end
        return examples

    def build_generation_prompt(
        self, messages: list[Message], role: Role = "assistant", prefill: str | None = None
    ) -> sdk.ModelInput:
        """Build generation prompt with ``<think></think>`` prefill to disable thinking.

        Args:
            messages (list[Message]): The conversation messages.
            role (Role): The role for the generation prompt (default "assistant").
            prefill (str | None): Optional prefill text. If None, defaults to
                ``<think></think>`` to disable thinking.

        Returns:
            sdk.ModelInput: The tokenized model input ready for sampling.
        """
        # If no prefill specified, use <think></think> to disable thinking
        if prefill is None:
            prefill = "<think></think>"
        return super(KimiK25Renderer, self).build_generation_prompt(messages, role=role, prefill=prefill)
