"""Renderer for the Moonshot Kimi K3.2 Flash XTML chat protocol.

Kimi K3.2 Flash speaks the same XTML framing, reserved-special-token vocabulary,
tool-argument literal preservation, and tool-result reordering contract as Kimi
K3.1, backed by the vendored, hash-pinned ``encoding_k32_flash.py`` under
``training.renderer.tito._vendored.kimi_k32_flash`` so checkpoint Python is
never fetched or executed.

What differs from ``kimi_k31``:

* **Continuous thinking-effort scale (1..100).** ``encoding_k32_flash`` replaces
  discrete ``thinking_effort`` tier strings with an integer ``1..100`` rendered
  in the ``thinking-effort`` system message (and rejects ``thinking_effort``).
  The default ``kimi_k32_flash`` renderer sets ``reasoning_effort_value=75``,
  matching standard Fireworks serving (``KimiK32FlashConversationStyle``) when a
  request omits ``reasoning_effort``. ``kimi_k32_flash_disable_thinking``
  disables the thinking channel and omits the effort message.
  ``kimi_k32_flash_<effort>`` pins one of the upstream encoder's
  ``REASONING_EFFORT_MAPPINGS`` tiers (``low=20``, ``medium=30``, ``high=40``,
  ``xhigh=50``, ``max=100``). ``prepare_conversation`` / ``from_api`` resolves
  API ``reasoning_effort`` values on standard Fireworks serving's scale
  (``none``/``False`` -> disabled, ``minimal``/``low`` -> ``50``,
  ``None``/``True``/``medium``/``high``/``xhigh`` -> ``75``, ``max`` -> ``100``,
  or an explicit ``reasoning_effort_value`` integer ``1..100``).
* **Consecutive text-part merging.** In multipart message content, adjacent
  ``{"type": "text"}`` parts are concatenated before tokenization so BPE merges
  can cross text-part boundaries while never crossing image boundaries.
* **Vision training capability.** Shares Kimi K3.1's MoonViT image token
  counter and supports still images in user and tool messages.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from training.renderer import register_renderer
from training.renderer.base import Message
from training.renderer.image_processing import ImageProcessor
from training.renderer.kimi_k3 import (
    STOP_SEQUENCE,
    KimiK3Conversation,
    KimiK3Renderer,
    KimiK3RenderOptions,
    _deep_sort,
    _normalize_tool_choice,
)
from training.renderer.kimi_k31 import KimiK31Renderer, _ResponseParser, load_image_token_counter
from training.renderer.plugins import register_renderer_image_capability
from training.renderer.tito._vendored.kimi_k32_flash import (
    encoding_k32_flash as _vendored_encoder_k32_flash,
)
from training.renderer.tokenizer import Tokenizer
from training.tokenization.contracts import (
    KIMI_K32_FLASH_DEFAULT_EFFORT_VALUE,
    KIMI_K32_FLASH_THINKING_EFFORTS,
)

DEFAULT_EFFORT_VALUE = KIMI_K32_FLASH_DEFAULT_EFFORT_VALUE
THINKING_EFFORTS = KIMI_K32_FLASH_THINKING_EFFORTS
THINKING_EFFORT_MAPPINGS: dict[str, int] = {
    "low": 20,
    "medium": 30,
    "high": 40,
    "xhigh": 50,
    "max": 100,
}


def resolve_effort_value(reasoning_effort: Any = None, value: int | None = None) -> int:
    """Resolve API ``reasoning_effort`` and optional numeric ``value`` on serving's 0..100 scale.

    Mirrors ``KimiK32FlashConversationStyle.resolve_effort_value`` in standard
    Fireworks serving: ``none``/``False``/``0`` -> ``0``, ``minimal``/``low`` ->
    ``50``, ``None``/``True``/``medium``/``high``/``xhigh`` -> ``75``, ``max``
    -> ``100``, and an explicit integer ``value`` in ``1..100`` wins directly
    (which is how Moonshot vendor-compat mode passes ``20/30/40/50/100``).
    """
    if isinstance(reasoning_effort, Mapping):
        if value is None and "reasoning_effort_value" in reasoning_effort:
            raw_val = reasoning_effort["reasoning_effort_value"]
            if type(raw_val) is not int or not 0 <= raw_val <= 100:
                raise ValueError(f"Kimi K3.2 Flash reasoning_effort_value must be an integer 0..100, got {raw_val!r}")
            value = raw_val
        reasoning_effort = reasoning_effort.get("effort", reasoning_effort.get("reasoning_effort"))

    if value is not None:
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError(f"Kimi K3.2 Flash reasoning_effort_value must be an integer 0..100, got {value!r}")
        if value == 0:
            return 0

    if reasoning_effort is False or reasoning_effort == "none":
        return 0

    if type(reasoning_effort) is int:
        if not 0 <= reasoning_effort <= 100:
            raise ValueError(
                f"Kimi K3.2 Flash numeric reasoning_effort must be an integer 0..100, got {reasoning_effort!r}"
            )
        return reasoning_effort

    if value is not None:
        return value

    if reasoning_effort in ("minimal", "low"):
        return 50
    if reasoning_effort == "max":
        return 100
    if reasoning_effort in (None, True, "medium", "high", "xhigh"):
        return DEFAULT_EFFORT_VALUE
    raise ValueError(f"Unsupported Kimi K3.2 Flash reasoning effort: {reasoning_effort!r}")


@dataclass(frozen=True)
class KimiK32FlashRenderOptions(KimiK3RenderOptions):
    """K3.2 Flash request controls over the continuous 1..100 thinking-effort scale."""

    thinking_effort: str | None = None
    reasoning_effort: str | None = None
    reasoning_effort_value: int | None = None

    def __post_init__(self) -> None:
        if self.thinking_effort is not None:
            raise ValueError("Use reasoning_effort or reasoning_effort_value for Kimi K3.2 Flash")
        if self.reasoning_effort is not None and self.reasoning_effort_value is not None:
            raise ValueError("Specify at most one of reasoning_effort or reasoning_effort_value for Kimi K3.2 Flash")
        if self.reasoning_effort is not None and self.reasoning_effort not in THINKING_EFFORTS:
            raise ValueError(
                "Kimi K3.2 Flash reasoning_effort must be None or one of "
                + ", ".join(THINKING_EFFORTS)
                + f"; got {self.reasoning_effort!r}"
            )
        if self.reasoning_effort_value is not None and (
            type(self.reasoning_effort_value) is not int or not 1 <= self.reasoning_effort_value <= 100
        ):
            raise ValueError(
                "Kimi K3.2 Flash reasoning_effort_value must be an integer from 1 to 100; "
                f"got {self.reasoning_effort_value!r}"
            )

    @classmethod
    def from_api(
        cls,
        *,
        reasoning_effort: Any = None,
        reasoning_effort_value: int | None = None,
        thinking: Any = None,
        tool_choice: Any = None,
        response_format: Any = None,
    ) -> "KimiK32FlashRenderOptions":
        if isinstance(thinking, Mapping):
            thinking_type = thinking.get("type", "enabled")
            if thinking_type in {"disabled", "none"}:
                effort = 0
            elif thinking_type == "enabled":
                nested_effort = (
                    reasoning_effort
                    if reasoning_effort is not None
                    else thinking.get("effort", thinking.get("reasoning_effort"))
                )
                nested_value = (
                    reasoning_effort_value
                    if reasoning_effort_value is not None
                    else thinking.get("reasoning_effort_value")
                )
                effort = resolve_effort_value(nested_effort, nested_value)
            else:
                raise ValueError(f"Unsupported Kimi K3.2 Flash thinking type: {thinking_type!r}")
        elif thinking is False:
            effort = 0
        else:
            effort = resolve_effort_value(reasoning_effort, reasoning_effort_value)

        return cls(
            thinking=effort > 0,
            reasoning_effort_value=effort if effort > 0 else None,
            tool_choice=_normalize_tool_choice(tool_choice),
            response_format=_deep_sort(response_format),
        )

    def native_kwargs(self, *, include_request_tail: bool = True) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"thinking": self.thinking}
        if self.thinking:
            if self.reasoning_effort_value is not None:
                kwargs["reasoning_effort_value"] = self.reasoning_effort_value
            elif self.reasoning_effort is not None:
                kwargs["reasoning_effort"] = self.reasoning_effort
            else:
                kwargs["reasoning_effort_value"] = DEFAULT_EFFORT_VALUE
        if include_request_tail:
            if self.tool_choice is not None:
                kwargs["tool_choice"] = self.tool_choice
            if self.response_format is not None:
                kwargs["response_format"] = copy.deepcopy(self.response_format)
        return kwargs


class KimiK32FlashConversation(KimiK3Conversation):
    """K3.2 Flash conversation envelope whose ``options=None`` keeps the renderer's defaults."""

    def __init__(
        self,
        messages: Iterable[Mapping[str, Any]],
        *,
        tools: Iterable[Mapping[str, Any]] | None = None,
        options: KimiK32FlashRenderOptions | None = None,
    ) -> None:
        super().__init__(messages, tools=tools, options=options)
        self.options = options


class KimiK32FlashRenderer(KimiK31Renderer):
    """Kimi K3.1 XTML renderer adapted to the K3.2 Flash encoder contract."""

    _options_cls = KimiK32FlashRenderOptions
    _conversation_cls = KimiK32FlashConversation
    _encoder_module = _vendored_encoder_k32_flash

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_processor: ImageProcessor | None = None,
        *,
        options: KimiK32FlashRenderOptions | None = None,
    ) -> None:
        resolved_options = options or KimiK32FlashRenderOptions(
            thinking=True,
            reasoning_effort_value=DEFAULT_EFFORT_VALUE,
        )
        KimiK3Renderer.__init__(self, tokenizer, image_processor=image_processor, options=resolved_options)
        if THINKING_EFFORT_MAPPINGS != self._encoder_module.REASONING_EFFORT_MAPPINGS or tuple(
            THINKING_EFFORT_MAPPINGS
        ) != THINKING_EFFORTS:
            raise TypeError("The kimi_k32_flash renderer's effort mappings must match its packaged release encoder")
        self._parser = _ResponseParser(tokenizer, thinking=self.default_options.thinking)

    def prepare_conversation(
        self,
        messages: Iterable[Mapping[str, Any]],
        *,
        tools: Iterable[Mapping[str, Any]] | None = None,
        request_kwargs: Mapping[str, Any] | None = None,
    ) -> KimiK32FlashConversation:
        """Bind API request controls to a whole-conversation K3.2 Flash render."""
        request_kwargs = request_kwargs or {}
        default_opts = self.default_options
        if not isinstance(default_opts, KimiK32FlashRenderOptions):
            raise TypeError(
                f"KimiK32FlashRenderer requires KimiK32FlashRenderOptions, got {type(default_opts).__name__}"
            )

        has_effort_override = "reasoning_effort" in request_kwargs or "reasoning_effort_value" in request_kwargs
        if "thinking" in request_kwargs:
            thinking_options = KimiK32FlashRenderOptions.from_api(
                thinking=request_kwargs.get("thinking"),
                reasoning_effort=request_kwargs.get("reasoning_effort"),
                reasoning_effort_value=request_kwargs.get("reasoning_effort_value"),
            )
            thinking = thinking_options.thinking
            reasoning_effort = thinking_options.reasoning_effort
            reasoning_effort_value = thinking_options.reasoning_effort_value
        elif has_effort_override and default_opts.thinking:
            thinking_options = KimiK32FlashRenderOptions.from_api(
                thinking=True,
                reasoning_effort=request_kwargs.get("reasoning_effort"),
                reasoning_effort_value=request_kwargs.get("reasoning_effort_value"),
            )
            thinking = thinking_options.thinking
            reasoning_effort = thinking_options.reasoning_effort
            reasoning_effort_value = thinking_options.reasoning_effort_value
        else:
            thinking = default_opts.thinking
            reasoning_effort = default_opts.reasoning_effort
            reasoning_effort_value = default_opts.reasoning_effort_value

        tool_choice = (
            _normalize_tool_choice(request_kwargs["tool_choice"])
            if "tool_choice" in request_kwargs
            else default_opts.tool_choice
        )
        response_format = (
            _deep_sort(request_kwargs["response_format"])
            if "response_format" in request_kwargs
            else copy.deepcopy(default_opts.response_format)
        )
        return KimiK32FlashConversation(
            messages,
            tools=tools,
            options=KimiK32FlashRenderOptions(
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                reasoning_effort_value=reasoning_effort_value,
                tool_choice=tool_choice,
                response_format=response_format,
            ),
        )


def _factory(
    options: KimiK32FlashRenderOptions,
) -> Callable[[Tokenizer, ImageProcessor | None], KimiK32FlashRenderer]:
    def build(tokenizer: Tokenizer, image_processor: ImageProcessor | None = None) -> KimiK32FlashRenderer:
        return KimiK32FlashRenderer(tokenizer, image_processor=image_processor, options=options)

    return build


register_renderer(
    "kimi_k32_flash",
    _factory(KimiK32FlashRenderOptions(thinking=True, reasoning_effort_value=DEFAULT_EFFORT_VALUE)),
)
register_renderer(
    "kimi_k32_flash_disable_thinking",
    _factory(KimiK32FlashRenderOptions(thinking=False)),
)
for _effort in THINKING_EFFORTS:
    register_renderer(
        f"kimi_k32_flash_{_effort}",
        _factory(KimiK32FlashRenderOptions(thinking=True, reasoning_effort=_effort)),
    )

for _name in (
    "kimi_k32_flash",
    "kimi_k32_flash_disable_thinking",
    *(f"kimi_k32_flash_{effort}" for effort in THINKING_EFFORTS),
):
    register_renderer_image_capability(
        _name,
        load_image_token_counter,
        supports_images=True,
        supports_tool_images=True,
    )

__all__ = [
    "DEFAULT_EFFORT_VALUE",
    "KimiK32FlashConversation",
    "KimiK32FlashRenderOptions",
    "KimiK32FlashRenderer",
    "STOP_SEQUENCE",
    "THINKING_EFFORTS",
    "THINKING_EFFORT_MAPPINGS",
    "resolve_effort_value",
]
