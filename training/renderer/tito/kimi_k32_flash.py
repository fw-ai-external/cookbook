"""Pinned Kimi K3.2 Flash full-history TITO model-format primitive.

Kimi K3.2 Flash shares Kimi K3.1's XTML framing, segment tokenization, literal
tool-argument preservation, tool-result reordering, and token-level response
parser, while replacing discrete ``thinking_effort`` tier strings with the
continuous ``1..100`` numeric scale in ``encoding_k32_flash.py`` and merging
consecutive multipart text segments.

* ``kimi_k32_flash`` renders ``thinking_effort=75`` (``reasoning_effort_value=75``),
  matching Fireworks serving when a request omits ``reasoning_effort``.
* ``kimi_k32_flash_<low|medium|high|xhigh|max>`` pins the corresponding upstream
  ``REASONING_EFFORT_MAPPINGS`` tier (``20``, ``30``, ``40``, ``50``, ``100``).

Certified for full-history rendering only, text-only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from fireworks.training.sdk import TITOChatRequest, TITOError

from training.renderer.tito.kimi_k31 import KimiK31TITORenderer
from training.renderer.tito.shared import TITORendererCertification
from training.tokenization.contracts import (
    KIMI_K32_FLASH_CONTRACT_SHA256,
    KIMI_K32_FLASH_DEFAULT_EFFORT_VALUE,
    KIMI_K32_FLASH_REPOSITORY,
    KIMI_K32_FLASH_REVISION,
    KIMI_K32_FLASH_THINKING_EFFORTS,
)

KIMI_K32_FLASH_RENDERER_NAME = "kimi_k32_flash"
DEFAULT_EFFORT_VALUE = KIMI_K32_FLASH_DEFAULT_EFFORT_VALUE
THINKING_EFFORTS = KIMI_K32_FLASH_THINKING_EFFORTS

KIMI_K32_FLASH_ENCODER_FILE = "encoding_k32_flash.py"
KIMI_K32_FLASH_ENCODER_SHA256 = "6ff0b0613bea4afb20b3479196d86a42e300ae179300b3e24ee15765052f7a65"
KIMI_K32_FLASH_TOKENIZER_FINGERPRINT = KIMI_K32_FLASH_CONTRACT_SHA256

_CERTIFICATION_PREFIX = f"kimi-k3.2-flash@{KIMI_K32_FLASH_ENCODER_SHA256[:8]}-full-history"
_CERTIFICATION_REVISION = "v1"


class KimiK32FlashTITORenderer(KimiK31TITORenderer):
    """Pinned Kimi K3.2 Flash full-history TITO model-format primitive."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        certification: TITORendererCertification,
        reasoning_effort: str | None = None,
        reasoning_effort_value: int | None = None,
    ) -> None:
        if reasoning_effort is not None and reasoning_effort_value is not None:
            raise ValueError("Specify at most one of reasoning_effort or reasoning_effort_value for Kimi K3.2 Flash")
        if reasoning_effort is not None and reasoning_effort not in THINKING_EFFORTS:
            raise ValueError(
                "Kimi K3.2 Flash reasoning_effort must be None or one of "
                + ", ".join(THINKING_EFFORTS)
                + f"; got {reasoning_effort!r}"
            )
        if reasoning_effort_value is not None and (
            type(reasoning_effort_value) is not int or not 1 <= reasoning_effort_value <= 100
        ):
            raise ValueError(
                "Kimi K3.2 Flash reasoning_effort_value must be an integer from 1 to 100; "
                f"got {reasoning_effort_value!r}"
            )
        super().__init__(tokenizer, certification=certification, thinking_effort=None)
        self.renderer_id = KIMI_K32_FLASH_RENDERER_NAME
        self.reasoning_effort = reasoning_effort
        self.reasoning_effort_value = (
            reasoning_effort_value
            if reasoning_effort_value is not None or reasoning_effort is not None
            else DEFAULT_EFFORT_VALUE
        )
        # lazy: load the vendored K3.2 Flash encoder only when instantiating this TITO renderer.
        from training.renderer.tito._vendored.kimi_k32_flash import (
            encoding_k32_flash as _vendored_encoder,
        )

        self._encoder = _vendored_encoder

    def render_segments(self, request: TITOChatRequest) -> list[Any]:
        """The packaged K3.2 Flash encoder's XTML segments for ``request``."""
        self._validate_request(request)
        messages, tools = self._template_inputs(request)
        try:
            return self._encoder.build_chat_segments(
                messages,
                tools=tools or None,
                add_generation_prompt=True,
                thinking=True,
                reasoning_effort=self.reasoning_effort,
                reasoning_effort_value=self.reasoning_effort_value,
            )
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            raise TITOError("tito_invalid_request", 400, f"Kimi K3.2 Flash XTML render failed: {exc}") from exc

    def render_contract_id(self, request: TITOChatRequest) -> str:
        contract = {
            "renderer_id": self.renderer_id,
            "certification_id": self.certification_id,
            "model": request.model,
            "tools": [dict(tool) for tool in request.tools],
            "renderer_class": type(self).__qualname__,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_effort_value": self.reasoning_effort_value,
        }
        return hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()


def _build_renderer(
    *,
    reasoning_effort: str | None = None,
    reasoning_effort_value: int | None = None,
) -> Callable[[Any, TITORendererCertification], KimiK32FlashTITORenderer]:
    def factory(tokenizer: Any, certification: TITORendererCertification) -> KimiK32FlashTITORenderer:
        return KimiK32FlashTITORenderer(
            tokenizer,
            certification=certification,
            reasoning_effort=reasoning_effort,
            reasoning_effort_value=reasoning_effort_value,
        )

    return factory


def kimi_k32_flash_certifications() -> tuple[TITORendererCertification, ...]:
    """One certification per pinned K3.2 Flash thinking-effort prompt contract."""
    variants: list[tuple[str, str | None, int | None, str]] = [
        (KIMI_K32_FLASH_RENDERER_NAME, None, DEFAULT_EFFORT_VALUE, "default"),
    ]
    variants.extend((f"{KIMI_K32_FLASH_RENDERER_NAME}_{effort}", effort, None, effort) for effort in THINKING_EFFORTS)
    return tuple(
        TITORendererCertification(
            certification_id=f"{_CERTIFICATION_PREFIX}-{label}-{_CERTIFICATION_REVISION}",
            renderer_names=frozenset({name}),
            tokenizer_fingerprint=KIMI_K32_FLASH_TOKENIZER_FINGERPRINT,
            renderer_factory=_build_renderer(reasoning_effort=effort, reasoning_effort_value=effort_value),
            packaged_contract=True,
        )
        for name, effort, effort_value, label in variants
    )


__all__ = [
    "DEFAULT_EFFORT_VALUE",
    "KIMI_K32_FLASH_ENCODER_FILE",
    "KIMI_K32_FLASH_ENCODER_SHA256",
    "KIMI_K32_FLASH_RENDERER_NAME",
    "KIMI_K32_FLASH_REPOSITORY",
    "KIMI_K32_FLASH_REVISION",
    "KIMI_K32_FLASH_TOKENIZER_FINGERPRINT",
    "KimiK32FlashTITORenderer",
    "THINKING_EFFORTS",
    "kimi_k32_flash_certifications",
]
