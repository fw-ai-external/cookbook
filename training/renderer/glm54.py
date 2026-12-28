"""GLM-5.4 reuses the GLM-5.3-Flash renderer for text and still images."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from training.renderer import register_renderer
from training.renderer.glm5 import GLM53FlashRenderer
from training.renderer.glm53_flash_effort import load_image_token_counter
from training.renderer.plugins import register_renderer_image_capability
from training.renderer.tokenizer import Tokenizer

GLM54_REASONING_EFFORTS = ("low", "high", "max")
GLM54_EFFORT_RENDERERS = tuple(f"glm54_{effort}" for effort in GLM54_REASONING_EFFORTS)


def _preserved_renderer(tokenizer: Tokenizer, image_processor: Any = None) -> GLM53FlashRenderer:
    return GLM53FlashRenderer(tokenizer, image_processor=image_processor)


def _interleaved_renderer(tokenizer: Tokenizer, image_processor: Any = None) -> GLM53FlashRenderer:
    return GLM53FlashRenderer(tokenizer, image_processor=image_processor, clear_thinking=True)


def _effort_factory(effort: str) -> Callable[[Tokenizer, Any], GLM53FlashRenderer]:
    def factory(tokenizer: Tokenizer, image_processor: Any = None) -> GLM53FlashRenderer:
        return GLM53FlashRenderer(tokenizer, image_processor=image_processor, reasoning_effort=effort)

    return factory


for _name, _factory in (
    ("glm54", _preserved_renderer),
    ("glm54_preserve_thinking", _preserved_renderer),
    ("glm54_interleaved", _interleaved_renderer),
    *((name, _effort_factory(effort)) for effort, name in zip(GLM54_REASONING_EFFORTS, GLM54_EFFORT_RENDERERS)),
):
    register_renderer(_name, _factory)
    register_renderer_image_capability(
        _name,
        load_image_token_counter,
        supports_images=True,
        supports_tool_images=True,
    )
