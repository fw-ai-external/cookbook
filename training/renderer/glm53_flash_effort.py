"""Effort-pinned GLM-5.3-Flash renderer names.

``glm53_flash_low``, ``glm53_flash_high`` and ``glm53_flash_max`` prepend the
``Reasoning Effort: <Low|High|Max>`` system line that serving renders for a
request's ``reasoning_effort`` (``low``; ``medium``/``high``; unset/``max``).
The effort lives in the registered name, so it survives pickling (a renderer is
rebuilt from its name alone) and reaches every path that builds a renderer from
``renderer_name``, such as the RL examples' ``--renderer-name``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from training.renderer import register_renderer
from training.renderer.glm5 import GLM53FlashRenderer, Glm53FlashImageTokenCounter
from training.renderer.plugins import register_renderer_image_capability
from training.renderer.tokenizer import Tokenizer

GLM53_FLASH_REASONING_EFFORTS = ("low", "high", "max")
GLM53_FLASH_EFFORT_RENDERERS = tuple(f"glm53_flash_{effort}" for effort in GLM53_FLASH_REASONING_EFFORTS)


def _effort_factory(effort: str) -> Callable[[Tokenizer, Any], GLM53FlashRenderer]:
    def factory(tokenizer: Tokenizer, image_processor: Any = None) -> GLM53FlashRenderer:
        return GLM53FlashRenderer(tokenizer, image_processor=image_processor, reasoning_effort=effort)

    return factory


def load_image_token_counter(model_name: str) -> Glm53FlashImageTokenCounter:
    """Load the GLM-5.3-Flash image token counter.

    Registered as these names' image loader so pickle restore uses the same
    counter as the supervised builders, instead of falling back to
    AutoImageProcessor (not registered for this model in the pinned
    Transformers release). Looks up ``from_pretrained`` at call time.
    """
    return Glm53FlashImageTokenCounter.from_pretrained(model_name)


for _effort, _name in zip(GLM53_FLASH_REASONING_EFFORTS, GLM53_FLASH_EFFORT_RENDERERS):
    register_renderer(_name, _effort_factory(_effort))
    register_renderer_image_capability(
        _name,
        load_image_token_counter,
        supports_images=True,
        supports_tool_images=True,
    )
