"""Effort-pinned Muse Glimmer renderer names.

``muse_glimmer_low``, ``muse_glimmer_medium``, ``muse_glimmer_high``, and
``muse_glimmer_xhigh`` pin ``MuseGlimmerOptions.reasoning_strength`` so
training matches serving's ``reasoning_effort``. The strength lives in the
registered name, so it survives pickling (a renderer is rebuilt from its name
alone) and works anywhere a renderer is built via ``get_renderer``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from training.renderer import register_renderer
from training.renderer.muse_glimmer import (
    MuseGlimmerImageTokenCounter,
    MuseGlimmerOptions,
    MuseGlimmerRenderer,
)
from training.renderer.plugins import register_renderer_image_capability
from training.renderer.tokenizer import Tokenizer

MUSE_GLIMMER_REASONING_STRENGTHS = ("low", "medium", "high", "xhigh")
MUSE_GLIMMER_EFFORT_RENDERERS = tuple(f"muse_glimmer_{strength}" for strength in MUSE_GLIMMER_REASONING_STRENGTHS)


def _effort_factory(strength: str) -> Callable[[Tokenizer, Any], MuseGlimmerRenderer]:
    def factory(tokenizer: Tokenizer, image_processor: Any = None) -> MuseGlimmerRenderer:
        return MuseGlimmerRenderer(
            tokenizer,
            image_processor=image_processor,
            options=MuseGlimmerOptions(reasoning_strength=strength),
        )

    return factory


def load_image_token_counter(model_name: str) -> MuseGlimmerImageTokenCounter:
    """Load the Muse Glimmer image token counter.

    Registered as these names' image loader so supervised builders and pickle
    restore use the same counter as ``muse_glimmer``, instead of falling back
    to ``AutoImageProcessor`` (not registered for Muse Glimmer in the pinned
    Transformers release). Looks up ``from_pretrained`` at call time.
    """
    return MuseGlimmerImageTokenCounter.from_pretrained(model_name)


for _strength, _name in zip(MUSE_GLIMMER_REASONING_STRENGTHS, MUSE_GLIMMER_EFFORT_RENDERERS, strict=True):
    register_renderer(_name, _effort_factory(_strength))
    register_renderer_image_capability(
        _name,
        load_image_token_counter,
        supports_images=True,
        supports_tool_images=False,
    )
