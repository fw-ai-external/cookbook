"""Full-history GLM-5.4 TITO rendering with the released chat template."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from training.renderer.tito.glm53_flash import GLM53FlashTITORenderer, REASONING_EFFORTS
from training.renderer.tito.shared import TITORendererCertification

GLM54_RENDERER_NAME = "glm54_preserve_thinking"
GLM54_REPOSITORY = "zai-org/GLM-5.4"
GLM54_REVISION = "e123c583d8cea643b7fec941d9b4b925a4ca4c2b"
GLM54_TOKENIZER_FINGERPRINT = (
    "326af2fa066c8dd6774c89b619737d33a98954b2395dd202c372c4879012ff50"
)


class GLM54TITORenderer(GLM53FlashTITORenderer):
    model_label = "GLM-5.4"
    default_renderer_name = GLM54_RENDERER_NAME


def _build_renderer(
    reasoning_effort: str,
) -> Callable[[Any, TITORendererCertification], GLM54TITORenderer]:
    def factory(tokenizer: Any, certification: TITORendererCertification) -> GLM54TITORenderer:
        return GLM54TITORenderer(
            tokenizer,
            certification=certification,
            reasoning_effort=reasoning_effort,
        )

    return factory


def glm54_certifications() -> tuple[TITORendererCertification, ...]:
    certifications = [
        TITORendererCertification(
            certification_id="glm-5.4-preserved@e123c583-full-history-v1",
            renderer_names=frozenset({GLM54_RENDERER_NAME}),
            tokenizer_fingerprint=GLM54_TOKENIZER_FINGERPRINT,
            renderer_factory=_build_renderer("max"),
        )
    ]
    for effort in REASONING_EFFORTS:
        certifications.append(
            TITORendererCertification(
                certification_id=f"glm-5.4-preserved@e123c583-{effort}-full-history-v1",
                renderer_names=frozenset({f"{GLM54_RENDERER_NAME}_{effort}"}),
                tokenizer_fingerprint=GLM54_TOKENIZER_FINGERPRINT,
                renderer_factory=_build_renderer(effort),
            )
        )
    return tuple(certifications)
