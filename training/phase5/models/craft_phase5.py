from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from training.craft.src.craftlab.models.craft_base import (
    CraftBaseModel,
    CraftPostprocessConfig,
)


@dataclass(frozen=True)
class CraftPhase5PostprocessConfig(CraftPostprocessConfig):
    min_component_size: int = 10


class CraftPhase5Model(CraftBaseModel):
    model_name = "craft_phase5"

    def __init__(
        self,
        *,
        pretrained: bool = False,
        freeze: bool = False,
        amp: bool = False,
        postprocess: CraftPhase5PostprocessConfig | None = None,
    ) -> None:
        super().__init__(
            pretrained=pretrained,
            freeze=freeze,
            amp=amp,
            postprocess=postprocess or CraftPhase5PostprocessConfig(),
        )

    def named_backbone_parameters(self) -> Iterator[tuple[str, object]]:
        for name, parameter in self.base_module().basenet.named_parameters():
            yield f"net.basenet.{name}", parameter

    def named_head_parameters(self) -> Iterator[tuple[str, object]]:
        base = self.base_module()
        for module_name in ("upconv1", "upconv2", "upconv3", "upconv4", "conv_cls"):
            module = getattr(base, module_name)
            for name, parameter in module.named_parameters():
                yield f"net.{module_name}.{name}", parameter

    def set_backbone_trainable(self, trainable: bool) -> None:
        for parameter in self.base_module().basenet.parameters():
            parameter.requires_grad = trainable
