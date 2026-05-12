from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch

from training.common.interfaces import ModelBatch, ModelOutputs
from training.craft.src.craftlab.models.craft_base import (
    CraftBaseModel,
    CraftPostprocessConfig,
)
from training.phase6.losses import SourceDatasetWeightedLoss


@dataclass(frozen=True)
class CraftPhase6PostprocessConfig(CraftPostprocessConfig):
    min_component_size: int = 10


class CraftPhase6Model(CraftBaseModel):
    model_name = "craft_phase6"

    def __init__(
        self,
        *,
        pretrained: bool = False,
        freeze: bool = False,
        amp: bool = False,
        postprocess: CraftPhase6PostprocessConfig | None = None,
    ) -> None:
        super().__init__(
            pretrained=pretrained,
            freeze=freeze,
            amp=amp,
            postprocess=postprocess or CraftPhase6PostprocessConfig(),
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

    def compute_loss(
        self,
        outputs: ModelOutputs,
        batch: ModelBatch,
        criterion: Any,
        *,
        neg_rto: float,
        n_min_neg: int | None = None,
    ) -> torch.Tensor:
        if not isinstance(criterion, SourceDatasetWeightedLoss):
            return super().compute_loss(
                outputs,
                batch,
                criterion,
                neg_rto=neg_rto,
                n_min_neg=n_min_neg,
            )

        target_char, target_affinity, confidence_mask = self._require_dense_supervision(
            batch
        )
        if outputs.affinity_heatmap is None:
            raise ValueError("CraftPhase6Model loss requires affinity_heatmap outputs.")
        if n_min_neg is None:
            raise TypeError(
                "SourceDatasetWeightedLoss requires n_min_neg; provide it explicitly."
            )

        source_dataset = None
        if batch.targets:
            source_dataset = batch.targets[0].metadata.get("source_dataset")

        loss = criterion(
            target_char,
            target_affinity,
            outputs.char_heatmap[:, 0, :, :],
            outputs.affinity_heatmap[:, 0, :, :],
            confidence_mask,
            neg_rto,
            n_min_neg,
            source_dataset=source_dataset,
        )
        outputs.losses["total"] = loss
        for name, value in criterion.last_source_losses.items():
            outputs.losses[f"source_dataset/{name}"] = value
        return loss
