from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from training.common.checkpoints import (
    get_model_state,
    load_checkpoint,
    save_checkpoint,
)
from training.common.interfaces import (
    CharacterBoxPrediction,
    DetectionTarget,
    DetectorModel,
    EvalImageInfo,
    ModelBatch,
    ModelOutputs,
)

from ..paths import training_root

_TRAINING_ROOT = training_root()
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from data import imgproc
from model.craft import CRAFT


@dataclass(frozen=True)
class CraftPostprocessConfig:
    text_threshold: float = 0.7
    link_threshold: float = 0.4
    low_text: float = 0.4
    poly: bool = False
    output_stride: int = 2


class CraftBaseModel(DetectorModel):
    """Baseline CRAFT adapter over the common detector interface."""

    model_name = "craft_base"

    def __init__(
        self,
        pretrained: bool = False,
        freeze: bool = False,
        amp: bool = False,
        postprocess: CraftPostprocessConfig | None = None,
        net: torch.nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.net = (
            net
            if net is not None
            else CRAFT(pretrained=pretrained, freeze=freeze, amp=amp)
        )
        self.amp = amp
        self.postprocess_config = postprocess or CraftPostprocessConfig()

    def base_module(self) -> torch.nn.Module:
        return self.net.module if hasattr(self.net, "module") else self.net

    @staticmethod
    def build_batch(
        images: torch.Tensor,
        char_heatmap: torch.Tensor | None = None,
        affinity_heatmap: torch.Tensor | None = None,
        confidence_mask: torch.Tensor | None = None,
        *,
        metadata: list[dict[str, Any]] | None = None,
    ) -> ModelBatch:
        labels: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        if char_heatmap is not None:
            labels["char_heatmap"] = char_heatmap
        if affinity_heatmap is not None:
            labels["affinity_heatmap"] = affinity_heatmap
        if confidence_mask is not None:
            masks["confidence_mask"] = confidence_mask

        targets = []
        if labels or masks:
            targets.append(
                DetectionTarget(
                    labels=labels,
                    masks=masks,
                    metadata={"target_format": "craft_dense_heatmaps"},
                )
            )

        return ModelBatch(images=images, targets=targets, metadata=metadata or [])

    @staticmethod
    def _require_dense_supervision(
        batch: ModelBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not batch.targets:
            raise ValueError(
                "CraftBaseModel requires dense supervision targets for training loss."
            )

        target = batch.targets[0]
        try:
            char_heatmap = target.labels["char_heatmap"]
            affinity_heatmap = target.labels["affinity_heatmap"]
            confidence_mask = target.masks["confidence_mask"]
        except KeyError as exc:
            raise KeyError(
                "CraftBaseModel training expects target labels 'char_heatmap', "
                "'affinity_heatmap', and mask 'confidence_mask'."
            ) from exc

        return char_heatmap, affinity_heatmap, confidence_mask

    def _forward_impl(self, batch: ModelBatch) -> ModelOutputs:
        raw_logits, features = self.net(batch.images)
        logits = raw_logits.permute(0, 3, 1, 2).contiguous()
        char_heatmap = logits[:, 0:1, :, :]
        affinity_heatmap = logits[:, 1:2, :, :]

        return ModelOutputs(
            char_heatmap=char_heatmap,
            affinity_heatmap=affinity_heatmap,
            features={"decoder": features},
            logits={"dense_maps": logits},
            metadata={
                "model_family": "craft",
                "output_stride": self.postprocess_config.output_stride,
            },
        )

    def forward(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward_impl(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward_impl(batch)

    def prepare_eval_batch(
        self,
        image: Any,
        *,
        device: torch.device | str | None = None,
        canvas_size: int = 1280,
        mag_ratio: float = 1.5,
    ) -> tuple[ModelBatch, EvalImageInfo]:
        img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
            image,
            canvas_size,
            interpolation=imgproc.cv2.INTER_LINEAR,
            mag_ratio=mag_ratio,
        )
        ratio_h = ratio_w = 1 / target_ratio
        x = imgproc.normalize_mean_variance(img_resized)
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        if device is not None:
            x = x.to(device)
        return (
            ModelBatch(
                images=x,
                metadata=[
                    {
                        "heatmap_height": int(size_heatmap[0]),
                        "heatmap_width": int(size_heatmap[1]),
                    }
                ],
            ),
            EvalImageInfo(
                ratio_w=ratio_w,
                ratio_h=ratio_h,
                original_height=int(image.shape[0]),
                original_width=int(image.shape[1]),
                heatmap_height=int(size_heatmap[0]),
                heatmap_width=int(size_heatmap[1]),
            ),
        )

    def compute_loss(
        self,
        outputs: ModelOutputs,
        batch: ModelBatch,
        criterion: Any,
        *,
        neg_rto: float,
        n_min_neg: int | None = None,
    ) -> torch.Tensor:
        target_char, target_affinity, confidence_mask = self._require_dense_supervision(
            batch
        )

        if outputs.affinity_heatmap is None:
            raise ValueError("CraftBaseModel loss requires affinity_heatmap outputs.")

        pred_char = outputs.char_heatmap[:, 0, :, :]
        pred_affinity = outputs.affinity_heatmap[:, 0, :, :]

        if n_min_neg is None:
            try:
                loss = criterion(
                    target_char,
                    target_affinity,
                    pred_char,
                    pred_affinity,
                    confidence_mask,
                    neg_rto,
                )
            except TypeError as exc:
                raise TypeError(
                    "The configured criterion requires n_min_neg; provide it explicitly."
                ) from exc
        else:
            try:
                loss = criterion(
                    target_char,
                    target_affinity,
                    pred_char,
                    pred_affinity,
                    confidence_mask,
                    neg_rto,
                    n_min_neg,
                )
            except TypeError:
                loss = criterion(
                    target_char,
                    target_affinity,
                    pred_char,
                    pred_affinity,
                    confidence_mask,
                    neg_rto,
                )

        outputs.losses["total"] = loss
        return loss

    def predict_character_boxes(
        self, outputs: ModelOutputs, batch: ModelBatch
    ) -> list[list[CharacterBoxPrediction]]:
        raise NotImplementedError(
            "craft_base does not expose character box extraction yet; it only exposes "
            "char_heatmap, affinity_heatmap, and grouped word boxes."
        )

    def load_from_checkpoint(
        self, path: str | Path, map_location: Any = None, strict: bool = True
    ) -> dict[str, Any]:
        checkpoint = load_checkpoint(path, map_location=map_location)
        state = get_model_state(checkpoint, preferred_keys=("model", "craft"))
        self.base_module().load_state_dict(state, strict=strict)
        return checkpoint

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int | None = None,
        optimizer_state: dict[str, Any] | None = None,
        scaler_state: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        save_checkpoint(
            path,
            model_state=self.base_module().state_dict(),
            step=step,
            optimizer_state=optimizer_state,
            scaler_state=scaler_state,
            model_family="craft",
            family_state_key="craft",
            extra=extra,
        )
