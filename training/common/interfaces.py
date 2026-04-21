from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn as nn

TensorDict = dict[str, torch.Tensor]
MetadataDict = dict[str, Any]


@dataclass
class DetectionTarget:
    """Task-agnostic supervision payload for one image or one batch element.

    `labels` may include model-independent supervision such as `char_heatmap`
    and model-specific extras such as `affinity_heatmap`, class labels, or
    auxiliary dense targets.
    """

    geometry: TensorDict = field(default_factory=dict)
    labels: TensorDict = field(default_factory=dict)
    masks: TensorDict = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)


@dataclass
class ModelBatch:
    """Normalized input contract shared by all detector families."""

    images: torch.Tensor
    targets: list[DetectionTarget] = field(default_factory=list)
    metadata: list[MetadataDict] = field(default_factory=list)


@dataclass(frozen=True)
class EvalImageInfo:
    ratio_w: float
    ratio_h: float
    original_height: int
    original_width: int
    heatmap_height: int
    heatmap_width: int


@dataclass
class CharacterBoxPrediction:
    """Character-level geometry predicted by a detector."""

    box: Any
    score: float | None = None
    character: str | None = None
    raw: MetadataDict = field(default_factory=dict)


@dataclass
class WordBoxPrediction:
    """Word or text-instance geometry grouped from character evidence."""

    box: Any
    score: float | None = None
    text: str | None = None
    raw: MetadataDict = field(default_factory=dict)


@dataclass
class ModelOutputs:
    """Unified response shared across detector families.

    Contract:
    - `char_heatmap` is mandatory and must be a single-channel dense output.
    - `affinity_heatmap` is mandatory and is the standard second dense output.
    - `character_boxes` are optional and may be unavailable in baseline models.
    - `word_boxes` are optional grouped instances produced by model-specific
      or shared post-processing.
    """

    char_heatmap: torch.Tensor
    affinity_heatmap: torch.Tensor
    character_boxes: list[list[CharacterBoxPrediction]] | None = None
    word_boxes: list[list[WordBoxPrediction]] | None = None
    features: TensorDict = field(default_factory=dict)
    logits: TensorDict = field(default_factory=dict)
    losses: dict[str, torch.Tensor] = field(default_factory=dict)
    aux_outputs: MetadataDict = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)


class DetectorModel(nn.Module, ABC):
    """Generic detector API regardless of architecture family.

    Every detector family must produce both dense heatmaps. Character boxes are
    optional. Word grouping defaults to the shared heatmap post-processing path.

    Stability boundary for this repo:
    - model -> dense heatmaps
    - common postprocessing -> word boxes
    - evaluator -> metrics from normalized predicted boxes vs normalized GT
    """

    model_name: str

    @abstractmethod
    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        """Run the train-time forward pass."""

    @abstractmethod
    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        """Run the eval-time forward pass."""

    def get_char_heatmap(self, outputs: ModelOutputs) -> torch.Tensor:
        """Return the mandatory single-channel character heatmap."""

        return outputs.char_heatmap

    def get_affinity_heatmap(self, outputs: ModelOutputs) -> torch.Tensor:
        """Return the mandatory single-channel affinity/link heatmap."""

        return outputs.affinity_heatmap

    def get_postprocess_config(self, outputs: ModelOutputs | None = None) -> Any:
        """Return the model's heatmap post-processing configuration.

        New detector families are expected to expose `postprocess_config` on the
        instance so the shared heatmap-to-box conversion path can stay model-agnostic.
        """

        config = getattr(self, "postprocess_config", None)
        if config is None:
            raise NotImplementedError(
                f"{self.model_name} does not expose a postprocess_config."
            )
        return config

    def prepare_eval_batch(
        self,
        image: Any,
        *,
        device: torch.device | str | None = None,
        canvas_size: int = 1280,
        mag_ratio: float = 1.5,
    ) -> tuple[ModelBatch, EvalImageInfo]:
        raise NotImplementedError(
            f"{self.model_name} does not implement eval preprocessing."
        )

    def predict_character_boxes(
        self, outputs: ModelOutputs, batch: ModelBatch
    ) -> list[list[CharacterBoxPrediction]]:
        """Return character-level boxes if the model supports them.

        Baseline models may keep this unimplemented while still exposing a
        character heatmap and optional word-level grouping.
        """

        raise NotImplementedError(
            f"{self.model_name} does not implement character box extraction."
        )

    def predict_word_boxes(
        self, outputs: ModelOutputs, batch: ModelBatch
    ) -> list[list[WordBoxPrediction]]:
        """Convert the model's dense heatmaps into word/text-instance boxes."""

        from training.common.postprocessing import (
            group_word_boxes_from_heatmaps,
            resolve_heatmap_postprocess_config,
        )

        char_heatmap = self.get_char_heatmap(outputs).detach().cpu().numpy()
        affinity_heatmap = self.get_affinity_heatmap(outputs).detach().cpu().numpy()
        config = resolve_heatmap_postprocess_config(self, outputs)

        grouped: list[list[WordBoxPrediction]] = []
        for sample_index in range(char_heatmap.shape[0]):
            heatmap_height = int(
                batch.metadata[sample_index].get("heatmap_height", char_heatmap.shape[-2])
            ) if sample_index < len(batch.metadata) and isinstance(batch.metadata[sample_index], dict) else int(char_heatmap.shape[-2])
            heatmap_width = int(
                batch.metadata[sample_index].get("heatmap_width", char_heatmap.shape[-1])
            ) if sample_index < len(batch.metadata) and isinstance(batch.metadata[sample_index], dict) else int(char_heatmap.shape[-1])
            sample_predictions = group_word_boxes_from_heatmaps(
                char_heatmap[sample_index, 0].astype("float32")[
                    :heatmap_height, :heatmap_width
                ],
                affinity_heatmap[sample_index, 0].astype("float32")[
                    :heatmap_height, :heatmap_width
                ],
                config=config,
                sample_index=sample_index,
            )
            grouped.append(
                [
                    WordBoxPrediction(
                        box=prediction["box"],
                        score=prediction["score"],
                        raw=prediction["raw"],
                    )
                    for prediction in sample_predictions
                ]
            )

        outputs.word_boxes = grouped
        return grouped

    def load_from_checkpoint(
        self, path: str | Path, map_location: Any = None, strict: bool = True
    ) -> dict[str, Any]:
        raise NotImplementedError(
            f"{self.model_name} does not implement checkpoint loading."
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int | None = None,
        optimizer_state: dict[str, Any] | None = None,
        scaler_state: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError(
            f"{self.model_name} does not implement checkpoint saving."
        )

    def predict_image_word_boxes(
        self,
        image: Any,
        *,
        device: torch.device | str | None = None,
        canvas_size: int = 1280,
        mag_ratio: float = 1.5,
    ) -> tuple[list[WordBoxPrediction], ModelOutputs, EvalImageInfo]:
        batch, image_info = self.prepare_eval_batch(
            image,
            device=device,
            canvas_size=canvas_size,
            mag_ratio=mag_ratio,
        )
        with torch.no_grad():
            outputs = self.forward_eval(batch)
        predictions = self.predict_word_boxes(outputs, batch)[0]
        scaled_predictions: list[WordBoxPrediction] = []
        for prediction in predictions:
            box = prediction.box.copy()
            box[:, 0] *= image_info.ratio_w
            box[:, 1] *= image_info.ratio_h
            scaled_predictions.append(
                WordBoxPrediction(
                    box=box,
                    score=prediction.score,
                    text=prediction.text,
                    raw=prediction.raw,
                )
            )
        return scaled_predictions, outputs, image_info


class DatasetAdapter(Protocol):
    """Converts raw dataset storage into the shared training/eval batch contract."""

    dataset_name: str

    def validate_layout(self, root: Path) -> list[str]: ...

    def build_train_dataset(self, config: Any) -> Any: ...

    def build_eval_dataset(self, config: Any) -> Any: ...

    def collate_batch(self, samples: list[Any]) -> ModelBatch: ...


class TrainerRunner(Protocol):
    """Owns optimization strategy while remaining architecture-agnostic."""

    runner_name: str

    def fit(self, model: DetectorModel, config: Any) -> MetadataDict: ...

    def resume(
        self, model: DetectorModel, checkpoint_path: Path, config: Any
    ) -> MetadataDict: ...


class Evaluator(Protocol):
    """Consumes normalized predictions and ground truth for benchmark or domain eval."""

    evaluator_name: str

    def evaluate(self, model: DetectorModel, config: Any) -> MetadataDict: ...
