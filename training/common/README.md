# training/common

`training/common/` defines the shared contracts for every model family that will live under `training/`.

This layer is intentionally small. Its job is not to hide every modeling detail. Its job is to make sure all detector families can plug into the same high-level pipeline.

## Design Goal

Every implementation should be able to:

- receive a normalized batch structure,
- expose train/eval forward paths,
- return a mandatory single-channel character heatmap,
- return a mandatory single-channel affinity/link heatmap,
- optionally expose character boxes and grouped word boxes,
- return losses, logits, and auxiliary outputs through a common shape,
- load weights from a checkpoint path and save checkpoints through a common method shape,
- plug into shared runners and evaluators.

## Core Interfaces

- `ModelBatch`: common input contract for images, targets, and metadata.
- `DetectionTarget`: normalized supervision container.
- `CharacterBoxPrediction`: normalized character-level geometry.
- `WordBoxPrediction`: normalized grouped text-instance geometry.
- `ModelOutputs`: normalized output container with mandatory `char_heatmap`.
- `DetectorModel`: abstract detector interface with:
  - required `forward_train` / `forward_eval`
  - required `char_heatmap`
  - required `affinity_heatmap`
  - optional `predict_character_boxes`
  - shared-default `predict_word_boxes`
  - required `load_from_checkpoint` / `save_checkpoint`
- `DatasetAdapter`: dataset-specific loader/normalization interface.
- `TrainerRunner`: optimization strategy interface.
- `Evaluator`: evaluation interface.

## Contract Policy

The shared contract is intentionally biased toward CRAFT-like families, but it
does not force every future detector to behave exactly like CRAFT.

- `char_heatmap` is mandatory for all models.
- `affinity_heatmap` is mandatory for all trained detector models.
- `predict_character_boxes()` must exist in the API, but may raise
  `NotImplementedError` in models that cannot recover character boxes directly.
- `predict_word_boxes()` should use the shared common heatmap post-processing path unless there is a proven reason not to.
- checkpoint load/save methods must exist on every detector family so the train/eval pipeline can instantiate and restore models consistently.

## Required Detector Contract

Any new trained detector family added under `training/` should follow these rules:

- `forward_eval()` must return both `char_heatmap` and `affinity_heatmap`.
- `forward_train()` must return the same dense outputs plus any losses or aux outputs it needs.
- `prepare_eval_batch(image, ...)` must convert a raw image into a `ModelBatch` plus resize metadata.
- `load_from_checkpoint(path, ...)` must restore weights from a saved checkpoint path.
- `save_checkpoint(path, ...)` must persist weights in a replayable format.
- `postprocess_config` must exist on the model instance and describe the common heatmap-to-box thresholds and stride.
- heatmap-to-box conversion should go through the shared common post-processing path by default.
- evaluation should consume the normalized detector outputs and shared post-processing surface, not model-specific box code hidden inside each family.

## Minimal Use-Case Contract

For this repository, the stable detector contract is intentionally narrow:

1. input:
   `ModelBatch(images=...)`
2. output:
   `ModelOutputs(char_heatmap=..., affinity_heatmap=...)`
3. persistence:
   `load_from_checkpoint(...)` and `save_checkpoint(...)`
4. post-processing:
   shared common heatmap-to-box conversion
5. evaluation:
   metrics must consume normalized predicted boxes, not architecture-specific internals

In other words:

- the model is responsible for producing dense heatmaps,
- the model is responsible for preprocessing raw images for eval,
- the common layer is responsible for converting heatmaps into word boxes,
- the evaluator is responsible for comparing predicted boxes against normalized ground truth.

That split is the stability boundary. New model families should plug into it, not redefine it.

## Skeleton For New Models

This is the expected shape for a new detector family:

```python
from pathlib import Path
from typing import Any

import torch

from training.common import DetectorModel, ModelBatch, ModelOutputs, HeatmapWordPostprocessConfig


class MyDetector(DetectorModel):
    model_name = "my_detector"

    def __init__(self) -> None:
        super().__init__()
        self.postprocess_config = HeatmapWordPostprocessConfig(
            text_threshold=0.7,
            link_threshold=0.4,
            low_text=0.4,
            output_stride=2,
        )
        self.net = ...

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        return self._forward(batch)

    def prepare_eval_batch(self, image, *, device=None, canvas_size=1280, mag_ratio=1.5):
        ...

    def _forward(self, batch: ModelBatch) -> ModelOutputs:
        char_heatmap = ...
        affinity_heatmap = ...
        return ModelOutputs(
            char_heatmap=char_heatmap,
            affinity_heatmap=affinity_heatmap,
        )

    def load_from_checkpoint(
        self, path: str | Path, map_location: Any = None, strict: bool = True
    ) -> dict[str, Any]:
        ...

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int | None = None,
        optimizer_state: dict[str, Any] | None = None,
        scaler_state: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        ...
```

If a model can produce better box decoding than the shared path, it may override `predict_word_boxes()`. That should be the exception, not the default.

## Tooling

The repo should keep formatting and import ordering configuration in version control even if local environments do not yet have every tool installed. The intended baseline is:

- `isort` for import ordering
- `black` for formatting-compatible line length

Tool adoption should remain conservative: do not migrate core runtime code to new framework dependencies unless the dependency is already part of the validated environment.

For the full step-by-step model integration guide, see [../docs/models/ADDING_MODEL.md](../docs/models/ADDING_MODEL.md).

This allows:

- `training/craft/` to expose `char_heatmap + affinity_heatmap + word_boxes`,
- `training/phase2/` to improve the CRAFT/VGG recipe,
- `training/phase3/` to experiment with ConvNeXt-style CRAFT variants,
- a future non-CRAFT model to keep the same top-level contract while still sharing the same post-processing and evaluation surfaces.

## Intended Structure

- `training/craft/`: phase 1 / frozen baseline implementation.
- `training/phase2/`: improved CRAFT-family implementation with better recipes/data.
- `training/phase3/`: architecture-changing CRAFT-family experiments.
- future `training/<new_model>/`: alternative detector family such as DBNet or FAST.

The point is to let all of them share the same high-level orchestration without forcing identical internal architectures.
