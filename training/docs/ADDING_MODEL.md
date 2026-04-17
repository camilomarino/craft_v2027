# Adding A New Model

This guide explains how to add a new detector family to the training stack without breaking the shared pipeline.

The main rule is simple:

- the model owns dense prediction,
- the common layer owns post-processing and evaluation,
- the baseline CRAFT trainers remain baseline code and should not be used as the architectural template for new model families.

## Goal

A new model family should plug into the shared surfaces under `training/common/` so that:

- checkpoints are loaded and saved consistently,
- heatmaps are converted to boxes through the common path,
- evaluation is architecture-agnostic,
- tests can validate the family against the same contract used by existing models.

## Where To Put The Code

New detector families should live in their own subtree:

```text
training/<model_name>/
```

Recommended structure:

```text
training/<model_name>/
  README.md
  config/
  src/
    <package_name>/
      __init__.py
      models/
      datasets/
      runners/
```

Do not add new model-family logic under `training/craft/` unless the work is truly part of the CRAFT baseline line.

## Required Model Contract

Every new detector family must implement `DetectorModel` from `training/common/interfaces.py`.

The required pieces are:

1. `forward_train(batch) -> ModelOutputs`
2. `forward_eval(batch) -> ModelOutputs`
3. `prepare_eval_batch(image, ...) -> (ModelBatch, EvalImageInfo)`
4. `load_from_checkpoint(path, ...)`
5. `save_checkpoint(path, ...)`
6. `postprocess_config`

The outputs must include:

- `char_heatmap`
- `affinity_heatmap`

Even if the internal architecture is not CRAFT-like, the stable contract for this repo is still two dense heatmaps. If a future detector cannot naturally produce those outputs, that model does not yet fit the shared detector surface and needs an explicit design decision before being added.

## Minimal Skeleton

```python
from pathlib import Path
from typing import Any

import torch

from training.common import (
    DetectorModel,
    EvalImageInfo,
    HeatmapWordPostprocessConfig,
    ModelBatch,
    ModelOutputs,
)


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

    def _forward(self, batch: ModelBatch) -> ModelOutputs:
        char_heatmap = ...
        affinity_heatmap = ...
        return ModelOutputs(
            char_heatmap=char_heatmap,
            affinity_heatmap=affinity_heatmap,
        )

    def prepare_eval_batch(
        self,
        image,
        *,
        device=None,
        canvas_size=1280,
        mag_ratio=1.5,
    ) -> tuple[ModelBatch, EvalImageInfo]:
        ...

    def load_from_checkpoint(
        self,
        path: str | Path,
        map_location: Any = None,
        strict: bool = True,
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

## What The Model Should Not Own

By default, do not reimplement these things inside the model family:

- heatmap-to-box grouping
- metric computation
- ad hoc checkpoint formats unrelated to the common helpers
- one-off evaluation scripts tightly bound to that architecture

Use the common path unless there is a proven reason not to.

## Post-Processing

The default path is:

1. model returns `char_heatmap` and `affinity_heatmap`
2. `DetectorModel.predict_word_boxes()` uses the shared logic in `training/common/postprocessing.py`
3. evaluation consumes normalized `WordBoxPrediction` outputs

Only override `predict_word_boxes()` if:

- the shared heatmap grouping is measurably wrong for that family, and
- the replacement is still cleanly normalized to the shared prediction dataclasses.

That should be the exception, not the default.

## Evaluation

Use the common evaluation surface in `training/common/evaluation.py`.

The expected path is:

1. raw image
2. `prepare_eval_batch(...)`
3. `forward_eval(...)`
4. common `predict_image_word_boxes(...)`
5. common `evaluate_samples(...)`

Do not make the evaluator depend on model-specific internals.

## Checkpoints

New models must support replayable checkpoints through:

- `load_from_checkpoint(...)`
- `save_checkpoint(...)`

Checkpoint behavior should be consistent with the common helpers in `training/common/checkpoints.py`.

Minimum expectation:

- model weights are recoverable,
- train step is persisted when provided,
- optimizer and scaler state can be saved when the runner needs them,
- the payload can be inspected without architecture-specific scripts.

## Tests Required Before Merging

Any new model family should add tests in `training/tests/`.

At minimum:

1. contract tests
   The family must satisfy the same expectations as `test_detector_contract.py`.
2. checkpoint roundtrip
   Save and reload weights successfully.
3. eval preprocessing test
   `prepare_eval_batch(...)` returns a valid `ModelBatch` and `EvalImageInfo`.
4. forward output test
   `forward_eval(...)` returns both heatmaps with the expected shapes.
5. common postprocess path test
   `predict_word_boxes(...)` returns normalized grouped predictions.

Strongly recommended:

1. one smoke test for `predict_image_word_boxes(...)`
2. one evaluation test using `evaluate_samples(...)`
3. one config-loading test if the model family introduces new config entrypoints

## Recommended Workflow

Use this order when adding a model:

1. create the new subtree under `training/<model_name>/`
2. implement the detector class with the shared contract only
3. write contract tests first
4. make common evaluation pass
5. add config and runner integration
6. only after that start tuning architecture or training recipe

This keeps failures local and makes it easier to distinguish interface bugs from model-quality issues.

## Practical Checklist

Before considering the model family integrated, confirm all of the following:

- detector class exists and subclasses `DetectorModel`
- both heatmaps are returned
- `prepare_eval_batch(...)` exists
- checkpoint load/save exists
- `postprocess_config` exists
- common evaluation runs
- contract tests pass
- checkpoint tests pass
- CLI or runner integration works if added

If any of those are missing, the model is not yet integrated into the shared platform.
