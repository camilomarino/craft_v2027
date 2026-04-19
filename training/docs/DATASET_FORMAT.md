# Dataset Format

This document explains the dataset contract in this repository.

Its purpose is practical:

- show how datasets are currently stored,
- show what the frozen CRAFT baseline expects,
- and explain how to implement a new dataset and dataloader without coupling new code to the historical CRAFT loaders.

There are two different layers to keep separate:

1. raw dataset storage on disk,
2. the normalized dataset/dataloader contract consumed by models and runners.

## 1. Current raw dataset layout

Today the baseline workflow uses two datasets directly, but the repo-level dataset
registry now covers the full set from the original CRAFT paper:

- `synthtext`
- `icdar2013`
- `icdar2015`
- `icdar2017_mlt`
- `msra_td500`
- `totaltext`
- `ctw1500`

The current frozen baseline still trains only on `SynthText -> ICDAR2015`.

Canonical repo-local raw paths:

```text
data/raw/
├── ctw1500/
├── icdar2013/
├── synthtext/
│   └── SynthText/
│       ├── gt.mat
│       └── ...
└── icdar2015/
    ├── ch4_training_images/
    ├── ch4_training_localization_transcription_gt/
    ├── ch4_test_images/
    └── ch4_test_localization_transcription_gt/
├── icdar2017_mlt/
├── msra_td500/
└── totaltext/
```

These paths are part of the current baseline contract and are validated by the dataset CLI.

Relevant code:

- [training/craft/src/craftlab/paths.py](../craft/src/craftlab/paths.py)
- [training/craft/src/craftlab/datasets.py](../craft/src/craftlab/datasets.py)

Additional paper datasets use a canonical split layout under their dataset root:

```text
train_images/
train_gts/
test_images/
test_gts/
```

`icdar2017_mlt` additionally keeps:

```text
val_images/
val_gts/
```

The common evaluator consumes those canonical layouts per dataset name.

## 2. What the frozen CRAFT baseline expects

The historical CRAFT baseline does not consume a generic annotation schema. It expects dataset-specific raw layouts.

### SynthText

The baseline `SynthTextDataSet` reads `gt.mat` and uses:

- `imnames`
- `txt`
- `charBB`
- optionally `wordBB`

The loader assumes:

- `imnames[i]` is the image path relative to `SynthText/`,
- `txt[i]` contains the image transcription content,
- `charBB[i]` provides character-level boxes.

Relevant code:

- [training/craft/data/dataset.py](../craft/data/dataset.py)

### ICDAR2015-style data

The baseline `CustomDataset` expects ICDAR2015-style training data:

```text
data/raw/icdar2015/ch4_training_images/
data/raw/icdar2015/ch4_training_localization_transcription_gt/
```

For an image `img_123.jpg`, it expects:

```text
ch4_training_localization_transcription_gt/gt_img_123.txt
```

Each annotation line must follow:

```text
x1,y1,x2,y2,x3,y3,x4,y4,text
```

Notes:

- the first 8 fields are interpreted as integer coordinates,
- they define a quadrilateral with 4 points,
- everything after the first 8 fields is joined back into the transcription,
- ignored labels are controlled by config through `do_not_care_label`,
- the current baseline defaults to `["###", ""]`.

Example:

```text
377,117,463,117,463,151,377,151,HELLO
120,220,245,220,245,261,120,261,###
```

Relevant code:

- [training/craft/data/dataset.py](../craft/data/dataset.py)
- [training/craft/config/baseline/icdar2015_baseline.yaml](../craft/config/baseline/icdar2015_baseline.yaml)

### Eval split

The baseline eval path expects:

```text
data/raw/icdar2015/ch4_test_images/
data/raw/icdar2015/ch4_test_localization_transcription_gt/
```

Relevant code:

- [training/craft/utils/inference_boxes.py](../craft/utils/inference_boxes.py)
- [training/craft/eval.py](../craft/eval.py)

## 3. The common contract for new datasets

New datasets should not be wired directly into the legacy CRAFT dataset classes unless the goal is to reproduce the original baseline behavior.

New dataset integrations should target the shared interfaces under `training/common/`.

The key entry point is `DatasetAdapter`:

- `dataset_name`
- `validate_layout(root)`
- `build_train_dataset(config)`
- `build_eval_dataset(config)`
- `collate_batch(samples)`

Reference:

- [training/common/interfaces.py](../common/interfaces.py)

## 4. What a train dataset item should contain

A raw dataset can store annotations in any native format, but once loaded by your adapter or dataset class, each sample should normalize to the information needed to build a `ModelBatch`.

At minimum, a sample should expose:

- the decoded image,
- text-instance geometry,
- ignore flags,
- optional transcription text,
- optional extra supervision for the target model family.

In normalized terms, one sample usually maps to:

- `image`
- `annotations`
- `source_dataset`
- `split`

And each annotation should be representable as:

- `points`: polygon or quadrilateral shaped `N x 2`
- `text`: transcription if available
- `ignore`: whether the instance should be excluded from loss or eval
- `level`: optional label granularity such as `char`, `word`, `line`, or `paragraph`

## 5. What the dataloader must build

The dataloader boundary in this repo is the shared `ModelBatch` dataclass.

`ModelBatch` contains:

- `images: torch.Tensor`
- `targets: list[DetectionTarget]`
- `metadata: list[dict[str, Any]]`

Reference:

- [training/common/interfaces.py](../common/interfaces.py)

### `images`

This is the batched image tensor consumed by the model.

Typical shape:

```text
[B, C, H, W]
```

### `targets`

Each batch element may have one `DetectionTarget` with:

- `geometry`
- `labels`
- `masks`
- `metadata`

This intentionally separates task-independent structure from model-specific supervision.

Examples:

- a CRAFT-like model may place `char_heatmap` and `affinity_heatmap` in `labels`,
- a different detector may keep shared geometry in `geometry` and auxiliary maps in `labels`,
- ignore masks or confidence masks can live in `masks`.

### `metadata`

This is per-sample non-tensor information needed downstream, for example:

- image path,
- original image size,
- dataset name,
- split,
- annotation counts,
- scale information.

## 6. Recommended normalized target structure

For a text detection dataset, a good default is:

```python
DetectionTarget(
    geometry={
        "word_polygons": ...,
    },
    labels={
        "char_heatmap": ...,
        "affinity_heatmap": ...,
    },
    masks={
        "ignore_mask": ...,
        "confidence_mask": ...,
    },
    metadata={
        "texts": ...,
        "ignore_flags": ...,
        "source_dataset": ...,
    },
)
```

Not every model needs every field.

The rule is simpler than the structure:

- put geometry under `geometry`,
- put supervised dense outputs under `labels`,
- put binary/soft masks under `masks`,
- put bookkeeping under `metadata`.

## 7. How to implement a new dataset

The recommended path is:

1. keep the raw dataset in its native on-disk layout,
2. write a `DatasetAdapter` that knows how to validate that layout,
3. implement a train dataset that loads one sample and normalizes it,
4. implement an eval dataset that exposes normalized polygons and ignore flags,
5. implement `collate_batch()` to build `ModelBatch`.

Do not force every dataset into the historical CRAFT raw layout unless that dataset is specifically intended to be used by the frozen baseline.

## 8. How to implement a new dataloader

In practice, "dataset" and "dataloader" responsibilities should be split like this:

### Dataset object

Responsible for:

- finding files,
- loading images,
- parsing annotations,
- converting them to a normalized per-sample representation,
- generating model-specific supervision if needed.

### Collate function / dataloader boundary

Responsible for:

- stacking image tensors,
- packaging `DetectionTarget` objects,
- attaching per-sample metadata,
- returning a `ModelBatch`.

If your model family needs custom supervision, keep that logic in the dataset or adapter layer and still return the shared `ModelBatch` outward.

## 9. CRAFT-specific note

The frozen CRAFT baseline still has dataset code that is tightly coupled to:

- SynthText `gt.mat`,
- ICDAR2015-style `gt_*.txt`,
- pseudo-character generation,
- CRAFT-specific region and affinity targets.

That is acceptable for the baseline.

It should not become the pattern for new model families.

For new work, prefer:

- dataset-specific raw parsing,
- shared normalized batch contract,
- common evaluation,
- common post-processing where applicable.

## 10. Minimum validation before using a dataset in training

Before a dataset is added to an experiment, verify:

1. the raw layout validates cleanly,
2. one training sample loads correctly,
3. one eval sample loads correctly,
4. polygons are well-formed,
5. ignore labels survive normalization,
6. `collate_batch()` returns a valid `ModelBatch`,
7. the common evaluator can consume the eval output.

## 11. Practical takeaway

If you are adding a new dataset, the question is not "how do I make it look like SynthText or ICDAR2015 on disk?"

The correct question is:

"How do I convert this dataset into the shared sample and `ModelBatch` contract?"

Only the frozen baseline needs the legacy raw layouts. New dataset work should target the common interface layer.
