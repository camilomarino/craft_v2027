# craft-lab

`craft-lab` is the active dataset/train/eval workspace for this repository.

This subtree should be treated as the **Phase 1 / baseline CRAFT family implementation**. General roadmaps and cross-model interfaces live one level up under `training/`.

## Scope

This subtree owns:

- dataset registration, import, download, and validation,
- declarative experiment plans,
- baseline training and evaluation orchestration,
- the reusable code needed to evolve the baseline without piling on more bash entrypoints.

## What This Phase Provides

- Frozen reference line for CRAFT/EasyOCR-style training.
- Legacy VGG/CRAFT architecture and runner behavior kept stable for comparison.
- Dataset registry and provenance manifests used by the later phases.
- Baseline metrics and checkpoints that define whether phase 2 and phase 3 are
  improving the system or only changing it.

Phase 1 is not the place for new architecture or training-recipe experiments.
Those belong in `training/phase2/` or `training/phase3/`.

## Runtime Layout

Training code lives in `training/craft`, while datasets live at repo root:

```text
data/raw/synthtext/SynthText/
data/raw/icdar2015/
data/raw/icdar2013/
data/raw/icdar2017_mlt/
data/raw/msra_td500/
data/raw/totaltext/
data/raw/ctw1500/
```

Configs resolve these paths through `${SYNTHTEXT_ROOT}`, `${ICDAR2015_ROOT}`, and
the additional dataset root vars exposed by `craftlab.paths`.

## Primary Commands

From the repo root:

```bash
make dataset-list
make prepare-baseline-data
make import-existing-layout
make check-layout
make smoke
make train-baseline
make eval-baseline
```

Direct CLI usage:

```bash
PYTHONPATH=training/craft/src python3 -m craftlab dataset list
PYTHONPATH=training/craft/src python3 -m craftlab train list
PYTHONPATH=training/craft/src python3 -m craftlab train run baseline_v1
```

With an explicit interpreter:

```bash
make PYTHON=/path/to/python train-baseline
```

## Experiments

Experiment definitions live under `config/experiments/`.

- `baseline_v1`: full two-stage baseline.
- `smoke_baseline`: short regression path.

Each experiment selects the stage order, runner (`train_synth`, `train`, `eval`), and YAML configs explicitly.

## Dataset Operations

Supported datasets are registered in the Python CLI and write provenance manifests into `data/manifests/`.

Download/prepare overrides use dataset-specific env vars:

- `<DATASET>_SOURCE_URLS`
- `<DATASET>_ARCHIVE_PATH`
- `<DATASET>_STAGE_DIR`
- `<DATASET>_CURL_CONFIG`

Local import defaults:

- `SYNTH_SRC=/home/cmarino/datasets/craft/SynthText`
- `ICDAR_SRC=/home/cmarino/datasets/craft/ICDAR2015-layout`
- `ICDAR2013_SRC=/home/cmarino/datasets/craft/ICDAR2013`
- `ICDAR2017_MLT_SRC=/home/cmarino/datasets/craft/ICDAR2017-MLT`
- `MSRA_TD500_SRC=/home/cmarino/datasets/craft/MSRA-TD500`
- `TOTALTEXT_SRC=/home/cmarino/datasets/craft/TotalText`
- `CTW1500_SRC=/home/cmarino/datasets/craft/CTW1500`

Override those env vars if needed, and use `--mode auto|hardlink|symlink|copy` when importing.

## Notes

- `python3` may not include the trainer dependencies; pass `PYTHON=/path/to/env/python` when needed.
- Real training still assumes CUDA-capable execution.
- Evaluation should go through the training/common loader or the phase-specific eval entrypoints.

## References

- [Training Roadmap](../docs/roadmap/ROADMAP.md)
- [Current Phase Applications](../docs/roadmap/APPLY_TO_CURRENT_PHASES.md)
- [Dataset Format](../docs/datasets/DATASET_FORMAT.md)
- [Common Interfaces](../common/README.md)
- [Provenance](docs/PROVENANCE.md)
