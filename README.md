# CRAFT Monorepo

This repo is centered on one primary workflow: `dataset -> train -> eval` for the CRAFT baseline and follow-up experiments.

- `training/craft/` is the phase-1 frozen baseline.
- `training/phase2/` is the VGG/CRAFT-compatible training line.
- `training/phase3/` is the ConvNeXt CRAFT line.
- `training/common/` holds shared loading/evaluation contracts.

The frozen baseline remains `SynthText -> ICDAR2015`.
The dataset registry additionally covers the rest of the original CRAFT paper set:
`ICDAR2013`, `ICDAR2017-MLT`, `MSRA-TD500`, `Total-Text`, and `CTW-1500`.

## Repository Layout

```text
.
├── data/
│   ├── external/
│   ├── manifests/
│   └── raw/
└── training/
    ├── common/
    │   └── model_loader.py
    ├── craft/
    │   ├── config/
    │   │   ├── baseline/
    │   │   └── experiments/
    │   └── src/craftlab/
    ├── phase2/
    │   ├── config/
    │   ├── datasets/
    │   ├── models/
    │   └── runner.py
    ├── phase3/
    │   ├── config/
    │   ├── datasets/
    │   ├── models/
    │   └── runner.py
    └── docs/
```

## Environment

Install from the repository root:

```bash
pip install -r requirements.txt
```

That installs the phase-1 package in editable mode and the runtime dependencies
needed by the phase-2/phase-3 training code, including the Hugging Face stack
used by ConvNeXtV2.

## Phase 1: Baseline CRAFT

Use the unified CLI through the root `Makefile`:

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
PYTHONPATH=training/craft/src python3 -m craftlab dataset validate
PYTHONPATH=training/craft/src python3 -m craftlab train list
PYTHONPATH=training/craft/src python3 -m craftlab train run baseline_v1
```

If you need a specific interpreter:

```bash
make PYTHON=/path/to/python train-baseline
```

## Phase 2: VGG/CRAFT Training Line

Phase 2 keeps the CRAFT/VGG architecture family but improves the training recipe:
AMP, AdamW, EMA, resumable step checkpoints, shared evaluation loading, explicit
real/SynthText batch mixing, and async ICDAR pseudo-label cache refresh.

```bash
python -m training.phase2.train --yaml=synth_smoke
python -m training.phase2.train --yaml=icdar2015_smoke
python -m training.phase2.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

Full runs use `synth_full` followed by `icdar2015_full`. See
[training/phase2/README.md](training/phase2/README.md) for the current checkpoint
resume command and phase-specific details.

## Phase 3: ConvNeXt CRAFT

Phase 3 is where architecture changes live. It keeps CRAFT-style dense
`char_heatmap` and `affinity_heatmap` outputs but replaces the VGG feature
extractor with a ConvNeXtV2 encoder and a lightweight dense decoder.

```bash
python -m training.phase3.train --yaml=synth_smoke
python -m training.phase3.train --yaml=icdar2015_smoke
python -m training.phase3.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

See [training/phase3/README.md](training/phase3/README.md) for architecture,
initialization, and loss details.

## Data Layout

Datasets must stay outside git. In the current local layout, `data` is expected
to be a symlink to an external dataset root, for example:

```text
data -> /home/camilo.marino/craft-data
```

The repo-level dataset contract includes canonical raw roots for the original
CRAFT paper datasets:

```text
data/raw/synthtext/SynthText/
data/raw/icdar2013/
data/raw/icdar2015/
data/raw/icdar2017_mlt/
data/raw/msra_td500/
data/raw/totaltext/
data/raw/ctw1500/
```

Dataset acquisition and local import both write manifests under `data/manifests/`, so each run has provenance for how the data arrived in the repo.

The exact baseline dataset layout and annotation format are documented in
[training/docs/datasets/DATASET_FORMAT.md](training/docs/datasets/DATASET_FORMAT.md).

## Evaluation

Cross-family evaluation should go through the phase-specific eval entrypoints or
the shared loader in `training/common/model_loader.py`. The loader supports:

- `craft_base`
- `craft_phase2`
- `craft_phase3_convnext`

## Training Docs

- [training/docs/README.md](training/docs/README.md)
- [training/docs/roadmap/ROADMAP.md](training/docs/roadmap/ROADMAP.md)
- [training/docs/roadmap/APPLY_TO_CURRENT_PHASES.md](training/docs/roadmap/APPLY_TO_CURRENT_PHASES.md)
- [training/docs/datasets/DATASET_FORMAT.md](training/docs/datasets/DATASET_FORMAT.md)
- [training/docs/models/ADDING_MODEL.md](training/docs/models/ADDING_MODEL.md)
- [training/docs/status/TRAINING_STATUS.md](training/docs/status/TRAINING_STATUS.md)
- [training/craft/README.md](training/craft/README.md)
- [training/phase2/README.md](training/phase2/README.md)
- [training/phase3/README.md](training/phase3/README.md)
- [training/craft/docs/PROVENANCE.md](training/craft/docs/PROVENANCE.md)
