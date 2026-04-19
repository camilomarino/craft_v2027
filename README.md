# CRAFT Monorepo

This repo is now centered on one primary workflow: `dataset -> train -> eval` for the CRAFT baseline and follow-up experiments.

- `training/craft/` is the active surface for datasets, experiment plans, training, and evaluation.
- `inference/` is preserved as an isolated legacy inference surface and is no longer the main entrypoint for experimentation.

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
├── inference/
└── training/
    ├── common/
    ├── docs/
    └── craft/
        ├── config/
        │   ├── baseline/
        │   └── experiments/
        └── src/craftlab/
```

## Primary Workflow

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

You can also call the CLI directly:

```bash
PYTHONPATH=training/craft/src python3 -m craftlab dataset validate
PYTHONPATH=training/craft/src python3 -m craftlab train list
PYTHONPATH=training/craft/src python3 -m craftlab train run baseline_v1
```

If you need a specific interpreter:

```bash
make PYTHON=/path/to/python train-baseline
```

## Data Layout

The repo-level dataset contract includes canonical raw roots for the original CRAFT
paper datasets:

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
[training/docs/DATASET_FORMAT.md](training/docs/DATASET_FORMAT.md).

## Experiments

Experiment orchestration lives under `training/craft/config/experiments/`.

- `baseline_v1`: frozen two-stage baseline.
- `smoke_baseline`: short smoke path for quick regression checks.

This keeps stage order, runner choice, and config selection declarative instead of hiding them in bash scripts.

## Legacy Inference

The original inference entrypoint still works independently:

```bash
python inference/test.py --trained_model=[weightfile] --test_folder=[folder path]
```

## Training Docs

- [training/docs/README.md](training/docs/README.md)
- [training/docs/ROADMAP.md](training/docs/ROADMAP.md)
- [training/docs/DATASET_FORMAT.md](training/docs/DATASET_FORMAT.md)
- [training/craft/README.md](training/craft/README.md)
- [training/craft/docs/PROVENANCE.md](training/craft/docs/PROVENANCE.md)
