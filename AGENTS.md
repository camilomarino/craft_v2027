# Repository Guidelines

## Project Structure & Module Organization

This repository has two main surfaces:

- `inference/`: legacy CRAFT inference code and assets such as `craft.py`, `test.py`, and `basenet/`.
- `training/`: the training platform. `training/common/` defines shared interfaces, `training/docs/` holds general roadmaps, and `training/craft/` is the frozen CRAFT-family baseline implementation.

Datasets live at the repo root under `data/raw/synthtext/SynthText/` and `data/raw/icdar2015/`. Provenance manifests are written to `data/manifests/`.

## Build, Test, and Development Commands

Run all commands from the repository root unless noted otherwise.

- `make dataset-list`: list registered datasets managed by the CLI.
- `make prepare-baseline-data`: download and normalize SynthText and ICDAR2015 into `data/raw/`.
- `make import-existing-layout`: import datasets from an existing local layout into `data/raw/`.
- `make check-layout`: validate that required dataset paths and files exist.
- `make smoke`: run the `smoke_baseline` experiment plan.
- `make train-baseline`: launch the `baseline_v1` experiment plan.
- `make eval-baseline`: run the eval stage for `baseline_v1`.
- `PYTHONPATH=training/craft/src python3 -m craftlab train list`: inspect available experiments directly through the CLI.
- `make PYTHON=/path/to/python train-baseline`: use a specific interpreter, for example the project Conda env.

## Coding Style & Naming Conventions

Python is the primary language. Follow existing style: 4-space indentation, `snake_case` for functions and variables, `PascalCase` for classes, and concise module names. Keep config names descriptive and stage-specific, for example `baseline/icdar2015_baseline.yaml`. There is no configured formatter in the repo, so match surrounding code closely and keep imports and file layout tidy.

When adding a new detector family, prefer placing generic contracts in `training/common/` and the concrete implementation in its own subtree such as `training/craft/` or a future `training/<model_name>/`.

## Testing Guidelines

There is no standalone `pytest` suite yet. Use workflow checks as the test surface:

- `make check-layout` before any training-related change.
- `make smoke` for fast regression coverage.
- `make eval-baseline` when changing model, metric, or inference behavior.

If you add tests later, place them near the affected module or under a dedicated `tests/` tree and name files `test_*.py`.

## Commit & Pull Request Guidelines

Recent history uses short, imperative commit subjects, often focused on one change, for example `Add baseline CRAFT training scaffold`. Prefer that style and keep commits narrow.

Pull requests should include:

- a short summary of user-visible or training-impacting changes,
- commands run (`make check-layout`, `make smoke`, etc.),
- dataset or environment assumptions,
- screenshots or sample outputs only when UI or visual inference output changes.
