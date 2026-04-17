# Repository Guidelines

## Project Structure & Module Organization

This repository has two main surfaces:

- `inference/`: legacy CRAFT inference code and assets such as `craft.py`, `test.py`, and `basenet/`.
- `training/craft/`: the active training workspace, including configs in `config/`, reusable code in `src/`, model code in `model/`, metrics in `metrics/`, helper scripts in `scripts/`, and run outputs in `exp/`.

Datasets live at the repo root under `data/raw/synthtext/SynthText/` and `data/raw/icdar2015/`. Repo-level data preparation scripts are in `scripts/data/`.

## Build, Test, and Development Commands

Run all commands from the repository root unless noted otherwise.

- `make prepare-baseline-data`: download and prepare SynthText and ICDAR2015 into `data/raw/`.
- `make import-existing-layout`: import datasets from an existing local layout.
- `make check-layout`: validate that required dataset paths and files exist.
- `make smoke`: run a short baseline smoke pass.
- `make train-baseline`: launch the full baseline pipeline `SynthText -> ICDAR2015`.
- `make eval-baseline`: evaluate the trained baseline.
- `make PYTHON=/path/to/python smoke`: use a specific interpreter, for example the project Conda env.

## Coding Style & Naming Conventions

Python is the primary language. Follow existing style: 4-space indentation, `snake_case` for functions and variables, `PascalCase` for classes, and concise module names. Keep config names descriptive and stage-specific, for example `baseline/icdar2015_baseline.yaml`. There is no configured formatter in the repo, so match surrounding code closely and keep imports and file layout tidy.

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
