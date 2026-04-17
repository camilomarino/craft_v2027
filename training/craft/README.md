# craft-lab

`craft-lab` is the training and research workspace for the CRAFT baseline in this repo.

## Scope

This subtree is responsible for:

- reproducing the current two-stage baseline,
- validating dataset layout before training,
- running smoke, full baseline, and evaluation entrypoints,
- providing a stable base for later data and architecture changes.

## Runtime Layout

Training code lives in `training/craft`, but datasets now live at repo root:

```text
data/raw/synthtext/SynthText/
data/raw/icdar2015/
```

Configs resolve those paths through `${SYNTHTEXT_ROOT}`, `${ICDAR2015_ROOT}`, and `${TRAINING_ROOT}`.

## Commands

From the repo root:

```bash
make check-layout
make smoke
make train-baseline
make eval-baseline
```

With an explicit interpreter:

```bash
make PYTHON=/path/to/python smoke
```

You can also run the local Makefile directly:

```bash
cd training/craft
make check-layout
make smoke
```

## Data Preparation

Repo-managed download scripts:

```bash
bash scripts/data/prepare_synthtext.sh
bash scripts/data/prepare_icdar2015.sh
```

If the historical local layout already exists:

```bash
bash scripts/data/import_existing_layout.sh
```

The import script copies or hard-links from:

- `SYNTH_SRC=/home/cmarino/datasets/craft/SynthText`
- `ICDAR_SRC=/home/cmarino/datasets/craft/ICDAR2015-layout`

Override those env vars if needed.

## Baseline Configs

- `baseline/syn_train_baseline_smoke`
- `baseline/syn_train_baseline`
- `baseline/icdar2015_baseline_smoke`
- `baseline/icdar2015_baseline`

Those configs are the frozen starting point for later phases.

## Notes

- `python3` from the system environment may not include the trainer dependencies.
- The training scripts still assume CUDA-capable execution for real runs.
- The repo-local data layout is now the official contract; historical `datasets/` and `data_root_dir/` layouts are migration-only.

## References

- [Roadmap](docs/ROADMAP.md)
- [Provenance](docs/PROVENANCE.md)
