# CRAFT Monorepo

This repository combines two related codepaths around CRAFT text detection:

- `inference/`: the legacy inference layout derived from the original upstream project.
- `training/craft/`: the active research and training workspace used to reproduce and evolve the EasyOCR-style baseline.

The current reproducible training recipe is `SynthText -> ICDAR2015`.

## Repository Layout

```text
.
├── data/
│   ├── external/
│   ├── manifests/
│   └── raw/
├── docs/
├── inference/
├── scripts/
│   └── data/
└── training/
    └── craft/
```

## Quick Start

Prepare data with one of these flows:

```bash
make import-existing-layout
make prepare-baseline-data
```

Then validate and run the baseline pipeline:

```bash
make check-layout
make smoke
make train-baseline
make eval-baseline
```

If you need a specific interpreter:

```bash
make PYTHON=/path/to/python smoke
make PYTHON=/path/to/python train-baseline
```

## Data Layout

The repo-level dataset contract is:

```text
data/raw/synthtext/SynthText/
data/raw/icdar2015/
```

`training/craft` resolves these paths through config expansion, so training configs stay portable and do not hardcode machine-specific directories.

## Inference

The legacy inference entrypoint still works:

```bash
python inference/test.py --trained_model=[weightfile] --test_folder=[folder path]
```

Pretrained weights referenced by the original CRAFT project are not managed by the training workflow in this repo.

## Training Docs

Start with:

- [training/craft/README.md](training/craft/README.md)
- [training/craft/docs/ROADMAP.md](training/craft/docs/ROADMAP.md)
- [training/craft/docs/PROVENANCE.md](training/craft/docs/PROVENANCE.md)
