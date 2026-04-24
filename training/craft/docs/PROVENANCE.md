# Provenance

This training stack starts from two upstream references:

1. the official Clova AI CRAFT repository for paper intent,
2. the EasyOCR CRAFT trainer code as the runnable training baseline.

## Current Position

The baseline remains EasyOCR-derived because it already provides a working two-stage training path. The repo has been reorganized so that:

- `training/craft/` owns baseline reproduction and research changes,
- `training/phase2/` and `training/phase3/` own the newer model-family experiments,
- `data/raw/...` is the official repo-local dataset contract.

## Dataset Provenance For The Current Baseline

Baseline datasets:

- SynthText under `data/raw/synthtext/SynthText/`
- ICDAR2015 under `data/raw/icdar2015/`

Historical source references:

- SynthText official page and Academic Torrents mirror
- ICDAR2015 official RRC downloads page

The command-line flow that was previously used successfully relied on Kaggle-hosted mirrors over HTTP because:

- Academic Torrents stalled behind the proxy on `tacuari`
- the ICDAR2015 official download path requires web login

This repo now supports both:

- repo-managed dataset commands through the unified `craftlab` CLI
- importing an already existing local layout into `data/raw/...`

For the broader original-paper dataset set, provenance manifests now distinguish:

- direct staged layouts via `<DATASET>_STAGE_DIR`,
- predownloaded archives via `<DATASET>_ARCHIVE_PATH`,
- network fetches via `<DATASET>_SOURCE_URLS`,
- and the concrete source URL that was actually used.

## Immediate Cleanup Targets

- keep the baseline reproducible,
- centralize path handling,
- isolate data layout from trainer-local directories,
- preserve a frozen baseline line before architecture changes.

General roadmaps and cross-model plans now live in `training/docs/`, while this directory stays focused on baseline-specific provenance.
