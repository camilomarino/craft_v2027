# Provenance

This repo starts from two upstream references:

1. the official CRAFT repository from Clova AI,
2. the EasyOCR `trainer/craft` training code currently used as the working baseline.

## Current Position

At this stage, the executable baseline is copied from the EasyOCR trainer because it already contains a workable end-to-end training path.

The official CRAFT repository should be used as the architectural and methodological reference for:

- the original model intent,
- inference behavior,
- the historical baseline to compare against,
- future cleanup when aligning train and inference code.

## Intent of This Repo

This repo is not meant to stay as a blind copy.

The plan is:

- keep the current training recipe reproducible,
- progressively reduce trainer-specific debt,
- explicitly document what comes from EasyOCR and what is re-aligned to the official CRAFT implementation,
- evolve the model in controlled steps.

## Dataset Provenance For The Current Baseline

The current runnable baseline was prepared with:

- SynthText content laid out as `datasets/SynthText/`
- ICDAR2015 content laid out as `data_root_dir/`

The original public references remain:

- SynthText official page and Academic Torrents mirror
- ICDAR2015 official RRC page

But the command-line path that actually worked for the current baseline used Kaggle-hosted mirrors over HTTP because:

- Academic Torrents stalled behind the proxy on `tacuari`
- the official ICDAR2015 RRC download path requires web login

See [README.md](/Users/camilo/phd2026/craft/trainer/craft/README.md) for the exact commands used to populate the local layout.

## Immediate Cleanup Targets

- make path and config handling repo-local,
- remove hidden assumptions about filesystem layout,
- isolate data loading and experiment orchestration from model code,
- keep architectural changes separate from infrastructure changes.
