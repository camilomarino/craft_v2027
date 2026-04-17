# Roadmap

## Phase 0: Baseline Reproduction

Goal: reproduce the current working CRAFT pipeline with minimal moving parts.

Deliverables:

- repo-local baseline configs,
- dataset layout validator,
- smoke and full training scripts,
- evaluation entrypoint,
- experiment naming convention,
- one documented remote layout for `tacuari`.

Exit criteria:

- smoke passes on SynthText and ICDAR2015,
- full two-stage run can be launched from this repo,
- final ICDAR2015 evaluation is scriptable.

## Phase 1: Training Hygiene

Goal: make experiments easier to trust and compare.

Tasks:

- centralize path handling,
- add structured experiment metadata,
- persist git hash and config snapshot per run,
- add deterministic flags and seed handling,
- add checkpoint resume and early validation helpers,
- add lightweight tests for config and dataset loading.

Exit criteria:

- every run records enough metadata to be replayed,
- resuming a run is explicit and documented,
- config errors fail early.

## Phase 2: Stronger Baseline Without Architectural Drift

Goal: improve the current CRAFT recipe before changing the model family.

Tasks:

- cleaner augmentation ablations,
- modern optimizer and scheduler comparisons,
- mixed-precision cleanup,
- gradient accumulation for smaller GPUs,
- better logging of train and eval metrics,
- weak-supervision cleanup for custom data.

Candidate changes:

- AdamW,
- cosine decay with warmup,
- EMA of weights,
- gradient clipping,
- stronger validation cadence.

Exit criteria:

- stronger and more stable baseline than the copied recipe,
- performance deltas documented against the original baseline.

## Phase 3: Data Expansion

Goal: widen data coverage before replacing the architecture.

Tasks:

- add more public scene-text datasets,
- normalize polygon and transcription formats,
- track per-dataset sampling ratios,
- add dataset cards and data provenance notes,
- create a unified training manifest.

Candidate datasets:

- ICDAR variants beyond 2015,
- Total-Text,
- CTW1500,
- MLT-style multilingual data,
- newer synthetic data sources.

Exit criteria:

- one config can compose multiple datasets,
- data additions are measured rather than guessed.

## Phase 4: Synthetic Data Refresh

Goal: improve synthetic pretraining quality.

Tasks:

- document the current SynthText recipe,
- evaluate newer synthetic corpora,
- generate a new synthetic dataset with better fonts, distortions, and multilingual coverage,
- add hard cases for curved text, dense text, and low contrast scenes.

Open questions:

- keep compatibility with the original region/affinity supervision,
- decide whether synthetic generation should stay offline or become on-the-fly.

## Phase 5: Backbone Modernization

Goal: test better feature extractors while preserving the CRAFT supervision idea.

Tasks:

- isolate backbone from head,
- define a stable detection head interface,
- benchmark stronger encoders with comparable capacity and compute budgets,
- compare VGG against modern CNN and transformer backbones.

Candidate backbones:

- ConvNeXt-Tiny,
- EfficientNet variants,
- MobileNetV4-style light encoders for deployment,
- hierarchical ViT backbones if memory is acceptable.

Exit criteria:

- backbone swap is configuration-driven,
- head and loss remain comparable,
- compute and memory tradeoffs are documented.

## Phase 6: Architecture Exploration Beyond Classic CRAFT

Goal: keep the core idea, but allow a cleaner modern detector if it wins decisively.

Tasks:

- compare classic region/affinity prediction against newer dense text detectors,
- test multi-scale heads,
- test decoupled feature pyramids,
- evaluate whether polygon-aware heads outperform the original postprocess.

Rule for this phase:

- do not mix architecture changes with data changes in the same experiment line unless the baseline line is already stable.

## Operating Rules

- keep one frozen baseline branch of configs,
- every architectural change must first pass the smoke path,
- prefer incremental PR-sized changes,
- document what changed, why it changed, and what metric moved.
