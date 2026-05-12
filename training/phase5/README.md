# Phase 5

Phase 5 is the VGG/CRAFT-compatible training line.

It keeps the legacy CRAFT detector family and changes the training recipe,
dataset mixing, pseudo-labeling, checkpointing, and evaluation path. This phase
is the current strong VGG baseline: it should remain architecturally conservative
so improvements can be attributed to training mechanics rather than a new
backbone.

## Current Result

The current guarded ICDAR2015 fine-tune run finished 25k steps under:

```text
training/phase5/exp/icdar2015_full_guarded/
```

Best local ICDAR2015 full-eval checkpoint:

```text
training/phase5/exp/icdar2015_full_guarded/best_checkpoint_step15500.pth
```

Metrics from the shared evaluator:

```text
precision 0.8653
recall    0.7978
hmean     0.8302
```

Final step-25000 checkpoint metrics were slightly lower but close:

```text
precision 0.8624
recall    0.7935
hmean     0.8265
```

This is stronger than the local legacy CRAFT baseline and slightly above the
local EasyOCR/runtime `craft_mlt_25k.pth` measurement in hmean. The remaining
gap to the EasyOCR trainer README number is mainly precision, not recall.

## What This Phase Improves

- Training loop: AMP, AdamW, LR scheduling, gradient clipping, EMA, structured
  stdout/train.log progress, config snapshots, run metadata, and frequent
  resumable checkpoints.
- Evaluation: checkpoints load through `training/common/model_loader.py`,
  including EMA weights when present, so phase 1, phase 2, and phase 3 are
  compared with one evaluator.
- SynthText pretraining: larger GPU-oriented batches, tuned dataloader workers,
  checkpointing every 250 steps, visible progress, and ICDAR2015 validation
  during long runs.
- ICDAR2015 fine-tuning: explicit `real_batch_size: 16` and
  `synth_batch_size: 4`, instead of hidden ratio math.
- Pseudo-labeling: ICDAR2015 character targets are generated with the legacy
  CRAFT postprocess/confidence path, cached, prefetched before training, and
  refreshed asynchronously while training continues.
- Teacher refresh: the teacher is updated from the current student/EMA under
  `teacher_update_policy: on_full_eval_accept`, so a bad full eval does not
  replace a better teacher.
- Guard rails: collapse guard, minimum recall check, accepted-teacher thresholds,
  no early stopping by default, and checkpoint/full-eval/teacher-refresh aligned
  on `control_interval: 250`.
- No distillation: the teacher only generates pseudo-character supervision. The
  student is not optimized to mimic raw teacher heatmaps.

## Active Full Configs

`synth_full`:

- `model.pretrained: true`
- `criterion: maploss_v3`
- `batch_size: 12`
- `num_workers: 8`
- `amp: true`
- `amp_init_scale: 256`
- `save_every_n_steps: 250`
- `keep_step_checkpoints: false`
- `eval.fast.interval: 250`
- `eval.full.interval: 10000`
- `early_stopping: false`

`icdar2015_full`:

- `model.pretrained: false`
- `init_checkpoint_path: training/phase5/exp/synth_full/best_checkpoint.pth`
- `criterion: maploss_v2`
- `real_batch_size: 16`
- `synth_batch_size: 4`
- `real_num_workers: 4`
- `synth_num_workers: 8`
- `amp: true`
- `amp_init_scale: 256`
- `pseudo_cache.enabled: true`
- `pseudo_cache.prefill_before_training: true`
- `pseudo_cache.async_updates: true`
- `teacher_update_policy: on_full_eval_accept`
- `teacher_refresh_interval: 250`
- `save_every_n_steps: 250`
- `keep_step_checkpoints: true`
- `collapse_guard_enabled: true`
- `eval.full.interval: 250`
- `early_stopping: false`

## Training Stages

- `synth_full`: SynthText pretraining for the VGG/CRAFT-compatible phase-5
  model.
- `icdar2015_full`: ICDAR2015 fine-tuning initialized from the SynthText best
  checkpoint, with mixed SynthText batches and pseudo-label caching.
- `synth_smoke` and `icdar2015_smoke`: CPU-friendly regression configs for
  import/config/runner checks.

The full ICDAR2015 recipe expects the SynthText checkpoint at:

```text
training/phase5/exp/synth_full/best_checkpoint.pth
```

## Entrypoints

Canonical imports live under `training.phase5`:

```bash
python -m training.phase5.train --yaml=synth_smoke
python -m training.phase5.train --yaml=icdar2015_smoke
python -m training.phase5.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

Full runs should be launched deliberately, preferably in tmux:

```bash
python -m training.phase5.train --yaml=synth_full
python -m training.phase5.train --yaml=icdar2015_full
```

## Runtime Notes

- Phase 5 intentionally does not use multiscale training, word-crop auxiliary
  batches, or a new decoder. Those experiments belong in phase 3+.
- ICDAR pseudo-labels are cached and refreshed asynchronously; SynthText uses
  ground-truth character boxes directly.
- Teacher refresh is accepted only after full-eval checks under
  `teacher_update_policy: on_full_eval_accept`.
- `max_steps` counts optimizer updates. Early stopping is disabled in full
  configs; collapse guard remains enabled for obviously broken fine-tunes.

## Boundaries

Do not add new architecture experiments here. Keep phase 2 focused on the
CRAFT/VGG family. If a change requires a new backbone, decoder, or substantially
different feature hierarchy, put it in `training/phase3/`.

The common boundary is model loading/evaluation in
`training/common/model_loader.py`; broad shared training abstractions should not
be introduced unless the phase-specific implementations have stabilized.
