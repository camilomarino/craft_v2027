# Phase 2

Phase 2 is the VGG/CRAFT-compatible training line.

It intentionally keeps the CRAFT/VGG detector family so changes in training
recipe can be measured without also changing the architecture. This is the main
line for improving the legacy CRAFT baseline before moving to a new backbone.

## What This Phase Improves

- Modern training loop around the legacy CRAFT architecture: AMP, AdamW, warmup
  plus cosine decay, gradient clipping, EMA, structured logs, config snapshots,
  run metadata, and frequent resumable checkpoints.
- Comparable evaluation path: checkpoints are loaded through
  `training/common/model_loader.py`, including EMA weights when present, so
  `craft_base`, `craft_phase2`, and `craft_phase3_convnext` can be evaluated by
  the same evaluator.
- More stable SynthText pretraining: larger GPU-oriented batch settings, tuned
  dataloader workers, camera-like augmentations (`jpeg`, `gamma`, noise, blur,
  downscale), and ICDAR2015 validation during training.
- Better ICDAR2015 fine-tuning mechanics: explicit `real_batch_size` and
  `synth_batch_size` instead of hidden ratio math, so real/SynthText mixing is
  visible and tunable.
- Self-refresh pseudo-labeling for real data: ICDAR2015 character heatmaps are
  generated with the CRAFT postprocess/confidence path, cached, prefetched before
  training, and refreshed asynchronously while training continues.
- Teacher refresh uses the current student/EMA state. There is no extra
  distillation loss: the teacher only generates pseudo-character supervision.
- Step-qualified checkpoints (`*_step{N}.pth`) plus stable aliases
  (`last_checkpoint.pth`, `best_checkpoint.pth`) make interrupted long runs
  resumable and auditable.

## Training Stages

- `synth_full`: SynthText pretraining for `craft_phase2`.
- `icdar2015_full`: ICDAR2015 fine-tuning initialized from the SynthText best
  checkpoint, with mixed SynthText batches and pseudo-label caching.
- `synth_smoke` and `icdar2015_smoke`: CPU-friendly regression configs for
  import/config/runner checks.

The full ICDAR2015 recipe expects the SynthText checkpoint at:

```text
training/phase2/exp/synth_full/best_checkpoint.pth
```

To resume the current interrupted SynthText run, pass the checkpoint explicitly:

```bash
python -m training.phase2.train \
  --yaml=synth_full \
  --set=train.resume_checkpoint=/home/camilo.marino/craft/training/phase2/exp/synth_full/last_checkpoint.pth
```

## Entrypoints

Canonical imports now live under `training.phase2`:

```bash
python -m training.phase2.train --yaml=synth_smoke
python -m training.phase2.train --yaml=icdar2015_smoke
python -m training.phase2.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

The two-stage tmux helper is:

```bash
bash training/phase2/scripts/run_two_stage_chain_tmux.sh --dry-run
```

Remove `--dry-run` only when intentionally launching a long run.

## Boundaries

This folder is intentionally phase-specific. Do not add a new `shared/` training
implementation layer here. Cross-family evaluation belongs in
`training/common/model_loader.py`, which is the stable common boundary for loading
and evaluating `craft_base`, `craft_phase2`, and `craft_phase3_convnext`.

Keep phase-2 architecture changes conservative. If the experiment requires a new
backbone or decoder, put it in `training/phase3/` instead.
