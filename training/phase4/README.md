# Phase 3_b

Phase 3_b is the controlled ConvNeXt ablation.

It is intentionally **phase2 plus one architectural change**:

- keep the phase2 runner, optimizer recipe, dataset mixing, pseudo-label cache,
  teacher refresh, evaluation cadence, checkpointing, and augmentations;
- replace only the VGG/CRAFT model with a ConvNeXtV2 CRAFT-style detector;
- avoid phase3 changes such as multiscale training, word-crop auxiliary batches,
  keep-ratio padding, Maploss_v4, backbone freezing schedules, and altered
  dataset proportions.

The purpose is attribution. If this phase improves phase2, the gain is likely
from the backbone/decoder change. If it underperforms, the architecture change
itself is suspect before adding more training complexity.

The full configs include one small stability addition for this architecture:
the backbone learning-rate scale ramps from `0.1` to the configured
`backbone_lr_scale: 0.5` during the first `750` steps. The decoder/head keeps
its configured LR from the start. This is not a freeze schedule; it only avoids
moving the pretrained ConvNeXtV2 backbone too aggressively while the randomly
initialized dense decoder/head starts adapting.

## Model

The model family is:

```text
craft_phase4_convnext
```

The code lives in:

```text
training/phase4/models/convnext_phase4.py
```

Full SynthText training uses the general-purpose pretrained backbone:

```text
facebook/convnextv2-tiny-22k-224
```

ICDAR2015 fine-tuning sets `pretrained_name: null` and expects initialization
from the phase4 SynthText checkpoint:

```text
training/phase4/exp/synth_full/best_checkpoint.pth
```

Only the ConvNeXt backbone starts from external pretrained weights. The CRAFT
dense decoder/head are initialized locally because there is no allowed
general-purpose CRAFT-compatible decoder checkpoint without leaking from
CRAFT/EasyOCR-style text detection training.

## What Is Kept From Phase2

- `synth_full`: `batch_size: 12`, `num_workers: 8`, `criterion: maploss_v3`,
  `neg_rto: 1.0`, ICDAR validation during SynthText pretraining.
- `icdar2015_full`: `real_batch_size: 16`, `synth_batch_size: 4`,
  `criterion: maploss_v2`, `neg_rto: 0.3`, `control_interval: 250`,
  `teacher_refresh_interval: 250`.
- Backbone LR ramp: `start_scale: 0.1 -> backbone_lr_scale: 0.5` by step `750`
  for the full configs; head LR is unchanged.
- Pseudo-labeling: ICDAR2015 character boxes are generated with the same CRAFT
  pseudo-label/confidence path used by phase2, cached before training, and
  refreshed asynchronously.
- Teacher policy: teacher refresh comes from student/EMA and is accepted under
  `teacher_update_policy: on_full_eval_accept`.
- Evaluation: uses the common evaluator and loads EMA weights through
  `training/common/model_loader.py`.
- No distillation: the teacher only produces pseudo-character supervision.

## What Is Not Included

These are deliberately excluded to keep the ablation clean:

- no multiscale full-image sampling;
- no word-crop batches;
- no resize policy change versus phase2;
- no loss change versus phase2;
- no freeze/unfreeze schedule;
- no modified real/SynthText sampling ratio.

## Entrypoints

```bash
python -m training.phase4.train --yaml=synth_smoke
python -m training.phase4.train --yaml=icdar2015_smoke
python -m training.phase4.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

Full runs:

```bash
python -m training.phase4.train --yaml=synth_full
python -m training.phase4.train --yaml=icdar2015_full
```

Two-stage tmux helper:

```bash
bash training/phase4/scripts/run_two_stage_chain_tmux.sh
```

## Baseline To Beat

The phase2 guarded ICDAR2015 run is the main baseline:

```text
training/phase2/exp/icdar2015_full_guarded/best_checkpoint_step15500.pth
precision 0.8653
recall    0.7978
hmean     0.8302
```

Phase4 should first be compared at equal evaluation protocol and similar
training stage. Early phase3 results showed that adding several architectural
and training changes at once made attribution impossible; this phase exists to
avoid that.
