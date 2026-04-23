# craft-modern

`training/craft_modern/` is the Phase 2 training branch for a stronger CRAFT baseline.

This subtree exists to modernize the training recipe without mutating the frozen
historical baseline under `training/craft/`.

Current scope:

- baseline two-stage datasets (`SynthText`, `ICDAR2015`)
- shared detector interfaces
- shared heatmap post-processing
- shared evaluation
- modern training recipe components such as `AdamW`, warmup+cosine scheduling,
  EMA, gradient clipping, accumulation, and explicit checkpointing
- reproducibility artifacts per run:
  - config snapshot
  - run metadata
  - git/environment capture
  - explicit seed and deterministic settings

The model family remains CRAFT-compatible:

- it still emits `char_heatmap`
- it still emits `affinity_heatmap`
- it still uses the common heatmap-to-box path for grouped detections

Canonical runnable entrypoints:

- `python -m training.craft_modern.train --yaml=phase2/synth_smoke`
- `python -m training.craft_modern.train --yaml=phase2/icdar2015_smoke`
- `python -m training.craft_modern.train --yaml=phase2/synth_full`
- `python -m training.craft_modern.train --yaml=phase2/synth_resume_safe`
- `python -m training.craft_modern.train --yaml=phase2/icdar2015_full`
- `python -m training.craft_modern.eval --yaml=phase2/synth_resume_safe --checkpoint=/abs/path/to/checkpoint.pth`
- `bash training/craft_modern/scripts/run_two_stage_chain_tmux.sh`

Config overrides:

- `python -m training.craft_modern.train --yaml=phase2/synth_full --set=train.max_steps=100 --set=train.log_path=/tmp/train.log`

Operational notes:

- `craft_modern` modernizes the recipe and runner, not the detector architecture. The
  model is still CRAFT-compatible and loads legacy CRAFT checkpoints.
- `EMA`, explicit resume, periodic evaluation, and reproducibility artifacts are part
  of the canonical path. Evaluation loads EMA weights automatically when a checkpoint
  carries `ema_state`.
- `ICDAR2015` phase-2 training still relies on the legacy pseudo-character target
  path, so the configs wire a teacher checkpoint by default from the frozen baseline:
  `${CRAFT_ROOT}/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth`.
- The canonical `ICDAR2015` phase-2 recipe mixes real data with a small SynthText
  minibatch on every step, following the stronger legacy baseline recipe.
- The chained tmux launcher runs `SynthText` first, resolves the resulting
  `best_checkpoint_step{N}.pth`, and then uses that modern checkpoint as both the
  ICDAR15 init checkpoint and teacher checkpoint for the second stage.
