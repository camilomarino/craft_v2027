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
