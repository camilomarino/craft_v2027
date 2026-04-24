# Phase 3

Phase 3 is the ConvNeXtV2 CRAFT-family experiment.

It is the first phase where architecture changes are allowed. The goal is to keep
the CRAFT dense-heatmap task and evaluator, but replace the old VGG feature
extractor with a stronger general-purpose visual backbone and a lightweight dense
decoder.

## What This Phase Improves

- Architecture: ConvNeXtV2-Tiny style encoder instead of VGG, with support for
  generic Hugging Face pretrained weights such as
  `facebook/convnextv2-tiny-22k-224`. These are not CRAFT/EasyOCR weights.
- Decoder: lightweight FPN-style fusion from four encoder stages, a shallow
  detail branch from the input image, depthwise-separable smoothing, GroupNorm,
  GELU activations, and a small heatmap head for `char_heatmap` plus
  `affinity_heatmap`.
- Initialization: pretrained encoder when configured, Xavier decoder init,
  small-normal heatmap head init, unit norm scales, zero biases, backbone LR
  scaling, head LR scaling, and optional layer decay.
- Training recipe: same AMP/AdamW/warmup-cosine/EMA/checkpoint/logging backbone
  as phase 2, with phase-3-specific LR scales and optional backbone freeze at
  the start of SynthText training.
- Loss: `maploss_v4` keeps CRAFT-style hard-negative mining but allows a
  weighted MSE + SmoothL1 pixel loss and separate char/affinity weighting. This
  is intended to be less brittle for a randomly initialized decoder than pure
  MSE.
- Data and labels: preserves the CRAFT target contract, so SynthText dense
  labels and ICDAR2015 pseudo-character labels are still comparable to phase 1
  and phase 2.
- Teacher-student mechanics: ICDAR2015 uses the same pseudo-label cache,
  prefill, async refresh, and EMA-backed student refresh pattern as phase 2. The
  teacher generates targets only; there is no distillation loss.

## Training Stages

- `synth_full`: ConvNeXtV2 CRAFT pretraining on SynthText. The default config
  uses `facebook/convnextv2-tiny-22k-224` as a generic pretrained backbone.
- `icdar2015_full`: ICDAR2015 fine-tuning initialized from the phase-3 SynthText
  best checkpoint, with mixed SynthText batches and pseudo-label caching.
- `synth_smoke` and `icdar2015_smoke`: small configs that avoid heavyweight
  assumptions and are meant for fast import/shape/runner checks.

The full ICDAR2015 recipe expects the phase-3 SynthText checkpoint at:

```text
training/phase3/exp/synth_full/best_checkpoint.pth
```

## Entrypoints

```bash
python -m training.phase3.train --yaml=synth_smoke
python -m training.phase3.train --yaml=icdar2015_smoke
python -m training.phase3.eval --yaml=icdar2015_full --checkpoint=/abs/path/to/checkpoint.pth
```

For full training, use the non-smoke configs deliberately:

```bash
python -m training.phase3.train --yaml=synth_full
python -m training.phase3.train --yaml=icdar2015_full
```

## Boundaries

Phase 3 should remain free to diverge from phase 2. If the runner, datasets, or
pseudo-label strategy need phase-3-specific behavior, fork that code into this
folder instead of creating a broad `shared/` abstraction prematurely.

The common boundary that should remain shared is model loading/evaluation in
`training/common/model_loader.py`, so metrics can be compared across phase 1,
phase 2, and phase 3 with one evaluator.

Do not use CRAFT, EasyOCR, or OCR-specific pretrained weights as phase-3
initialization unless the experiment explicitly allows that leakage. The intended
default is a general visual pretrain plus CRAFT-style supervision.
