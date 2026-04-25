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
  scaling, head LR scaling, optional layer decay, and backbone warmup freezing.
- Training recipe: same AMP/AdamW/warmup-cosine/EMA/checkpoint/logging backbone
  as phase 2, with phase-3-specific LR scales and optional backbone freeze at
  the start of full runs. The full configs use a conservative GradScaler
  `amp_init_scale: 128`, and the dense CRAFT loss is computed in fp32 even when
  the forward pass uses AMP.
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

## Current State

Phase 3 has passed unit tests, smoke tests, and short GPU micro-benchmarks. It
does not yet have a full trained checkpoint. The next intended run is
`synth_full` for 50k optimizer steps on SynthText.

The ConvNeXtV2-Tiny checkpoint has been downloaded into the local Hugging Face
cache. Full configs should now load it offline after the first download.

The latest short `synth_full` GPU check used the real full config with eval and
checkpoint writes disabled for 20 steps. It completed successfully on `cuda:0`.
Startup took roughly 1-2 minutes because SynthText metadata is loaded for the
multiscale loaders; once warm, most steps were roughly `0.27-0.35s`, with
occasional dataloader stalls. This is acceptable for launch, but should be
monitored in the first long run.

## Training Stages

- `synth_full`: ConvNeXtV2 CRAFT pretraining on SynthText. The default config
  uses `facebook/convnextv2-tiny-22k-224` as a generic pretrained backbone and
  freezes that backbone for the first 1000 steps while the random decoder/head
  adapts. It uses multi-scale batches at `512`, `768`, `1024`, and `2048`, with
  per-scale batch sizes chosen to keep the approximate pixel budget stable.
- `icdar2015_full`: ICDAR2015 fine-tuning initialized from the phase-3 SynthText
  best checkpoint, with mixed SynthText batches and pseudo-label caching. It
  freezes ConvNeXtV2 for the first 500 steps as a short stabilization period
  before low-LR backbone fine-tuning starts.
- `synth_smoke` and `icdar2015_smoke`: small configs that avoid heavyweight
  assumptions and are meant for fast import/shape/runner checks.

The full ICDAR2015 recipe expects the phase-3 SynthText checkpoint at:

```text
training/phase3/exp/synth_full/best_checkpoint.pth
```

## Active Full Configs

`synth_full`:

- `model.use_hf_backbone: true`
- `model.pretrained_name: facebook/convnextv2-tiny-22k-224`
- `criterion: maploss_v4`
- `loss_type: mse_smooth_l1`
- `batch_size: 12`
- `num_workers: 8`
- `amp: true`
- `amp_init_scale: 128`
- `freeze_backbone: true`
- `freeze_backbone_steps: 1000`
- `word_crops.enabled: true`
- `word_crops.batch_size: 32`
- `word_crops.step_probability: 0.20`
- `word_crops.cache_synthtext: false`
- `multiscale.enabled: true`
- `multiscale.sizes: 512, 768, 1024, 2048`
- `save_every_n_steps: 250`
- `keep_step_checkpoints: false`
- `eval.fast.interval: 250`
- `eval.full.interval: 10000`
- `early_stopping: false`

`icdar2015_full`:

- `criterion: maploss_v4`
- `loss_type: mse_smooth_l1`
- `init_checkpoint_path: training/phase3/exp/synth_full/best_checkpoint.pth`
- `real_batch_size: 16`
- `synth_batch_size: 4`
- `real_num_workers: 4`
- `synth_num_workers: 8`
- `amp: true`
- `amp_init_scale: 128`
- `freeze_backbone: true`
- `freeze_backbone_steps: 500`
- `word_crops.enabled: true`
- `word_crops.batch_size: 32`
- `word_crops.step_probability: 0.20`
- `word_crops.cache_synthtext: false`
- `pseudo_cache.enabled: true`
- `pseudo_cache.prefill_before_training: true`
- `pseudo_cache.async_updates: true`
- `teacher_update_policy: on_full_eval_accept`
- `teacher_refresh_interval: 250`
- `refresh_teacher_from_student: true`
- `save_every_n_steps: 250`
- `keep_step_checkpoints: true`
- `collapse_guard_enabled: true`
- `eval.full.interval: 250`
- `early_stopping: false`

## ConvNeXtV2 Size Variants

The default full config starts with ConvNeXtV2-Tiny because it is the safest
quality/latency baseline. The architecture is not hardcoded to Tiny.

Backbone size is controlled by config:

```yaml
model:
  use_hf_backbone: true
  pretrained_name: "facebook/convnextv2-tiny-22k-224"
  encoder_depths: [3, 3, 9, 3]
  encoder_dims: [96, 192, 384, 768]
```

If `pretrained_name` is set, the Hugging Face checkpoint config determines the
actual encoder channel sizes and the decoder is built from those channels. The
local `encoder_depths` and `encoder_dims` values are used when constructing a
random Hugging Face ConvNeXtV2 model or the native offline smoke-test encoder.

Changing to a larger or smaller ConvNeXtV2 variant should be treated as a new
architecture experiment:

- keep the same CRAFT output contract,
- adjust `pretrained_name` and, for random/native variants, `encoder_depths` and
  `encoder_dims`,
- verify decoder capacity, memory, throughput, and ONNX/export behavior,
- do not reuse phase-3 checkpoints across incompatible backbone sizes unless the
  load is intentionally partial and documented.

Tiny remains the default because it keeps phase 3 lightweight while the training
recipe and decoder are still being validated.

## Input Size Policy

Phase 3 should handle input sizes the same way as the VGG/CRAFT baseline unless
an experiment explicitly changes that axis.

Training:

- datasets produce fixed-size canvases controlled by `data.output_size`;
- phase-3 training configs use `data.resize.mode: keep_ratio_pad`, so crops are
  resized without aspect distortion and padded to the training canvas;
- image and heatmap resizing uses OpenCV `INTER_AREA` when downscaling and
  `INTER_LINEAR` when upscaling; confidence masks use nearest-neighbor and
  padded regions get confidence `0.0`, so the loss ignores artificial borders;
- dense targets are resized to half resolution, matching the CRAFT stride-2
  output contract, using `INTER_AREA` for heatmaps and nearest-neighbor for
  confidence masks;
- fixed-size canvases keep batching simple while avoiding square-resize
  deformation.

`synth_full` intentionally changes the fixed size per batch, not within a batch:

```yaml
train:
  multiscale:
    enabled: true
    base_output_size: 768
    batch_size_policy: "constant_pixels"
    sizes:
      - output_size: 512
      - output_size: 768
      - output_size: 1024
      - output_size: 2048
```

The runner builds one DataLoader per scale and samples a scale each step. With
`constant_pixels`, batch size is scaled approximately as:

```text
batch_size(scale) ~= base_batch_size * (base_output_size / scale)^2
```

For the default SynthText base batch size `12`, this resolves to approximately:

```text
512 -> 27 images
768 -> 12 images
1024 -> 7 images
2048 -> 2 images
```

This keeps VRAM pressure roughly comparable while exposing the detector to both
very small and very large text scales. Sizes are still padded/stacked only within
same-scale batches.

## Word-Crop Auxiliary Batches

Phase 3 also trains on a small auxiliary batch of word-only crops. The motivation
is practical: ICDAR pseudo-labeling asks the teacher to run on cropped word
images resized to a canonical word height, but the detector would otherwise be
trained mostly on full scene crops. The auxiliary batch makes the student/EMA
teacher explicitly good on the same word-crop domain used for pseudo-character
box generation.

The rule for labels is intentionally strict:

- SynthText word crops are always eligible because SynthText has real character
  boxes.
- ICDAR word crops are eligible only when the pseudo-label confidence is `1.0`,
  meaning the watershed character count exactly matches the transcription.
- ICDAR fallback labels with confidence `0.5` are excluded from this auxiliary
  source; they remain usable in the normal full-image training path through the
  confidence mask.

Word crops are not concatenated with full-image batches because their natural
teacher-domain size is different. They use separate optimizer steps, sampled by
probability:

```text
with probability 0.80:
    maploss_v4(full_image_batch)

with probability 0.20:
    maploss_v4(word_crop_batch)
```

There is no special word-specific loss. `maploss_v4` is the same CRAFT dense
heatmap loss used for full images; the word-crop branch only changes the input
domain and the sampling pool.

Default full configs use:

```yaml
train:
  word_crops:
    enabled: true
    batch_size: 32
    step_probability: 0.20
    target_height: 128       # same canonical height used by pseudo-labeling
    max_width: 512
    min_confidence: 1.0
    random_horizontal_offset: true
    supervise_padding: true
    blank_probability: 0.05
    blank_image_value: "zero"
```

The word-crop batch size is fixed and independent of the full-image multiscale
choice. Word crops are always `128 x 512`, so they can use a much larger batch
than full-scene `768`, `1024`, or `2048` crops. The default is:

```text
full-image branch: scale-dependent batch size
word-crop branch: 32 crops on 20% of optimizer steps
```

The word-crop branch is therefore high-throughput, but it does not dominate the
training because its frequency is controlled by `step_probability`. Batch size
mainly controls gradient variance/throughput. In ICDAR fine-tuning the word-crop
source is sampled from a global pool balanced between ICDAR confident crops and
SynthText crops when both are available.

ICDAR word-crop images and dense CRAFT targets are cached under the run exp
directory. New cache writes use pickle payloads rather than compressed `.npz`
files because training prefers lower CPU latency over smaller files. SynthText
word-crop caching is disabled by default via `cache_synthtext: false`: the pool
is huge, reuse is low, and caching hundreds of thousands of deterministic GT
crops would waste large amounts of disk. For ICDAR, the pseudo-cache refresh
that builds word-level pseudo-character boxes also materializes eligible
word-crop cache files and writes a per-image manifest of valid words. The ICDAR
word-crop dataset keeps a stable length equal to the number of do-care word
boxes; each requested index resolves to that word if it is valid, or to the
nearest currently valid manifest entry. Cached metadata includes word text, word
bbox, character bboxes, confidence, and pseudo-cache version. ICDAR entries are
keyed by pseudo-cache version, so they refresh naturally as the EMA teacher
updates.

Current word-crop padding policy: crops are scaled to `target_height=128`, then
placed at a random horizontal offset inside `max_width=512` whenever the word
fits completely. Image padding uses the dataset mean, region/affinity targets
stay zero, and `supervise_padding: true` sets the confidence mask to one over
the padded area. The unused canvas therefore becomes explicit negative
supervision instead of being ignored by the loss. A random 20k-image SynthText
estimate on the current dataset showed this matters:

```text
word crops sampled: 169582
width == 512:       21.6%
width < 480:        75.0%
median width:       337 px
median pad:         34.2% of the 512-wide canvas
mean pad:           33.2% of the 512-wide canvas
```

The full configs also use `blank_probability: 0.05`: on 5% of word-crop samples
the branch receives a zero-valued image with zero region/affinity targets and
confidence one everywhere. This keeps the word-crop branch from becoming a
"there is always text" specialist. Keep this probability small unless an
ablation shows otherwise; too many blank word crops could reduce the branch's
value for small-character recall.

Eval/inference:

- raw images are resized with preserved aspect ratio,
- the longer side is capped by `eval.canvas_size`,
- the canvas is padded to the same multiple-of-32 policy used by CRAFT,
- metadata records the valid heatmap area so padded regions are ignored during
  postprocess.

ConvNeXtV2 itself is convolutional and does not require a fixed 224x224 input at
training/eval time. The 224 in the pretrained checkpoint name describes the
pretraining regime, not a hard detector input-size requirement.

## Runtime Notes

- Full-image and word-crop batches are separate optimizer steps. The
  `step_probability` flag controls frequency; there is no hidden word-crop loss
  weight.
- The dense CRAFT loss is computed in fp32 even when the forward pass uses AMP.
  This avoids early GradScaler overflows in the randomly initialized decoder.
- If AMP skips an optimizer update, the runner logs it and does not advance the
  training step. `max_steps` therefore means actual optimizer updates.
- `synth_full` builds one DataLoader per training scale plus one word-crop
  loader. Startup takes about 1-2 minutes on the current machine because
  SynthText metadata is loaded for each loader; this is a one-time cost before
  the 50k-step run.
- `data.resize.mode: keep_ratio_pad` is active in full and smoke configs; square
  distortion is not used.
- After the current 50k SynthText run finishes, run a threshold grid on ICDAR13
  and ICDAR15 before judging the checkpoint. Sweep at least
  `text_threshold`, `link_threshold`, and `low_text`; the current fixed
  thresholds may be favoring recall over precision for phase3.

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

## Backbone Warmup Freeze

The full phase-3 configs intentionally start by training only the CRAFT-specific
decoder and heads. This is useful because the ConvNeXtV2 backbone starts from a
generic visual pretrain, while the decoder/head are task-specific and either
randomly initialized or adapting to a new supervision regime.

During the freeze window:

- ConvNeXtV2 parameters have `requires_grad=false`.
- The encoder is kept in eval mode to avoid train-mode stochasticity in frozen
  features.
- Decoder and CRAFT heads remain trainable.
- The runner logs `backbone_trainable=false` at freeze start and
  `backbone_trainable=true` when the backbone is unfrozen.

After the freeze window, ConvNeXtV2 is fine-tuned with `backbone_lr_scale` and
layer-wise decay, so it moves more conservatively than the decoder/head.
