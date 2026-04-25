# Phase 4 Character Auxiliary Training

This document captures the planned phase 4 direction: improve character-aware
detection by adding word-crop training and an auxiliary character classifier,
without replacing the CRAFT objective or expanding phase 3 scope.

The main detector remains:

```text
image -> encoder/decoder -> char_region + affinity
```

The auxiliary work must not make the system heavy, must not require a VLM at
runtime, and must not let random newly initialized heads damage a detector that
already works.

## Motivation

The current real-data pseudo-labeling path uses word annotations:

```text
word box + transcription -> teacher on word crop -> pseudo character boxes
```

The teacher sees perspective-warped word crops resized to a canonical scale. The
student, however, is mostly trained on full-image or large crop batches. A future
auxiliary stream can make the student better in the same mode where it later acts
as the teacher.

Potential benefits:

- better character-level features,
- better future teacher pseudo-labels,
- stronger handling of small words after canonical resizing,
- a way to use transcriptions beyond geometry generation,
- optional character identity diagnostics without changing inference.

## Trusted Character Samples

Do not train character identity on every pseudo-label. Use only samples where the
alignment is likely correct.

Reliable sources:

- `SynthText`: use real character boxes when available.
- ICDAR-style real data: use only words where the pseudo-character count matches
  the normalized transcription length.

Suggested filters for real data:

- `pseudo_len == len(normalized_text)`,
- pseudo-label confidence above a high threshold, for example `>= 0.8` or
  `== 1.0` for the first ablation,
- all characters are in the configured vocabulary,
- horizontal or otherwise unambiguous reading order at first,
- no ignored words such as `###`.

If any condition fails, the word can still be used for normal CRAFT detection
loss, but it should not contribute character classification loss.

## Word-Crop Stream

Use canonical word crops instead of arbitrary word image sizes.

The crop should mirror the pseudo-labeling path:

```text
word quadrilateral
-> perspective warp
-> resize height to 128 px
-> keep proportional width
-> pad by batch
```

Do not force every word to `128x128`; that distorts character proportions.

Recommended controls:

```yaml
word_crop:
  enabled: false
  height: 128
  max_width: 768
  interval_steps: 4
  max_words_per_batch: 32
```

The word-crop stream can train two losses:

```text
word_crop_detection_loss = CRAFT loss on local char/affinity maps
char_classification_loss = CE loss on trusted character boxes
```

The word-crop detection loss teaches the detector to operate well on the same
canonical input used by the teacher. The character classification loss teaches
the features to separate character identities.

## Character Classifier

If character boxes are trusted, use direct per-character classification rather
than CTC.

CTC is useful when only the word transcription is trusted. Here the assumption is
stronger: for selected words, `char_box_i` corresponds to `text_i`.

Minimal architecture:

```text
decoder_features
+ trusted char boxes
-> ROIAlign or local crop pooling
-> small classifier
-> vocab logits
```

Keep the classifier small:

```text
ROIAlign 4x4
-> lightweight conv or MLP
-> Linear(vocab_size)
```

The detector output contract does not change. In normal inference, the
classifier can be disabled or ignored.

## Full Training Loop

The main stream remains unchanged:

```text
full-image batch
-> CRAFT char/affinity loss
```

A future auxiliary stream can run every few steps:

```text
word-crop batch
-> CRAFT char/affinity loss on canonical word crops
-> character classification loss on trusted character boxes
```

Combined loss:

```text
loss =
    detection_loss_full_image
  + lambda_word_det * detection_loss_word_crop
  + lambda_char_cls * char_classification_loss
```

Initial conservative values:

```yaml
loss_weights:
  lambda_word_det: 0.1
  lambda_char_cls: 0.01
```

Increase only after verifying that detection hmean and character separation do
not regress.

## Initialization And Freeze Rules

The most important safety rule: newly initialized random modules must not
backpropagate noisy gradients into a good detector at the start.

### ConvNeXtV2 Initialization Before Phase 4

Phase 3 uses a generic pretrained ConvNeXtV2 backbone and randomly initialized
CRAFT-specific decoder/heads. The backbone should start frozen so the random
parts can adapt before changing pretrained visual features. Phase 4 should only
start after this detector path is stable.

Recommended schedule:

```text
Stage A: detector warmup
  freeze ConvNeXtV2 backbone
  train decoder + CRAFT heads only
  no character classifier loss

Stage B: detector stabilization
  optionally unfreeze late backbone stages with low LR
  keep CRAFT detection as the only loss

Stage C: classifier calibration
  add character classifier
  train classifier with detector features detached
  no classifier gradients into backbone or decoder

Stage D: low-weight joint training
  allow classifier gradients into decoder only, not full backbone
  keep lambda_char_cls small

Stage E: optional full fine-tune
  only if metrics prove benefit
  unfreeze selected backbone stages with a much lower LR
```

The classifier branch should begin with one of these protections:

```text
decoder_features_for_cls = decoder_features.detach()
```

or equivalent optimizer/freeze rules that ensure only the classifier head updates.

Do not let random classifier weights update the ConvNeXtV2 backbone or CRAFT
decoder until the classifier has learned a meaningful mapping.

### Learning Rates

Use discriminative learning rates if the auxiliary branch is enabled:

```yaml
learning_rates:
  backbone: 0.1x base_lr
  decoder: 1.0x base_lr
  craft_heads: 1.0x base_lr
  char_classifier: 1.0x to 3.0x base_lr during classifier-only calibration
```

The classifier can learn faster while detached. Once joint gradients are enabled,
reduce its LR or keep `lambda_char_cls` very small.

## Efficiency Notes

Do not process one character at a time.

If using ROIAlign on full-image features, flatten all trusted characters in the
batch into one tensor:

```text
rois: N_chars x 5  # batch_idx, x1, y1, x2, y2
labels: N_chars
```

Then run one vectorized ROIAlign call and one classifier call.

Always cap the number of characters:

```yaml
char_classifier:
  max_chars_per_batch: 512
```

Word-crop batches add extra forward passes, but crops are small and controlled.
They are also easier to debug and are less sensitive to original text scale than
classifying tiny characters from full-image features.

## Why Not A VLM

A VLM or autoregressive image-to-text model is conceptually possible, but it is
not aligned with the lightweight constraint.

Problems:

- heavier encoder/decoder,
- autoregressive latency per word,
- language priors may hallucinate plausible words,
- runtime complexity grows beyond a detector.

If recognition is needed, prefer lightweight OCR-specific heads:

- per-character CE when trusted character boxes exist,
- CTC word recognition only when box-to-character alignment is not trusted.

For the current idea, the trusted-box assumption makes direct per-character CE
the simpler first experiment.

## Metrics Before Adoption

Do not adopt this branch unless it improves or preserves the detector.

Required checks:

- ICDAR2015 hmean / precision / recall do not regress,
- ICDAR2013 and fixed SynthText eval do not regress,
- character classifier accuracy on trusted samples is meaningful,
- pseudo-label equal-length rate improves or remains stable,
- pseudo-label confidence distribution improves or remains stable,
- latency and memory overhead are measured,
- inference can run with the classifier disabled.

## Recommended First Experiment

1. Add metadata only: count trusted words and trusted characters per batch.
2. Add word-crop dataset generation with canonical height `128`.
3. Train classifier with detached features only.
4. Verify character accuracy and no detector metric regression.
5. Add word-crop CRAFT detection loss with `lambda_word_det = 0.1`.
6. Only if stable, allow low-weight classifier gradients into the decoder.

This keeps the branch useful for character understanding while protecting the
main CRAFT detector from random auxiliary weights.
