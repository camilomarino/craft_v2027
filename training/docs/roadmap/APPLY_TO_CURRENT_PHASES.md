# Applying The Roadmap To Current Phases

This document maps the strategic roadmap to the current package layout:

- `training/craft/`: phase 1, frozen CRAFT/EasyOCR-style baseline.
- `training/phase2/`: VGG/CRAFT training line, no architecture drift.
- `training/phase3/`: ConvNeXtV2 CRAFT architecture line.
- `training/phase4/`: future character auxiliary training line, not implemented
  yet.

The main line is character-aware text detection. Detector families that do not
learn character structure are not near-term successors.

## Already Applied

- Phase 1 is preserved as the frozen comparison line.
- Phase 2 has experiment hygiene: config snapshots, run metadata, explicit
  resume, EMA, warmup/cosine schedule, AdamW, gradient clipping, structured
  logging, step checkpoints, and lightweight tests.
- Phase 2 made dataset mixing explicit with `real_batch_size` and
  `synth_batch_size`.
- Phase 2 and phase 3 share evaluation through `training/common/model_loader.py`
  instead of model-specific eval scripts.
- Phase 2 and phase 3 use confidence-aware pseudo-label weighting for ICDAR2015
  instead of treating all pseudo-character labels as equally trustworthy.
- Phase 2 and phase 3 use the teacher only as a pseudo-label generator. Generic
  teacher-student distillation loss was removed.
- Phase 3 starts the architecture modernization track with a ConvNeXtV2 encoder,
  lightweight dense decoder, general visual pretraining, and CRAFT-compatible
  character/affinity outputs.

## Current Main Line

### Phase 2

Use phase 2 to make the VGG/CRAFT recipe trustworthy and comparable.

- Keep the architecture fixed.
- Keep ICDAR pseudo-labeling character-aware.
- Track hmean, precision, recall, GPU memory, images/sec, checkpoint size, and
  pseudo-label cache health for serious checkpoints.
- Use cross-dataset eval on ICDAR2015, ICDAR2013, and fixed SynthText samples so
  the model is not tuned only to ICDAR2015.

### Phase 3

Use phase 3 for architecture work while keeping the CRAFT detection contract.

- Keep `char_region` and `affinity` as the primary outputs.
- Keep generic pretrained weights only. CRAFT/EasyOCR/OCR-specific weights would
  leak the target task.
- Benchmark model size, latency, memory, and throughput before long runs.
- Test ONNX export early. This is a deployment gate, not a training trick.
- Vary one architecture axis at a time: encoder, decoder width, detail branch,
  loss weights, or freeze schedule.

## Deferred Character-Aware Ideas

### Auxiliary Word-Level Channel

A future phase may add one or two word-level auxiliary outputs without replacing
CRAFT:

- `word_region`: dense soft mask of the annotated word polygon.
- `word_kernel`: optional shrunken/central word mask to separate adjacent words.

The goal would be to help grouping and suppress isolated false positives while
keeping character detection primary:

```text
loss = L_char + L_affinity + lambda_word * L_word_region
```

`lambda_word` should start small so the model does not collapse into word blobs
and lose character separation. The initial implementation should keep the
existing CRAFT postprocess unchanged and use the auxiliary channel only for
training or analysis. Only after a positive ablation should `word_region` affect
postprocess.

### Phase 4 Character Recognition Signal

Transcriptions are currently used to derive pseudo-character geometry. A later
track can use them as a recognition signal. This is phase 4 work and should not
be mixed into the current phase 3 architecture experiment.

The detailed design is documented in
[PHASE4_CHARACTER_AUXILIARY_TRAINING.md](PHASE4_CHARACTER_AUXILIARY_TRAINING.md).

Low-risk order:

1. train a strong character-aware detector,
2. add a lightweight recognizer as a second stage,
3. use recognition confidence for diagnostics or pseudo-label filtering,
4. only then consider detector-side character classification heads.

Detector-side classification is harder than it looks because SynthText has true
character boxes, but ICDAR-style real data has only word boxes plus
transcription. The model would need reliable character-to-geometry alignment
before a per-character classification loss is trustworthy.

## Explicitly Not Main-Line

- **DBNet / DB-Lite**: useful detector families, but they learn word/text
  regions, not character boxes. They are not aligned with the current goal of
  becoming very strong at character localization.
- **FAST / FAST-Lite**: serious maximum-speed detectors, but also not
  character-box learners. Keep only as external speed references.
- **Generic distillation loss**: removed from phase 2 and phase 3. It can be
  revisited only if there is a deliberately stronger teacher and a clear
  deployable student, not as part of the current pseudo-labeling loop.

## Next Useful Work

1. Phase 3 ONNX/export smoke test.
2. Phase 3 latency and memory benchmark against phase 1 and phase 2.
3. Phase 3 small-step training sanity check after each architecture change.
4. Phase 2/phase 3 pseudo-label quality report: cache age, confidence
   histogram, low-confidence fraction, and refresh throughput.
5. Phase 4 implementation plan for the auxiliary `word_region` and character
   classification branches before changing training logic.
