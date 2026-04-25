# Training Roadmap

This is the canonical roadmap for the training platform as a whole. It combines execution planning and modernization strategy in a single document.

Status note: this document is a strategic roadmap, not the package layout. The
current code layout uses `training/craft/` for phase 1, `training/phase2/` for
the VGG/CRAFT training line, `training/phase3/` for ConvNeXt CRAFT, and reserves
future `training/phase4/` for character auxiliary training. See
[APPLY_TO_CURRENT_PHASES.md](APPLY_TO_CURRENT_PHASES.md) for the concrete mapping
from roadmap ideas to the current phase folders.

The guiding constraint is:

> Improve the 2019-era CRAFT baseline aggressively, but keep the resulting system lightweight, fast, and easy to deploy.

The target is not "highest possible benchmark score at any cost". The target is "best quality / latency / simplicity tradeoff for a modern character-aware OCR detector".

## 1. Current Position

The baseline remains valuable because it is reproducible, but the project has
already moved beyond a direct 2019 reproduction.

Already applied:

- phase 1 is frozen as the CRAFT/EasyOCR-style comparison line,
- phase 2 keeps VGG/CRAFT but adds experiment hygiene, EMA, AdamW,
  warmup/cosine schedule, gradient clipping, resume, structured logs,
  explicit real/SynthText mixing, and async ICDAR pseudo-label caching,
- phase 2 and phase 3 share evaluation through the common model loader,
- generic distillation loss was removed from phase 2 and phase 3,
- phase 3 starts the architecture modernization track with ConvNeXtV2 while
  preserving CRAFT-compatible character/affinity outputs.

Remaining risks:

- phase 3 still needs real latency, memory, and export benchmarks,
- pseudo-label quality needs better reporting,
- character-level quality must remain the primary criterion, not only word-level
  hmean.

## 2. Non-Negotiable Rules

- **Fast first**: latency, model size, memory, and exportability are first-class metrics.
- **Baseline preserved**: keep one frozen CRAFT baseline line untouched for comparison.
- **One axis at a time**: do not mix architecture changes, data expansion, and training-trick changes in the same experiment wave.
- **Deployment-aware**: every promising candidate must be benchmarked on GPU and CPU, and preferably in ONNX/TensorRT/OpenVINO-compatible form.
- **No unnecessary abstraction**: prefer the smallest shared interface that enables backbone swaps, new datasets, and CRAFT-compatible architecture variants.

Acceptance gates for any candidate that might become the new reference:

- measurable gain in hmean / recall / precision,
- no severe degradation in latency or throughput,
- model size still compatible with edge or near-edge deployment,
- training and evaluation remain reproducible from the repo.

## 3. Quick Path

If the roadmap needs to be reduced to the essential sequence, follow this order:

1. keep phase 1 frozen and evaluated,
2. keep phase 2 as the stronger VGG/CRAFT recipe line,
3. benchmark phase 3 ConvNeXtV2 CRAFT against phase 1 and phase 2,
4. add ONNX/export and latency gates for phase 3,
5. improve pseudo-label quality reporting,
6. only after phase 3 is understood, start phase 4 design for auxiliary
   word-level and character-classification signals.

## 4. Platform Execution Stages

These are historical roadmap stages. They are not one-to-one with the current
`training/phase*` package names.

### Stage 0: Baseline Reproduction

Goal: reproduce the current working CRAFT pipeline with minimal moving parts.

Deliverables:

- repo-local baseline configs,
- dataset layout validator,
- smoke and full training entrypoints,
- evaluation entrypoint,
- experiment naming convention,
- one documented remote layout for `tacuari`.

Exit criteria:

- smoke passes on SynthText and ICDAR2015,
- full two-stage run can be launched from this repo,
- final ICDAR2015 evaluation is scriptable.

### Stage 1: Training Hygiene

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

### Stage 2: Stronger Baseline Without Architectural Drift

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

### Stage 3: Data Expansion

Goal: widen data coverage before replacing the architecture.

Tasks:

- execute the dataset roadmap defined in Section 7,
- add unified manifests, provenance notes, and split tracking,
- make dataset mixture policies explicit and reproducible.

Exit criteria:

- one config can compose multiple datasets,
- sampling ratios and split provenance are versioned,
- data additions are measured rather than guessed.

### Stage 4: Backbone And Model Modernization

Goal: replace old feature extractors and decoders without losing the lightweight
or character-aware constraints.

Tasks:

- isolate backbone from head,
- define a stable detection head interface,
- benchmark stronger encoders with comparable capacity and compute budgets,
- compare classic CRAFT against modern CRAFT-compatible detectors.

Exit criteria:

- backbone or detector swaps are configuration-driven,
- interfaces remain stable enough for multiple CRAFT-compatible variants,
- compute and memory tradeoffs are documented.

## 5. Architecture Roadmap

### Track A: ConvNeXtV2 CRAFT

This is the current phase 3 line.

Goal: preserve the core strengths of CRAFT, namely character region + affinity
supervision, while replacing the old feature extractor and decoder with a modern
general visual backbone.

Core rules:

- keep `char_region` and `affinity` as the primary outputs,
- keep generic pretrained weights only,
- benchmark latency, memory, checkpoint size, and ONNX export before long runs,
- change one architecture axis at a time.

Success criteria:

- materially better generalization than the frozen CRAFT baseline,
- same or better character separation,
- no severe latency or memory regression,
- clean evaluation through the common model loader.

### Track B: Phase 4 Auxiliary Word-Level Channel

This is deferred to phase 4.

The idea is to add word-level dense supervision without replacing CRAFT:

```text
char_region
affinity
word_region     # future auxiliary channel
word_kernel     # optional future auxiliary channel
```

Training would remain dense and differentiable:

```text
loss = L_char + L_affinity + lambda_word * L_word_region
```

Constraints:

- `lambda_word` should start small,
- the initial ablation should not change the CRAFT postprocess,
- the word channel must not become the main signal,
- success should be measured by character separation and word hmean, not by word
  masks alone.

### Track C: Phase 4 Character Recognition Signal

This is also deferred to phase 4.

The current datasets with transcription use text to derive pseudo-character
geometry. A recognition signal may be useful later, but it should come after a
strong detector:

1. train a strong character-aware detector,
2. add or reuse a lightweight recognizer,
3. use recognizer confidence for diagnostics or pseudo-label filtering,
4. only then consider detector-side character classification heads.

Detector-side character classification requires reliable alignment between
transcript characters and character boxes. SynthText has true character boxes,
but ICDAR-style real data does not. If the alignment is wrong, the classifier
will inject incorrect supervision.

Detailed phase 4 design:
[PHASE4_CHARACTER_AUXILIARY_TRAINING.md](PHASE4_CHARACTER_AUXILIARY_TRAINING.md).

### Explicitly Not Main-Line

- `DBNet` / `DB-Lite`: useful word/text-region detectors, but they do not learn
  character boxes by design.
- `FAST` / `FAST-Lite`: serious speed-oriented detectors, but not
  character-box learners.
- generic distillation loss: removed from phase 2 and phase 3. The teacher is a
  pseudo-label generator, not a logit/feature target.

## 6. Training Roadmap

### 6.1 Hygiene And Stability

Before major architecture changes:

- deterministic seeds and explicit reproducibility flags,
- config snapshot + git hash + environment capture per run,
- best-checkpoint tracking by validation metric instead of "last checkpoint only",
- explicit resume semantics,
- consistent logging for train loss, eval hmean, precision, recall, FPS, and memory.

### 6.2 Modern Optimization Basics

Recommended upgrades relative to the current recipe:

- `AdamW` instead of plain Adam where it helps generalization,
- cosine decay with warmup instead of abrupt step decay,
- gradient clipping,
- EMA of weights,
- gradient accumulation for smaller GPUs,
- mixed precision cleanup,
- channels-last and compile/export benchmarking where useful.

Expected benefit:

- better convergence stability,
- smoother comparison across experiments,
- better accuracy without major architecture risk.

### 6.3 Better Supervision And Curriculum

The current schedule is too simple for modern OCR practice.

Recommended additions:

- curriculum and mixture policy should follow Section 7 rather than being redefined per experiment,
- hard-example emphasis for:
  - small text,
  - low contrast,
  - blur,
  - perspective distortion,
  - dense text regions,
  - curved text,
  - multilingual clutter,
- balanced crop policy so the model sees enough positive text pixels.

### 6.4 Pseudo-Labeling Quality

The teacher in phase 2 and phase 3 should generate pseudo-character labels only.
It should not be used as a generic distillation target.

Recommended diagnostics:

- pseudo-label confidence histogram,
- low-confidence fraction,
- cache hit/miss rate,
- cache age,
- refresh throughput,
- visual samples of high-confidence and low-confidence words.

Practical recommendation:

- keep the teacher refresh through EMA/student checkpoints,
- keep confidence-aware weighting,
- do not make the student imitate teacher logits or feature maps.

### 6.5 Semi-Supervised Learning

Once the baseline is stable:

- collect unlabeled domain images,
- run the current best detector,
- retain only high-confidence pseudo-labels,
- filter by geometry and detector confidence consistency,
- use interior high-confidence masks more aggressively than uncertain borders,
- retrain with confidence-aware weighting.

This is especially useful if the real target domain differs from public benchmarks.

### 6.6 Pretraining

Options to explore:

- strong ImageNet pretrained mobile backbones,
- OCR-domain pretraining from PaddleOCR-like lightweight backbones,
- self-supervised visual pretraining only if it gives clear gains without making the stack heavy or brittle.

Recommendation:

- prefer proven, lightweight supervised backbones first,
- postpone heavier SSL experiments until the lightweight detector family is already competitive.

## 7. Dataset Roadmap

This is the single source of truth for dataset selection, mixture policy, annotation normalization, and synthetic-data refresh. Other sections should reference this one instead of restating dataset strategy.

### 7.1 Keep The Baseline Frozen

Never lose the original line:

- `SynthText -> ICDAR2015`

That line is the anchor for every claim.

### 7.2 Add Public Datasets By Failure Mode

Do not add datasets randomly. Add them because they cover specific weaknesses.

#### Curved / arbitrary-shape text

- `Total-Text`
- `CTW1500`

#### Oriented / multi-oriented text

- `ICDAR2013`
- `ICDAR2015`
- `MSRA-TD500`

#### Multilingual / script diversity

- `ICDAR2017-MLT`
- `ICDAR2019-MLT`
- ReCTS or similar regional datasets if target languages justify them

#### Dense / realistic / recognition-rich scene text

- `TextOCR`
- `HierText`
- `COCO-Text`

These become especially relevant if future plans include recognition, character confidence, or richer text semantics.

### 7.3 Normalize Annotation Formats

This is mandatory once more datasets enter:

- quadrilateral to polygon conversion,
- polygon simplification rules,
- ignore-label normalization,
- transcription normalization,
- level normalization when datasets include `char`, `word`, `line`, or `paragraph` labels,
- per-dataset quality checks,
- explicit split manifests.

Without this, dataset expansion becomes a source of noise rather than improvement.

### 7.4 Synthetic Data Refresh

`SynthText` is useful, but old.

Modern synthetic data should better cover:

- curved text,
- denser layouts,
- extreme perspective,
- low-light scenes,
- reflections,
- motion blur,
- multilingual scripts,
- richer font diversity,
- longer words and mixed-case patterns,
- background clutter similar to real signage and packaging.

Recommended strategy:

- keep the old synthetic baseline for comparison,
- add a refreshed synthetic branch,
- measure whether the new synthetic corpus helps real benchmarks or only overfits synthetic style.

### 7.5 Domain Data

If there is a target product domain, the biggest gains may come from targeted real data rather than generic benchmark chasing.

Examples:

- storefront text,
- receipts,
- product packaging,
- street signs,
- industrial labels,
- low-resolution mobile captures.

Recommended rule:

- after public dataset expansion, build a small but very clean domain validation set,
- use that set to decide whether benchmark gains are actually useful.

## 8. Speed And Deployment

If the goal is lightweight and fast, this is as important as model accuracy.

### Metrics that must be tracked for every serious experiment

- parameters,
- FLOPs / MACs,
- peak memory,
- latency per image,
- throughput,
- exportability to ONNX,
- TensorRT / OpenVINO / CPU behavior,
- post-processing cost.

### Optimization levers

- input resize policy,
- batch-size-1 optimization,
- post-process simplification,
- structured pruning,
- quantization-aware training,
- FP16 / INT8 deployment,
- fused operators,
- `torch.compile` / graph export benchmarking,
- reduced channel counts in neck/head,
- fewer multi-scale branches.

### Warning

Some text detectors look fast in papers but become much slower in production due to:

- expensive post-processing,
- poor CPU behavior,
- unsupported export operators,
- irregular tensor shapes,
- multi-scale evaluation assumptions.

The repo should therefore maintain a deployment benchmark suite, not just paper-style benchmark scripts.

## 9. Character Classification And Probabilities

This should be treated as a separate product track, not as phase 1 of detector modernization.

### Recommended near-term approach

Use a two-stage pipeline:

1. lightweight detector,
2. lightweight recognizer.

Why:

- detector and recognizer can evolve independently,
- recognizer probabilities are natural outputs,
- uncertainty calibration is easier,
- deployment can mix fast detector + slightly stronger recognizer only when needed.

### Recognizer candidates

For a lightweight recognizer, prefer efficient CTC-style models before autoregressive decoders.

Strong future candidates:

- `SVTR` / `SVTRv2`,
- lightweight CRNN-derived recognizers,
- mobile PaddleOCR-style recognizers.

### Probability output

If probabilities need to be trustworthy:

- keep per-character logits,
- expose sequence-level confidence,
- calibrate with temperature scaling or similar post-hoc methods,
- evaluate Expected Calibration Error, not only raw accuracy.

### Joint spotting later

Only after detector and recognizer are individually strong should you consider:

- end-to-end text spotting,
- shared detector-recognizer backbones,
- per-instance RoI recognizers,
- script classification as an auxiliary head.

Recommendation:

- do **not** make the detector itself predict character identities in the first modernization phase.

## 10. Recommended Execution Order

1. **Freeze and evaluate the current CRAFT baseline**
2. **Upgrade experiment hygiene, benchmarking, and deployment measurements**
3. **Benchmark phase 3 ConvNeXtV2 CRAFT against phase 1 and phase 2**
4. **Add ONNX/export checks for phase 3**
5. **Improve pseudo-label quality reporting**
6. **Expand data strategically once phase 3 is understood**
7. **Only then start phase 4: auxiliary word-level and character-classification signals**

If this order is respected, the repo can evolve from a 2019 reproduction into a
modern lightweight character-aware OCR detection platform without collapsing into
a heavy, research-only codebase.

## 11. KPI Matrix

Every serious model candidate should be ranked on the same matrix:

| Category | Metrics |
| --- | --- |
| Detection quality | Precision, Recall, Hmean |
| Shape robustness | ICDAR2015, Total-Text, CTW1500 |
| Multilingual robustness | MLT-style benchmarks |
| Efficiency | Params, FLOPs, latency, throughput |
| Deployment | ONNX export, TensorRT/OpenVINO viability, CPU speed |
| Stability | variance across seeds, resume behavior, checkpoint consistency |
| Product value | domain-set performance, false positives, confidence calibration |

The best model is not the one with the highest hmean. The best model is the one with the best **quality / latency / simplicity** tradeoff.

## References

- CRAFT: https://arxiv.org/abs/1904.01941
- ConvNeXtV2: https://arxiv.org/abs/2301.00808
- Total-Text: https://arxiv.org/abs/1710.10400
- CTW1500: https://arxiv.org/abs/1712.02170
- TextOCR: https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf
- HierText: https://arxiv.org/abs/2203.15143
- ICDAR2019-MLT: https://arxiv.org/abs/1907.00945
- SVTR: https://arxiv.org/abs/2205.00159
- SVTRv2: https://arxiv.org/abs/2411.15858
