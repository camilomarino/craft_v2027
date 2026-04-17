# Training Roadmap

This is the canonical roadmap for the training platform as a whole. It combines execution planning and modernization strategy in a single document.

The guiding constraint is:

> Improve the 2019-era CRAFT baseline aggressively, but keep the resulting system lightweight, fast, and easy to deploy.

The target is not "highest possible benchmark score at any cost". The target is "best quality / latency / simplicity tradeoff for a modern OCR detector".

## 1. Current Position

The baseline remains valuable because it is reproducible, but it still carries several 2019 assumptions:

- VGG-style backbone with weak efficiency relative to modern mobile CNNs and efficient ViTs.
- CRAFT region/affinity supervision with no clean abstraction between backbone, neck, head, and training recipe.
- Two fixed datasets (`SynthText`, `ICDAR2015`) with no unified mixture policy.
- Minimal experiment hygiene compared with current practice: weak scheduling, no EMA, no distillation, no semi-supervised loop, no deployment-first benchmarking.
- Evaluation remains benchmark-centric, but not yet product-centric: no latency, throughput, memory, or export gates for deciding whether a model is actually better.

Implication: a model can gain accuracy while still moving the repo in the wrong direction if it becomes heavier, slower, or harder to deploy.

## 2. Non-Negotiable Rules

- **Fast first**: latency, model size, memory, and exportability are first-class metrics.
- **Baseline preserved**: keep one frozen CRAFT baseline line untouched for comparison.
- **One axis at a time**: do not mix architecture changes, data expansion, and training-trick changes in the same experiment wave.
- **Deployment-aware**: every promising candidate must be benchmarked on GPU and CPU, and preferably in ONNX/TensorRT/OpenVINO-compatible form.
- **No unnecessary abstraction**: prefer the smallest shared interface that enables backbone swaps, new datasets, and new model families.

Acceptance gates for any candidate that might become the new reference:

- measurable gain in hmean / recall / precision,
- no severe degradation in latency or throughput,
- model size still compatible with edge or near-edge deployment,
- training and evaluation remain reproducible from the repo.

## 3. Quick Path

If the roadmap needs to be reduced to the essential sequence, follow this order:

1. evaluate and freeze the current CRAFT baseline,
2. fix experiment hygiene and deployment benchmarking,
3. build `CRAFT-Lite++` with `RepViT` or `MobileOne` plus a lightweight neck,
4. expand data through the dataset roadmap and modernize the training recipe,
5. add distillation, semi-supervision, and post-process optimization,
6. add PTQ / QAT and structured pruning,
7. only then evaluate `DB-Lite` or `FAST-Lite` if latency still misses target.

## 4. Platform Execution Phases

### Phase 0: Baseline Reproduction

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

### Phase 1: Training Hygiene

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

### Phase 2: Stronger Baseline Without Architectural Drift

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

### Phase 3: Data Expansion

Goal: widen data coverage before replacing the architecture.

Tasks:

- execute the dataset roadmap defined in Section 6,
- add unified manifests, provenance notes, and split tracking,
- make dataset mixture policies explicit and reproducible.

Exit criteria:

- one config can compose multiple datasets,
- sampling ratios and split provenance are versioned,
- data additions are measured rather than guessed.

### Phase 4: Backbone And Model Modernization

Goal: replace old feature extractors and, if necessary, the detector family itself without losing the lightweight constraint.

Tasks:

- isolate backbone from head,
- define a stable detection head interface,
- benchmark stronger encoders with comparable capacity and compute budgets,
- compare classic CRAFT against modern lightweight detectors.

Exit criteria:

- backbone or detector swaps are configuration-driven,
- interfaces remain stable enough for multiple model families,
- compute and memory tradeoffs are documented.

## 5. Architecture Roadmap

### Track A: CRAFT-Lite++

This is the main modernization branch and the architecture that should be implemented next.

Goal: preserve the core strengths of CRAFT, namely region + affinity supervision and strong arbitrary-shape flexibility, while replacing the slow 2019-era backbone, neck, recipe, and deployment assumptions.

Why this is the right direction:

- it preserves the main inductive bias that still makes CRAFT valuable on small, dense, curved, and tightly packed text,
- it minimizes migration risk relative to a full detector-family replacement,
- it gives the highest short-term return per engineering hour,
- it produces a directly comparable successor to the frozen baseline rather than a completely different stack.

Core CRAFT-Lite++ ideas:

- keep the current region / affinity output semantics,
- modernize the encoder and multi-scale fusion aggressively,
- keep the data strategy in Section 6 compatible with character-aware supervision,
- simplify and optimize post-processing rather than pretending it is free.

Backbone direction:

- default target backbone: `RepViT-M0.9` or `RepViT-M1.0`,
- second candidate: `MobileOne-S1`,
- lowest-risk fallback: `MobileNetV3-Large reduced_tail`,
- avoid large generic ViTs in the first implementation because they are likely to hurt latency, memory, and exportability without a clear payoff.

Neck direction:

- default target neck: `Lite-FPN`,
- optional higher-capacity variant: small `BiFPN`,
- PAN-style `FPEM/FFM` ideas are acceptable if they materially improve multi-scale quality without inflating latency.

Recommended implementation order:

1. `RepViT or MobileOne backbone swap`
2. lightweight `Lite-FPN` neck
3. CRAFT head cleanup with modern losses and cleaner output calibration
4. optimized post-processing and benchmark harness
5. PTQ / QAT evaluation
6. structured channel pruning if latency still misses target

Success criteria:

- materially better generalization than the frozen CRAFT baseline,
- same or better arbitrary-shape behavior,
- lower end-to-end latency after post-processing is included,
- clean ONNX export and predictable CPU / GPU runtime.

### Track B: DB-Lite Migration Path

This is the pragmatic product branch if CRAFT-Lite++ still misses the latency or deployment target.

Goal: keep the lightweight constraint but migrate to a simpler dense detector head that is easier to binarize, quantize, and export.

Recommended direction:

- `PP-HGNetV2` or `PP-LCNet / RepViT` style backbone,
- lightweight fusion neck,
- `DB` / `DB++` / `PFHead` style prediction head.

Why this track matters:

- simpler outputs,
- cleaner INT8 path,
- easier ONNX / TensorRT / LiteRT deployment,
- lower post-processing complexity than raw CRAFT region + affinity grouping.

Questions to answer experimentally:

- does DB-Lite match or exceed CRAFT-Lite++ on dense small text,
- how much end-to-end latency disappears once CRAFT-style post-processing is removed,
- how much arbitrary-shape recall is lost or preserved on Total-Text and CTW1500.

### Track C: FAST-Lite

This is the maximum-speed branch, not the default successor.

When to prioritize it:

- only after CRAFT-Lite++ is benchmarked,
- or earlier if the hard KPI is FPS first and everything else is secondary.

Why:

- FAST is explicitly optimized for strong accuracy-speed tradeoff,
- the head is minimalist and deployment-friendly,
- it is a serious candidate if the target is edge inference at very low latency.

Main caution:

- it is not an evolution of CRAFT,
- it requires broader revalidation of recall failure modes,
- it should be treated as a separate detector family, not as a minor refactor.

### Track D: Recognition-Aware Future

If the long-term goal is "detect text and also classify characters with probabilities", do **not** force that into phase 1 of detector modernization.

Recommended path:

1. build a strong detector first,
2. add a lightweight recognizer as a second stage,
3. use recognizer agreement as a training or pseudo-labeling signal later,
4. only then evaluate a unified spotting architecture if the two-stage pipeline is too slow.

Why:

- much lower engineering risk,
- easier supervision and debugging,
- recognizer probabilities are naturally better defined than detector-side guesses.

## 6. Training Roadmap

### 5.1 Hygiene And Stability

Before major architecture changes:

- deterministic seeds and explicit reproducibility flags,
- config snapshot + git hash + environment capture per run,
- best-checkpoint tracking by validation metric instead of "last checkpoint only",
- explicit resume semantics,
- consistent logging for train loss, eval hmean, precision, recall, FPS, and memory.

### 5.2 Modern Optimization Basics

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

### 5.3 Better Supervision And Curriculum

The current schedule is too simple for modern OCR practice.

Recommended additions:

- curriculum and mixture policy should follow Section 6 rather than being redefined per experiment,
- hard-example emphasis for:
  - small text,
  - low contrast,
  - blur,
  - perspective distortion,
  - dense text regions,
  - curved text,
  - multilingual clutter,
- balanced crop policy so the model sees enough positive text pixels.

### 5.4 Distillation

This is one of the highest-ROI ways to keep models small.

Recommended strategy:

- train a stronger teacher first,
- distill into a mobile student,
- distill both feature maps and logits / masks,
- evaluate whether detector-only distillation is enough before trying end-to-end OCR distillation.

Practical recommendation:

- use a heavier teacher only for training,
- keep the student as the deployable model.

### 5.5 Semi-Supervised Learning

Once the baseline is stable:

- collect unlabeled domain images,
- run the current best detector,
- retain only high-confidence pseudo-labels,
- filter by geometry and detector confidence consistency,
- use interior high-confidence masks more aggressively than uncertain borders,
- retrain with confidence-aware weighting.

This is especially useful if the real target domain differs from public benchmarks.

### 5.6 Pretraining

Options to explore:

- strong ImageNet pretrained mobile backbones,
- OCR-domain pretraining from PaddleOCR-like lightweight backbones,
- self-supervised visual pretraining only if it gives clear gains without making the stack heavy or brittle.

Recommendation:

- prefer proven, lightweight supervised backbones first,
- postpone heavier SSL experiments until the lightweight detector family is already competitive.

## 7. Dataset Roadmap

This is the single source of truth for dataset selection, mixture policy, annotation normalization, and synthetic-data refresh. Other sections should reference this one instead of restating dataset strategy.

### 6.1 Keep The Baseline Frozen

Never lose the original line:

- `SynthText -> ICDAR2015`

That line is the anchor for every claim.

### 6.2 Add Public Datasets By Failure Mode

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

### 6.3 Normalize Annotation Formats

This is mandatory once more datasets enter:

- quadrilateral to polygon conversion,
- polygon simplification rules,
- ignore-label normalization,
- transcription normalization,
- level normalization when datasets include `char`, `word`, `line`, or `paragraph` labels,
- per-dataset quality checks,
- explicit split manifests.

Without this, dataset expansion becomes a source of noise rather than improvement.

### 6.4 Synthetic Data Refresh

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

### 6.5 Domain Data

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
3. **Build `CRAFT-Lite++` with `RepViT` or `MobileOne` and a lightweight neck**
4. **Expand data strategically and modernize the training recipe**
5. **Add distillation, semi-supervision, and post-process optimization**
6. **Add PTQ / QAT and structured pruning**
7. **Only then evaluate `DB-Lite` as the main migration branch**
8. **Only then evaluate `FAST-Lite` if the KPI is extreme speed**
9. **Add recognition and probability outputs as a second-stage module**

If this order is respected, the repo can evolve from a 2019 reproduction into a modern lightweight OCR detection platform without collapsing into a heavy, research-only codebase.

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
- DBNet: https://arxiv.org/abs/1911.08947
- DBNet++ / ASF: https://arxiv.org/abs/2202.10304
- FAST: https://arxiv.org/abs/2111.02394
- PP-OCR: https://arxiv.org/abs/2009.09941
- PP-OCRv2: https://arxiv.org/abs/2109.03144
- PP-LCNet: https://arxiv.org/abs/2109.15099
- EfficientViT: https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_EfficientViT_Memory_Efficient_Vision_Transformer_With_Cascaded_Group_Attention_CVPR_2023_paper.pdf
- Total-Text: https://arxiv.org/abs/1710.10400
- CTW1500: https://arxiv.org/abs/1712.02170
- TextOCR: https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf
- HierText: https://arxiv.org/abs/2203.15143
- ICDAR2019-MLT: https://arxiv.org/abs/1907.00945
- SVTR: https://arxiv.org/abs/2205.00159
- SVTRv2: https://arxiv.org/abs/2411.15858
