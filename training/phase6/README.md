# Phase 6

Phase 6 is a document-heavy VGG/CRAFT-compatible finetuning stage using DDI-100 plus the existing real/SynthText mix.

The goal is not a new architecture. It keeps the stable phase2 CRAFT/VGG model family and changes the data geometry: DDI-100 is trained as local zoomed tiles instead of full pages compressed to `768x768`. This preserves small character detail while still mixing ICDAR2015, other real datasets, and SynthText.

## Dataset Preparation

DDI-100 is downloaded from the public Yandex Disk folder referenced by the official DDI-100 repository. The dataset is large, roughly 300GB compressed/source data, so downloads must be resumable and must stay outside git.

Canonical local layout:

```text
data/raw/ddi100/
  .download/             # zip archives, resumable curl targets
  books/                 # extracted book parts
  train.pickle
  test.pickle
  download_manifest.json
```

Prepare it with:

```bash
make prepare-ddi100-data
```

Equivalent direct command:

```bash
PYTHONPATH=training/craft/src python -m craftlab dataset prepare ddi100
```

The downloader resolves each file through the Yandex public-resource API, downloads with `curl -L --fail --retry 5 --retry-delay 20 -C -`, extracts each zip into `books/<part_id>/`, and writes manifests under `data/manifests/` and `data/raw/ddi100/download_manifest.json`.

Validate with:

```bash
PYTHONPATH=training/craft/src python -m craftlab dataset validate ddi100
```

## Training Recipe

The original main config is:

```bash
python -m training.phase6.train --yaml=ddi_static_mix_full
```

The current ablation config for mixing local and full-page DDI supervision is:

```bash
python -m training.phase6.train --yaml=ddi_static_mix_dual_ddi_full
```

Default optimizer-step mix:

```text
ddi_batch_size        = 8
icdar2015_batch_size  = 6
rest_real_batch_size  = 3
synth_batch_size      = 3
signal weights        = 40 percent DDI / 30 percent ICDAR2015 / 30 percent rest
```

Dual-DDI optimizer-step mix:

```text
normal 768 steps:
  ddi_batch_size        = 3   # local DDI tiles
  icdar2015_batch_size  = 6
  rest_real_batch_size  = 5
  synth_batch_size      = 6

full-page DDI steps:
  ddi_full_batch_size       = 1
  ddi_full_step_fraction    = 0.15
  ddi100_full.output_size   = 2560
  ddi100_full.resize        = keep aspect + pad

effective objective target:
  15 percent local DDI / 15 percent full-page DDI /
  20 percent ICDAR2015 / 20 percent rest real / 30 percent SynthText
```

Full-page DDI is not concatenated with the `768x768` batches because tensor sizes differ. The runner schedules it as independent optimizer steps using a deterministic fractional schedule. With `ddi_full_step_fraction=0.15`, exactly 15 out of each 100 optimizer steps are full-page DDI steps.

DDI-100 uses `gen_masks/*_0.png` text layers with matching `gen_boxes/*.pickle`. The photo-composited `gen_imgs/*.png` files are not used for direct CRAFT supervision because the released `gen_boxes` align with the generated text layer, not with the warped/photo-composited image. DDI boxes are stored as `y,x`; the adapter converts them to ordered CRAFT-style `x,y` quadrilaterals. Character boxes from DDI are used directly to build region/affinity heatmaps, so no teacher and no pseudo-labeling are used for DDI.

The Yandex release currently downloaded locally contains 32 book archives (`01` through `33`, with no `30.zip`) and 86,580 usable `gen_masks/*_0.png` samples with matching `gen_boxes/*.pickle`. Phase6 trains on the DDI `train.pickle` split and evaluates on `test.pickle`.

## DDI Tiled Training

The current DDI path does not resize a full page to `768x768`. Each training sample dynamically chooses a text anchor, crops a square source tile, generates CRAFT region/affinity/confidence targets at the tile's native local resolution, and then resizes the tile and dense targets to `output_size`.

Default DDI tiling:

```text
tile_source_size       = 736 px
output_size            = 768 px
tiles_per_image_epoch  = 8
target_mean_box_height = 30 px
max_retries            = 20
```

The `736 px` tile size comes from measured DDI geometry: DDI word/character boxes have mean height about `28.7 px` in original coordinates, so a `736 -> 768` local resize yields roughly `30 px` effective target height. This is the key difference from full-page `768`, where the same boxes collapse to about `6 px`.

DDI tiled training sets `saved_gt_dir: null` because the dense target depends on the random tile. Static full-page DDI target caches are intentionally not used in this mode.

## Dual DDI Full-Page Ablation

`ddi_static_mix_dual_ddi_full` tests the hypothesis that DDI can help Berrutti/general document pages if the model sometimes sees whole-page layout instead of only zoomed local crops.

The important difference from the tiled recipe is scale:

- Local DDI crops preserve character detail and are batched with ICDAR/rest/SynthText at `768x768`.
- Full-page DDI keeps the page aspect ratio, pads to a square canvas, and trains at `2560x2560`.
- `2560` was chosen because DDI character boxes average about 20 px high after resizing, which is near the lower useful scale while leaving memory headroom on the RTX 6000.
- Full-page steps use `batch_size=1` and `ddi_full_num_workers=1` so the CPU can prepare the next dense page target while normal steps continue.

This is still phase6: same VGG/CRAFT model, same phase2 initialization, same `Maploss_v2`, same static teacher/prefilled pseudo-labels for non-DDI real datasets, and no teacher/student refresh.

## Tiled Evaluation

DDI100 and Berrutti evals use tiled heatmap fusion instead of global `mag_ratio` scaling.

```text
DDI100 tile_source_size    = 736 px
Berrutti tile_source_size  = 1568 px
tile_input_size            = 768 px
overlap                    = 0.5
```

For every image, phase6 builds an overlapping tile grid, forwards each tile, projects the char/link heatmaps back to a global stride-2 heatmap, blends overlaps with a Hann-style weighted average, and runs the standard CRAFT postprocess once on the fused heatmaps. The evaluator remains unchanged: DDI100 uses polygon IoU and Berrutti uses line coverage.

ICDAR2015 eval remains the normal single-image CRAFT eval unless a `tiling` block is explicitly added to its eval config.

## Configs

- `ddi_static_mix_smoke`: CPU smoke config for DDI tiled train plus static real/SynthText mix.
- `ddi_static_mix_full`: GPU config starting from the phase2 ICDAR15 checkpoint, using DDI tiled train, static pseudo-labels for other real datasets, SynthText, and tiled DDI/Berrutti fast eval.
- `ddi_static_mix_dual_ddi_smoke`: smoke config that alternates a normal mixed step and a DDI full-page step.
- `ddi_static_mix_dual_ddi_full`: GPU ablation with 15 percent local DDI, 15 percent full-page DDI, 20 percent ICDAR2015, 20 percent other real data, and 30 percent SynthText.
- `ddi_synth_*`: older DDI/SynthText-only configs kept for comparison, not the main phase6 recipe.

The default full run writes to:

```text
training/phase6/exp/ddi_static_mix_tiled_zoom/
```

## Boundaries

- Do not use DDI teacher pseudo-labeling; DDI already has character boxes.
- Do not train DDI as full-page `768x768` unless running an explicit ablation.
- Do not put downloaded data or extracted books in git.
- Do not launch the full download or full training casually; the download is hundreds of GB and the training should run in tmux.
- Architecture changes belong in later phases, not here.
