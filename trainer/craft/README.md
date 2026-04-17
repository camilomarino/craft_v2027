# craft-lab

`craft-lab` is a research-oriented CRAFT training repo built to start from a reproducible baseline and evolve incrementally.

The baseline in this repo is the current working EasyOCR CRAFT trainer, with the minimum fixes and wrappers needed to:

- reproduce the current two-stage pipeline,
- run smoke tests and full training from one place,
- validate dataset layout before burning GPU time,
- leave a clean path for architecture and data upgrades.

## Scope

This repo is organized around three layers:

1. `baseline`: reproduce the current CRAFT recipe as faithfully as possible.
2. `stabilization`: make training easier to run, debug, compare, and extend.
3. `research`: introduce stronger backbones, more data, and newer training techniques without losing the original CRAFT idea.

## Repository Layout

```text
trainer/craft/
├── config/
│   ├── baseline/
│   ├── custom_data_train.yaml
│   ├── load_config.py
│   └── syn_train.yaml
├── data/
├── data_root_dir/
├── datasets/
├── docs/
├── exp/
├── notebooks/
├── scripts/
├── src/craftlab/
├── eval.py
├── train.py
├── trainSynth.py
├── train_distributed.py
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Baseline Workflow

### 1. Put the data in repo-local paths

Expected layout:

```text
datasets/
└── SynthText/
    ├── gt.mat
    ├── 0/
    ├── 1/
    └── ...

data_root_dir/
├── ch4_training_images/
├── ch4_training_localization_transcription_gt/
├── ch4_test_images/
└── ch4_test_localization_transcription_gt/
```

### How the baseline datasets were downloaded

This is the path that was actually used to get the current working baseline running.

#### SynthText

Original source references:

- official SynthText page: [http://www.robots.ox.ac.uk/~vgg/data/scenetext/](http://www.robots.ox.ac.uk/~vgg/data/scenetext/)
- Academic Torrents mirror: [https://academictorrents.com/details/2dba9518166cbd141534cbf381aa3e99a087e83c](https://academictorrents.com/details/2dba9518166cbd141534cbf381aa3e99a087e83c)

What was actually used:

- Kaggle HTTP download of `wassefy/synthtext`

Reason:

- BitTorrent did not make progress behind the `tacuari` proxy, so the reproducible path ended up being plain HTTP from Kaggle.

Example download flow with a modern Kaggle access token:

```bash
mkdir -p ~/.kaggle
chmod 700 ~/.kaggle
printf '%s' "$KAGGLE_ACCESS_TOKEN" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
printf 'header = "Authorization: Bearer %s"\n' "$KAGGLE_ACCESS_TOKEN" > ~/.kaggle/curl_kaggle.conf
chmod 600 ~/.kaggle/curl_kaggle.conf

mkdir -p datasets
curl --config ~/.kaggle/curl_kaggle.conf \
  -L --fail --retry 5 --retry-delay 20 -C - \
  -o datasets/synthtext_kaggle.zip \
  "https://www.kaggle.com/api/v1/datasets/download/wassefy/synthtext"

unzip -q -n datasets/synthtext_kaggle.zip -d datasets
```

Expected result:

```text
datasets/SynthText/gt.mat
datasets/SynthText/<many image subdirectories>
```

#### ICDAR2015

Original source reference:

- official RRC page: [https://rrc.cvc.uab.es/?ch=4&com=downloads](https://rrc.cvc.uab.es/?ch=4&com=downloads)

What was actually used:

- Kaggle HTTP download of `bestofbests9/icdar2015`

Reason:

- the official RRC path requires web login, so the reproducible command-line path used here was Kaggle.

Example download flow:

```bash
mkdir -p datasets/ICDAR2015
curl --config ~/.kaggle/curl_kaggle.conf \
  -L --fail --retry 5 --retry-delay 20 \
  -o datasets/ICDAR2015/icdar2015.zip \
  "https://www.kaggle.com/api/v1/datasets/download/bestofbests9/icdar2015"

unzip -q -n datasets/ICDAR2015/icdar2015.zip -d datasets/ICDAR2015

mkdir -p data_root_dir
cp -R datasets/ICDAR2015/Detection/ch4_training_images data_root_dir/
cp -R datasets/ICDAR2015/Detection/ch4_training_localization_transcription_gt data_root_dir/
cp -R datasets/ICDAR2015/Detection/ch4_test_images data_root_dir/
cp -R datasets/ICDAR2015/Detection/ch4_test_localization_transcription_gt data_root_dir/
```

Expected result:

```text
data_root_dir/ch4_training_images
data_root_dir/ch4_training_localization_transcription_gt
data_root_dir/ch4_test_images
data_root_dir/ch4_test_localization_transcription_gt
```

If you already have the current `tacuari` layout available, use:

```bash
./scripts/link_existing_easyocr_layout.sh
```

Default remote assumptions for that script:

- `SYNTH_SRC=/home/cmarino/datasets/craft/SynthText`
- `ICDAR_SRC=/home/cmarino/datasets/craft/ICDAR2015-layout`

### 2. Validate the layout

```bash
python scripts/check_layout.py
```

### 3. Run the smoke test

```bash
make smoke
```

### 4. Run the full two-stage baseline

```bash
make train-baseline
```

### 5. Evaluate the final ICDAR2015 checkpoint

```bash
make eval-baseline
```

## Key Baseline Configs

- `baseline/syn_train_baseline_smoke`
- `baseline/syn_train_baseline`
- `baseline/icdar2015_baseline_smoke`
- `baseline/icdar2015_baseline`

Those are the configs to preserve while the repo is being stabilized.

## What Is Already Changed Relative to the Copied Trainer

The dataset sampling path was fixed so sampled runs do not fail before `img_names` is loaded. That change is in [dataset.py](/Users/camilo/phd2026/craft/trainer/craft/data/dataset.py):60.

## Development Principles

- keep one baseline that stays reproducible,
- change one variable at a time,
- keep experiment names explicit,
- prefer wrappers and additive modules before rewriting core training code,
- separate data changes, optimization changes, and architecture changes in the roadmap.

## Next Reading

- [Roadmap](/Users/camilo/phd2026/craft/trainer/craft/docs/ROADMAP.md)
- [Provenance](/Users/camilo/phd2026/craft/trainer/craft/docs/PROVENANCE.md)
