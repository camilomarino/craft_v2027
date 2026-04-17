#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

SYNTH_SRC="${SYNTH_SRC:-/home/cmarino/datasets/craft/SynthText}"
ICDAR_SRC="${ICDAR_SRC:-/home/cmarino/datasets/craft/ICDAR2015-layout}"

mkdir -p datasets data_root_dir
ln -sfn "$SYNTH_SRC" datasets/SynthText

for name in \
  ch4_training_images \
  ch4_training_localization_transcription_gt \
  ch4_test_images \
  ch4_test_localization_transcription_gt
do
  ln -sfn "$ICDAR_SRC/$name" "data_root_dir/$name"
done

echo "Linked SynthText from: $SYNTH_SRC"
echo "Linked ICDAR2015 from: $ICDAR_SRC"
