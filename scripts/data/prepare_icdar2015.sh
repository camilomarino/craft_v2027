#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW_DIR="$ROOT/data/raw/icdar2015"
STAGE_DIR="${STAGE_DIR:-$ROOT/data/external/icdar2015}"
ARCHIVE_PATH="${ARCHIVE_PATH:-$ROOT/data/external/icdar2015.zip}"
KAGGLE_URL="${KAGGLE_URL:-https://www.kaggle.com/api/v1/datasets/download/bestofbests9/icdar2015}"
CURL_CONFIG="${CURL_CONFIG:-${HOME}/.kaggle/curl_kaggle.conf}"
MANIFEST="$ROOT/data/manifests/icdar2015.download.env"

mkdir -p "$RAW_DIR" "$STAGE_DIR" "$ROOT/data/external" "$ROOT/data/manifests"

if [ ! -f "$ARCHIVE_PATH" ]; then
  if [ ! -f "$CURL_CONFIG" ]; then
    echo "missing archive and curl config: set ARCHIVE_PATH to an existing zip or provide $CURL_CONFIG" >&2
    exit 1
  fi

  curl --config "$CURL_CONFIG" \
    -L --fail --retry 5 --retry-delay 20 -C - \
    -o "$ARCHIVE_PATH" \
    "$KAGGLE_URL"
fi

unzip -q -n "$ARCHIVE_PATH" -d "$STAGE_DIR"

for name in \
  ch4_training_images \
  ch4_training_localization_transcription_gt \
  ch4_test_images \
  ch4_test_localization_transcription_gt
do
  rm -rf "$RAW_DIR/$name"
  cp -a "$STAGE_DIR/Detection/$name" "$RAW_DIR/$name"
done

cat >"$MANIFEST" <<EOF
ARCHIVE_PATH=$ARCHIVE_PATH
STAGE_DIR=$STAGE_DIR
OUTPUT_DIR=$RAW_DIR
SOURCE_URL=$KAGGLE_URL
EOF

echo "Prepared ICDAR2015 under $RAW_DIR"
