#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="$ROOT/data/raw/synthtext"
ARCHIVE_PATH="${ARCHIVE_PATH:-$ROOT/data/external/synthtext_kaggle.zip}"
KAGGLE_URL="${KAGGLE_URL:-https://www.kaggle.com/api/v1/datasets/download/wassefy/synthtext}"
CURL_CONFIG="${CURL_CONFIG:-${HOME}/.kaggle/curl_kaggle.conf}"
MANIFEST="$ROOT/data/manifests/synthtext.download.env"

mkdir -p "$OUT_DIR" "$ROOT/data/external" "$ROOT/data/manifests"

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

unzip -q -n "$ARCHIVE_PATH" -d "$OUT_DIR"

cat >"$MANIFEST" <<EOF
ARCHIVE_PATH=$ARCHIVE_PATH
OUTPUT_DIR=$OUT_DIR
SOURCE_URL=$KAGGLE_URL
EOF

echo "Prepared SynthText under $OUT_DIR"
