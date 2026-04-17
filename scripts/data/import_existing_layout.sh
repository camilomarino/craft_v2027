#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SYNTH_SRC="${SYNTH_SRC:-/home/cmarino/datasets/craft/SynthText}"
ICDAR_SRC="${ICDAR_SRC:-/home/cmarino/datasets/craft/ICDAR2015-layout}"
SYNTH_DEST="$ROOT/data/raw/synthtext/SynthText"
ICDAR_DEST="$ROOT/data/raw/icdar2015"
MANIFEST_DIR="$ROOT/data/manifests"
IMPORT_MODE="${IMPORT_MODE:-auto}"

mkdir -p "$ROOT/data/raw/synthtext" "$ICDAR_DEST" "$MANIFEST_DIR"

copy_tree() {
  local src="$1"
  local dest="$2"

  if [ ! -e "$src" ]; then
    echo "missing source: $src" >&2
    return 1
  fi

  rm -rf "$dest"
  mkdir -p "$(dirname "$dest")"

  case "$IMPORT_MODE" in
    hardlink)
      cp -a -l "$src" "$dest"
      ;;
    symlink)
      ln -s "$src" "$dest"
      ;;
    copy)
      cp -a "$src" "$dest"
      ;;
    auto)
      if cp -a -l "$src" "$dest" 2>/dev/null; then
        return 0
      fi
      if ln -s "$src" "$dest" 2>/dev/null; then
        return 0
      fi
      cp -a "$src" "$dest"
      ;;
    *)
      echo "unsupported IMPORT_MODE: $IMPORT_MODE" >&2
      return 1
      ;;
  esac
}

copy_tree "$SYNTH_SRC" "$SYNTH_DEST"

for name in \
  ch4_training_images \
  ch4_training_localization_transcription_gt \
  ch4_test_images \
  ch4_test_localization_transcription_gt
do
  copy_tree "$ICDAR_SRC/$name" "$ICDAR_DEST/$name"
done

cat >"$MANIFEST_DIR/synthtext.imported.env" <<EOF
SOURCE=$SYNTH_SRC
DESTINATION=$SYNTH_DEST
METHOD=local-import
IMPORT_MODE=$IMPORT_MODE
EOF

cat >"$MANIFEST_DIR/icdar2015.imported.env" <<EOF
SOURCE=$ICDAR_SRC
DESTINATION=$ICDAR_DEST
METHOD=local-import
IMPORT_MODE=$IMPORT_MODE
EOF

echo "Imported SynthText into $SYNTH_DEST"
echo "Imported ICDAR2015 into $ICDAR_DEST"
