#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON:-python}"
export PYTHONPATH="src:${PYTHONPATH:-}"
"$PYTHON_BIN" scripts/check_layout.py
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON_BIN" trainSynth.py --yaml=baseline/syn_train_baseline_smoke
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON_BIN" train.py --yaml=baseline/icdar2015_baseline_smoke
