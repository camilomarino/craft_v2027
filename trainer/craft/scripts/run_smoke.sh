#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src:${PYTHONPATH:-} python scripts/check_layout.py
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python trainSynth.py --yaml=baseline/syn_train_baseline_smoke
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python train.py --yaml=baseline/icdar2015_baseline_smoke
