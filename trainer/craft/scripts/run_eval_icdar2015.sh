#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src:${PYTHONPATH:-} python scripts/check_layout.py
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python eval.py --yaml=baseline/icdar2015_baseline
