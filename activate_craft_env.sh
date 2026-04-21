#!/usr/bin/env bash
set -e
export TMPDIR=/datos/cmarino/tmp
export PIP_CACHE_DIR=/datos/cmarino/.pip-cache
export XDG_CACHE_HOME=/datos/cmarino/.cache
source /datos/cmarino/venvs/craft-easyocr/bin/activate
export PYTHONPATH="$HOME/craft/training/craft:$HOME/craft:$HOME/craft/training/craft/src${PYTHONPATH:+:$PYTHONPATH}"
