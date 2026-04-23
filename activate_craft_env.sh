#!/usr/bin/env bash
set -e

CRAFT_REPO_ROOT="${CRAFT_REPO_ROOT:-$HOME/craft}"
CRAFT_ENV_DIR="${CRAFT_ENV_DIR:-$HOME/.conda/envs/craft-modern}"
CRAFT_CONDA_ROOT="${CRAFT_CONDA_ROOT:-$HOME/anaconda3}"

export TMPDIR="${TMPDIR:-$HOME/.cache/craft/tmp}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"

mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

if [ -f "$CRAFT_ENV_DIR/bin/activate" ] && [ -f "$CRAFT_ENV_DIR/pyvenv.cfg" ]; then
  source "$CRAFT_ENV_DIR/bin/activate"
elif [ -x "$CRAFT_ENV_DIR/bin/python" ]; then
  # Prefix-based conda envs are enough for this project without shell-level
  # activation, and this avoids machine-specific global conda interference.
  export PATH="$CRAFT_ENV_DIR/bin:$PATH"
  export CONDA_PREFIX="$CRAFT_ENV_DIR"
  export CONDA_DEFAULT_ENV="$CRAFT_ENV_DIR"
  hash -r
else
  echo "Missing virtualenv at $CRAFT_ENV_DIR" >&2
  echo "Create it with:" >&2
  echo "  \"$CRAFT_CONDA_ROOT/bin/conda\" create -y -p \"$CRAFT_ENV_DIR\" python=3.11 pip" >&2
  echo "  \"$CRAFT_ENV_DIR/bin/pip\" install -r \"$CRAFT_REPO_ROOT/requirements.txt\"" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="$CRAFT_ENV_DIR/bin:$PATH"
hash -r
export PYTHONPATH="$CRAFT_REPO_ROOT/training/craft:$CRAFT_REPO_ROOT:$CRAFT_REPO_ROOT/training/craft/src${PYTHONPATH:+:$PYTHONPATH}"
