#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ACTIVATE_ENV_SCRIPT="${REPO_ROOT}/activate_craft_env.sh"
SESSION_NAME="craft-modern-train"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
DRY_RUN=0
INSIDE_TMUX="${CRAFT_MODERN_CHAIN_INSIDE_TMUX:-0}"
CHAIN_PYTHON="python"

usage() {
  cat <<'EOF'
Usage: run_two_stage_chain_tmux.sh [--session-name NAME] [--run-id ID] [--dry-run]

Launch a sequential craft_modern training chain inside tmux:
  1. phase2/synth_full
  2. phase2/icdar2015_full initialized from the new SynthText best checkpoint

Defaults:
  session-name: craft-modern-train
  run-id: UTC timestamp
EOF
}

quote_args() {
  local quoted=()
  local arg
  for arg in "$@"; do
    quoted+=("$(printf '%q' "$arg")")
  done
  printf '%s ' "${quoted[@]}"
}

resolve_best_step_checkpoint() {
  local best_path="$1"
  "$CHAIN_PYTHON" - "$best_path" <<'PY'
from pathlib import Path
import sys
import torch

best_path = Path(sys.argv[1])
if not best_path.exists():
    raise SystemExit(f"Missing best checkpoint: {best_path}")

payload = torch.load(best_path, map_location="cpu")
step = payload.get("step")
if step is None:
    raise SystemExit(f"Checkpoint does not carry a step: {best_path}")

step_path = best_path.with_name(f"{best_path.stem}_step{int(step)}{best_path.suffix}")
if not step_path.exists():
    raise SystemExit(f"Missing step-qualified best checkpoint: {step_path}")

print(step_path)
PY
}

validate_checkpoint() {
  local checkpoint_path="$1"
  "$CHAIN_PYTHON" - "$checkpoint_path" <<'PY'
from pathlib import Path
import sys
import torch

checkpoint_path = Path(sys.argv[1])
if not checkpoint_path.exists():
    raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

payload = torch.load(checkpoint_path, map_location="cpu")
if not isinstance(payload, dict) or "model" not in payload:
    raise SystemExit(f"Checkpoint payload is missing model state: {checkpoint_path}")
PY
}

stage_banner() {
  local title="$1"
  printf '\n========== %s ==========\n' "$title"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session-name)
      SESSION_NAME="$2"
      shift 2
      ;;
    --run-id)
      RUN_ID="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

RUN_ROOT="${REPO_ROOT}/training/craft_modern/exp/chained/${RUN_ID}"
SYNTH_ROOT="${RUN_ROOT}/synth_full"
ICDAR_ROOT="${RUN_ROOT}/icdar2015_full"
VIS_ROOT="${RUN_ROOT}/vis_result"
CHAIN_LOG="${RUN_ROOT}/chain.log"
WINDOW_NAME="${RUN_ID}"

build_stage_command() {
  local stage_yaml="$1"
  shift
  local -a args=("$@")
  local quoted_args
  quoted_args="$(quote_args "${args[@]}")"
  printf 'cd %q && source %q && python -m training.craft_modern.train --yaml=%q %s' \
    "$REPO_ROOT" \
    "$ACTIVATE_ENV_SCRIPT" \
    "$stage_yaml" \
    "$quoted_args"
}

build_outer_tmux_command() {
  local -a args=(
    "CRAFT_MODERN_CHAIN_INSIDE_TMUX=1"
    "bash"
    "$0"
    "--session-name"
    "$SESSION_NAME"
    "--run-id"
    "$RUN_ID"
  )
  printf 'cd %q && %s' "$REPO_ROOT" "$(quote_args "${args[@]}")"
}

if [[ "$INSIDE_TMUX" != "1" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required but was not found in PATH." >&2
    exit 1
  fi

  local_cmd="$(build_outer_tmux_command)"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    stage_banner "Dry Run"
    echo "Session: ${SESSION_NAME}"
    echo "Window:  ${WINDOW_NAME}"
    echo "Run root: ${RUN_ROOT}"
    echo "tmux command:"
    echo "$local_cmd"
    exit 0
  fi

  mkdir -p "$RUN_ROOT"
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    if tmux list-windows -t "$SESSION_NAME" -F '#W' | grep -Fxq "$WINDOW_NAME"; then
      WINDOW_NAME="${WINDOW_NAME}-$(date -u +%H%M%S)"
    fi
    tmux new-window -d -t "${SESSION_NAME}:" -n "$WINDOW_NAME"
  else
    tmux new-session -d -s "$SESSION_NAME" -n "$WINDOW_NAME"
  fi
  tmux send-keys -t "${SESSION_NAME}:${WINDOW_NAME}" "$local_cmd" C-m
  echo "Started chained training in tmux session '${SESSION_NAME}' window '${WINDOW_NAME}'."
  echo "Attach with: tmux attach -t ${SESSION_NAME}"
  exit 0
fi

mkdir -p "$RUN_ROOT" "$SYNTH_ROOT" "$ICDAR_ROOT" "$VIS_ROOT"
exec > >(tee -a "$CHAIN_LOG") 2>&1

source "$ACTIVATE_ENV_SCRIPT"
CHAIN_PYTHON="$(command -v python)"

stage_banner "Two-Stage Modern CRAFT Chain"
echo "Run ID: ${RUN_ID}"
echo "Run root: ${RUN_ROOT}"
echo "Session: ${SESSION_NAME}"
echo "Python: ${CHAIN_PYTHON}"

SYNTH_ARGS=(
  "--set=runtime.vis_test_dir=${VIS_ROOT}"
  "--set=train.resume_checkpoint=null"
  "--set=train.last_checkpoint_path=${SYNTH_ROOT}/last_checkpoint.pth"
  "--set=train.save_checkpoint_path=${SYNTH_ROOT}/last_checkpoint.pth"
  "--set=train.best_checkpoint_path=${SYNTH_ROOT}/best_checkpoint.pth"
  "--set=train.history_path=${SYNTH_ROOT}/history.json"
  "--set=train.run_metadata_path=${SYNTH_ROOT}/run_metadata.json"
  "--set=train.config_snapshot_path=${SYNTH_ROOT}/config_snapshot.json"
  "--set=train.log_path=${SYNTH_ROOT}/train.log"
)

ICDAR_ARGS=(
  "--set=runtime.vis_test_dir=${VIS_ROOT}"
  "--set=train.last_checkpoint_path=${ICDAR_ROOT}/last_checkpoint.pth"
  "--set=train.save_checkpoint_path=${ICDAR_ROOT}/last_checkpoint.pth"
  "--set=train.best_checkpoint_path=${ICDAR_ROOT}/best_checkpoint.pth"
  "--set=train.history_path=${ICDAR_ROOT}/history.json"
  "--set=train.run_metadata_path=${ICDAR_ROOT}/run_metadata.json"
  "--set=train.config_snapshot_path=${ICDAR_ROOT}/config_snapshot.json"
  "--set=train.log_path=${ICDAR_ROOT}/train.log"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  stage_banner "Dry Run"
  echo "$(build_stage_command "phase2/synth_full" "${SYNTH_ARGS[@]}")"
  echo
  echo "# After SynthText, resolve best_checkpoint_step{N}.pth and reuse it for stage 2."
  exit 0
fi

stage_banner "Stage 1: SynthText"
echo "Command:"
echo "$(build_stage_command "phase2/synth_full" "${SYNTH_ARGS[@]}")"
bash -lc "$(build_stage_command "phase2/synth_full" "${SYNTH_ARGS[@]}")"

SYNTH_BEST="${SYNTH_ROOT}/best_checkpoint.pth"
validate_checkpoint "$SYNTH_BEST"
SYNTH_BEST_STEP="$(resolve_best_step_checkpoint "$SYNTH_BEST")"
validate_checkpoint "$SYNTH_BEST_STEP"

stage_banner "SynthText Checkpoint Handoff"
echo "Stable best checkpoint: ${SYNTH_BEST}"
echo "Step-qualified best checkpoint: ${SYNTH_BEST_STEP}"

ICDAR_ARGS+=(
  "--set=train.init_checkpoint_path=${SYNTH_BEST_STEP}"
  "--set=train.teacher_checkpoint_path=${SYNTH_BEST_STEP}"
  "--set=distill.teacher_checkpoint_path=${SYNTH_BEST_STEP}"
)

stage_banner "Stage 2: ICDAR2015"
echo "Command:"
echo "$(build_stage_command "phase2/icdar2015_full" "${ICDAR_ARGS[@]}")"
bash -lc "$(build_stage_command "phase2/icdar2015_full" "${ICDAR_ARGS[@]}")"

stage_banner "Completed"
echo "Two-stage chain finished successfully."
