#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
checkpoint_path="${TMPDIR:-/tmp}/craft_mlt_25k.pth"

git -C "$repo_root" show master:craft_mlt_25k.pth > "$checkpoint_path"

cd "$repo_root"
source ./activate_craft_env.sh
cd training/craft
python eval.py --yaml=baseline/icdar2015_master_mlt_eval
