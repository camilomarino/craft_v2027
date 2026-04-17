#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

import scipy.io as scio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from craftlab.layout import EXPECTED_ICDAR_DIRS, repo_root, validate_layout
from craftlab.paths import icdar2015_root, synthtext_root


def file_count(path: Path) -> int:
    return sum(1 for item in path.iterdir() if item.is_file())


def main() -> int:
    root = repo_root()
    status = validate_layout(root)

    if not status["ok"]:
        for problem in status["problems"]:
            print(problem, file=sys.stderr)
        return 1

    synth_root = synthtext_root()
    gt = scio.loadmat(synth_root / "gt.mat")

    print(f"repo_root: {root}")
    print(f"synth_gt: {synth_root / 'gt.mat'}")
    print(f"synth_imnames: {len(gt['imnames'][0])}")
    print(f"synth_keys: {sorted(k for k in gt.keys() if not k.startswith('__'))}")

    icdar_root = icdar2015_root()
    for name in EXPECTED_ICDAR_DIRS:
        print(f"{name}: {file_count(icdar_root / name)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
