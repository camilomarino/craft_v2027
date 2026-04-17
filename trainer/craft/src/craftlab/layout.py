from __future__ import annotations

from pathlib import Path


EXPECTED_ICDAR_DIRS = (
    "ch4_training_images",
    "ch4_training_localization_transcription_gt",
    "ch4_test_images",
    "ch4_test_localization_transcription_gt",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def validate_layout(root: Path | None = None) -> dict:
    root = root or repo_root()
    synth_root = root / "datasets" / "SynthText"
    synth_gt = synth_root / "gt.mat"
    icdar_root = root / "data_root_dir"

    problems = []
    if not synth_gt.exists():
        problems.append(f"Missing SynthText ground truth: {synth_gt}")

    missing_icdar = [name for name in EXPECTED_ICDAR_DIRS if not (icdar_root / name).exists()]
    for name in missing_icdar:
        problems.append(f"Missing ICDAR2015 directory: {icdar_root / name}")

    return {
        "ok": not problems,
        "root": str(root),
        "synth_gt": str(synth_gt),
        "icdar_root": str(icdar_root),
        "problems": problems,
    }
