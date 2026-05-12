from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any


EXPECTED_ICDAR_DIRS = (
    "ch4_training_images",
    "ch4_training_localization_transcription_gt",
    "ch4_test_images",
    "ch4_test_localization_transcription_gt",
)

EXPECTED_ICDAR2013_DIRS = (
    "Challenge2_Training_Task12_Images",
    "Challenge2_Training_Task1_GT",
    "Challenge2_Test_Task12_Images",
    "Challenge2_Test_Task1_GT",
)

EXPECTED_ICDAR2017_MLT_DIRS = (
    "train_images",
    "train_gts",
    "val_images",
    "val_gts",
    "test_images",
    "test_gts",
)

EXPECTED_MSRA_TD500_DIRS = (
    "train_images",
    "train_gts",
    "test_images",
    "test_gts",
)

EXPECTED_TOTALTEXT_DIRS = (
    "train_images",
    "train_gts",
    "test_images",
    "test_gts",
)

EXPECTED_CTW1500_DIRS = (
    "train_images",
    "train_gts",
    "test_images",
    "test_gts",
)

EXPECTED_DDI100_DIRS = (
    "books",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def training_root() -> Path:
    return repo_root() / "training" / "craft"


def data_root() -> Path:
    return repo_root() / "data"


def synthtext_root() -> Path:
    return data_root() / "raw" / "synthtext" / "SynthText"


def icdar2015_root() -> Path:
    return data_root() / "raw" / "icdar2015"


def icdar2013_root() -> Path:
    return data_root() / "raw" / "icdar2013"


def icdar2017_mlt_root() -> Path:
    return data_root() / "raw" / "icdar2017_mlt"


def msra_td500_root() -> Path:
    return data_root() / "raw" / "msra_td500"


def totaltext_root() -> Path:
    return data_root() / "raw" / "totaltext"


def ctw1500_root() -> Path:
    return data_root() / "raw" / "ctw1500"


def ddi100_root() -> Path:
    return data_root() / "raw" / "ddi100"


def dataset_roots() -> dict[str, str]:
    return {
        "REPO_ROOT": str(repo_root()),
        "TRAINING_ROOT": str(training_root()),
        "DATA_ROOT": str(data_root()),
        "SYNTHTEXT_ROOT": str(synthtext_root()),
        "ICDAR2013_ROOT": str(icdar2013_root()),
        "ICDAR2015_ROOT": str(icdar2015_root()),
        "ICDAR2017_MLT_ROOT": str(icdar2017_mlt_root()),
        "MSRA_TD500_ROOT": str(msra_td500_root()),
        "TOTALTEXT_ROOT": str(totaltext_root()),
        "CTW1500_ROOT": str(ctw1500_root()),
        "DDI100_ROOT": str(ddi100_root()),
    }


def expand_path_vars(value: str) -> str:
    expanded = value
    for key, path in dataset_roots().items():
        expanded = expanded.replace(f"${{{key}}}", path)
    return os.path.expandvars(expanded)


def resolve_config_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: resolve_config_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_config_tree(item) for item in value]
    if isinstance(value, str):
        return expand_path_vars(value)
    return value


def validate_layout(root: Path | None = None) -> dict:
    _ = root or repo_root()
    synth_root = synthtext_root()
    synth_gt = synth_root / "gt.mat"
    icdar_root = icdar2015_root()

    problems = []
    if not synth_gt.exists():
        problems.append(f"Missing SynthText ground truth: {synth_gt}")

    missing_icdar = [name for name in EXPECTED_ICDAR_DIRS if not (icdar_root / name).exists()]
    for name in missing_icdar:
        problems.append(f"Missing ICDAR2015 directory: {icdar_root / name}")

    return {
        "ok": not problems,
        "root": str(repo_root()),
        "data_root": str(data_root()),
        "synth_root": str(synth_root),
        "synth_gt": str(synth_gt),
        "icdar_root": str(icdar_root),
        "problems": problems,
    }


def ensure_repo_data_dirs() -> None:
    for path in (
        data_root(),
        data_root() / "raw",
        data_root() / "external",
        data_root() / "manifests",
        synthtext_root().parent,
        icdar2013_root(),
        icdar2015_root(),
        icdar2017_mlt_root(),
        msra_td500_root(),
        totaltext_root(),
        ctw1500_root(),
        ddi100_root(),
    ):
        path.mkdir(parents=True, exist_ok=True)


def import_tree(src: Path, dest: Path) -> str:
    if dest.exists():
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        else:
            shutil.rmtree(dest)
    shutil.copytree(src, dest, symlinks=True)
    return str(dest)
