from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def data_root() -> Path:
    return repo_root() / "data"


def training_root() -> Path:
    return repo_root() / "training" / "phase6"


def craft_root() -> Path:
    return repo_root() / "training" / "craft"


def synthtext_root() -> Path:
    return data_root() / "raw" / "synthtext" / "SynthText"


def icdar2015_root() -> Path:
    return data_root() / "raw" / "icdar2015"


def ddi100_root() -> Path:
    return data_root() / "raw" / "ddi100"


def path_vars() -> dict[str, str]:
    return {
        "REPO_ROOT": str(repo_root()),
        "DATA_ROOT": str(data_root()),
        "TRAINING_ROOT": str(training_root()),
        "CRAFT_ROOT": str(craft_root()),
        "SYNTHTEXT_ROOT": str(synthtext_root()),
        "ICDAR2015_ROOT": str(icdar2015_root()),
        "DDI100_ROOT": str(ddi100_root()),
    }


def expand_path_vars(value: str) -> str:
    expanded = value
    for key, path in path_vars().items():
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
