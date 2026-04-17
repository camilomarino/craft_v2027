from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .paths import training_root


@dataclass(frozen=True)
class StageSpec:
    name: str
    runner: str
    config: str
    description: str = ""
    cuda_visible_devices: str | None = None


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    description: str
    train_stages: tuple[StageSpec, ...]
    eval_stage: StageSpec | None
    train_datasets: tuple[str, ...]
    eval_datasets: tuple[str, ...]


def experiments_dir() -> Path:
    return training_root() / "config" / "experiments"


def _load_stage(raw: dict[str, object]) -> StageSpec:
    return StageSpec(
        name=str(raw["name"]),
        runner=str(raw["runner"]),
        config=str(raw["config"]),
        description=str(raw.get("description", "")),
        cuda_visible_devices=(
            str(raw["cuda_visible_devices"]) if raw.get("cuda_visible_devices") is not None else None
        ),
    )


def load_experiment(name: str) -> ExperimentSpec:
    path = experiments_dir() / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(list_experiment_names())
        raise ValueError(f"Unknown experiment '{name}'. Known experiments: {known}")

    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    train_stages = tuple(_load_stage(stage) for stage in raw.get("train_stages", []))
    eval_stage = _load_stage(raw["eval_stage"]) if raw.get("eval_stage") else None

    return ExperimentSpec(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        train_stages=train_stages,
        eval_stage=eval_stage,
        train_datasets=tuple(str(item) for item in raw.get("train_datasets", [])),
        eval_datasets=tuple(str(item) for item in raw.get("eval_datasets", [])),
    )


def list_experiment_names() -> list[str]:
    return sorted(path.stem for path in experiments_dir().glob("*.yaml"))


def list_experiments() -> list[ExperimentSpec]:
    return [load_experiment(name) for name in list_experiment_names()]
