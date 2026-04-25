from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .interfaces import DetectionTarget, ModelBatch


@dataclass
class ExponentialMovingAverage:
    decay: float

    def __post_init__(self) -> None:
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] | None = None

    def initialize(self, model: torch.nn.Module) -> None:
        self.shadow = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }

    def update(self, model: torch.nn.Module) -> None:
        if not self.shadow:
            self.initialize(model)
            return

        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                if name not in self.shadow:
                    self.shadow[name] = tensor.detach().clone()
                    continue
                if not torch.is_floating_point(self.shadow[name]):
                    self.shadow[name] = tensor.detach().clone()
                    continue
                self.shadow[name].mul_(self.decay).add_(
                    tensor.detach(), alpha=1.0 - self.decay
                )

    def store(self, model: torch.nn.Module) -> None:
        self.backup = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }

    def copy_to(self, model: torch.nn.Module) -> None:
        if not self.shadow:
            return
        model.load_state_dict(self.shadow, strict=False)

    def restore(self, model: torch.nn.Module) -> None:
        if self.backup is None:
            return
        model.load_state_dict(self.backup, strict=False)
        self.backup = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {name: tensor.clone() for name, tensor in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = {name: tensor.clone() for name, tensor in state["shadow"].items()}


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(int(warmup_steps), 0)
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)

        if total_steps <= warmup_steps:
            return 1.0

        progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_legacy_step_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    milestones: list[int] | tuple[int, ...],
    gamma: float = 0.2,
) -> torch.optim.lr_scheduler.LambdaLR:
    resolved_milestones = sorted(int(step) for step in milestones)
    gamma = float(gamma)

    def lr_lambda(step: int) -> float:
        passed = sum(1 for milestone in resolved_milestones if int(step) >= milestone)
        return gamma**passed

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_training_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Any,
) -> torch.optim.lr_scheduler.LambdaLR:
    train_cfg = getattr(config, "train", config)
    scheduler_name = str(train_cfg.get("scheduler", "warmup_cosine"))
    if scheduler_name == "warmup_cosine":
        return build_warmup_cosine_scheduler(
            optimizer,
            total_steps=int(train_cfg.max_steps),
            warmup_steps=int(train_cfg.warmup_steps),
            min_lr_ratio=float(train_cfg.min_lr_ratio),
        )
    if scheduler_name == "legacy_step_decay":
        milestones = train_cfg.get("lr_decay_steps")
        if milestones is None:
            lr_decay = train_cfg.get("lr_decay")
            if lr_decay is None:
                milestones = []
            else:
                milestones = [int(lr_decay), int(lr_decay) * 2]
        return build_legacy_step_scheduler(
            optimizer,
            milestones=list(milestones),
            gamma=float(train_cfg.get("lr_decay_gamma", train_cfg.get("gamma", 0.2))),
        )
    raise ValueError(f"Unknown scheduler: {scheduler_name}")


def move_batch_to_device(batch: ModelBatch, device: torch.device | str) -> ModelBatch:
    resolved = torch.device(device)

    targets: list[DetectionTarget] = []
    for target in batch.targets:
        targets.append(
            DetectionTarget(
                geometry={
                    key: value.to(resolved) for key, value in target.geometry.items()
                },
                labels={
                    key: value.to(resolved) for key, value in target.labels.items()
                },
                masks={key: value.to(resolved) for key, value in target.masks.items()},
                metadata=copy.deepcopy(target.metadata),
            )
        )

    return ModelBatch(
        images=batch.images.to(resolved),
        targets=targets,
        metadata=copy.deepcopy(batch.metadata),
    )


def set_global_seed(
    seed: int | None,
    *,
    deterministic: bool = False,
    deterministic_warn_only: bool = False,
    cudnn_benchmark: bool = False,
) -> dict[str, Any]:
    resolved_seed = None if seed is None else int(seed)
    if resolved_seed is not None:
        random.seed(resolved_seed)
        try:
            import numpy as np
        except ImportError:
            np = None
        if np is not None:
            np.random.seed(resolved_seed)
        torch.manual_seed(resolved_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(resolved_seed)

    if bool(deterministic) and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(
            bool(deterministic),
            warn_only=bool(deterministic) and bool(deterministic_warn_only),
        )
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(deterministic)

    return {
        "seed": resolved_seed,
        "deterministic": bool(deterministic),
        "deterministic_warn_only": bool(deterministic_warn_only),
        "cudnn_benchmark": bool(cudnn_benchmark),
    }


def to_builtin_data(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin_data(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def infer_run_artifact_dir(config: Any) -> Path | None:
    candidate_keys = (
        "run_metadata_path",
        "config_snapshot_path",
        "history_path",
        "last_checkpoint_path",
        "best_checkpoint_path",
        "save_checkpoint_path",
    )
    train_cfg = getattr(config, "train", {})
    for key in candidate_keys:
        path = train_cfg.get(key)
        if path:
            return Path(path).expanduser().resolve().parent
    return None


def git_run_metadata(repo_root: str | Path | None = None) -> dict[str, Any]:
    cwd = Path(repo_root or Path.cwd()).resolve()

    def _read(args: list[str]) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip() or None

    return {
        "commit": _read(["rev-parse", "HEAD"]),
        "short_commit": _read(["rev-parse", "--short", "HEAD"]),
        "branch": _read(["rev-parse", "--abbrev-ref", "HEAD"]),
        "is_dirty": bool(_read(["status", "--short"])),
    }


def environment_run_metadata() -> dict[str, Any]:
    cuda_device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "pid": os.getpid(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(cuda_device_count),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_version": torch.backends.cudnn.version(),
    }


def write_json_artifact(
    path: str | Path | None, payload: dict[str, Any] | list[Any]
) -> None:
    if not path:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(to_builtin_data(payload), handle, indent=2, sort_keys=True)


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
