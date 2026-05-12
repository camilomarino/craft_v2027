from __future__ import annotations

import itertools
import json
import math
import random
import time
import warnings
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from training.common import (
    ExponentialMovingAverage,
    build_training_scheduler,
    environment_run_metadata,
    evaluate_samples,
    evaluator_for_dataset,
    git_run_metadata,
    infer_run_artifact_dir,
    move_batch_to_device,
    set_global_seed,
    timestamp_utc,
    to_builtin_data,
    write_json_artifact,
)
from training.common.checkpoints import checkpoint_step, load_checkpoint
from training.common.interfaces import (
    DetectionTarget,
    DetectorModel,
    ModelBatch,
    TrainerRunner,
)
from training.craft.loss.mseloss import Maploss_v2, Maploss_v3, Maploss_v4
from training.craft.src.craftlab.models.craft_base import CraftBaseModel
from training.phase3.datasets import DATASET_ADAPTERS
from training.phase3.datasets.adapters import (
    build_dense_heatmap_batch,
    build_synthtext_train_dataset,
    build_word_crop_train_dataset,
    resolve_mixed_synthtext_data,
)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        value = config.get(key)
        return default if value is None else value
    return getattr(config, key, default)


def _configure_dataloader_worker(_worker_id: int) -> None:
    # Keep CPU-side libraries from multiplying threads across workers.
    torch.set_num_threads(1)
    try:
        import cv2

        cv2.setNumThreads(0)
        if hasattr(cv2, "ocl"):
            cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass


@dataclass
class ValidationRecord:
    kind: str
    step: int
    precision: float
    recall: float
    hmean: float
    learning_rate: float


@dataclass
class TrainLoopState:
    step: int = 0
    best_metric: float | None = None
    best_metric_name: str = "hmean"
    no_improve_evals: int = 0
    full_eval_count: int = 0
    stopped_early: bool = False
    stop_reason: str | None = None
    history: list[ValidationRecord] = field(default_factory=list)


class Phase3CraftRunner(TrainerRunner):
    runner_name = "phase3_craft"

    def _infinite_batches(self, loader: DataLoader):
        while True:
            for batch in loader:
                yield batch

    def _use_ema(self, config: Any) -> bool:
        if config.train.get("use_ema") is not None:
            return bool(config.train.get("use_ema"))
        return config.train.get("ema_decay") is not None

    def _resolve_device(self, configured_device: str | None) -> torch.device:
        if not configured_device:
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        requested = torch.device(configured_device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return requested

    def _artifact_path(
        self,
        config: Any,
        key: str,
        *,
        default_name: str,
    ) -> str | None:
        explicit_path = config.train.get(key)
        if explicit_path:
            return str(explicit_path)
        artifact_dir = infer_run_artifact_dir(config)
        if artifact_dir is None:
            return None
        return str(artifact_dir / default_name)

    def _log_path(self, config: Any) -> str | None:
        return self._artifact_path(
            config,
            "log_path",
            default_name="train.log",
        )

    def _log_event(self, config: Any, message: str) -> None:
        timestamp = timestamp_utc()
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        log_path = self._log_path(config)
        if not log_path:
            return
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")

    def _format_duration(self, total_seconds: float | None) -> str:
        if total_seconds is None or not math.isfinite(total_seconds):
            return "unknown"
        total_seconds = max(int(total_seconds), 0)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
        return f"{minutes:d}m{seconds:02d}s"

    def _step_checkpoint_path(self, path: str | None, step: int) -> str | None:
        if not path:
            return None
        resolved = Path(path)
        suffix = resolved.suffix or ".pth"
        stem = resolved.stem
        if f"step{step}" in stem:
            return str(resolved)
        return str(resolved.with_name(f"{stem}_step{step}{suffix}"))

    def _keep_all_step_checkpoints(self, config: Any) -> bool:
        return bool(config.train.get("keep_step_checkpoints", False))

    def _should_write_step_checkpoint(self, config: Any, *, label: str) -> bool:
        if self._keep_all_step_checkpoints(config):
            return True
        return label == "best"

    def _prune_step_checkpoints(
        self,
        path: str | None,
        *,
        keep_paths: set[str] | None = None,
    ) -> None:
        if not path:
            return
        resolved = Path(path)
        suffix = resolved.suffix or ".pth"
        pattern = f"{resolved.stem}_step*{suffix}"
        keep_resolved = {str(Path(item).resolve()) for item in (keep_paths or set())}
        for candidate in resolved.parent.glob(pattern):
            if str(candidate.resolve()) in keep_resolved:
                continue
            try:
                candidate.unlink()
            except FileNotFoundError:
                continue

    def _write_run_artifacts(
        self,
        config: Any,
        *,
        model: DetectorModel,
        state: TrainLoopState,
        status: str,
        result: dict[str, Any] | None = None,
    ) -> None:
        metadata_path = self._artifact_path(
            config,
            "run_metadata_path",
            default_name="run_metadata.json",
        )
        config_snapshot_path = self._artifact_path(
            config,
            "config_snapshot_path",
            default_name="config_snapshot.json",
        )
        if metadata_path is None and config_snapshot_path is None:
            return

        run_mode = "fresh"
        if config.train.get("resume_checkpoint"):
            run_mode = "resume"
        elif config.train.get("init_checkpoint_path"):
            run_mode = "init"

        metadata = {
            "runner_name": self.runner_name,
            "model_name": getattr(model, "model_name", model.__class__.__name__),
            "status": status,
            "timestamp_utc": timestamp_utc(),
            "run_mode": run_mode,
            "git": git_run_metadata(),
            "environment": environment_run_metadata(),
            "reproducibility": {
                "seed": config.train.get("seed"),
                "deterministic": bool(config.train.get("deterministic", False)),
                "cudnn_benchmark": bool(config.train.get("cudnn_benchmark", False)),
            },
            "checkpoints": {
                "init_checkpoint_path": config.train.get("init_checkpoint_path"),
                "resume_checkpoint": config.train.get("resume_checkpoint"),
                "teacher_checkpoint_path": self._teacher_checkpoint_path(config),
                "last_checkpoint_path": config.train.get("last_checkpoint_path"),
                "best_checkpoint_path": config.train.get("best_checkpoint_path"),
            },
            "state": {
                "step": state.step,
                "best_metric": state.best_metric,
                "best_metric_name": state.best_metric_name,
                "full_eval_count": state.full_eval_count,
                "no_improve_evals": state.no_improve_evals,
                "stopped_early": state.stopped_early,
                "stop_reason": state.stop_reason,
            },
            "result": result,
        }
        write_json_artifact(metadata_path, metadata)
        write_json_artifact(config_snapshot_path, to_builtin_data(dict(config)))

    def _build_criterion(self, config: Any) -> torch.nn.Module:
        if config.train.criterion == "maploss_v2":
            return Maploss_v2()
        if config.train.criterion == "maploss_v3":
            return Maploss_v3()
        if config.train.criterion == "maploss_v4":
            loss_cfg = getattr(config.train, "loss", {})
            return Maploss_v4(
                loss_type=loss_cfg.get("loss_type", "mse_smooth_l1"),
                char_weight=float(loss_cfg.get("char_weight", 1.0)),
                affinity_weight=float(loss_cfg.get("affinity_weight", 1.0)),
                smooth_l1_beta=float(loss_cfg.get("smooth_l1_beta", 0.1)),
                mse_weight=float(loss_cfg.get("mse_weight", 0.5)),
                smooth_l1_weight=float(loss_cfg.get("smooth_l1_weight", 0.5)),
            )
        raise ValueError(f"Unknown criterion: {config.train.criterion}")

    def _build_adapter(self, dataset_name: str):
        try:
            return DATASET_ADAPTERS[dataset_name]()
        except KeyError as exc:
            known = ", ".join(sorted(DATASET_ADAPTERS))
            raise ValueError(
                f"Unknown phase-2 dataset '{dataset_name}'. Known datasets: {known}"
            ) from exc

    def _teacher_checkpoint_path(self, config: Any) -> str | None:
        if config.train.get("teacher_checkpoint_path"):
            return str(config.train.teacher_checkpoint_path)
        return None

    def _maybe_load_init_checkpoint(
        self,
        model: DetectorModel,
        config: Any,
        device: torch.device,
    ) -> str | None:
        init_checkpoint = config.train.get("init_checkpoint_path")
        if not init_checkpoint:
            return None

        model.load_from_checkpoint(
            init_checkpoint,
            map_location=device,
            strict=bool(config.train.get("strict_init_checkpoint_load", True)),
        )
        return str(init_checkpoint)

    def _build_teacher(
        self,
        config: Any,
        device: torch.device,
        model: DetectorModel,
        ema: ExponentialMovingAverage | None = None,
    ) -> torch.nn.Module | None:
        if bool(config.train.get("refresh_teacher_from_student", True)):
            if ema is None or not ema.shadow:
                raise ValueError(
                    "ICDAR self-refresh pseudo-labeling requires initialized EMA. "
                    "Set use_ema=true/ema_decay or disable refresh_teacher_from_student."
                )
            teacher = deepcopy(model)
            teacher.to(device)
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            teacher.load_state_dict(ema.shadow, strict=True)
            return teacher

        teacher_checkpoint = self._teacher_checkpoint_path(config)
        if not teacher_checkpoint:
            return None

        teacher = CraftBaseModel(pretrained=False, amp=bool(config.train.amp))
        teacher.load_from_checkpoint(
            teacher_checkpoint,
            map_location=device,
        )
        teacher.to(device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        return teacher

    def _refresh_teacher(
        self,
        teacher: torch.nn.Module | None,
        model: DetectorModel,
        ema: ExponentialMovingAverage | None,
        *,
        dataset: Any | None,
        device: torch.device,
        config: Any,
        block_until_ready: bool = False,
    ) -> bool:
        if teacher is None:
            return False
        refresh_from_student = bool(config.train.get("refresh_teacher_from_student", True))
        if refresh_from_student:
            if ema is None or not ema.shadow:
                raise ValueError(
                    "ICDAR self-refresh pseudo-labeling requires initialized EMA. "
                    "Set use_ema=true/ema_decay or disable refresh_teacher_from_student."
                )
            teacher.load_state_dict(ema.shadow, strict=True)
        teacher.to(device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        if dataset is not None:
            if hasattr(dataset, "synchronize_teacher"):
                message = dataset.synchronize_teacher(
                    teacher,
                    device,
                    wait=block_until_ready,
                )
                if message:
                    self._log_event(config, message)
            elif hasattr(dataset, "update_model"):
                dataset.update_model(teacher)
                if hasattr(dataset, "update_device"):
                    dataset.update_device(device.index if device.index is not None else 0)
        return True

    def _train_loader_num_workers(self, config: Any) -> int:
        return int(config.train.get("real_num_workers", config.train.num_workers))

    def _synth_loader_num_workers(self, config: Any) -> int:
        return int(config.train.get("synth_num_workers", config.train.num_workers))

    def _word_crop_config(self, config: Any) -> Any | None:
        word_crops = config.train.get("word_crops")
        if not word_crops or not bool(_cfg_get(word_crops, "enabled", False)):
            return None
        return word_crops

    def _word_crop_step_probability(self, config: Any) -> float:
        word_crops = self._word_crop_config(config)
        if word_crops is None:
            return 0.0
        probability = float(_cfg_get(word_crops, "step_probability", 0.20))
        return max(0.0, min(probability, 1.0))

    def _word_crop_loader_num_workers(self, config: Any) -> int:
        word_crops = self._word_crop_config(config)
        if word_crops is None:
            return 0
        default_workers = int(config.train.get("synth_num_workers", config.train.num_workers))
        return int(_cfg_get(word_crops, "num_workers", default_workers))

    def _word_crop_batch_size(
        self,
        config: Any,
        *,
        primary_batch_size: int,
        synth_batch_size: int,
    ) -> int:
        word_crops = self._word_crop_config(config)
        if word_crops is None:
            return 0
        explicit = _cfg_get(word_crops, "batch_size", None)
        if explicit is not None:
            return max(int(explicit), 0)
        fraction = float(_cfg_get(word_crops, "batch_size_fraction", 0.20))
        if fraction <= 0.0:
            return 0
        total_supervised = max(int(primary_batch_size) + int(synth_batch_size), 1)
        batch_size = int(round(total_supervised * fraction))
        min_batch_size = int(_cfg_get(word_crops, "min_batch_size", 1))
        max_batch_size = _cfg_get(word_crops, "max_batch_size", None)
        batch_size = max(batch_size, min_batch_size)
        if max_batch_size is not None:
            batch_size = min(batch_size, int(max_batch_size))
        return max(batch_size, 0)

    def _primary_loader_batch_size(self, config: Any) -> int:
        if str(config.data.dataset_name) == "icdar2015":
            return int(config.train.get("real_batch_size", config.train.batch_size))
        return int(config.train.batch_size)

    def _mixed_synth_batch_size(self, config: Any) -> int:
        if str(config.data.dataset_name) != "icdar2015" or not bool(
            config.data.get("use_synthtext", False)
        ):
            return 0
        explicit = config.train.get("synth_batch_size")
        if explicit is not None:
            return int(explicit)
        synth_ratio = max(int(config.data.get("synth_ratio", 1)), 1)
        return max(1, int(config.train.batch_size) // synth_ratio)

    def _make_loader(self, adapter: Any, config: Any) -> DataLoader:
        dataset = adapter.build_train_dataset(config)
        loader_kwargs = {
            "batch_size": self._primary_loader_batch_size(config),
            "shuffle": bool(config.train.get("shuffle", True)),
            "num_workers": self._train_loader_num_workers(config),
            "pin_memory": bool(config.train.get("pin_memory", False)),
            "drop_last": bool(config.train.get("drop_last", False)),
            "collate_fn": adapter.collate_batch,
        }
        if loader_kwargs["num_workers"] > 0:
            if "prefetch_factor" in config.train:
                loader_kwargs["prefetch_factor"] = int(config.train.prefetch_factor)
            if "persistent_workers" in config.train:
                loader_kwargs["persistent_workers"] = bool(
                    config.train.persistent_workers
                )
            loader_kwargs["worker_init_fn"] = _configure_dataloader_worker
        return DataLoader(
            dataset,
            **loader_kwargs,
        )

    def _make_mixed_synth_loader(self, config: Any) -> DataLoader | None:
        synth_data = resolve_mixed_synthtext_data(config)
        if synth_data is None:
            return None

        synth_dataset = build_synthtext_train_dataset(config, data=synth_data)
        synth_batch_size = self._mixed_synth_batch_size(config)
        if synth_batch_size <= 0:
            return None
        loader_kwargs = {
            "batch_size": synth_batch_size,
            "shuffle": bool(config.train.get("shuffle", True)),
            "num_workers": self._synth_loader_num_workers(config),
            "pin_memory": bool(config.train.get("pin_memory", False)),
            "drop_last": True,
            "collate_fn": build_dense_heatmap_batch,
        }
        if loader_kwargs["num_workers"] > 0:
            if "prefetch_factor" in config.train:
                loader_kwargs["prefetch_factor"] = int(config.train.prefetch_factor)
            if "persistent_workers" in config.train:
                loader_kwargs["persistent_workers"] = bool(
                    config.train.persistent_workers
                )
            loader_kwargs["worker_init_fn"] = _configure_dataloader_worker
        return DataLoader(
            synth_dataset,
            **loader_kwargs,
        )

    def _make_word_crop_loader(
        self,
        config: Any,
        *,
        primary_batch_size: int,
        synth_batch_size: int,
    ) -> DataLoader | None:
        word_crop_batch_size = self._word_crop_batch_size(
            config,
            primary_batch_size=primary_batch_size,
            synth_batch_size=synth_batch_size,
        )
        if word_crop_batch_size <= 0:
            return None
        dataset = build_word_crop_train_dataset(config)
        if dataset is None:
            return None
        num_workers = self._word_crop_loader_num_workers(config)
        loader_kwargs = {
            "batch_size": word_crop_batch_size,
            "shuffle": True,
            "num_workers": num_workers,
            "pin_memory": bool(config.train.get("pin_memory", False)),
            "drop_last": True,
            "collate_fn": build_dense_heatmap_batch,
        }
        if loader_kwargs["num_workers"] > 0:
            if "prefetch_factor" in config.train:
                loader_kwargs["prefetch_factor"] = int(config.train.prefetch_factor)
            if "persistent_workers" in config.train:
                loader_kwargs["persistent_workers"] = bool(
                    config.train.persistent_workers
                )
            loader_kwargs["worker_init_fn"] = _configure_dataloader_worker
        return DataLoader(dataset, **loader_kwargs)

    def _multiscale_config(self, config: Any) -> Any | None:
        multiscale = config.train.get("multiscale")
        if not multiscale or not bool(_cfg_get(multiscale, "enabled", False)):
            return None
        sizes = _cfg_get(multiscale, "sizes", [])
        if not sizes:
            raise ValueError("train.multiscale.enabled=true requires non-empty sizes.")
        return multiscale

    def _scaled_batch_size(
        self,
        *,
        base_batch_size: int,
        base_output_size: int,
        output_size: int,
        explicit: Any = None,
        policy: str = "constant_pixels",
        allow_zero: bool = False,
    ) -> int:
        if explicit is not None:
            minimum = 0 if allow_zero else 1
            return max(int(explicit), minimum)
        base_batch_size = max(int(base_batch_size), 1)
        base_output_size = max(int(base_output_size), 1)
        output_size = max(int(output_size), 1)
        if policy == "constant_pixels":
            scaled = base_batch_size * (float(base_output_size) / float(output_size)) ** 2
            return max(int(round(scaled)), 1)
        if policy in {"constant_batch", "fixed"}:
            return base_batch_size
        raise ValueError(f"Unknown multiscale batch_size_policy: {policy}")

    def _multiscale_specs(
        self,
        config: Any,
        *,
        primary_batch_size: int,
        synth_batch_size: int,
    ) -> list[dict[str, Any]]:
        multiscale = self._multiscale_config(config)
        if multiscale is None:
            return [
                {
                    "output_size": int(config.data.output_size),
                    "weight": 1.0,
                    "batch_size": int(primary_batch_size),
                    "synth_batch_size": int(synth_batch_size),
                }
            ]

        base_output_size = int(
            _cfg_get(multiscale, "base_output_size", int(config.data.output_size))
        )
        policy = str(_cfg_get(multiscale, "batch_size_policy", "constant_pixels"))
        specs: list[dict[str, Any]] = []
        for raw_entry in _cfg_get(multiscale, "sizes", []):
            if isinstance(raw_entry, int):
                entry = {"output_size": int(raw_entry)}
            else:
                entry = dict(raw_entry)
            output_size = int(entry["output_size"])
            spec = {
                "output_size": output_size,
                "weight": float(entry.get("weight", 1.0)),
                "batch_size": self._scaled_batch_size(
                    base_batch_size=primary_batch_size,
                    base_output_size=base_output_size,
                    output_size=output_size,
                    explicit=entry.get("batch_size"),
                    policy=policy,
                ),
                "synth_batch_size": self._scaled_batch_size(
                    base_batch_size=max(int(synth_batch_size), 1),
                    base_output_size=base_output_size,
                    output_size=output_size,
                    explicit=entry.get("synth_batch_size"),
                    policy=policy,
                    allow_zero=True,
                )
                if synth_batch_size > 0
                else 0,
            }
            specs.append(spec)
        if not specs:
            raise ValueError("Resolved multiscale spec list is empty.")
        if sum(max(float(spec["weight"]), 0.0) for spec in specs) <= 0.0:
            raise ValueError("At least one multiscale size must have positive weight.")
        return specs

    def _config_for_scale(
        self,
        config: Any,
        spec: dict[str, Any],
        *,
        dataset_name: str,
    ) -> Any:
        scaled = deepcopy(config)
        output_size = int(spec["output_size"])
        scaled["data"]["output_size"] = output_size
        if "synthtext" in scaled["data"]:
            scaled["data"]["synthtext"]["output_size"] = output_size
        if dataset_name == "icdar2015":
            scaled["train"]["real_batch_size"] = int(spec["batch_size"])
        scaled["train"]["batch_size"] = int(spec["batch_size"])
        scaled["train"]["synth_batch_size"] = int(spec.get("synth_batch_size", 0))
        return scaled

    def _make_loader_groups(
        self,
        adapter: Any,
        config: Any,
        *,
        dataset_name: str,
    ) -> list[dict[str, Any]]:
        primary_batch_size = self._primary_loader_batch_size(config)
        mixed_synth_batch_size = self._mixed_synth_batch_size(config)
        specs = self._multiscale_specs(
            config,
            primary_batch_size=primary_batch_size,
            synth_batch_size=mixed_synth_batch_size,
        )
        groups = []
        for spec in specs:
            scale_config = self._config_for_scale(
                config,
                spec,
                dataset_name=dataset_name,
            )
            loader = self._make_loader(adapter, scale_config)
            synth_loader = None
            if dataset_name == "icdar2015":
                synth_loader = self._make_mixed_synth_loader(scale_config)
            groups.append(
                {
                    "output_size": int(spec["output_size"]),
                    "weight": float(spec["weight"]),
                    "batch_size": int(spec["batch_size"]),
                    "synth_batch_size": int(spec.get("synth_batch_size", 0)),
                    "config": scale_config,
                    "loader": loader,
                    "iterator": self._infinite_batches(loader),
                    "synth_loader": synth_loader,
                    "synth_iterator": (
                        self._infinite_batches(synth_loader)
                        if synth_loader is not None
                        else None
                    ),
                }
            )
        return groups

    def _select_loader_group(self, groups: list[dict[str, Any]]) -> dict[str, Any]:
        if len(groups) == 1:
            return groups[0]
        weights = [max(float(group["weight"]), 0.0) for group in groups]
        return random.choices(groups, weights=weights, k=1)[0]

    def _format_multiscale_specs(self, groups: list[dict[str, Any]]) -> str:
        if len(groups) == 1:
            return ""
        parts = []
        for group in groups:
            parts.append(
                f"{int(group['output_size'])}:"
                f"bs{int(group['batch_size'])}"
                f"/synth{int(group.get('synth_batch_size', 0))}"
                f"/w{float(group['weight']):g}"
            )
        return " multiscale=" + ",".join(parts)

    def _close_dataset(self, dataset: Any | None) -> None:
        if dataset is None:
            return
        target = getattr(dataset, "legacy_dataset", dataset)
        if hasattr(target, "close"):
            target.close()

    def _cache_metrics(self, dataset: Any | None) -> dict[str, Any] | None:
        if dataset is None:
            return None
        target = getattr(dataset, "legacy_dataset", dataset)
        metrics_fn = getattr(target, "cache_metrics", None)
        if not callable(metrics_fn):
            return None
        try:
            return metrics_fn()
        except Exception:
            return None

    def _format_cache_metrics(self, metrics: dict[str, Any] | None) -> str:
        if not metrics:
            return ""
        return (
            f" cache_hits={int(metrics.get('hits', 0))}"
            f" cache_misses={int(metrics.get('misses', 0))}"
            f" cache_version={int(metrics.get('last_refresh_version', 0))}"
            f" cache_active_version={int(metrics.get('active_refresh_version', 0))}"
            f" cache_cursor={int(metrics.get('cursor', 0))}"
            f" cache_last_index={int(metrics.get('last_refreshed_index', -1))}"
            f" cache_known={int(metrics.get('known_entries', 0))}"
            f" cache_mean_age={float(metrics.get('mean_version_age', 0.0)):.2f}"
            f" cache_refreshed={int(metrics.get('refreshed_entries', 0))}"
            f" cache_rate={float(metrics.get('refreshed_entries_per_minute', 0.0)):.2f}/min"
            f" cache_conf_mean={float(metrics.get('confidence_mean', 0.0)):.3f}"
            f" cache_fallback_frac={float(metrics.get('fallback_fraction', 0.0)):.3f}"
        )

    def _control_interval(self, config: Any) -> int:
        return int(config.train.get("control_interval", 0) or 0)

    def _save_interval(self, config: Any) -> int:
        control_interval = self._control_interval(config)
        if control_interval > 0:
            return control_interval
        return int(config.train.get("save_every_n_steps", 0))

    def _full_eval_interval(self, config: Any) -> int:
        control_interval = self._control_interval(config)
        if control_interval > 0:
            return control_interval
        return int(getattr(config.eval.full, "interval", 0))

    def _teacher_update_policy(self, config: Any) -> str:
        return str(config.train.get("teacher_update_policy", "interval"))

    def _batch_metrics(self, batch: ModelBatch) -> dict[str, Any]:
        if not batch.targets:
            return {}
        target = batch.targets[0]
        char = target.labels.get("char_heatmap")
        if char is None:
            return {}
        flat = char.detach().float().view(char.shape[0], -1)
        empty_fraction = float((flat.max(dim=1).values <= 0).float().mean())
        char_max_mean = float(flat.max(dim=1).values.mean())
        source_counts = target.metadata.get("source_dataset_counts", {})
        if not source_counts:
            source_counts = Counter(
                str(item.get("dataset_name", "unknown")) for item in batch.metadata
            )
        output_size_counts = target.metadata.get("output_size_counts", {})
        if not output_size_counts:
            output_size_counts = Counter(
                int(item.get("output_size", 0)) for item in batch.metadata
            )
        return {
            "empty_target_fraction": empty_fraction,
            "target_char_max_mean": char_max_mean,
            "source_dataset_counts": dict(source_counts),
            "output_size_counts": dict(output_size_counts),
        }

    def _format_batch_metrics(self, metrics: dict[str, Any] | None) -> str:
        if not metrics:
            return ""
        source_counts = metrics.get("source_dataset_counts") or {}
        source_mix = ",".join(
            f"{key}:{int(value)}" for key, value in sorted(source_counts.items())
        )
        output_size_counts = metrics.get("output_size_counts") or {}
        output_size_mix = ",".join(
            f"{key}:{int(value)}" for key, value in sorted(output_size_counts.items())
        )
        return (
            f" batch_empty={float(metrics.get('empty_target_fraction', 0.0)):.3f}"
            f" target_char_max_mean={float(metrics.get('target_char_max_mean', 0.0)):.3f}"
            f" source_mix={source_mix or 'unknown'}"
            f" output_size_mix={output_size_mix or 'unknown'}"
        )

    def _format_word_crop_metrics(
        self,
        metrics: dict[str, Any] | None,
        maploss: float | None,
    ) -> str:
        if not metrics:
            return ""
        source_counts = metrics.get("source_dataset_counts") or {}
        source_mix = ",".join(
            f"{key}:{int(value)}" for key, value in sorted(source_counts.items())
        )
        loss_text = "none" if maploss is None else f"{float(maploss):.6f}"
        return (
            f" word_crop_maploss={loss_text}"
            f" word_source_mix={source_mix or 'unknown'}"
        )

    def _collapse_guard_stop_reason(
        self,
        metrics: dict[str, float],
        config: Any,
        previous_best: float | None,
    ) -> str | None:
        if not bool(config.train.get("collapse_guard_enabled", False)):
            return None
        hmean = float(metrics.get("hmean", 0.0))
        recall = float(metrics.get("recall", 0.0))
        zero_threshold = float(config.train.get("collapse_guard_zero_hmean", 0.0))
        if hmean <= zero_threshold:
            return f"collapse guard: hmean {hmean:.4f} <= {zero_threshold:.4f}"
        min_recall = config.train.get("collapse_guard_min_recall")
        if min_recall is not None and recall < float(min_recall):
            return (
                "collapse guard: recall "
                f"{recall:.4f} < {float(min_recall):.4f}"
            )
        max_drop = config.train.get("collapse_guard_max_hmean_drop")
        if previous_best is not None and max_drop is not None:
            floor = float(previous_best) - float(max_drop)
            if hmean < floor:
                return (
                    "collapse guard: hmean "
                    f"{hmean:.4f} < best_floor {floor:.4f}"
                )
        return None

    def _should_accept_teacher_update(
        self,
        metrics: dict[str, float],
        config: Any,
        previous_best: float | None,
        *,
        is_best: bool,
    ) -> bool:
        hmean = float(metrics.get("hmean", 0.0))
        recall = float(metrics.get("recall", 0.0))
        if hmean <= 0.0:
            return False
        min_recall = config.train.get("teacher_accept_min_recall")
        if min_recall is not None and recall < float(min_recall):
            return False
        if is_best or previous_best is None:
            return True
        max_drop = float(config.train.get("teacher_accept_max_hmean_drop", 0.0))
        return hmean >= float(previous_best) - max_drop

    def _merge_batches(self, *batches: ModelBatch) -> ModelBatch:
        valid_batches = [batch for batch in batches if batch is not None]
        if not valid_batches:
            raise ValueError("At least one batch is required to build a training step.")
        if len(valid_batches) == 1:
            return valid_batches[0]

        images = torch.cat([batch.images for batch in valid_batches], dim=0)
        geometry: dict[str, torch.Tensor] = {}
        labels: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        for key in valid_batches[0].targets[0].geometry:
            geometry[key] = torch.cat(
                [batch.targets[0].geometry[key] for batch in valid_batches], dim=0
            )
        for key in valid_batches[0].targets[0].labels:
            labels[key] = torch.cat(
                [batch.targets[0].labels[key] for batch in valid_batches], dim=0
            )
        for key in valid_batches[0].targets[0].masks:
            masks[key] = torch.cat(
                [batch.targets[0].masks[key] for batch in valid_batches], dim=0
            )
        metadata = list(
            itertools.chain.from_iterable(batch.metadata for batch in valid_batches)
        )
        source_dataset = [
            str(item.get("dataset_name", "unknown")) for item in metadata
        ]
        target_metadata = dict(valid_batches[0].targets[0].metadata)
        target_metadata["source_dataset"] = source_dataset
        target_metadata["source_dataset_counts"] = dict(Counter(source_dataset))

        return ModelBatch(
            images=images,
            targets=[
                DetectionTarget(
                    geometry=geometry,
                    labels=labels,
                    masks=masks,
                    metadata=target_metadata,
                )
            ],
            metadata=metadata,
        )

    def _parameter_groups(
        self, model: DetectorModel, config: Any
    ) -> list[dict[str, Any]]:
        custom_groups = getattr(model, "build_parameter_groups", None)
        if callable(custom_groups):
            groups = custom_groups(config)
            if groups:
                return groups

        if not hasattr(model, "named_backbone_parameters") or not hasattr(
            model, "named_head_parameters"
        ):
            return [
                {
                    "params": [
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ],
                    "lr": float(config.train.lr),
                    "weight_decay": float(config.train.weight_decay),
                }
            ]

        base_lr = float(config.train.lr)
        weight_decay = float(config.train.weight_decay)
        backbone_lr = base_lr * float(config.train.get("backbone_lr_scale", 1.0))
        head_lr = base_lr * float(config.train.get("head_lr_scale", 1.0))
        no_decay_on_bias_and_norm = bool(
            config.train.get("no_decay_on_bias_and_norm", True)
        )

        backbone_decay: list[torch.nn.Parameter] = []
        backbone_no_decay: list[torch.nn.Parameter] = []
        head_decay: list[torch.nn.Parameter] = []
        head_no_decay: list[torch.nn.Parameter] = []

        def route(
            named_parameters: Any,
            decay_bucket: list[torch.nn.Parameter],
            no_decay_bucket: list[torch.nn.Parameter],
        ) -> None:
            for name, parameter in named_parameters:
                if not parameter.requires_grad:
                    continue
                use_no_decay = False
                if no_decay_on_bias_and_norm:
                    if name.endswith(".bias") or parameter.ndim <= 1:
                        use_no_decay = True
                if use_no_decay:
                    no_decay_bucket.append(parameter)
                else:
                    decay_bucket.append(parameter)

        route(model.named_backbone_parameters(), backbone_decay, backbone_no_decay)
        route(model.named_head_parameters(), head_decay, head_no_decay)

        groups = []
        if backbone_decay:
            groups.append(
                {
                    "params": backbone_decay,
                    "lr": backbone_lr,
                    "weight_decay": weight_decay,
                }
            )
        if backbone_no_decay:
            groups.append(
                {
                    "params": backbone_no_decay,
                    "lr": backbone_lr,
                    "weight_decay": 0.0,
                }
            )
        if head_decay:
            groups.append(
                {
                    "params": head_decay,
                    "lr": head_lr,
                    "weight_decay": weight_decay,
                }
            )
        if head_no_decay:
            groups.append(
                {
                    "params": head_no_decay,
                    "lr": head_lr,
                    "weight_decay": 0.0,
                }
            )
        return groups

    def _desired_backbone_trainable(self, state: TrainLoopState, config: Any) -> bool:
        freeze_backbone = bool(config.train.get("freeze_backbone", False))
        freeze_steps = int(config.train.get("freeze_backbone_steps", 0))
        return not (freeze_backbone and state.step < freeze_steps)

    def _apply_backbone_freeze_policy(
        self,
        model: DetectorModel,
        config: Any,
        state: TrainLoopState,
        current_trainable: bool | None,
    ) -> bool | None:
        if not hasattr(model, "set_backbone_trainable"):
            return current_trainable
        desired_trainable = self._desired_backbone_trainable(state, config)
        if desired_trainable == current_trainable:
            return current_trainable
        model.set_backbone_trainable(desired_trainable)
        freeze_steps = int(config.train.get("freeze_backbone_steps", 0))
        if desired_trainable:
            message = (
                f"backbone_trainable=true step={state.step} "
                f"freeze_steps={freeze_steps}"
            )
        else:
            message = (
                f"backbone_trainable=false step={state.step} "
                f"freeze_steps={freeze_steps}"
            )
        self._log_event(config, message)
        return desired_trainable

    def _sanity_check_batch(self, batch: Any, config: Any) -> None:
        if not batch.targets:
            raise ValueError("Phase-3 training requires dense supervision targets.")
        target = batch.targets[0]
        char = target.labels["char_heatmap"]
        affinity = target.labels["affinity_heatmap"]
        mask = target.masks["confidence_mask"]
        if char.shape != affinity.shape or char.shape != mask.shape:
            raise ValueError("Dense train targets must share the same [B,H,W] shape.")
        empty_fraction = float(
            (char.max(dim=-1).values.max(dim=-1).values <= 0).float().mean()
        )
        max_empty_fraction = float(config.train.get("max_empty_target_fraction", 1.0))
        if empty_fraction > max_empty_fraction:
            raise ValueError(
                f"Empty target fraction {empty_fraction:.3f} exceeds configured limit "
                f"{max_empty_fraction:.3f}."
            )

    def _write_history(self, state: TrainLoopState, config: Any) -> None:
        history_path = config.train.get("history_path")
        if not history_path:
            return
        Path(history_path).parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as handle:
            json.dump([asdict(item) for item in state.history], handle, indent=2)

    def _save_runner_checkpoint(
        self,
        model: DetectorModel,
        path: str | None,
        *,
        config: Any,
        step: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        scaler: torch.cuda.amp.GradScaler,
        amp_enabled: bool,
        ema: ExponentialMovingAverage | None,
        state: TrainLoopState,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not path:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload_extra = {
            "ema_state": ema.state_dict() if ema is not None else None,
            "scheduler": scheduler.state_dict(),
            "best_metric": state.best_metric,
            "best_metric_name": state.best_metric_name,
            "no_improve_evals": state.no_improve_evals,
            "full_eval_count": state.full_eval_count,
            "stopped_early": state.stopped_early,
            "stop_reason": state.stop_reason,
            "history": [asdict(item) for item in state.history],
            "reproducibility": {
                "seed": config.train.get("seed"),
                "deterministic": bool(config.train.get("deterministic", False)),
                "cudnn_benchmark": bool(config.train.get("cudnn_benchmark", False)),
            },
            "git": git_run_metadata(),
        }
        if extra:
            payload_extra.update(extra)
        model.save_checkpoint(
            path,
            step=step,
            optimizer_state=optimizer.state_dict(),
            scaler_state=scaler.state_dict() if amp_enabled else None,
            extra=payload_extra,
        )

    def _save_checkpoint_bundle(
        self,
        model: DetectorModel,
        path: str | None,
        *,
        config: Any,
        step: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        scaler: torch.cuda.amp.GradScaler,
        amp_enabled: bool,
        ema: ExponentialMovingAverage | None,
        state: TrainLoopState,
        extra: dict[str, Any] | None = None,
        label: str,
    ) -> None:
        if not path:
            return
        self._save_runner_checkpoint(
            model,
            path,
            config=config,
            step=step,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            amp_enabled=amp_enabled,
            ema=ema,
            state=state,
            extra=extra,
        )
        step_path = None
        if self._should_write_step_checkpoint(config, label=label):
            step_path = self._step_checkpoint_path(path, step)
        if step_path is not None and step_path != path:
            self._save_runner_checkpoint(
                model,
                step_path,
                config=config,
                step=step,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                amp_enabled=amp_enabled,
                ema=ema,
                state=state,
                extra=extra,
            )
        if not self._keep_all_step_checkpoints(config):
            keep_paths = {step_path} if step_path else set()
            self._prune_step_checkpoints(path, keep_paths=keep_paths)
        self._log_event(
            config,
            f"checkpoint label={label} step={step} path={step_path or path}",
        )

    def _run_validation(
        self,
        kind: str,
        model: DetectorModel,
        ema: ExponentialMovingAverage | None,
        config: Any,
        device: torch.device,
        state: TrainLoopState,
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        adapter = self._build_adapter(str(config.eval.dataset_name))
        samples = adapter.build_eval_dataset(config)
        section = getattr(config.eval, kind)
        max_samples = int(section.get("max_samples", 0))
        if max_samples > 0:
            samples = samples[:max_samples]
        evaluator = evaluator_for_dataset(str(config.eval.dataset_name))
        model.eval()
        try:
            if ema is not None:
                ema.store(model)
                ema.copy_to(model)
            metrics = evaluate_samples(
                model,
                samples,
                device=device,
                canvas_size=int(config.eval.canvas_size),
                mag_ratio=float(config.eval.mag_ratio),
                evaluator=evaluator,
            )
        finally:
            if ema is not None:
                ema.restore(model)
            model.train()

        state.history.append(
            ValidationRecord(
                kind=kind,
                step=state.step,
                precision=float(metrics["precision"]),
                recall=float(metrics["recall"]),
                hmean=float(metrics["hmean"]),
                learning_rate=max(float(group["lr"]) for group in optimizer.param_groups),
            )
        )
        self._log_event(
            config,
            "eval "
            f"kind={kind} step={state.step} "
            f"precision={float(metrics['precision']):.4f} "
            f"recall={float(metrics['recall']):.4f} "
            f"hmean={float(metrics['hmean']):.4f}",
        )
        return metrics

    def _update_best_and_early_stop(
        self,
        state: TrainLoopState,
        metrics: dict[str, float],
        config: Any,
    ) -> bool:
        state.full_eval_count += 1
        metric_name = str(config.train.get("selection_metric", "hmean"))
        min_delta = float(config.train.get("min_delta", 0.0))
        candidate = float(metrics[metric_name])
        improved = (
            state.best_metric is None
            or candidate > float(state.best_metric) + min_delta
        )
        if improved:
            state.best_metric = candidate
            state.best_metric_name = metric_name
            state.no_improve_evals = 0
            return True

        state.no_improve_evals += 1
        if bool(config.train.get("early_stopping", False)):
            min_evals = int(config.train.get("min_evals_before_stop", 1))
            patience = int(config.train.get("patience", 0))
            if state.full_eval_count >= min_evals and state.no_improve_evals > patience:
                state.stopped_early = True
                state.stop_reason = f"no improvement in {metric_name} for {state.no_improve_evals} full evals"
        return False

    def fit(self, model: DetectorModel, config: Any) -> dict[str, Any]:
        device = self._resolve_device(config.train.device)
        state = TrainLoopState(
            best_metric_name=str(config.train.get("selection_metric", "hmean"))
        )
        set_global_seed(
            config.train.get("seed"),
            deterministic=bool(config.train.get("deterministic", False)),
            deterministic_warn_only=bool(
                config.train.get("deterministic_warn_only", False)
            ),
            cudnn_benchmark=bool(config.train.get("cudnn_benchmark", False)),
        )
        warnings.filterwarnings(
            "once",
            message=(
                ".*upsample_bilinear2d_backward_out_cuda does not have a "
                "deterministic implementation.*"
            ),
            category=UserWarning,
        )
        model.to(device)
        self._log_event(
            config,
            "starting run "
            f"dataset={config.data.dataset_name} device={device} "
            f"max_steps={int(config.train.max_steps)} "
            f"batch_size={int(config.train.batch_size)} "
            f"real_batch_size={self._primary_loader_batch_size(config)} "
            f"synth_batch_size={self._mixed_synth_batch_size(config)} "
            f"word_crop_batch_size={self._word_crop_batch_size(config, primary_batch_size=self._primary_loader_batch_size(config), synth_batch_size=self._mixed_synth_batch_size(config))} "
            f"word_crop_step_probability={self._word_crop_step_probability(config):g} "
            f"accumulation={max(int(config.train.gradient_accumulation_steps), 1)}",
        )
        self._write_run_artifacts(
            config,
            model=model,
            state=state,
            status="running",
            result=None,
        )
        try:
            dataset_name = str(config.data.dataset_name)
            adapter = self._build_adapter(dataset_name)
            if dataset_name == "icdar2015":
                refresh_from_student = bool(
                    config.train.get("refresh_teacher_from_student", True)
                )
                if refresh_from_student and not self._use_ema(config):
                    raise ValueError(
                        "ICDAR self-refresh pseudo-labeling requires EMA. "
                        "Set use_ema=true/ema_decay or disable refresh_teacher_from_student."
                    )
                if (
                    not refresh_from_student
                    and self._teacher_checkpoint_path(config) is None
                ):
                    raise ValueError(
                        "Phase-3 ICDAR2015 training requires a teacher checkpoint "
                        "or refresh_teacher_from_student=true because the legacy ICDAR "
                        "loader builds pseudo-character targets."
                    )
            loader_groups = self._make_loader_groups(
                adapter,
                config,
                dataset_name=dataset_name,
            )
            loader = loader_groups[0]["loader"]
            cache_metrics_dataset = loader.dataset
            synth_loader = loader_groups[0]["synth_loader"]
            word_loader = self._make_word_crop_loader(
                config,
                primary_batch_size=self._primary_loader_batch_size(config),
                synth_batch_size=self._mixed_synth_batch_size(config),
            )
            word_iterator = (
                self._infinite_batches(word_loader)
                if word_loader is not None
                else None
            )
            if len(loader_groups) > 1:
                self._log_event(
                    config,
                    "configured multiscale batches"
                    f"{self._format_multiscale_specs(loader_groups)}",
                )
            if word_loader is not None:
                self._log_event(
                    config,
                    "configured word-crop steps "
                    f"batch_size={self._word_crop_batch_size(config, primary_batch_size=self._primary_loader_batch_size(config), synth_batch_size=self._mixed_synth_batch_size(config))} "
                    f"step_probability={self._word_crop_step_probability(config):g}",
                )

            criterion = self._build_criterion(config)
            optimizer = torch.optim.AdamW(
                self._parameter_groups(model, config),
                lr=float(config.train.lr),
                weight_decay=float(config.train.weight_decay),
            )
            scheduler = build_training_scheduler(optimizer, config)
            amp_enabled = bool(config.train.amp) and device.type == "cuda"
            scaler_kwargs: dict[str, Any] = {"enabled": amp_enabled}
            if config.train.get("amp_init_scale") is not None:
                scaler_kwargs["init_scale"] = float(config.train.amp_init_scale)
            if config.train.get("amp_growth_interval") is not None:
                scaler_kwargs["growth_interval"] = int(config.train.amp_growth_interval)
            scaler = torch.cuda.amp.GradScaler(**scaler_kwargs)

            resume_checkpoint = config.train.get("resume_checkpoint")
            checkpoint_ema_state = None
            loaded_init_checkpoint = None
            if resume_checkpoint:
                checkpoint = load_checkpoint(resume_checkpoint, map_location=device)
                model.load_from_checkpoint(
                    resume_checkpoint,
                    map_location=device,
                    strict=bool(config.train.get("strict_checkpoint_load", True)),
                )
                if checkpoint.get("optimizer") is not None:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                if checkpoint.get("scaler") is not None and amp_enabled:
                    scaler.load_state_dict(checkpoint["scaler"])
                if checkpoint.get("scheduler") is not None:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                checkpoint_ema_state = checkpoint.get("ema_state")
                state.step = int(checkpoint_step(checkpoint) or 0)
                state.best_metric = checkpoint.get("best_metric")
                state.best_metric_name = str(
                    checkpoint.get("best_metric_name", state.best_metric_name)
                )
                state.no_improve_evals = int(checkpoint.get("no_improve_evals", 0))
                state.full_eval_count = int(checkpoint.get("full_eval_count", 0))
                state.stopped_early = bool(checkpoint.get("stopped_early", False))
                state.stop_reason = checkpoint.get("stop_reason")
                state.history = [
                    ValidationRecord(**record)
                    for record in checkpoint.get("history", [])
                ]
                if (
                    state.stopped_early
                    and not bool(config.train.get("early_stopping", False))
                    and (
                        state.stop_reason is None
                        or str(state.stop_reason).startswith("no improvement in ")
                    )
                ):
                    state.stopped_early = False
                    state.stop_reason = None
                    state.no_improve_evals = 0
                    self._log_event(
                        config,
                        "cleared checkpoint early-stop state because early_stopping=false",
                    )
                self._log_event(
                    config,
                    f"resumed checkpoint path={resume_checkpoint} step={state.step}",
                )
            else:
                loaded_init_checkpoint = self._maybe_load_init_checkpoint(
                    model,
                    config,
                    device,
                )
                if loaded_init_checkpoint is not None:
                    self._log_event(
                        config,
                        f"loaded init checkpoint path={loaded_init_checkpoint}",
                    )

            ema = None
            if self._use_ema(config):
                ema = ExponentialMovingAverage(decay=float(config.train.ema_decay))
                if checkpoint_ema_state is not None:
                    ema.load_state_dict(checkpoint_ema_state)
                    self._log_event(config, "ema restored source=checkpoint")
                else:
                    ema.initialize(model)
                    self._log_event(config, "ema initialized source=model")

            teacher = None
            if dataset_name == "icdar2015":
                teacher = self._build_teacher(config, device, model, ema)
            if dataset_name == "icdar2015" and teacher is None:
                raise ValueError(
                    "Phase-3 ICDAR2015 training requires a teacher checkpoint "
                    "or refresh_teacher_from_student=true because the legacy ICDAR "
                    "loader builds pseudo-character targets."
                )

            accumulation_steps = max(int(config.train.gradient_accumulation_steps), 1)
            log_every_n_steps = max(int(config.train.get("log_every_n_steps", 25)), 1)
            save_every_n_steps = self._save_interval(config)
            teacher_refresh_interval = int(
                config.train.get("teacher_refresh_interval", 0)
            )
            teacher_update_policy = self._teacher_update_policy(config)
            best_checkpoint_path = config.train.get("best_checkpoint_path")
            last_checkpoint_path = config.train.get(
                "last_checkpoint_path", config.train.get("save_checkpoint_path")
            )
            word_crop_step_probability = self._word_crop_step_probability(config)

            if teacher is not None:
                self._refresh_teacher(
                    teacher,
                    model,
                    ema,
                    dataset=loader.dataset,
                    device=device,
                    config=config,
                    block_until_ready=True,
                )
                self._log_event(
                    config,
                    "teacher synchronized "
                    f"step={state.step} interval={teacher_refresh_interval}",
                )
                if (
                    teacher_refresh_interval > 0
                    and self._train_loader_num_workers(config) > 0
                    and not hasattr(
                        getattr(loader.dataset, "legacy_dataset", loader.dataset),
                        "synchronize_teacher",
                    )
                ):
                    self._log_event(
                        config,
                        "warning teacher refresh with num_workers>0 may not propagate "
                        "to already-forked dataset workers",
                    )

            fast_val_enabled = bool(getattr(config.eval, "enabled", False)) and bool(
                getattr(config.eval.fast, "enabled", False)
            )
            full_val_enabled = bool(getattr(config.eval, "enabled", False)) and bool(
                getattr(config.eval.full, "enabled", False)
            )
            fast_interval = int(getattr(config.eval.fast, "interval", 0))
            full_interval = self._full_eval_interval(config)

            model.train()
            backbone_trainable: bool | None = None
            started_at = time.monotonic()
            started_step = state.step
            while state.step < int(config.train.max_steps):
                backbone_trainable = self._apply_backbone_freeze_policy(
                    model,
                    config,
                    state,
                    backbone_trainable,
                )

                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0
                running_supervised_loss = 0.0
                running_word_crop_maploss = 0.0
                last_batch_metrics: dict[str, Any] | None = None
                last_word_crop_metrics: dict[str, Any] | None = None
                last_word_crop_maploss: float | None = None
                step_mode = "full_image"
                use_word_crop_step = (
                    word_iterator is not None
                    and random.random() < word_crop_step_probability
                )
                if use_word_crop_step:
                    step_mode = "word_crop"

                for _ in range(accumulation_steps):
                    active_loader = None
                    batch = None
                    if use_word_crop_step:
                        word_batch = move_batch_to_device(next(word_iterator), device)
                    else:
                        loader_group = self._select_loader_group(loader_groups)
                        active_loader = loader_group["loader"]
                        real_batch = move_batch_to_device(
                            next(loader_group["iterator"]),
                            device,
                        )
                        synth_batch = None
                        if loader_group["synth_iterator"] is not None:
                            synth_batch = move_batch_to_device(
                                next(loader_group["synth_iterator"]),
                                device,
                            )
                        batch = self._merge_batches(synth_batch, real_batch)
                        word_batch = None
                        self._sanity_check_batch(batch, config)
                        last_batch_metrics = self._batch_metrics(batch)
                    with torch.autocast(device_type=device.type, enabled=amp_enabled):
                        if word_batch is not None:
                            self._sanity_check_batch(word_batch, config)
                            word_outputs = model.forward_train(word_batch)
                            word_crop_maploss = model.compute_loss(
                                word_outputs,
                                word_batch,
                                criterion,
                                neg_rto=float(config.train.neg_rto),
                                n_min_neg=int(config.train.n_min_neg),
                            )
                            last_word_crop_metrics = self._batch_metrics(word_batch)
                            last_word_crop_maploss = float(
                                word_crop_maploss.detach().cpu()
                            )
                            total_supervised_loss = word_crop_maploss
                        else:
                            student_outputs = model.forward_train(batch)
                            supervised_loss = model.compute_loss(
                                student_outputs,
                                batch,
                                criterion,
                                neg_rto=float(config.train.neg_rto),
                                n_min_neg=int(config.train.n_min_neg),
                            )
                            word_crop_maploss = None
                            total_supervised_loss = supervised_loss
                        loss = total_supervised_loss / accumulation_steps

                    running_loss += float(loss.detach().cpu())
                    running_supervised_loss += (
                        float(total_supervised_loss.detach().cpu()) / accumulation_steps
                    )
                    if word_crop_maploss is not None:
                        running_word_crop_maploss += (
                            float(word_crop_maploss.detach().cpu()) / accumulation_steps
                        )
                    if amp_enabled:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                grad_norm = None
                if float(config.train.get("grad_clip_norm", 0.0)) > 0:
                    if amp_enabled:
                        scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=float(config.train.grad_clip_norm),
                    )

                optimizer_stepped = True
                previous_scale = None
                current_scale = None
                if amp_enabled:
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    current_scale = scaler.get_scale()
                    optimizer_stepped = current_scale >= previous_scale
                else:
                    optimizer.step()

                if not optimizer_stepped:
                    grad_norm_float = (
                        float(grad_norm) if grad_norm is not None else None
                    )
                    grad_norm_text = (
                        "n/a"
                        if grad_norm_float is None
                        else (
                            f"{grad_norm_float:.4f}"
                            if math.isfinite(grad_norm_float)
                            else str(grad_norm_float)
                        )
                    )
                    self._log_event(
                        config,
                        "amp skipped optimizer update "
                        f"attempted_step={state.step + 1} "
                        f"loss={running_loss:.6f} "
                        f"grad_norm={grad_norm_text} "
                        f"scale={previous_scale:g}->{current_scale:g}",
                    )
                    continue

                scheduler.step()
                if ema is not None:
                    ema.update(model)
                state.step += 1

                teacher_refreshed = False
                if (
                    teacher is not None
                    and teacher_update_policy == "interval"
                    and teacher_refresh_interval > 0
                    and state.step % teacher_refresh_interval == 0
                ):
                    teacher_refreshed = self._refresh_teacher(
                        teacher,
                        model,
                        ema,
                        dataset=loader.dataset,
                        device=device,
                        config=config,
                    )
                    if teacher_refreshed:
                        self._log_event(
                            config,
                            f"teacher synchronized step={state.step}",
                        )

                steps_completed = max(state.step - started_step, 1)
                elapsed_seconds = time.monotonic() - started_at
                seconds_per_step = elapsed_seconds / float(steps_completed)
                remaining_steps = max(int(config.train.max_steps) - state.step, 0)
                eta_seconds = seconds_per_step * float(remaining_steps)
                if (
                    state.step == 1
                    or state.step % log_every_n_steps == 0
                    or teacher_refreshed
                ):
                    current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
                    max_lr = max(current_lrs)
                    min_lr = min(current_lrs)
                    grad_norm_text = (
                        f"{float(grad_norm):.4f}"
                        if grad_norm is not None
                        else "none"
                    )
                    self._log_event(
                        config,
                        "progress "
                        f"step={state.step}/{int(config.train.max_steps)} "
                        f"loss={running_loss:.6f} "
                        f"supervised_loss={running_supervised_loss:.6f} "
                        f"lr={max_lr:.6g} "
                        f"lr_min={min_lr:.6g} "
                        f"grad_norm={grad_norm_text} "
                        f"eta={self._format_duration(eta_seconds)}"
                        f" step_mode={step_mode}"
                        f"{self._format_batch_metrics(last_batch_metrics)}"
                        f"{self._format_word_crop_metrics(last_word_crop_metrics, last_word_crop_maploss)}"
                        f"{self._format_cache_metrics(self._cache_metrics(cache_metrics_dataset))}",
                    )

                if save_every_n_steps > 0 and state.step % save_every_n_steps == 0:
                    self._save_checkpoint_bundle(
                        model,
                        last_checkpoint_path,
                        config=config,
                        step=state.step,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        amp_enabled=amp_enabled,
                        ema=ema,
                        state=state,
                        extra={
                            "running_loss": running_loss,
                            "running_word_crop_maploss": running_word_crop_maploss,
                            "grad_norm": (
                                float(grad_norm) if grad_norm is not None else None
                            ),
                        },
                        label="last",
                    )

                if (
                    fast_val_enabled
                    and fast_interval > 0
                    and state.step % fast_interval == 0
                ):
                    self._run_validation(
                        "fast", model, ema, config, device, state, optimizer
                    )

                if (
                    full_val_enabled
                    and full_interval > 0
                    and state.step % full_interval == 0
                ):
                    previous_best = state.best_metric
                    metrics = self._run_validation(
                        "full", model, ema, config, device, state, optimizer
                    )
                    stop_reason = self._collapse_guard_stop_reason(
                        metrics,
                        config,
                        previous_best,
                    )
                    if stop_reason is not None:
                        state.stopped_early = True
                        state.stop_reason = stop_reason
                        self._log_event(config, stop_reason)
                    is_best = False
                    if not state.stopped_early:
                        is_best = self._update_best_and_early_stop(
                            state, metrics, config
                        )
                    if is_best:
                        self._save_checkpoint_bundle(
                            model,
                            best_checkpoint_path,
                            config=config,
                            step=state.step,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            amp_enabled=amp_enabled,
                            ema=ema,
                            state=state,
                            extra={"last_full_eval": metrics},
                            label="best",
                        )
                    if teacher is not None and teacher_update_policy == "on_full_eval_accept":
                        accepted = (
                            not state.stopped_early
                            and self._should_accept_teacher_update(
                                metrics,
                                config,
                                previous_best,
                                is_best=is_best,
                            )
                        )
                        if accepted:
                            self._refresh_teacher(
                                teacher,
                                model,
                                ema,
                                dataset=loader.dataset,
                                device=device,
                                config=config,
                            )
                            action = "accepted"
                        else:
                            action = "rejected"
                        delta = 0.0
                        if previous_best is not None:
                            delta = float(metrics["hmean"]) - float(previous_best)
                        self._log_event(
                            config,
                            "teacher_update "
                            f"policy={teacher_update_policy} action={action} "
                            f"step={state.step} hmean={float(metrics['hmean']):.4f} "
                            f"best_before={previous_best} delta={delta:.4f}",
                        )
                    if state.stopped_early:
                        break

            self._save_checkpoint_bundle(
                model,
                last_checkpoint_path,
                config=config,
                step=state.step,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                amp_enabled=amp_enabled,
                ema=ema,
                state=state,
                extra={
                    "final_lr": max(
                        float(group["lr"]) for group in optimizer.param_groups
                    )
                },
                label="final",
            )
            self._write_history(state, config)

            last_eval = None
            if state.history:
                last_eval = asdict(state.history[-1])

            result = {
                "step": state.step,
                "best_metric": state.best_metric,
                "best_metric_name": state.best_metric_name,
                "last_eval": last_eval,
                "final_lr": max(float(group["lr"]) for group in optimizer.param_groups),
                "device": str(device),
                "stopped_early": state.stopped_early,
                "stop_reason": state.stop_reason,
            }
            self._write_run_artifacts(
                config,
                model=model,
                state=state,
                status="completed",
                result=result,
            )
            self._log_event(
                config,
                "completed "
                f"step={state.step} best_{state.best_metric_name}={state.best_metric}",
            )
            return result
        except Exception as exc:
            state.stop_reason = str(exc)
            self._write_history(state, config)
            self._write_run_artifacts(
                config,
                model=model,
                state=state,
                status="failed",
                result={
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "step": state.step,
                    "device": str(device),
                },
            )
            self._log_event(
                config,
                f"failed step={state.step} error_type={type(exc).__name__} "
                f"error_message={exc}",
            )
            raise
        finally:
            closed_dataset_ids: set[int] = set()
            for group in locals().get("loader_groups", []):
                for key in ("loader", "synth_loader"):
                    candidate_loader = group.get(key)
                    dataset = getattr(candidate_loader, "dataset", None)
                    if dataset is None or id(dataset) in closed_dataset_ids:
                        continue
                    self._close_dataset(dataset)
                    closed_dataset_ids.add(id(dataset))
            word_dataset = getattr(locals().get("word_loader", None), "dataset", None)
            if word_dataset is not None and id(word_dataset) not in closed_dataset_ids:
                self._close_dataset(word_dataset)
                closed_dataset_ids.add(id(word_dataset))
            if not closed_dataset_ids:
                self._close_dataset(
                    getattr(locals().get("loader", None), "dataset", None)
                )
                self._close_dataset(
                    getattr(locals().get("synth_loader", None), "dataset", None)
                )

    def resume(
        self, model: DetectorModel, checkpoint_path: str, config: Any
    ) -> dict[str, Any]:
        config.train.resume_checkpoint = checkpoint_path
        return self.fit(model, config)
