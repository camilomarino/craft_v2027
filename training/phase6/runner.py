from __future__ import annotations

import itertools
import json
import math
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
from training.phase6.datasets import DATASET_ADAPTERS
from training.phase6.datasets.adapters import (
    build_dense_heatmap_batch,
    build_ddi100_train_dataset,
    build_static_real_mix_train_dataset,
    build_synthtext_train_dataset,
    resolve_mixed_synthtext_data,
)
from training.phase6.losses import SourceDatasetWeightedLoss
from training.phase6.tiled_evaluation import (
    evaluate_samples_tiled,
    tiled_eval_config_from_mapping,
)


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
    dataset_name: str = ""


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


class Phase6CraftRunner(TrainerRunner):
    runner_name = "phase6_all_real_vgg"

    def _uses_pseudo_real_dataset(self, dataset_name: str) -> bool:
        return dataset_name in {"icdar2015", "real_mix"}

    def _uses_mixed_synthtext(self, config: Any) -> bool:
        return bool(config.data.get("use_synthtext", False)) and str(
            config.data.dataset_name
        ) in {"icdar2015", "real_mix", "ddi100"}

    def _uses_static_ddi_mix(self, config: Any) -> bool:
        return str(config.data.dataset_name) == "ddi_static_mix"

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
            criterion = Maploss_v2()
        elif config.train.criterion == "maploss_v3":
            criterion = Maploss_v3()
        elif config.train.criterion == "maploss_v4":
            loss_cfg = getattr(config.train, "loss", {})
            criterion = Maploss_v4(
                loss_type=loss_cfg.get("loss_type", "mse_smooth_l1"),
                char_weight=float(loss_cfg.get("char_weight", 1.0)),
                affinity_weight=float(loss_cfg.get("affinity_weight", 1.0)),
                smooth_l1_beta=float(loss_cfg.get("smooth_l1_beta", 0.1)),
                mse_weight=float(loss_cfg.get("mse_weight", 0.5)),
                smooth_l1_weight=float(loss_cfg.get("smooth_l1_weight", 0.5)),
            )
        else:
            raise ValueError(f"Unknown criterion: {config.train.criterion}")

        loss_cfg = getattr(config.train, "loss", {})
        source_weighting_cfg = loss_cfg.get("source_dataset_weighting", {})
        if bool(source_weighting_cfg.get("enabled", False)):
            criterion = SourceDatasetWeightedLoss.from_config(
                criterion,
                source_weighting_cfg,
            )
        return criterion

    def _build_adapter(self, dataset_name: str):
        try:
            return DATASET_ADAPTERS[dataset_name]()
        except KeyError as exc:
            known = ", ".join(sorted(DATASET_ADAPTERS))
            raise ValueError(
                f"Unknown phase-6 dataset '{dataset_name}'. Known datasets: {known}"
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

    def _primary_loader_batch_size(self, config: Any) -> int:
        if self._uses_mixed_synthtext(config):
            return int(config.train.get("real_batch_size", config.train.batch_size))
        return int(config.train.batch_size)

    def _mixed_synth_batch_size(self, config: Any) -> int:
        if not self._uses_mixed_synthtext(config):
            return 0
        explicit = config.train.get("synth_batch_size")
        if explicit is not None:
            return int(explicit)
        synth_ratio = max(int(config.data.get("synth_ratio", 1)), 1)
        return max(1, int(config.train.batch_size) // synth_ratio)

    def _static_mix_batch_size(self, config: Any, key: str) -> int:
        return int(config.train.get(key, 0))

    def _static_mix_num_workers(self, config: Any, key: str) -> int:
        return int(config.train.get(key, config.train.get("num_workers", 0)))

    def _static_mix_section_enabled(self, config: Any, key: str) -> bool:
        section = config.data.get(key, None)
        if section is None:
            return False
        return bool(section.get("enabled", True))

    def _static_mix_ddi_full_fraction(self, config: Any) -> float:
        return max(0.0, min(1.0, float(config.train.get("ddi_full_step_fraction", 0.0))))

    def _use_static_mix_ddi_full_step(self, config: Any, step: int) -> bool:
        fraction = self._static_mix_ddi_full_fraction(config)
        if fraction <= 0.0:
            return False
        # Deterministic low-discrepancy schedule. For 0.15 this emits 15 full
        # page steps every 100 optimizer steps without needing a random stream.
        return int((int(step) + 1) * fraction) > int(int(step) * fraction)

    def _static_mix_data_config(self, config: Any, key: str) -> Any:
        parent_data = config.data
        section = dict(parent_data.get(key, {}))
        for common_key in (
            "output_size",
            "mean",
            "variance",
            "gauss_init_size",
            "gauss_sigma",
            "enlarge_region",
            "enlarge_affinity",
            "vis_opt",
            "sample",
            "image_aug",
            "aug",
        ):
            if common_key not in section and common_key in parent_data:
                section[common_key] = parent_data[common_key]
        child = deepcopy(dict(config))
        child["data"] = section
        return type(config)(child)

    def _filtered_static_real_mix_config(
        self,
        config: Any,
        *,
        include_names: set[str] | None = None,
        exclude_names: set[str] | None = None,
    ) -> Any:
        real_config = self._static_mix_data_config(config, "real_mix")
        data = deepcopy(dict(real_config.data))
        filtered = []
        for item in list(data.get("real_datasets", [])):
            name = str(item.get("name", ""))
            if include_names is not None and name not in include_names:
                continue
            if exclude_names is not None and name in exclude_names:
                continue
            filtered.append(item)
        data["real_datasets"] = filtered
        child = deepcopy(dict(real_config))
        child["data"] = data
        return type(config)(child)

    def _make_dense_loader(
        self,
        dataset: Any,
        *,
        batch_size: int,
        num_workers: int,
        config: Any,
        drop_last: bool,
    ) -> DataLoader:
        loader_kwargs = {
            "batch_size": batch_size,
            "shuffle": bool(config.train.get("shuffle", True)),
            "num_workers": num_workers,
            "pin_memory": bool(config.train.get("pin_memory", False)),
            "drop_last": drop_last,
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

    def _make_static_mix_loaders(
        self,
        config: Any,
    ) -> tuple[
        DataLoader,
        DataLoader | None,
        DataLoader,
        DataLoader | None,
        DataLoader,
        DataLoader,
    ]:
        ddi_config = self._static_mix_data_config(config, "ddi100")
        ddi_full_config = (
            self._static_mix_data_config(config, "ddi100_full")
            if self._static_mix_section_enabled(config, "ddi100_full")
            and self._static_mix_batch_size(config, "ddi_full_batch_size") > 0
            and self._static_mix_ddi_full_fraction(config) > 0.0
            else None
        )
        icdar2015_config = self._filtered_static_real_mix_config(
            config,
            include_names={"icdar2015"},
        )
        icdar2017_batch_size = self._static_mix_batch_size(
            config,
            "icdar2017_batch_size",
        )
        icdar2017_config = (
            self._filtered_static_real_mix_config(
                config,
                include_names={"icdar2017_mlt"},
            )
            if icdar2017_batch_size > 0
            else None
        )
        rest_exclude_names = {"icdar2015"}
        if icdar2017_config is not None:
            rest_exclude_names.add("icdar2017_mlt")
        rest_real_config = self._filtered_static_real_mix_config(
            config,
            exclude_names=rest_exclude_names,
        )
        synth_config = self._static_mix_data_config(config, "synthtext")
        ddi_loader = self._make_dense_loader(
            build_ddi100_train_dataset(ddi_config),
            batch_size=self._static_mix_batch_size(config, "ddi_batch_size"),
            num_workers=self._static_mix_num_workers(config, "ddi_num_workers"),
            config=config,
            drop_last=True,
        )
        ddi_full_loader = None
        if ddi_full_config is not None:
            ddi_full_loader = self._make_dense_loader(
                build_ddi100_train_dataset(ddi_full_config),
                batch_size=self._static_mix_batch_size(config, "ddi_full_batch_size"),
                num_workers=self._static_mix_num_workers(
                    config,
                    "ddi_full_num_workers",
                ),
                config=config,
                drop_last=True,
            )
        icdar2015_loader = self._make_dense_loader(
            build_static_real_mix_train_dataset(icdar2015_config),
            batch_size=self._static_mix_batch_size(config, "icdar2015_batch_size"),
            num_workers=self._static_mix_num_workers(config, "real_num_workers"),
            config=config,
            drop_last=True,
        )
        icdar2017_loader = None
        if icdar2017_config is not None:
            icdar2017_loader = self._make_dense_loader(
                build_static_real_mix_train_dataset(icdar2017_config),
                batch_size=icdar2017_batch_size,
                num_workers=self._static_mix_num_workers(
                    config,
                    "icdar2017_num_workers",
                ),
                config=config,
                drop_last=True,
            )
        rest_real_loader = self._make_dense_loader(
            build_static_real_mix_train_dataset(rest_real_config),
            batch_size=self._static_mix_batch_size(config, "rest_real_batch_size"),
            num_workers=self._static_mix_num_workers(config, "real_num_workers"),
            config=config,
            drop_last=True,
        )
        synth_loader = self._make_dense_loader(
            build_synthtext_train_dataset(synth_config),
            batch_size=self._static_mix_batch_size(config, "synth_batch_size"),
            num_workers=self._static_mix_num_workers(config, "synth_num_workers"),
            config=config,
            drop_last=True,
        )
        return (
            ddi_loader,
            ddi_full_loader,
            icdar2015_loader,
            icdar2017_loader,
            rest_real_loader,
            synth_loader,
        )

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
        useful_signal = self._source_useful_signal(target)
        return {
            "empty_target_fraction": empty_fraction,
            "target_char_max_mean": char_max_mean,
            "source_dataset_counts": dict(source_counts),
            "source_useful_signal": useful_signal,
        }

    def _format_batch_metrics(self, metrics: dict[str, Any] | None) -> str:
        if not metrics:
            return ""
        source_counts = metrics.get("source_dataset_counts") or {}
        source_mix = ",".join(
            f"{key}:{int(value)}" for key, value in sorted(source_counts.items())
        )
        useful_signal = metrics.get("source_useful_signal") or {}
        signal_mix = ",".join(
            f"{key}:{float(value):.3f}"
            for key, value in sorted(useful_signal.items())
        )
        return (
            f" batch_empty={float(metrics.get('empty_target_fraction', 0.0)):.3f}"
            f" target_char_max_mean={float(metrics.get('target_char_max_mean', 0.0)):.3f}"
            f" source_mix={source_mix or 'unknown'}"
            f" signal_mix={signal_mix or 'unknown'}"
        )

    def _source_useful_signal(self, target: DetectionTarget) -> dict[str, float]:
        source_names = target.metadata.get("source_dataset") or []
        if not source_names:
            return {}
        char = target.labels.get("char_heatmap")
        affinity = target.labels.get("affinity_heatmap")
        mask = target.masks.get("confidence_mask")
        if char is None or affinity is None or mask is None:
            return {}
        positive = ((char > 0.1).float() + (affinity > 0.1).float()) * mask.float()
        per_image = positive.detach().float().view(positive.shape[0], -1).sum(dim=1)
        totals: Counter[str] = Counter()
        for idx, source_name in enumerate(source_names):
            if idx < per_image.numel():
                totals[str(source_name)] += float(per_image[idx].cpu())
        total = sum(totals.values())
        if total <= 0:
            return {key: 0.0 for key in totals}
        return {key: value / total for key, value in totals.items()}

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

    def _sanity_check_batch(self, batch: Any, config: Any) -> None:
        if not batch.targets:
            raise ValueError("Phase-6 training requires dense supervision targets.")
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
        eval_config: Any | None = None,
    ) -> dict[str, float]:
        eval_config = eval_config or config.eval
        section = getattr(eval_config, kind)
        max_samples = int(section.get("max_samples", 0))
        eval_config_data = deepcopy(dict(eval_config))
        eval_config_data["max_samples_for_loader"] = max_samples
        eval_wrapper = type(config)({"eval": eval_config_data})
        adapter = self._build_adapter(str(eval_config.dataset_name))
        samples = adapter.build_eval_dataset(eval_wrapper)
        if max_samples > 0:
            samples = samples[:max_samples]
        evaluator = evaluator_for_dataset(str(eval_config.dataset_name))
        tiling_config = tiled_eval_config_from_mapping(getattr(eval_config, "tiling", None))
        model.eval()
        try:
            if ema is not None:
                ema.store(model)
                ema.copy_to(model)
            if tiling_config is not None:
                metrics = evaluate_samples_tiled(
                    model,
                    samples,
                    device=device,
                    tiling=tiling_config,
                    evaluator=evaluator,
                )
            else:
                metrics = evaluate_samples(
                    model,
                    samples,
                    device=device,
                    canvas_size=int(eval_config.canvas_size),
                    mag_ratio=float(eval_config.mag_ratio),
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
                dataset_name=str(eval_config.dataset_name),
            )
        )
        self._log_event(
            config,
            "eval "
            f"kind={kind} dataset={str(eval_config.dataset_name)} step={state.step} "
            f"mode={'tiled' if tiling_config is not None else 'single'} "
            f"precision={float(metrics['precision']):.4f} "
            f"recall={float(metrics['recall']):.4f} "
            f"hmean={float(metrics['hmean']):.4f}",
        )
        return metrics

    def _additional_eval_configs(self, config: Any) -> list[Any]:
        configs = getattr(config.eval, "additional_datasets", [])
        return [
            item if hasattr(item, "get") and not isinstance(item, dict) else type(config)(item)
            for item in list(configs or [])
        ]

    def _run_validation_suite(
        self,
        kind: str,
        model: DetectorModel,
        ema: ExponentialMovingAverage | None,
        config: Any,
        device: torch.device,
        state: TrainLoopState,
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        primary_metrics = self._run_validation(
            kind,
            model,
            ema,
            config,
            device,
            state,
            optimizer,
        )
        for eval_config in self._additional_eval_configs(config):
            section = getattr(eval_config, kind, None)
            if section is None or not bool(section.get("enabled", True)):
                continue
            self._run_validation(
                kind,
                model,
                ema,
                config,
                device,
                state,
                optimizer,
                eval_config=eval_config,
            )
        return primary_metrics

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
            f"ddi_batch_size={self._static_mix_batch_size(config, 'ddi_batch_size')} "
            f"ddi_full_batch_size={self._static_mix_batch_size(config, 'ddi_full_batch_size')} "
            f"ddi_full_step_fraction={self._static_mix_ddi_full_fraction(config):.3f} "
            f"icdar2015_batch_size={self._static_mix_batch_size(config, 'icdar2015_batch_size')} "
            f"icdar2017_batch_size={self._static_mix_batch_size(config, 'icdar2017_batch_size')} "
            f"rest_real_batch_size={self._static_mix_batch_size(config, 'rest_real_batch_size')} "
            f"synth_batch_size={self._static_mix_batch_size(config, 'synth_batch_size')} "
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
            static_ddi_mix = self._uses_static_ddi_mix(config)
            if self._uses_pseudo_real_dataset(dataset_name):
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
                        "Phase-6 real-dataset training requires a teacher checkpoint "
                        "or refresh_teacher_from_student=true because the legacy CRAFT "
                        "loader builds pseudo-character targets."
                    )
            real_static_loader = None
            ddi_full_static_loader = None
            icdar2015_static_loader = None
            icdar2017_static_loader = None
            rest_real_static_loader = None
            if static_ddi_mix:
                (
                    loader,
                    ddi_full_static_loader,
                    icdar2015_static_loader,
                    icdar2017_static_loader,
                    rest_real_static_loader,
                    synth_loader,
                ) = self._make_static_mix_loaders(config)
                real_static_loader = icdar2015_static_loader
                icdar2015_static_iterator = self._infinite_batches(
                    icdar2015_static_loader
                )
                icdar2017_static_iterator = (
                    self._infinite_batches(icdar2017_static_loader)
                    if icdar2017_static_loader is not None
                    else None
                )
                rest_real_static_iterator = self._infinite_batches(
                    rest_real_static_loader
                )
                synth_iterator = self._infinite_batches(synth_loader)
                ddi_full_static_iterator = (
                    self._infinite_batches(ddi_full_static_loader)
                    if ddi_full_static_loader is not None
                    else None
                )
                real_static_iterator = icdar2015_static_iterator
            else:
                loader = self._make_loader(adapter, config)
                synth_loader = None
                synth_iterator = None
                ddi_full_static_iterator = None
                real_static_iterator = None
                icdar2015_static_iterator = None
                icdar2017_static_iterator = None
                rest_real_static_iterator = None
            if not static_ddi_mix and self._uses_mixed_synthtext(config):
                synth_loader = self._make_mixed_synth_loader(config)
                if synth_loader is not None:
                    synth_iterator = self._infinite_batches(synth_loader)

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
            if self._uses_pseudo_real_dataset(dataset_name):
                teacher = self._build_teacher(config, device, model, ema)
            if static_ddi_mix:
                teacher = self._build_teacher(config, device, model, ema)
            if self._uses_pseudo_real_dataset(dataset_name) and teacher is None:
                raise ValueError(
                    "Phase-6 real-dataset training requires a teacher checkpoint "
                    "or refresh_teacher_from_student=true because the legacy CRAFT "
                    "loader builds pseudo-character targets."
                )
            if static_ddi_mix and teacher is None:
                raise ValueError(
                    "Phase-6 ddi_static_mix requires a fixed teacher_checkpoint_path "
                    "to prefill real-dataset pseudo labels before training."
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

            if static_ddi_mix:
                for static_loader in (
                    icdar2015_static_loader,
                    icdar2017_static_loader,
                    rest_real_static_loader,
                ):
                    self._refresh_teacher(
                        teacher,
                        model,
                        ema,
                        dataset=(
                            static_loader.dataset if static_loader is not None else None
                        ),
                        device=device,
                        config=config,
                        block_until_ready=True,
                    )
                self._log_event(
                    config,
                    "static pseudo-cache synchronized "
                    f"step={state.step} refresh_disabled=true",
                )
            elif teacher is not None:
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

            iterator = self._infinite_batches(loader)
            model.train()
            started_at = time.monotonic()
            started_step = state.step
            while state.step < int(config.train.max_steps):
                freeze_steps = int(config.train.get("freeze_backbone_steps", 0))
                freeze_backbone = bool(config.train.get("freeze_backbone", False))
                if freeze_backbone and hasattr(model, "set_backbone_trainable"):
                    model.set_backbone_trainable(state.step >= freeze_steps)

                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0
                running_supervised_loss = 0.0
                last_batch_metrics: dict[str, Any] | None = None

                for _ in range(accumulation_steps):
                    if static_ddi_mix:
                        use_full_ddi = (
                            ddi_full_static_iterator is not None
                            and self._use_static_mix_ddi_full_step(config, state.step)
                        )
                        if use_full_ddi:
                            batch = move_batch_to_device(
                                next(ddi_full_static_iterator),
                                device,
                            )
                        else:
                            primary_batch = move_batch_to_device(next(iterator), device)
                            icdar2015_batch = move_batch_to_device(
                                next(icdar2015_static_iterator), device
                            )
                            icdar2017_batch = (
                                move_batch_to_device(
                                    next(icdar2017_static_iterator),
                                    device,
                                )
                                if icdar2017_static_iterator is not None
                                else None
                            )
                            rest_real_batch = move_batch_to_device(
                                next(rest_real_static_iterator), device
                            )
                            synth_batch = move_batch_to_device(
                                next(synth_iterator), device
                            )
                            batch = self._merge_batches(
                                primary_batch,
                                icdar2015_batch,
                                icdar2017_batch,
                                rest_real_batch,
                                synth_batch,
                            )
                    else:
                        primary_batch = move_batch_to_device(next(iterator), device)
                        synth_batch = None
                        if synth_iterator is not None:
                            synth_batch = move_batch_to_device(
                                next(synth_iterator), device
                            )
                        batch = self._merge_batches(synth_batch, primary_batch)
                    self._sanity_check_batch(batch, config)
                    last_batch_metrics = self._batch_metrics(batch)
                    with torch.autocast(device_type=device.type, enabled=amp_enabled):
                        student_outputs = model.forward_train(batch)
                        supervised_loss = model.compute_loss(
                            student_outputs,
                            batch,
                            criterion,
                            neg_rto=float(config.train.neg_rto),
                            n_min_neg=int(config.train.n_min_neg),
                        )
                        loss = supervised_loss / accumulation_steps

                    running_loss += float(loss.detach().cpu())
                    running_supervised_loss += (
                        float(supervised_loss.detach().cpu()) / accumulation_steps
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
                if amp_enabled:
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer_stepped = scaler.get_scale() >= previous_scale
                else:
                    optimizer.step()

                if optimizer_stepped:
                    scheduler.step()
                if ema is not None and optimizer_stepped:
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
                        f"{self._format_batch_metrics(last_batch_metrics)}"
                        f"{self._format_cache_metrics(self._cache_metrics((real_static_loader or loader).dataset))}",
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
                    self._run_validation_suite(
                        "fast", model, ema, config, device, state, optimizer
                    )

                if (
                    full_val_enabled
                    and full_interval > 0
                    and state.step % full_interval == 0
                ):
                    previous_best = state.best_metric
                    metrics = self._run_validation_suite(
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
            self._close_dataset(getattr(locals().get("loader", None), "dataset", None))
            self._close_dataset(
                getattr(
                    locals().get("icdar2015_static_loader", None),
                    "dataset",
                    None,
                )
            )
            self._close_dataset(
                getattr(
                    locals().get("rest_real_static_loader", None),
                    "dataset",
                    None,
                )
            )
            self._close_dataset(
                getattr(locals().get("synth_loader", None), "dataset", None)
            )

    def resume(
        self, model: DetectorModel, checkpoint_path: str, config: Any
    ) -> dict[str, Any]:
        config.train.resume_checkpoint = checkpoint_path
        return self.fit(model, config)
