from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from training.common import (
    ExponentialMovingAverage,
    PolygonIoUEvaluator,
    build_warmup_cosine_scheduler,
    environment_run_metadata,
    evaluate_samples,
    git_run_metadata,
    infer_run_artifact_dir,
    move_batch_to_device,
    set_global_seed,
    timestamp_utc,
    to_builtin_data,
    write_json_artifact,
)
from training.common.checkpoints import checkpoint_step, load_checkpoint
from training.common.interfaces import DetectorModel, ModelOutputs, TrainerRunner
from training.craft.loss.mseloss import Maploss_v2, Maploss_v3
from training.craft.src.craftlab.models.craft_base import CraftBaseModel
from training.craft_modern.datasets import DATASET_ADAPTERS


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


class Phase2CraftRunner(TrainerRunner):
    runner_name = "phase2_craft"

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
        distill_cfg = getattr(config, "distill", None)
        if distill_cfg and distill_cfg.get("teacher_checkpoint_path"):
            return str(distill_cfg.teacher_checkpoint_path)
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
        self, config: Any, device: torch.device
    ) -> CraftBaseModel | None:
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
        return teacher

    def _make_loader(self, adapter: Any, config: Any) -> DataLoader:
        dataset = adapter.build_train_dataset(config)
        return DataLoader(
            dataset,
            batch_size=int(config.train.batch_size),
            shuffle=bool(config.train.get("shuffle", False)),
            num_workers=int(config.train.num_workers),
            pin_memory=bool(config.train.get("pin_memory", False)),
            drop_last=bool(config.train.get("drop_last", False)),
            collate_fn=adapter.collate_batch,
        )

    def _parameter_groups(
        self, model: DetectorModel, config: Any
    ) -> list[dict[str, Any]]:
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
            raise ValueError("Phase-2 training requires dense supervision targets.")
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

    def _distillation_loss(
        self,
        student_outputs: ModelOutputs,
        teacher_outputs: ModelOutputs | None,
        config: Any,
    ) -> torch.Tensor | None:
        distill_cfg = getattr(config, "distill", None)
        if teacher_outputs is None or distill_cfg is None:
            return None

        mode = str(distill_cfg.get("mode", "none"))
        if mode == "none":
            return None

        loss = None
        zero = student_outputs.char_heatmap.new_tensor(0.0)

        if mode in {"heatmap", "heatmap+feature"}:
            char_loss = F.mse_loss(
                student_outputs.char_heatmap, teacher_outputs.char_heatmap.detach()
            )
            affinity_loss = F.mse_loss(
                student_outputs.affinity_heatmap,
                teacher_outputs.affinity_heatmap.detach(),
            )
            heatmap_weight = float(distill_cfg.get("heatmap_loss_weight", 1.0))
            loss = zero + heatmap_weight * (char_loss + affinity_loss)

        if mode in {"feature", "heatmap+feature"}:
            student_feature = student_outputs.features.get("decoder")
            teacher_feature = teacher_outputs.features.get("decoder")
            if student_feature is not None and teacher_feature is not None:
                feature_weight = float(distill_cfg.get("feature_loss_weight", 1.0))
                feature_loss = F.mse_loss(student_feature, teacher_feature.detach())
                loss = (
                    loss if loss is not None else zero
                ) + feature_weight * feature_loss

        return loss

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
        evaluator = PolygonIoUEvaluator()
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
                learning_rate=float(optimizer.param_groups[0]["lr"]),
            )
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
        dataset_name = str(config.data.dataset_name)
        adapter = self._build_adapter(dataset_name)
        device = self._resolve_device(config.train.device)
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

        teacher = self._build_teacher(config, device)
        if dataset_name == "icdar2015" and teacher is None:
            raise ValueError(
                "Phase-2 ICDAR2015 training requires train.teacher_checkpoint_path "
                "because the legacy ICDAR loader builds pseudo-character targets."
            )
        loader = self._make_loader(adapter, config)

        if teacher is not None and hasattr(loader.dataset, "update_model"):
            loader.dataset.update_model(teacher)
            loader.dataset.update_device(
                device.index if device.index is not None else 0
            )

        criterion = self._build_criterion(config)
        optimizer = torch.optim.AdamW(
            self._parameter_groups(model, config),
            lr=float(config.train.lr),
            weight_decay=float(config.train.weight_decay),
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=int(config.train.max_steps),
            warmup_steps=int(config.train.warmup_steps),
            min_lr_ratio=float(config.train.min_lr_ratio),
        )
        amp_enabled = bool(config.train.amp) and device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        ema = None
        if self._use_ema(config):
            ema = ExponentialMovingAverage(decay=float(config.train.ema_decay))
            ema.initialize(model)

        state = TrainLoopState(
            best_metric_name=str(config.train.get("selection_metric", "hmean"))
        )
        resume_checkpoint = config.train.get("resume_checkpoint")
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
            if ema is not None and checkpoint.get("ema_state") is not None:
                ema.load_state_dict(checkpoint["ema_state"])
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
                ValidationRecord(**record) for record in checkpoint.get("history", [])
            ]
        else:
            self._maybe_load_init_checkpoint(model, config, device)

        self._write_run_artifacts(
            config,
            model=model,
            state=state,
            status="running",
            result=None,
        )

        accumulation_steps = max(int(config.train.gradient_accumulation_steps), 1)
        save_every_n_steps = int(config.train.get("save_every_n_steps", 0))
        keep_step_checkpoints = bool(
            config.train.get("keep_step_checkpoints", False)
        )
        best_checkpoint_path = config.train.get("best_checkpoint_path")
        last_checkpoint_path = config.train.get(
            "last_checkpoint_path", config.train.get("save_checkpoint_path")
        )

        fast_val_enabled = bool(getattr(config.eval, "enabled", False)) and bool(
            getattr(config.eval.fast, "enabled", False)
        )
        full_val_enabled = bool(getattr(config.eval, "enabled", False)) and bool(
            getattr(config.eval.full, "enabled", False)
        )
        fast_interval = int(getattr(config.eval.fast, "interval", 0))
        full_interval = int(getattr(config.eval.full, "interval", 0))

        iterator = itertools.cycle(loader)
        model.train()
        while state.step < int(config.train.max_steps):
            freeze_steps = int(config.train.get("freeze_backbone_steps", 0))
            freeze_backbone = bool(config.train.get("freeze_backbone", False))
            if freeze_backbone and hasattr(model, "set_backbone_trainable"):
                model.set_backbone_trainable(state.step >= freeze_steps)

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0

            for _ in range(accumulation_steps):
                batch = move_batch_to_device(next(iterator), device)
                self._sanity_check_batch(batch, config)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    student_outputs = model.forward_train(batch)
                    supervised_loss = model.compute_loss(
                        student_outputs,
                        batch,
                        criterion,
                        neg_rto=float(config.train.neg_rto),
                        n_min_neg=int(config.train.n_min_neg),
                    )
                    teacher_outputs = None
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_outputs = teacher.forward_eval(batch)
                    distill_loss = self._distillation_loss(
                        student_outputs, teacher_outputs, config
                    )
                    loss = supervised_loss
                    if distill_loss is not None:
                        loss = loss + distill_loss
                    loss = loss / accumulation_steps

                running_loss += float(loss.detach().cpu())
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

            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            if ema is not None:
                ema.update(model)
            state.step += 1

            if save_every_n_steps > 0 and state.step % save_every_n_steps == 0:
                self._save_runner_checkpoint(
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
                )
                if keep_step_checkpoints and last_checkpoint_path:
                    periodic_path = str(
                        Path(last_checkpoint_path).with_name(
                            f"{Path(last_checkpoint_path).stem}_step{state.step}{Path(last_checkpoint_path).suffix or '.pth'}"
                        )
                    )
                    self._save_runner_checkpoint(
                        model,
                        periodic_path,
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
                metrics = self._run_validation(
                    "full", model, ema, config, device, state, optimizer
                )
                is_best = self._update_best_and_early_stop(state, metrics, config)
                if is_best:
                    self._save_runner_checkpoint(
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
                    )
                if state.stopped_early:
                    break

        self._save_runner_checkpoint(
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
            extra={"final_lr": optimizer.param_groups[0]["lr"]},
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
            "final_lr": optimizer.param_groups[0]["lr"],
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
        return result

    def resume(
        self, model: DetectorModel, checkpoint_path: str, config: Any
    ) -> dict[str, Any]:
        config.train.resume_checkpoint = checkpoint_path
        return self.fit(model, config)
