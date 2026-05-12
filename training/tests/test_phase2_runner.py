from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from training.common.interfaces import (
    DetectionTarget,
    DetectorModel,
    ModelBatch,
    ModelOutputs,
)
from training.common.postprocessing import HeatmapWordPostprocessConfig
from training.common.training import (
    ExponentialMovingAverage,
    build_training_scheduler,
    build_warmup_cosine_scheduler,
)
from training.phase2.config.load_config import ConfigNode
from training.phase2 import Phase2CraftRunner


class _RunnerDummyModel(DetectorModel):
    model_name = "runner_dummy"

    def __init__(self) -> None:
        super().__init__()
        self.eval_forward_calls = 0
        self.postprocess_config = HeatmapWordPostprocessConfig()
        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, kernel_size=1, bias=True),
            torch.nn.BatchNorm2d(4),
            torch.nn.ReLU(),
        )
        self.head = torch.nn.Conv2d(4, 2, kernel_size=1, bias=True)

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        features = self.backbone(batch.images)
        logits = self.head(features)
        return ModelOutputs(
            char_heatmap=logits[:, 0:1],
            affinity_heatmap=logits[:, 1:2],
            features={"decoder": features},
        )

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        self.eval_forward_calls += 1
        return self.forward_train(batch)

    def compute_loss(self, outputs, batch, criterion, *, neg_rto, n_min_neg):
        target = batch.targets[0]
        char_target = target.labels["char_heatmap"]
        affinity_target = target.labels["affinity_heatmap"]
        mask = target.masks["confidence_mask"]
        return (
            ((outputs.char_heatmap[:, 0] - char_target) ** 2) * mask
            + ((outputs.affinity_heatmap[:, 0] - affinity_target) ** 2) * mask
        ).mean()

    def load_from_checkpoint(self, path, map_location=None, strict=True):
        payload = torch.load(path, map_location=map_location)
        self.load_state_dict(payload["model"], strict=strict)
        return payload

    def save_checkpoint(
        self,
        path,
        *,
        step=None,
        optimizer_state=None,
        scaler_state=None,
        extra=None,
    ):
        torch.save(
            {
                "model": self.state_dict(),
                "step": step,
                "optimizer": optimizer_state,
                "scaler": scaler_state,
                **(extra or {}),
            },
            path,
        )

    def named_backbone_parameters(self):
        return [
            (f"backbone.{name}", param)
            for name, param in self.backbone.named_parameters()
        ]

    def named_head_parameters(self):
        return [(f"head.{name}", param) for name, param in self.head.named_parameters()]

    def set_backbone_trainable(self, trainable: bool) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = trainable


class _FakeAdapter:
    def build_train_dataset(self, config):
        class _Dataset:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                return {
                    "image": torch.zeros((3, 8, 8), dtype=torch.float32),
                    "char_heatmap": torch.zeros((8, 8), dtype=torch.float32),
                    "affinity_heatmap": torch.zeros((8, 8), dtype=torch.float32),
                    "confidence_mask": torch.ones((8, 8), dtype=torch.float32),
                    "metadata": {"sample_index": index, "dataset_name": "synthtext"},
                }

        return _Dataset()

    def collate_batch(self, samples):
        images = torch.stack([sample["image"] for sample in samples], dim=0)
        char = torch.stack([sample["char_heatmap"] for sample in samples], dim=0)
        affinity = torch.stack(
            [sample["affinity_heatmap"] for sample in samples], dim=0
        )
        mask = torch.stack([sample["confidence_mask"] for sample in samples], dim=0)
        return ModelBatch(
            images=images,
            targets=[
                DetectionTarget(
                    labels={
                        "char_heatmap": char,
                        "affinity_heatmap": affinity,
                    },
                    masks={"confidence_mask": mask},
                )
            ],
            metadata=[sample["metadata"] for sample in samples],
        )

    def build_eval_dataset(self, config):
        return []


class _TeacherAwareDataset:
    def __init__(self) -> None:
        self.teacher_updates = 0
        self.device_updates: list[int] = []

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {
            "image": torch.zeros((3, 8, 8), dtype=torch.float32),
            "char_heatmap": torch.zeros((8, 8), dtype=torch.float32),
            "affinity_heatmap": torch.zeros((8, 8), dtype=torch.float32),
            "confidence_mask": torch.ones((8, 8), dtype=torch.float32),
            "metadata": {"sample_index": index, "dataset_name": "icdar2015"},
        }

    def update_model(self, net) -> None:
        self.teacher_updates += 1

    def update_device(self, gpu: int) -> None:
        self.device_updates.append(gpu)


class _SyncAwareDataset(_TeacherAwareDataset):
    def __init__(self) -> None:
        super().__init__()
        self.sync_wait_flags: list[bool] = []

    def synchronize_teacher(self, net, device, *, wait: bool) -> str:
        self.sync_wait_flags.append(wait)
        return f"sync wait={wait}"


class _TeacherAwareAdapter(_FakeAdapter):
    def __init__(self) -> None:
        self.dataset = _TeacherAwareDataset()

    def build_train_dataset(self, config):
        return self.dataset


class _SyncAwareAdapter(_FakeAdapter):
    def __init__(self) -> None:
        self.dataset = _SyncAwareDataset()

    def build_train_dataset(self, config):
        return self.dataset


def _base_config_dict() -> dict:
    return {
        "model": {"amp": False},
        "train": {
            "device": "cpu",
            "batch_size": 1,
            "num_workers": 0,
            "shuffle": False,
            "pin_memory": False,
            "drop_last": False,
            "amp": False,
            "lr": 1e-3,
            "weight_decay": 0.1,
            "backbone_lr_scale": 0.5,
            "head_lr_scale": 1.0,
            "no_decay_on_bias_and_norm": True,
            "warmup_steps": 1,
            "min_lr_ratio": 0.1,
            "use_ema": True,
            "ema_decay": 0.99,
            "grad_clip_norm": 1.0,
            "gradient_accumulation_steps": 1,
            "max_steps": 4,
            "seed": 1337,
            "deterministic": True,
            "deterministic_warn_only": False,
            "cudnn_benchmark": False,
            "criterion": "maploss_v3",
            "neg_rto": 1.0,
            "n_min_neg": 1,
            "freeze_backbone": False,
            "freeze_backbone_steps": 0,
            "selection_metric": "hmean",
            "early_stopping": False,
            "patience": 1,
            "min_delta": 0.0,
            "min_evals_before_stop": 1,
            "max_empty_target_fraction": 1.0,
            "resume_checkpoint": None,
            "save_checkpoint_path": None,
            "last_checkpoint_path": None,
            "best_checkpoint_path": None,
            "save_every_n_steps": 0,
            "history_path": None,
            "run_metadata_path": None,
            "config_snapshot_path": None,
            "teacher_checkpoint_path": None,
        },
        "data": {"dataset_name": "synthtext"},
        "eval": {
            "enabled": False,
            "dataset_name": "icdar2015",
            "canvas_size": 1280,
            "mag_ratio": 1.5,
            "fast": {"enabled": False, "interval": 0, "max_samples": 0},
            "full": {"enabled": False, "interval": 0, "max_samples": 0},
        },
    }


def _base_config() -> ConfigNode:
    return ConfigNode(_base_config_dict())


class CraftModernRunnerTests(unittest.TestCase):
    def test_infinite_batches_restarts_loader_without_caching_cycle(self) -> None:
        runner = Phase2CraftRunner()
        iterator = runner._infinite_batches([1, 2])
        self.assertEqual([next(iterator) for _ in range(5)], [1, 2, 1, 2, 1])

    def test_use_ema_helper_prefers_explicit_flag(self) -> None:
        runner = Phase2CraftRunner()
        config = _base_config()
        self.assertTrue(runner._use_ema(config))
        raw = _base_config_dict()
        raw["train"]["use_ema"] = False
        config = ConfigNode(raw)
        self.assertFalse(runner._use_ema(config))

    def test_refresh_teacher_can_prefill_async_dataset(self) -> None:
        runner = Phase2CraftRunner()
        config = _base_config()
        teacher = _RunnerDummyModel()
        model = deepcopy(teacher)
        ema = ExponentialMovingAverage(decay=0.99)
        ema.initialize(model)
        dataset = _SyncAwareDataset()

        refreshed = runner._refresh_teacher(
            teacher,
            model,
            ema,
            dataset=dataset,
            device=torch.device("cpu"),
            config=config,
            block_until_ready=True,
        )

        self.assertTrue(refreshed)
        self.assertEqual(dataset.sync_wait_flags, [True])

    def test_build_teacher_clones_student_when_refreshing_from_student(self) -> None:
        runner = Phase2CraftRunner()
        config = _base_config()
        config["train"]["refresh_teacher_from_student"] = True
        model = _RunnerDummyModel()
        with torch.no_grad():
            model.head.bias.fill_(3.0)
        ema = ExponentialMovingAverage(decay=0.99)
        ema.initialize(model)
        with torch.no_grad():
            model.head.bias.fill_(7.0)

        teacher = runner._build_teacher(config, torch.device("cpu"), model, ema)

        self.assertIsInstance(teacher, _RunnerDummyModel)
        self.assertIsNot(teacher, model)
        self.assertTrue(
            all(not parameter.requires_grad for parameter in teacher.parameters())
        )
        self.assertTrue(
            torch.allclose(
                teacher.head.bias.detach(),
                torch.full_like(teacher.head.bias.detach(), 3.0),
            )
        )

    def test_build_teacher_requires_ema_when_refreshing_from_student(self) -> None:
        runner = Phase2CraftRunner()
        config = _base_config()
        config["train"]["refresh_teacher_from_student"] = True
        with self.assertRaisesRegex(ValueError, "requires initialized EMA"):
            runner._build_teacher(
                config,
                torch.device("cpu"),
                _RunnerDummyModel(),
                ema=None,
            )
        with self.assertRaisesRegex(ValueError, "requires initialized EMA"):
            runner._build_teacher(
                config,
                torch.device("cpu"),
                _RunnerDummyModel(),
                ema=ExponentialMovingAverage(decay=0.99),
            )

    def test_refresh_teacher_can_keep_static_checkpoint_teacher(self) -> None:
        runner = Phase2CraftRunner()
        config = _base_config()
        config["train"]["refresh_teacher_from_student"] = False
        teacher = _RunnerDummyModel()
        model = _RunnerDummyModel()
        with torch.no_grad():
            teacher.head.bias.fill_(0.0)
            model.head.bias.fill_(7.0)

        refreshed = runner._refresh_teacher(
            teacher,
            model,
            None,
            dataset=None,
            device=torch.device("cpu"),
            config=config,
        )

        self.assertTrue(refreshed)
        self.assertTrue(
            torch.allclose(teacher.head.bias, torch.zeros_like(teacher.head.bias))
        )

    def test_parameter_groups_apply_scales_and_no_decay(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        config = _base_config()
        groups = runner._parameter_groups(model, config)
        self.assertEqual(len(groups), 4)
        self.assertEqual(groups[0]["lr"], 5e-4)
        self.assertEqual(groups[0]["weight_decay"], 0.1)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        self.assertEqual(groups[2]["lr"], 1e-3)
        self.assertEqual(groups[3]["weight_decay"], 0.0)

    def test_training_scheduler_supports_legacy_step_decay(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        raw = _base_config_dict()
        raw["train"]["scheduler"] = "legacy_step_decay"
        raw["train"]["lr_decay_steps"] = [2, 4]
        raw["train"]["lr_decay_gamma"] = 0.2
        config = ConfigNode(raw)
        optimizer = torch.optim.AdamW(
            runner._parameter_groups(model, config),
            lr=float(config.train.lr),
            weight_decay=float(config.train.weight_decay),
        )
        scheduler = build_training_scheduler(optimizer, config)

        lrs = []
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
            scheduler.step()
            lrs.append(max(group["lr"] for group in optimizer.param_groups))

        self.assertAlmostEqual(lrs[0], 1e-3)
        self.assertAlmostEqual(lrs[1], 2e-4)
        self.assertAlmostEqual(lrs[3], 4e-5)

    def test_control_interval_overrides_save_and_full_eval_intervals(self) -> None:
        runner = Phase2CraftRunner()
        raw = _base_config_dict()
        raw["train"]["control_interval"] = 3
        raw["train"]["save_every_n_steps"] = 9
        raw["eval"]["full"]["interval"] = 11
        config = ConfigNode(raw)

        self.assertEqual(runner._save_interval(config), 3)
        self.assertEqual(runner._full_eval_interval(config), 3)

    def test_icdar_mix_batch_sizes_are_explicit(self) -> None:
        runner = Phase2CraftRunner()
        raw = _base_config_dict()
        raw["data"]["dataset_name"] = "icdar2015"
        raw["data"]["use_synthtext"] = True
        raw["data"]["synth_ratio"] = 5
        raw["train"]["batch_size"] = 16
        raw["train"]["real_batch_size"] = 12
        raw["train"]["synth_batch_size"] = 4
        config = ConfigNode(raw)
        self.assertEqual(runner._primary_loader_batch_size(config), 12)
        self.assertEqual(runner._mixed_synth_batch_size(config), 4)

        del raw["train"]["synth_batch_size"]
        config = ConfigNode(raw)
        self.assertEqual(runner._mixed_synth_batch_size(config), 3)

    def test_merge_batches_concatenates_dense_supervision(self) -> None:
        runner = Phase2CraftRunner()
        sample_a = _FakeAdapter().collate_batch([_FakeAdapter().build_train_dataset(None)[0]])
        sample_b = _FakeAdapter().collate_batch([_FakeAdapter().build_train_dataset(None)[1]])
        merged = runner._merge_batches(sample_a, sample_b)
        self.assertEqual(merged.images.shape[0], 2)
        self.assertEqual(merged.targets[0].labels["char_heatmap"].shape[0], 2)
        self.assertEqual(
            merged.targets[0].metadata["source_dataset"],
            ["synthtext", "synthtext"],
        )
        self.assertEqual(
            merged.targets[0].metadata["source_dataset_counts"],
            {"synthtext": 2},
        )
        self.assertEqual(len(merged.metadata), 2)

    def test_runner_completes_fit_and_saves_last_best_and_history(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["last_checkpoint_path"] = str(tmp / "last.pth")
            raw["train"]["best_checkpoint_path"] = str(tmp / "best.pth")
            raw["train"]["history_path"] = str(tmp / "history.json")
            raw["train"]["run_metadata_path"] = str(tmp / "run_metadata.json")
            raw["train"]["config_snapshot_path"] = str(tmp / "config_snapshot.json")
            raw["eval"]["enabled"] = True
            raw["eval"]["fast"]["enabled"] = True
            raw["eval"]["fast"]["interval"] = 1
            raw["eval"]["full"]["enabled"] = True
            raw["eval"]["full"]["interval"] = 2
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ), patch(
                "training.phase2.runner.evaluate_samples",
                side_effect=[
                    {"precision": 0.1, "recall": 0.1, "hmean": 0.1},
                    {"precision": 0.2, "recall": 0.2, "hmean": 0.2},
                    {"precision": 0.3, "recall": 0.3, "hmean": 0.3},
                    {"precision": 0.4, "recall": 0.4, "hmean": 0.4},
                    {"precision": 0.5, "recall": 0.5, "hmean": 0.5},
                    {"precision": 0.6, "recall": 0.6, "hmean": 0.6},
                ],
            ):
                result = runner.fit(model, config)

            self.assertEqual(result["step"], 4)
            self.assertTrue((tmp / "last.pth").exists())
            self.assertFalse((tmp / "last_step4.pth").exists())
            self.assertTrue((tmp / "best.pth").exists())
            self.assertTrue((tmp / "best_step4.pth").exists())
            self.assertTrue((tmp / "history.json").exists())
            self.assertTrue((tmp / "run_metadata.json").exists())
            self.assertTrue((tmp / "config_snapshot.json").exists())
            history = json.loads((tmp / "history.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(history), 2)
            run_metadata = json.loads(
                (tmp / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_metadata["status"], "completed")
            self.assertEqual(run_metadata["reproducibility"]["seed"], 1337)
            self.assertIn("git", run_metadata)
            config_snapshot = json.loads(
                (tmp / "config_snapshot.json").read_text(encoding="utf-8")
            )
            self.assertEqual(config_snapshot["train"]["seed"], 1337)

    def test_runner_completes_fit_without_ema(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["use_ema"] = False
            raw["train"]["last_checkpoint_path"] = str(tmp / "last.pth")
            raw["train"]["run_metadata_path"] = str(tmp / "run_metadata.json")
            raw["train"]["config_snapshot_path"] = str(tmp / "config_snapshot.json")
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(model, config)

            self.assertEqual(result["step"], 4)
            payload = torch.load(tmp / "last.pth", map_location="cpu")
            self.assertIsNone(payload.get("ema_state"))

    def test_runner_writes_failed_metadata_when_fit_raises(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["run_metadata_path"] = str(tmp / "run_metadata.json")
            raw["train"]["config_snapshot_path"] = str(tmp / "config_snapshot.json")
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                side_effect=RuntimeError("boom"),
            ), self.assertRaisesRegex(RuntimeError, "boom"):
                runner.fit(model, config)

            run_metadata = json.loads(
                (tmp / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_metadata["status"], "failed")
            self.assertEqual(run_metadata["result"]["error_type"], "RuntimeError")
            self.assertEqual(run_metadata["result"]["error_message"], "boom")

    def test_periodic_checkpoint_updates_last_without_step_snapshots_by_default(
        self,
    ) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["last_checkpoint_path"] = str(tmp / "last.pth")
            raw["train"]["save_every_n_steps"] = 1
            raw["train"]["max_steps"] = 1
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(model, config)

            self.assertEqual(result["step"], 1)
            self.assertTrue((tmp / "last.pth").exists())
            self.assertFalse((tmp / "last_step1.pth").exists())

    def test_periodic_checkpoint_keeps_step_snapshots_when_enabled(
        self,
    ) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["last_checkpoint_path"] = str(tmp / "last.pth")
            raw["train"]["save_every_n_steps"] = 1
            raw["train"]["keep_step_checkpoints"] = True
            raw["train"]["max_steps"] = 1
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(model, config)

            self.assertEqual(result["step"], 1)
            self.assertTrue((tmp / "last.pth").exists())
            self.assertTrue((tmp / "last_step1.pth").exists())

    def test_runner_writes_train_log_and_step_checkpoint_names(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _base_config_dict()
            raw["train"]["last_checkpoint_path"] = str(tmp / "last.pth")
            raw["train"]["log_path"] = str(tmp / "train.log")
            raw["train"]["save_every_n_steps"] = 1
            raw["train"]["max_steps"] = 1
            raw["train"]["log_every_n_steps"] = 1
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                runner.fit(model, config)

            log_text = (tmp / "train.log").read_text(encoding="utf-8")
            self.assertIn("starting run", log_text)
            self.assertIn("progress step=1/1", log_text)
            self.assertIn("checkpoint label=last step=1", log_text)
            self.assertFalse((tmp / "last_step1.pth").exists())

    def test_icdar_teacher_refresh_updates_dataset_periodically(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        teacher = _RunnerDummyModel()
        adapter = _TeacherAwareAdapter()
        raw = _base_config_dict()
        raw["data"]["dataset_name"] = "icdar2015"
        raw["train"]["max_steps"] = 2
        raw["train"]["teacher_refresh_interval"] = 1
        raw["train"]["teacher_checkpoint_path"] = "dummy-teacher.pth"
        config = ConfigNode(raw)

        with patch.object(
            Phase2CraftRunner,
            "_build_adapter",
            return_value=adapter,
        ), patch.object(
            Phase2CraftRunner,
            "_build_teacher",
            return_value=teacher,
        ):
            result = runner.fit(model, config)

        self.assertEqual(result["step"], 2)
        self.assertGreaterEqual(adapter.dataset.teacher_updates, 3)
        self.assertEqual(adapter.dataset.device_updates, [0, 0, 0])
        self.assertEqual(teacher.eval_forward_calls, 0)

    def test_guarded_teacher_update_rejects_degraded_full_eval(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        teacher = _RunnerDummyModel()
        adapter = _TeacherAwareAdapter()
        raw = _base_config_dict()
        raw["data"]["dataset_name"] = "icdar2015"
        raw["train"]["max_steps"] = 2
        raw["train"]["teacher_update_policy"] = "on_full_eval_accept"
        raw["train"]["teacher_accept_max_hmean_drop"] = 0.01
        raw["train"]["teacher_checkpoint_path"] = "dummy-teacher.pth"
        raw["eval"]["enabled"] = True
        raw["eval"]["full"]["enabled"] = True
        raw["eval"]["full"]["interval"] = 1
        config = ConfigNode(raw)

        with patch.object(
            Phase2CraftRunner,
            "_build_adapter",
            return_value=adapter,
        ), patch.object(
            Phase2CraftRunner,
            "_build_teacher",
            return_value=teacher,
        ), patch(
            "training.phase2.runner.evaluate_samples",
            side_effect=[
                {"precision": 0.5, "recall": 0.5, "hmean": 0.5},
                {"precision": 0.4, "recall": 0.4, "hmean": 0.4},
            ],
        ):
            result = runner.fit(model, config)

        self.assertEqual(result["step"], 2)
        self.assertEqual(adapter.dataset.teacher_updates, 2)
        self.assertEqual(adapter.dataset.device_updates, [0, 0])

    def test_collapse_guard_stops_after_zero_full_eval(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        raw = _base_config_dict()
        raw["train"]["max_steps"] = 3
        raw["train"]["collapse_guard_enabled"] = True
        raw["eval"]["enabled"] = True
        raw["eval"]["full"]["enabled"] = True
        raw["eval"]["full"]["interval"] = 1
        config = ConfigNode(raw)

        with patch.object(
            Phase2CraftRunner,
            "_build_adapter",
            return_value=_FakeAdapter(),
        ), patch(
            "training.phase2.runner.evaluate_samples",
            side_effect=[
                {"precision": 0.5, "recall": 0.5, "hmean": 0.5},
                {"precision": 0.0, "recall": 0.0, "hmean": 0.0},
            ],
        ):
            result = runner.fit(model, config)

        self.assertEqual(result["step"], 2)
        self.assertTrue(result["stopped_early"])
        self.assertIn("collapse guard", result["stop_reason"])

    def test_early_stopping_uses_full_validation(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        raw = _base_config_dict()
        raw["train"]["max_steps"] = 10
        raw["train"]["early_stopping"] = True
        raw["train"]["patience"] = 0
        raw["eval"]["enabled"] = True
        raw["eval"]["full"]["enabled"] = True
        raw["eval"]["full"]["interval"] = 1
        raw["eval"]["fast"]["enabled"] = False
        config = ConfigNode(raw)
        with patch.object(
            Phase2CraftRunner,
            "_build_adapter",
            return_value=_FakeAdapter(),
        ), patch(
            "training.phase2.runner.evaluate_samples",
            side_effect=[
                {"precision": 0.2, "recall": 0.2, "hmean": 0.2},
                {"precision": 0.2, "recall": 0.2, "hmean": 0.2},
            ],
        ):
            result = runner.fit(model, config)
        self.assertTrue(result["stopped_early"])
        self.assertIn("no improvement", result["stop_reason"])

    def test_resume_restores_runner_state(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "resume.pth"
            config = _base_config()
            optimizer = torch.optim.AdamW(
                runner._parameter_groups(model, config),
                lr=float(config.train.lr),
                weight_decay=float(config.train.weight_decay),
            )
            scheduler = build_warmup_cosine_scheduler(
                optimizer,
                total_steps=int(config.train.max_steps),
                warmup_steps=int(config.train.warmup_steps),
                min_lr_ratio=float(config.train.min_lr_ratio),
            )
            optimizer.zero_grad(set_to_none=True)
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
            scheduler.step()
            ema = ExponentialMovingAverage(decay=0.99)
            ema.initialize(model)
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": 3,
                    "optimizer": optimizer.state_dict(),
                    "ema_state": ema.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": 0.7,
                    "best_metric_name": "hmean",
                    "no_improve_evals": 1,
                    "full_eval_count": 2,
                    "history": [],
                },
                checkpoint_path,
            )
            raw = _base_config_dict()
            raw["train"]["resume_checkpoint"] = str(checkpoint_path)
            raw["train"]["max_steps"] = 3
            raw["train"]["run_metadata_path"] = str(Path(tmpdir) / "run_metadata.json")
            config = ConfigNode(raw)
            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(model, config)
            self.assertEqual(result["step"], 3)
            self.assertEqual(result["best_metric"], 0.7)
            run_metadata = json.loads(
                (Path(tmpdir) / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_metadata["run_mode"], "resume")

    def test_resume_clears_stale_early_stopping_when_disabled(self) -> None:
        runner = Phase2CraftRunner()
        model = _RunnerDummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "resume_early_stop.pth"
            model.save_checkpoint(
                checkpoint_path,
                step=3,
                extra={
                    "stopped_early": True,
                    "stop_reason": "no improvement in hmean for 3 full evals",
                    "no_improve_evals": 3,
                    "full_eval_count": 4,
                    "best_metric": 0.7,
                    "best_metric_name": "hmean",
                    "history": [],
                },
            )
            raw = _base_config_dict()
            raw["train"]["resume_checkpoint"] = str(checkpoint_path)
            raw["train"]["max_steps"] = 4
            raw["train"]["early_stopping"] = False
            raw["eval"]["enabled"] = False
            config = ConfigNode(raw)
            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(model, config)

            self.assertEqual(result["step"], 4)
            self.assertFalse(result["stopped_early"])
            self.assertIsNone(result["stop_reason"])

    def test_init_checkpoint_loads_model_without_advancing_resume_state(self) -> None:
        runner = Phase2CraftRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "init.pth"
            source_model = _RunnerDummyModel()
            with torch.no_grad():
                source_model.head.bias.fill_(3.0)
            source_model.save_checkpoint(checkpoint_path, step=9)

            raw = _base_config_dict()
            raw["train"]["init_checkpoint_path"] = str(checkpoint_path)
            raw["train"]["max_steps"] = 1
            config = ConfigNode(raw)
            target_model = _RunnerDummyModel()
            runner._maybe_load_init_checkpoint(
                target_model, config, torch.device(config.train.device)
            )
            self.assertTrue(
                torch.allclose(
                    target_model.head.bias.detach(),
                    torch.full_like(target_model.head.bias.detach(), 3.0),
                )
            )

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(target_model, config)

            self.assertEqual(result["step"], 1)

    def test_init_checkpoint_initializes_ema_from_loaded_weights(self) -> None:
        runner = Phase2CraftRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            checkpoint_path = tmp / "init.pth"
            last_checkpoint_path = tmp / "last.pth"

            source_model = _RunnerDummyModel()
            with torch.no_grad():
                source_model.head.bias.fill_(3.0)
            source_model.save_checkpoint(checkpoint_path, step=9)

            raw = _base_config_dict()
            raw["train"]["init_checkpoint_path"] = str(checkpoint_path)
            raw["train"]["last_checkpoint_path"] = str(last_checkpoint_path)
            raw["train"]["max_steps"] = 0
            config = ConfigNode(raw)

            with patch.object(
                Phase2CraftRunner,
                "_build_adapter",
                return_value=_FakeAdapter(),
            ):
                result = runner.fit(_RunnerDummyModel(), config)

            self.assertEqual(result["step"], 0)
            payload = torch.load(last_checkpoint_path, map_location="cpu")
            ema_shadow = payload["ema_state"]["shadow"]
            self.assertTrue(
                torch.allclose(
                    ema_shadow["head.bias"],
                    torch.full_like(ema_shadow["head.bias"], 3.0),
                )
            )

    def test_freeze_backbone_helper_changes_trainability(self) -> None:
        model = _RunnerDummyModel()
        model.set_backbone_trainable(False)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        model.set_backbone_trainable(True)
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

    def test_icdar_training_requires_teacher_checkpoint(self) -> None:
        raw = _base_config_dict()
        raw["data"]["dataset_name"] = "icdar2015"
        raw["train"]["refresh_teacher_from_student"] = False
        config = ConfigNode(raw)
        with self.assertRaises(ValueError):
            Phase2CraftRunner().fit(_RunnerDummyModel(), config)
