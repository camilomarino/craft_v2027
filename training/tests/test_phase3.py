from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import cv2
from torch.utils.data import DataLoader

from training.common import build_model_from_family, load_model_for_eval
from training.common.interfaces import DetectionTarget, DetectorModel, ModelBatch
from training.phase3 import Phase3CraftRunner
from training.phase3.config.load_config import ConfigNode, load_config
from training.phase3.datasets.adapters import (
    Phase3IcdarWordCropDataset,
    Phase3WordCropDataset,
    _build_word_crop_arrays,
    _resize_targets_keep_ratio_pad,
)
from training.phase3.datasets.async_icdar import AsyncPseudoLabelIcdarDataset
from training.phase3.models import ConvNextCraftModel
from training.phase3.runner import TrainLoopState
from training.phase3.train import build_model
from data.gaussian import GaussianBuilder


def _tiny_phase3_config() -> ConfigNode:
    return ConfigNode(load_config("phase3/synth_smoke"))


class _Phase3FakeDenseDataset:
    def __init__(self, *, dataset_name: str) -> None:
        self.dataset_name = dataset_name

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict:
        return {
            "image": torch.zeros((3, 64, 64), dtype=torch.float32),
            "char_heatmap": torch.zeros((32, 32), dtype=torch.float32),
            "affinity_heatmap": torch.zeros((32, 32), dtype=torch.float32),
            "confidence_mask": torch.ones((32, 32), dtype=torch.float32),
            "metadata": {
                "sample_index": index,
                "dataset_name": self.dataset_name,
                "output_size": 64,
            },
        }


def _collate_fake_dense_batch(samples: list[dict]) -> ModelBatch:
    images = torch.stack([sample["image"] for sample in samples], dim=0)
    char = torch.stack([sample["char_heatmap"] for sample in samples], dim=0)
    affinity = torch.stack([sample["affinity_heatmap"] for sample in samples], dim=0)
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
                metadata={"source_dataset_counts": {}},
            )
        ],
        metadata=[sample["metadata"] for sample in samples],
    )


class _Phase3FakeAdapter:
    def build_train_dataset(self, config):
        return _Phase3FakeDenseDataset(dataset_name=str(config.data.dataset_name))

    def collate_batch(self, samples):
        return _collate_fake_dense_batch(samples)

    def build_eval_dataset(self, config):
        return []


class CraftModernPhase3Tests(unittest.TestCase):
    def test_phase3_config_resolves_convnext_defaults(self) -> None:
        config = _tiny_phase3_config()
        self.assertEqual(config.model.use_hf_backbone, False)
        self.assertEqual(config.model.encoder_dims, [16, 32, 64, 128])
        self.assertEqual(config.model.decoder_channels, [64, 48, 32, 24, 16])
        self.assertEqual(config.model.pyramid_channels, 24)
        self.assertEqual(config.model.detail_channels, 16)
        self.assertEqual(config.model.head_channels, 16)
        self.assertEqual(config.model.decoder_norm, "groupnorm")
        self.assertEqual(config.train.layer_decay, 0.8)
        self.assertIn("/training/phase3/exp", config.train.log_path)

    def test_phase3_prunes_non_best_step_checkpoints_when_disabled(self) -> None:
        config = _tiny_phase3_config()
        config.train.keep_step_checkpoints = False
        runner = Phase3CraftRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            last_path = tmp / "last.pth"
            old_last_step = tmp / "last_step250.pth"
            old_last_step.write_text("old", encoding="utf-8")
            runner._prune_step_checkpoints(str(last_path))
            self.assertFalse(old_last_step.exists())

            best_path = tmp / "best.pth"
            old_best_step = tmp / "best_step10000.pth"
            new_best_step = tmp / "best_step20000.pth"
            old_best_step.write_text("old", encoding="utf-8")
            new_best_step.write_text("new", encoding="utf-8")
            runner._prune_step_checkpoints(
                str(best_path),
                keep_paths={str(new_best_step)},
            )
            self.assertFalse(old_best_step.exists())
            self.assertTrue(new_best_step.exists())
            self.assertFalse(runner._should_write_step_checkpoint(config, label="last"))
            self.assertTrue(runner._should_write_step_checkpoint(config, label="best"))

    def test_phase3_icdar_config_uses_guarded_control_interval(self) -> None:
        config = ConfigNode(load_config("phase3/icdar2015_full"))
        runner = Phase3CraftRunner()
        self.assertEqual(config.train.control_interval, 250)
        self.assertEqual(runner._save_interval(config), 250)
        self.assertEqual(runner._full_eval_interval(config), 250)
        self.assertEqual(config.train.teacher_update_policy, "on_full_eval_accept")
        self.assertTrue(config.train.collapse_guard_enabled)
        self.assertEqual(config.train.scheduler, "legacy_step_decay")
        self.assertIn("icdar2015_full_guarded", config.train.log_path)

    def test_build_phase3_model_from_smoke_config(self) -> None:
        model = build_model(_tiny_phase3_config())
        self.assertIsInstance(model, DetectorModel)
        self.assertEqual(model.model_name, "craft_phase3_convnext")

    def test_phase3_native_backbone_size_is_configurable(self) -> None:
        raw = load_config("phase3/synth_smoke")
        raw["model"]["encoder_depths"] = [1, 1, 1, 1]
        raw["model"]["encoder_dims"] = [8, 16, 32, 64]
        raw["model"]["decoder_channels"] = [32, 24, 16, 12, 8]
        raw["model"]["pyramid_channels"] = 12
        raw["model"]["detail_channels"] = 8
        raw["model"]["head_channels"] = 8
        config = ConfigNode(raw)
        model = build_model(config)
        self.assertEqual(model.encoder.channels, [8, 16, 32, 64])
        batch = ConvNextCraftModel.build_batch(torch.randn(1, 3, 64, 64))
        outputs = model.forward_train(batch)
        self.assertEqual(outputs.char_heatmap.shape, (1, 1, 32, 32))

    def test_multiscale_specs_use_constant_pixel_batch_sizes(self) -> None:
        raw = load_config("phase3/synth_smoke")
        raw["data"]["output_size"] = 768
        raw["train"]["batch_size"] = 12
        raw["train"]["multiscale"] = {
            "enabled": True,
            "base_output_size": 768,
            "batch_size_policy": "constant_pixels",
            "sizes": [
                {"output_size": 512, "weight": 0.1},
                {"output_size": 768, "weight": 0.3},
                {"output_size": 1024, "weight": 0.3},
                {"output_size": 2048, "weight": 0.3},
            ],
        }
        specs = Phase3CraftRunner()._multiscale_specs(
            ConfigNode(raw),
            primary_batch_size=12,
            synth_batch_size=0,
        )
        self.assertEqual([spec["output_size"] for spec in specs], [512, 768, 1024, 2048])
        self.assertEqual([spec["batch_size"] for spec in specs], [27, 12, 7, 2])

    def test_word_crop_batch_size_is_separate_from_multiscale_specs(self) -> None:
        raw = load_config("phase3/synth_smoke")
        raw["data"]["output_size"] = 768
        raw["train"]["batch_size"] = 12
        raw["train"]["word_crops"] = {
            "enabled": True,
            "batch_size": 32,
        }
        raw["train"]["multiscale"] = {
            "enabled": True,
            "base_output_size": 768,
            "batch_size_policy": "constant_pixels",
            "sizes": [
                {"output_size": 512, "weight": 0.1},
                {"output_size": 768, "weight": 0.3},
                {"output_size": 1024, "weight": 0.3},
                {"output_size": 2048, "weight": 0.3},
            ],
        }
        runner = Phase3CraftRunner()
        config = ConfigNode(raw)
        specs = runner._multiscale_specs(
            config,
            primary_batch_size=12,
            synth_batch_size=0,
        )
        self.assertTrue(all("word_crop_batch_size" not in spec for spec in specs))
        self.assertEqual(
            runner._word_crop_batch_size(
                config,
                primary_batch_size=12,
                synth_batch_size=0,
            ),
            32,
        )

    def test_multiscale_synth_batch_size_can_be_disabled_per_scale(self) -> None:
        raw = load_config("phase3/icdar2015_smoke")
        raw["data"]["output_size"] = 768
        raw["train"]["real_batch_size"] = 10
        raw["train"]["synth_batch_size"] = 2
        raw["train"]["multiscale"] = {
            "enabled": True,
            "base_output_size": 768,
            "batch_size_policy": "constant_pixels",
            "sizes": [
                {
                    "output_size": 2048,
                    "batch_size": 1,
                    "synth_batch_size": 0,
                    "weight": 1.0,
                },
            ],
        }
        runner = Phase3CraftRunner()
        config = ConfigNode(raw)
        specs = runner._multiscale_specs(
            config,
            primary_batch_size=10,
            synth_batch_size=2,
        )
        self.assertEqual(specs[0]["batch_size"], 1)
        self.assertEqual(specs[0]["synth_batch_size"], 0)

        scaled = runner._config_for_scale(config, specs[0], dataset_name="icdar2015")
        self.assertEqual(scaled.train.real_batch_size, 1)
        self.assertEqual(scaled.train.synth_batch_size, 0)

    def test_keep_ratio_resize_pads_without_training_on_padding(self) -> None:
        image = np.full((20, 40, 3), 200, dtype=np.uint8)
        region = np.ones((20, 40), dtype=np.float32)
        affinity = np.ones((20, 40), dtype=np.float32) * 0.5
        confidence = np.ones((20, 40), dtype=np.float32)
        resized = _resize_targets_keep_ratio_pad(
            [image, region, affinity, confidence],
            output_size=64,
            mean=[0.5, 0.5, 0.5],
            resize_config={
                "mode": "keep_ratio_pad",
                "pad_image_value": "mean",
                "pad_confidence_value": 0.0,
            },
        )
        resized_image, resized_region, resized_affinity, resized_confidence = resized
        self.assertEqual(resized_image.shape, (64, 64, 3))
        self.assertEqual(resized_region.shape, (64, 64))
        self.assertEqual(resized_affinity.shape, (64, 64))
        self.assertEqual(resized_confidence.shape, (64, 64))
        self.assertTrue(np.all(resized_confidence[:16] == 0.0))
        self.assertTrue(np.all(resized_confidence[48:] == 0.0))
        self.assertTrue(np.all(resized_confidence[16:48] == 1.0))
        self.assertTrue(np.all(resized_image[:16] == 128))

    def test_word_crop_arrays_match_teacher_crop_geometry(self) -> None:
        image = np.full((48, 96, 3), 200, dtype=np.uint8)
        word_bbox = np.array([[8, 12], [88, 12], [88, 36], [8, 36]], dtype=np.float32)
        char_boxes = np.array(
            [
                [[8, 12], [28, 12], [28, 36], [8, 36]],
                [[28, 12], [48, 12], [48, 36], [28, 36]],
                [[48, 12], [68, 12], [68, 36], [48, 36]],
                [[68, 12], [88, 12], [88, 36], [68, 36]],
            ],
            dtype=np.float32,
        )
        gaussian_builder = GaussianBuilder(
            32,
            6,
            [0.5, 0.5],
            [0.5, 0.5],
        )
        word_image, region, affinity, confidence = _build_word_crop_arrays(
            image=image,
            word_bbox=word_bbox,
            char_boxes=char_boxes,
            word="test",
            gaussian_builder=gaussian_builder,
            target_height=32,
            max_width=128,
            mean=[0.5, 0.5, 0.5],
        )
        self.assertEqual(word_image.shape, (32, 128, 3))
        self.assertEqual(region.shape, (32, 128))
        self.assertEqual(affinity.shape, (32, 128))
        self.assertEqual(confidence.shape, (32, 128))
        self.assertGreater(float(region.max()), 0.0)
        self.assertGreater(float(affinity.max()), 0.0)
        self.assertEqual(float(confidence[:, :100].max()), 1.0)
        self.assertEqual(float(confidence[:, 120:].max()), 0.0)

    def test_word_crop_can_randomize_offset_and_supervise_padding(self) -> None:
        image = np.full((48, 96, 3), 200, dtype=np.uint8)
        word_bbox = np.array([[8, 12], [88, 12], [88, 36], [8, 36]], dtype=np.float32)
        char_boxes = np.array(
            [
                [[8, 12], [28, 12], [28, 36], [8, 36]],
                [[28, 12], [48, 12], [48, 36], [28, 36]],
                [[48, 12], [68, 12], [68, 36], [48, 36]],
                [[68, 12], [88, 12], [88, 36], [68, 36]],
            ],
            dtype=np.float32,
        )
        gaussian_builder = GaussianBuilder(32, 6, [0.5, 0.5], [0.5, 0.5])
        with patch("training.phase3.datasets.adapters.random.randint", return_value=11):
            word_image, region, affinity, confidence = _build_word_crop_arrays(
                image=image,
                word_bbox=word_bbox,
                char_boxes=char_boxes,
                word="test",
                gaussian_builder=gaussian_builder,
                target_height=32,
                max_width=128,
                mean=[0.5, 0.5, 0.5],
                random_horizontal_offset=True,
                supervise_padding=True,
            )

        self.assertEqual(word_image.shape, (32, 128, 3))
        self.assertTrue(np.all(word_image[:, :11] == 128))
        self.assertTrue(np.all(region[:, :11] == 0.0))
        self.assertTrue(np.all(affinity[:, :11] == 0.0))
        self.assertTrue(np.all(confidence == 1.0))
        self.assertGreater(float(region[:, 11:].max()), 0.0)

    def test_blank_word_crop_sample_is_fully_negative(self) -> None:
        class TestWordCropDataset(Phase3WordCropDataset):
            dataset_name = "test_word"

        dataset = TestWordCropDataset(
            output_size=64,
            mean=[0.485, 0.456, 0.406],
            variance=[0.229, 0.224, 0.225],
            gauss_init_size=32,
            gauss_sigma=6,
            enlarge_region=[0.5, 0.5],
            enlarge_affinity=[0.5, 0.5],
            word_crops=ConfigNode(
                {
                    "target_height": 32,
                    "max_width": 128,
                    "blank_image_value": "zero",
                }
            ),
        )
        sample = dataset._blank_negative_sample(7)

        self.assertEqual(sample["image"].shape, (3, 32, 128))
        self.assertEqual(sample["char_heatmap"].shape, (16, 64))
        self.assertEqual(sample["affinity_heatmap"].shape, (16, 64))
        self.assertTrue(torch.all(sample["char_heatmap"] == 0))
        self.assertTrue(torch.all(sample["affinity_heatmap"] == 0))
        self.assertTrue(torch.all(sample["confidence_mask"] == 1))
        self.assertTrue(sample["metadata"]["word_crop_blank"])
        self.assertFalse(sample["metadata"]["word_crop_valid"])

    def test_icdar_pseudo_cache_writes_valid_word_crop_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "ch4_training_images"
            gt_dir = root / "ch4_training_localization_transcription_gt"
            image_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            image = np.full((32, 64, 3), 200, dtype=np.uint8)
            cv2.imwrite(str(image_dir / "img_1.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            (gt_dir / "gt_img_1.txt").write_text(
                "0,0,40,0,40,16,0,16,HI\n"
                "42,0,62,0,62,16,42,16,BAD\n"
                "0,20,20,20,20,31,0,31,###\n",
                encoding="utf-8",
            )
            pseudo_cache = {
                "enabled": True,
                "cache_dir": str(root / "pseudo-cache"),
                "refresh_device": "cpu",
                "prefill_before_training": True,
                "async_updates": False,
                "word_crop_cache_enabled": True,
                "word_crop_cache_dir": str(root / "word-crop-cache"),
                "word_crop_target_height": 32,
                "word_crop_max_width": 128,
                "word_crop_min_confidence": 1.0,
            }
            aug = ConfigNode(
                {
                    "random_scale": {"option": False},
                    "random_rotate": {"option": False},
                    "random_crop": {"option": False, "version": "random_resize_crop"},
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {"option": False},
                }
            )
            async_dataset = AsyncPseudoLabelIcdarDataset(
                output_size=64,
                data_dir=str(root),
                saved_gt_dir=None,
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=32,
                gauss_sigma=6,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
                watershed_param={"version": "skimage"},
                pseudo_vis_opt=False,
                do_not_care_label=["###", ""],
                pseudo_cache=pseudo_cache,
            )
            refresh_dataset = async_dataset._build_refresh_dataset()
            refresh_dataset.update_model(torch.nn.Identity())
            refresh_dataset.update_device(0)
            with patch.object(
                refresh_dataset.pseudo_charbox_builder,
                "build_char_box",
                side_effect=[
                    (
                        np.asarray(
                            [
                                [[0, 0], [20, 0], [20, 16], [0, 16]],
                                [[20, 0], [40, 0], [40, 16], [20, 16]],
                            ],
                            dtype=np.float32,
                        ),
                        1.0,
                        True,
                    ),
                    (
                        np.asarray(
                            [
                                [[42, 0], [49, 0], [49, 16], [42, 16]],
                                [[49, 0], [56, 0], [56, 16], [49, 16]],
                                [[56, 0], [62, 0], [62, 16], [56, 16]],
                            ],
                            dtype=np.float32,
                        ),
                        0.5,
                        True,
                    ),
                ],
            ):
                cached_entry = async_dataset._build_cached_entry(refresh_dataset, 0)
            self.assertEqual(len(cached_entry), 8)
            self.assertEqual(cached_entry[0], "img_1.jpg")
            self.assertEqual(cached_entry[1].shape, image.shape)

            payload = (
                "img_1.jpg",
                image,
                np.asarray(
                    [
                        [[0, 0], [40, 0], [40, 16], [0, 16]],
                        [[42, 0], [62, 0], [62, 16], [42, 16]],
                        [[0, 20], [20, 20], [20, 31], [0, 31]],
                    ],
                    dtype=np.float32,
                ),
                ["HI", "BAD", "###"],
                [
                    np.asarray(
                        [
                            [[0, 0], [20, 0], [20, 16], [0, 16]],
                            [[20, 0], [40, 0], [40, 16], [20, 16]],
                        ],
                        dtype=np.float32,
                    ),
                    np.asarray(
                        [
                            [[42, 0], [49, 0], [49, 16], [42, 16]],
                            [[49, 0], [56, 0], [56, 16], [49, 16]],
                            [[56, 0], [62, 0], [62, 16], [56, 16]],
                        ],
                        dtype=np.float32,
                    ),
                ],
                ["HI", "BAD"],
                [1.0, 0.5],
                [True, True],
            )

            with patch.object(
                async_dataset,
                "_build_pseudo_label_payload",
                return_value=payload,
            ):
                async_dataset.load_data(0)
            async_dataset.close()

            data = ConfigNode(
                {
                    "root": str(root),
                    "pseudo_cache": {"cache_dir": str(root / "pseudo-cache")},
                    "do_not_care_label": ["###", ""],
                    "sample": -1,
                    "output_size": 64,
                    "mean": [0.485, 0.456, 0.406],
                    "variance": [0.229, 0.224, 0.225],
                    "gauss_init_size": 32,
                    "gauss_sigma": 6,
                    "enlarge_region": [0.5, 0.5],
                    "enlarge_affinity": [0.5, 0.5],
                }
            )
            word_dataset = Phase3IcdarWordCropDataset(
                data=data,
                word_crops=ConfigNode(
                    {
                        "cache_dir": str(root / "word-crop-cache"),
                        "target_height": 32,
                        "max_width": 128,
                        "min_confidence": 1.0,
                        "manifest_refresh_interval": 1,
                    }
                ),
            )

            self.assertEqual(len(word_dataset), 2)
            sample = word_dataset[0]
            self.assertEqual(sample["image"].shape, (3, 32, 128))
            self.assertEqual(sample["char_heatmap"].shape, (16, 64))
            self.assertEqual(sample["affinity_heatmap"].shape, (16, 64))
            self.assertEqual(sample["metadata"]["word"], "HI")
            self.assertEqual(sample["metadata"]["word_index"], 0)
            self.assertEqual(sample["metadata"]["char_boxes"].shape, (2, 4, 2))
            self.assertEqual(sample["metadata"]["word_bbox"].shape, (4, 2))
            self.assertEqual(sample["metadata"]["pseudo_cache_version"], 0)
            self.assertAlmostEqual(
                float(sample["metadata"]["word_crop_confidence"]),
                1.0,
            )
            self.assertGreater(float(sample["char_heatmap"].max()), 0.0)
            self.assertEqual(float(sample["confidence_mask"].max()), 1.0)
            nearest_sample = word_dataset[1]
            self.assertEqual(nearest_sample["metadata"]["word"], "HI")

    def test_runner_can_train_word_crop_only_step(self) -> None:
        raw = load_config("phase3/synth_smoke")
        raw["train"]["max_steps"] = 1
        raw["train"]["batch_size"] = 1
        raw["train"]["use_ema"] = False
        raw["train"]["word_crops"] = {
            "enabled": True,
            "batch_size": 2,
            "step_probability": 1.0,
            "num_workers": 0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw["train"]["run_metadata_path"] = str(tmp / "run_metadata.json")
            raw["train"]["config_snapshot_path"] = str(tmp / "config_snapshot.json")
            raw["train"]["log_path"] = str(tmp / "train.log")
            config = ConfigNode(raw)
            word_loader = DataLoader(
                _Phase3FakeDenseDataset(dataset_name="word_crop"),
                batch_size=2,
                shuffle=False,
                collate_fn=_collate_fake_dense_batch,
            )

            runner = Phase3CraftRunner()
            with patch.object(
                Phase3CraftRunner,
                "_build_adapter",
                return_value=_Phase3FakeAdapter(),
            ), patch.object(
                Phase3CraftRunner,
                "_make_word_crop_loader",
                return_value=word_loader,
            ):
                result = runner.fit(build_model(config), config)

            self.assertEqual(result["step"], 1)
            log_text = (tmp / "train.log").read_text(encoding="utf-8")
            self.assertIn("step_mode=word_crop", log_text)
            self.assertIn("word_crop_maploss=", log_text)
            self.assertIn("word_source_mix=word_crop:2", log_text)

    def test_common_loader_builds_phase3_model(self) -> None:
        model = build_model_from_family("craft_phase3_convnext", _tiny_phase3_config())
        self.assertIsInstance(model, ConvNextCraftModel)

    def test_forward_outputs_dense_heatmaps_at_stride_two(self) -> None:
        model = build_model(_tiny_phase3_config())
        batch = ConvNextCraftModel.build_batch(torch.randn(2, 3, 64, 64))
        outputs = model.forward_train(batch)
        self.assertEqual(outputs.char_heatmap.shape, (2, 1, 32, 32))
        self.assertEqual(outputs.affinity_heatmap.shape, (2, 1, 32, 32))
        self.assertEqual(outputs.features["decoder"].shape[-2:], (32, 32))
        self.assertEqual(outputs.metadata["output_stride"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA autocast test requires GPU")
    def test_forward_eval_uses_cuda_autocast_when_amp_enabled(self) -> None:
        raw = load_config("phase3/synth_smoke")
        raw["model"]["amp"] = True
        model = build_model(ConfigNode(raw)).to(torch.device("cuda:0"))
        batch = ConvNextCraftModel.build_batch(
            torch.randn(1, 3, 64, 64, device=torch.device("cuda:0"))
        )
        with patch("torch.autocast", wraps=torch.autocast) as autocast:
            outputs = model.forward_eval(batch)
        self.assertTrue(outputs.char_heatmap.is_cuda)
        self.assertTrue(
            any(
                call.kwargs.get("device_type") == "cuda"
                and call.kwargs.get("enabled") is True
                for call in autocast.call_args_list
            )
        )

    def test_decoder_uses_groupnorm_and_small_heatmap_head_init(self) -> None:
        model = build_model(_tiny_phase3_config())
        group_norms = [
            module for module in model.decoder.modules() if isinstance(module, torch.nn.GroupNorm)
        ]
        self.assertGreater(len(group_norms), 0)
        final_conv = model.decoder.conv_cls[-1]
        self.assertIsInstance(final_conv, torch.nn.Conv2d)
        self.assertEqual(final_conv.weight.shape[0], 2)
        self.assertLess(float(final_conv.weight.detach().std()), 0.03)

    def test_parameter_groups_apply_layerwise_lr_decay(self) -> None:
        config = _tiny_phase3_config()
        model = build_model(config)
        groups = model.build_parameter_groups(config)
        lrs = sorted({round(float(group["lr"]), 12) for group in groups})
        head_lr = round(float(config.train.lr) * float(config.train.head_lr_scale), 12)
        max_backbone_lr = round(
            float(config.train.lr) * float(config.train.backbone_lr_scale),
            12,
        )
        self.assertIn(head_lr, lrs)
        self.assertIn(max_backbone_lr, lrs)
        self.assertLess(min(lrs), max_backbone_lr)
        self.assertGreaterEqual(len(lrs), 4)

    def test_backbone_freeze_switches_trainability_and_mode(self) -> None:
        model = build_model(_tiny_phase3_config())
        self.assertTrue(model.encoder.training)
        model.set_backbone_trainable(False)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        self.assertFalse(model.encoder.training)
        model.set_backbone_trainable(True)
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(model.encoder.training)

    def test_runner_backbone_freeze_policy_tracks_step(self) -> None:
        runner = Phase3CraftRunner()
        raw = load_config("phase3/synth_smoke")
        raw["train"]["freeze_backbone"] = True
        raw["train"]["freeze_backbone_steps"] = 2
        config = ConfigNode(raw)
        self.assertFalse(
            runner._desired_backbone_trainable(TrainLoopState(step=0), config)
        )
        self.assertFalse(
            runner._desired_backbone_trainable(TrainLoopState(step=1), config)
        )
        self.assertTrue(
            runner._desired_backbone_trainable(TrainLoopState(step=2), config)
        )

    def test_compute_loss_uses_dense_targets(self) -> None:
        model = build_model(_tiny_phase3_config())
        images = torch.randn(1, 3, 64, 64)
        target = torch.zeros(1, 32, 32)
        mask = torch.ones(1, 32, 32)
        batch = ConvNextCraftModel.build_batch(
            images,
            char_heatmap=target,
            affinity_heatmap=target,
            confidence_mask=mask,
        )
        outputs = model.forward_train(batch)

        def criterion(
            target_char,
            target_affinity,
            pred_char,
            pred_affinity,
            confidence_mask,
            neg_rto,
            n_min_neg,
        ):
            del neg_rto, n_min_neg
            return (
                ((pred_char - target_char) ** 2)
                + ((pred_affinity - target_affinity) ** 2)
            ).mul(confidence_mask).mean()

        loss = model.compute_loss(
            outputs,
            batch,
            criterion,
            neg_rto=1.0,
            n_min_neg=1000,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("total", outputs.losses)

    def test_checkpoint_round_trip(self) -> None:
        model = build_model(_tiny_phase3_config())
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "phase3.pth"
            model.save_checkpoint(checkpoint_path, step=7)
            restored = build_model(_tiny_phase3_config())
            checkpoint = restored.load_from_checkpoint(checkpoint_path, map_location="cpu")
        self.assertEqual(checkpoint["model_family"], "craft_phase3_convnext")
        self.assertEqual(checkpoint["step"], 7)

    def test_load_model_for_eval_restores_phase3_checkpoint(self) -> None:
        model = build_model(_tiny_phase3_config())
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "phase3_eval.pth"
            model.save_checkpoint(checkpoint_path, step=3)
            restored = load_model_for_eval(
                "craft_phase3_convnext",
                config=_tiny_phase3_config(),
                checkpoint_path=str(checkpoint_path),
                map_location="cpu",
                strict=True,
                device=torch.device("cpu"),
            )
        self.assertEqual(restored.model_name, "craft_phase3_convnext")
        self.assertEqual(next(restored.parameters()).device.type, "cpu")

    def test_prepare_eval_batch_matches_stride_two_metadata(self) -> None:
        model = build_model(_tiny_phase3_config())
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        batch, info = model.prepare_eval_batch(
            image,
            device=torch.device("cpu"),
            canvas_size=64,
            mag_ratio=1.0,
        )
        self.assertEqual(batch.images.shape[0], 1)
        self.assertEqual(info.heatmap_height, batch.metadata[0]["heatmap_height"])
        self.assertEqual(info.heatmap_width, batch.metadata[0]["heatmap_width"])


if __name__ == "__main__":
    unittest.main()
