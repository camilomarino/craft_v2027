from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.phase2.config.load_config import ConfigNode
from training.phase2.datasets.adapters import (
    Icdar2015Adapter,
    LegacyCraftTrainDataset,
    SynthTextAdapter,
    _apply_image_only_augmentations,
    build_dense_heatmap_batch,
    resolve_mixed_synthtext_data,
    load_icdar2015_eval_samples,
)


class _FakeLegacyDataset:
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int):
        image = np.zeros((3, 8, 8), dtype=np.float32)
        region = np.ones((4, 4), dtype=np.float32) * 0.5
        affinity = np.ones((4, 4), dtype=np.float32) * 0.25
        confidence = np.ones((4, 4), dtype=np.float32)
        return image, region, affinity, confidence


class CraftModernAdapterTests(unittest.TestCase):
    def test_synthtext_validate_layout_requires_gt_mat(self) -> None:
        adapter = SynthTextAdapter()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertTrue(adapter.validate_layout(root))
            (root / "gt.mat").write_bytes(b"ok")
            self.assertEqual(adapter.validate_layout(root), [])

    def test_icdar_validate_layout_checks_expected_directories(self) -> None:
        adapter = Icdar2015Adapter()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertEqual(len(adapter.validate_layout(root)), 4)
            for name in (
                "ch4_training_images",
                "ch4_training_localization_transcription_gt",
                "ch4_test_images",
                "ch4_test_localization_transcription_gt",
            ):
                (root / name).mkdir(parents=True)
            self.assertEqual(adapter.validate_layout(root), [])

    def test_adapter_collate_returns_model_batch(self) -> None:
        adapter = SynthTextAdapter()
        samples = [
            {
                "image": __import__("torch").zeros((3, 8, 8)),
                "char_heatmap": __import__("torch").zeros((4, 4)),
                "affinity_heatmap": __import__("torch").ones((4, 4)),
                "confidence_mask": __import__("torch").ones((4, 4)),
                "metadata": {"sample_index": 0, "dataset_name": "synthtext"},
            },
            {
                "image": __import__("torch").ones((3, 8, 8)),
                "char_heatmap": __import__("torch").ones((4, 4)),
                "affinity_heatmap": __import__("torch").zeros((4, 4)),
                "confidence_mask": __import__("torch").ones((4, 4)),
                "metadata": {"sample_index": 1, "dataset_name": "icdar2015"},
            },
        ]
        batch = adapter.collate_batch(samples)
        self.assertEqual(batch.images.shape, (2, 3, 8, 8))
        self.assertEqual(batch.targets[0].labels["char_heatmap"].shape, (2, 4, 4))
        self.assertEqual(
            batch.targets[0].metadata["source_dataset"],
            ["synthtext", "icdar2015"],
        )
        self.assertTrue(
            torch.equal(
                batch.targets[0].masks["source_is_synthtext"],
                torch.tensor([True, False]),
            )
        )
        self.assertTrue(
            torch.equal(
                batch.targets[0].masks["source_is_icdar2015"],
                torch.tensor([False, True]),
            )
        )
        self.assertEqual(len(batch.metadata), 2)

    def test_build_train_dataset_wraps_legacy_synth_dataset(self) -> None:
        config = ConfigNode(
            {
                "runtime": {"vis_test_dir": "/tmp"},
                "data": {
                    "output_size": 768,
                    "root": "/dataset",
                    "saved_gt_dir": None,
                    "mean": [0.1, 0.2, 0.3],
                    "variance": [0.1, 0.2, 0.3],
                    "gauss_init_size": 200,
                    "gauss_sigma": 40,
                    "enlarge_region": [0.5, 0.5],
                    "enlarge_affinity": [0.5, 0.5],
                    "aug": {"random_scale": {"option": False}},
                    "image_aug": {
                        "gaussian_noise_std": 0.1,
                        "avg_blur_kernel": 3,
                        "downscale_factor": 0.5,
                    },
                    "vis_opt": False,
                    "sample": 2,
                },
            }
        )
        with patch(
            "training.phase2.datasets.adapters.SynthTextDataSet",
            return_value=_FakeLegacyDataset(),
        ):
            dataset = SynthTextAdapter().build_train_dataset(config)
        self.assertEqual(len(dataset), 2)
        sample = dataset[0]
        self.assertEqual(sample["image"].shape, (3, 8, 8))

    def test_image_only_augmentations_skip_when_probability_zero(self) -> None:
        image = torch.linspace(-1.0, 1.0, steps=3 * 16 * 16).reshape(3, 16, 16)
        config = ConfigNode(
            {
                "jpeg": {"probability": 0.0, "quality_range": [30, 30]},
                "gamma": {"probability": 0.0, "range": [0.7, 0.7]},
                "gaussian_noise": {"probability": 0.0, "std_range": [0.1, 0.1]},
                "blur": {"probability": 0.0, "kernel_choices": [3]},
                "downscale": {"probability": 0.0, "scale_range": [0.5, 0.5]},
            }
        )
        augmented = _apply_image_only_augmentations(
            image,
            config,
            mean=[0.5, 0.5, 0.5],
            variance=[0.25, 0.25, 0.25],
        )
        self.assertTrue(torch.allclose(augmented, image))

    def test_image_only_augmentations_preserve_shape_and_finite_values(self) -> None:
        torch.manual_seed(0)
        image = torch.linspace(-1.0, 1.0, steps=3 * 16 * 16).reshape(3, 16, 16)
        config = ConfigNode(
            {
                "jpeg": {"probability": 1.0, "quality_range": [35, 35]},
                "gamma": {"probability": 1.0, "range": [0.7, 0.7]},
                "gaussian_noise": {"probability": 1.0, "std_range": [0.01, 0.01]},
                "blur": {"probability": 1.0, "kernel_choices": [3]},
                "downscale": {"probability": 1.0, "scale_range": [0.5, 0.5]},
            }
        )
        augmented = _apply_image_only_augmentations(
            image,
            config,
            mean=[0.5, 0.5, 0.5],
            variance=[0.25, 0.25, 0.25],
        )
        self.assertEqual(augmented.shape, image.shape)
        self.assertEqual(augmented.dtype, image.dtype)
        self.assertTrue(torch.isfinite(augmented).all())
        self.assertFalse(torch.allclose(augmented, image))

    def test_image_only_augmentations_do_not_change_dense_targets(self) -> None:
        torch.manual_seed(0)
        dataset = LegacyCraftTrainDataset(
            _FakeLegacyDataset(),
            dataset_name="synthtext",
            image_aug=ConfigNode(
                {
                    "gaussian_noise": {
                        "probability": 1.0,
                        "std_range": [0.01, 0.01],
                    }
                }
            ),
        )
        sample = dataset[0]
        self.assertEqual(sample["image"].shape, (3, 8, 8))
        self.assertTrue(
            torch.allclose(sample["char_heatmap"], torch.full((4, 4), 0.5))
        )
        self.assertTrue(
            torch.allclose(sample["affinity_heatmap"], torch.full((4, 4), 0.25))
        )
        self.assertTrue(torch.allclose(sample["confidence_mask"], torch.ones((4, 4))))

    def test_build_icdar_dataset_uses_async_cache_dataset_when_enabled(self) -> None:
        config = ConfigNode(
            {
                "runtime": {"vis_test_dir": "/tmp"},
                "data": {
                    "output_size": 768,
                    "root": "/dataset",
                    "saved_gt_dir": None,
                    "mean": [0.1, 0.2, 0.3],
                    "variance": [0.1, 0.2, 0.3],
                    "gauss_init_size": 200,
                    "gauss_sigma": 40,
                    "enlarge_region": [0.5, 0.5],
                    "enlarge_affinity": [0.5, 0.5],
                    "aug": {"random_scale": {"option": False}},
                    "vis_opt": False,
                    "sample": 2,
                    "pseudo_vis_opt": False,
                    "watershed": {"version": "skimage"},
                    "do_not_care_label": ["###", ""],
                    "pseudo_cache": {
                        "enabled": True,
                        "cache_dir": "/tmp/pseudo-cache",
                        "refresh_device": "cpu",
                    },
                },
            }
        )
        with patch(
            "training.phase2.datasets.adapters.AsyncPseudoLabelIcdarDataset",
            return_value=_FakeLegacyDataset(),
        ) as async_dataset:
            dataset = Icdar2015Adapter().build_train_dataset(config)
        async_dataset.assert_called_once()
        self.assertEqual(len(dataset), 2)

    def test_load_icdar_eval_samples_parses_ignore_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "ch4_test_images"
            gt_dir = root / "ch4_test_localization_transcription_gt"
            image_dir.mkdir()
            gt_dir.mkdir()
            (image_dir / "img_1.jpg").write_bytes(b"fake")
            (gt_dir / "gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,HELLO\n9,10,11,12,13,14,15,16,###\n",
                encoding="utf-8",
            )
            samples = load_icdar2015_eval_samples(root)
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 2)
        self.assertFalse(samples[0].annotations[0].ignore)
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_dense_collate_rejects_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            build_dense_heatmap_batch(
                [
                    {
                        "image": torch.zeros((3, 8, 8)),
                        "char_heatmap": torch.zeros((4, 4)),
                        "affinity_heatmap": torch.zeros((5, 5)),
                        "confidence_mask": torch.zeros((4, 4)),
                        "metadata": {},
                    }
                ]
            )

    def test_resolve_mixed_synthtext_data_inherits_shared_defaults(self) -> None:
        config = ConfigNode(
            {
                "data": {
                    "dataset_name": "icdar2015",
                    "root": "/icdar",
                    "use_synthtext": True,
                    "synth_ratio": 5,
                    "saved_gt_dir": None,
                    "output_size": 768,
                    "mean": [0.1, 0.2, 0.3],
                    "variance": [0.4, 0.5, 0.6],
                    "gauss_init_size": 200,
                    "gauss_sigma": 40,
                    "enlarge_region": [0.5, 0.5],
                    "enlarge_affinity": [0.5, 0.5],
                    "aug": {"random_crop": {"version": "random_resize_crop"}},
                    "synthtext": {
                        "root": "/synth",
                        "sample": 3,
                        "aug": {"random_crop": {"version": "random_resize_crop_synth"}},
                    },
                }
            }
        )
        synth_data = resolve_mixed_synthtext_data(config)
        self.assertEqual(synth_data.root, "/synth")
        self.assertEqual(synth_data.sample, 3)
        self.assertEqual(synth_data.output_size, 768)
        self.assertEqual(synth_data.variance, [0.4, 0.5, 0.6])
        self.assertEqual(
            synth_data.aug["random_crop"]["version"], "random_resize_crop_synth"
        )
