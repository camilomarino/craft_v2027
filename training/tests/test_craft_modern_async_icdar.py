from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from training.craft_modern.config.load_config import ConfigNode
from training.craft_modern.datasets.async_icdar import AsyncPseudoLabelIcdarDataset


class _TinyTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.amp = False


def _build_dataset(tmpdir: str) -> AsyncPseudoLabelIcdarDataset:
    root = Path(tmpdir)
    image_dir = root / "ch4_training_images"
    gt_dir = root / "ch4_training_localization_transcription_gt"
    image_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    cv2.imwrite(str(image_dir / "img_1.jpg"), image)
    (gt_dir / "gt_img_1.txt").write_text(
        "0,0,8,0,8,8,0,8,HELLO\n8,8,15,8,15,15,8,15,###\n",
        encoding="utf-8",
    )
    return AsyncPseudoLabelIcdarDataset(
        output_size=16,
        data_dir=str(root),
        saved_gt_dir=None,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229, 0.224, 0.225],
        gauss_init_size=200,
        gauss_sigma=40,
        enlarge_region=[0.5, 0.5],
        enlarge_affinity=[0.5, 0.5],
        aug=ConfigNode(
            {
                "random_scale": {"option": False},
                "random_rotate": {"option": False},
                "random_crop": {"option": False, "version": "random_resize_crop"},
                "random_horizontal_flip": {"option": False},
                "random_colorjitter": {"option": False},
            }
        ),
        vis_test_dir=str(root / "vis"),
        vis_opt=False,
        sample=-1,
        watershed_param={"version": "skimage"},
        pseudo_vis_opt=False,
        do_not_care_label=["###", ""],
        pseudo_cache={
            "enabled": True,
            "cache_dir": str(root / "pseudo-cache"),
            "refresh_device": "cpu",
            "prefill_before_training": True,
            "async_updates": False,
        },
    )


class CraftModernAsyncIcdarTests(unittest.TestCase):
    def test_load_data_reuses_disk_cache_after_first_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(tmpdir)
            dataset.net = _TinyTeacher()
            dataset.gpu = 0
            payload = (
                "img_1.jpg",
                np.array(
                    [
                        [[0, 0], [8, 0], [8, 8], [0, 8]],
                        [[8, 8], [15, 8], [15, 15], [8, 15]],
                    ],
                    dtype=np.float32,
                ),
                ["HELLO", "###"],
                [np.array([[[0, 0], [4, 0], [4, 8], [0, 8]]], dtype=np.float32)],
                ["HELLO"],
                [0.75],
                [True],
            )
            with patch.object(dataset, "_build_pseudo_label_payload", return_value=payload):
                _image, word_boxes, words, confidence_mask, horizontal = dataset.load_data(0)
            self.assertEqual(len(word_boxes), 1)
            self.assertEqual(words, ["HELLO"])
            self.assertEqual(horizontal, [True])
            self.assertAlmostEqual(float(confidence_mask[2, 2]), 0.75, places=3)
            self.assertEqual(float(confidence_mask[12, 12]), 0.0)

            with patch.object(
                dataset,
                "_build_pseudo_label_payload",
                side_effect=AssertionError("cache miss should not recompute"),
            ):
                _image, word_boxes, words, confidence_mask, horizontal = dataset.load_data(0)
            self.assertEqual(len(word_boxes), 1)
            self.assertEqual(words, ["HELLO"])
            self.assertEqual(horizontal, [True])
            self.assertAlmostEqual(float(confidence_mask[2, 2]), 0.75, places=3)
            metrics = dataset.cache_metrics()
            self.assertEqual(metrics["misses"], 1)
            self.assertEqual(metrics["hits"], 1)
            dataset.close()

    def test_synchronize_teacher_prefills_cache_when_waiting(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(tmpdir)
            teacher = _TinyTeacher()
            with patch.object(dataset, "_refresh_cache") as refresh_cache:
                message = dataset.synchronize_teacher(
                    teacher,
                    torch.device("cpu"),
                    wait=True,
                )
            refresh_cache.assert_called_once()
            self.assertIn("pseudo-cache prefilled", message)
            dataset.close()
