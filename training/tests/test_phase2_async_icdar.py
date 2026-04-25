from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from training.phase2.config.load_config import ConfigNode
from training.phase2.datasets.async_icdar import (
    AsyncPseudoLabelIcdarDataset,
    _PseudoRefreshRequest,
)


class _TinyTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.amp = False


def _build_dataset(
    tmpdir: str,
    *,
    pseudo_cache_overrides: dict[str, object] | None = None,
) -> AsyncPseudoLabelIcdarDataset:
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
    pseudo_cache = {
        "enabled": True,
        "cache_dir": str(root / "pseudo-cache"),
        "refresh_device": "cpu",
        "prefill_before_training": True,
        "async_updates": False,
    }
    if pseudo_cache_overrides:
        pseudo_cache.update(pseudo_cache_overrides)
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
        pseudo_cache=pseudo_cache,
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
            self.assertAlmostEqual(metrics["confidence_mean"], 0.75)
            self.assertEqual(metrics["fallback_fraction"], 0.0)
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

    def test_cache_indices_are_sorted_for_sampled_subsets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(tmpdir)
            dataset.sample = 3
            dataset.idx = np.array([7, 1, 5], dtype=np.int64)
            self.assertEqual(dataset._cache_indices(), [1, 5, 7])
            dataset.close()

    def test_refresh_cache_continues_from_cursor_after_new_teacher(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(tmpdir)
            dataset.net = _TinyTeacher()
            request_one = _PseudoRefreshRequest(
                version=1,
                state_dict=dataset.net.state_dict(),
                device="cpu",
            )
            request_two = _PseudoRefreshRequest(
                version=2,
                state_dict=dataset.net.state_dict(),
                device="cpu",
            )
            seen_indices: list[int] = []
            payload = (
                "img_1.jpg",
                np.array([[[0, 0], [8, 0], [8, 8], [0, 8]]], dtype=np.float32),
                ["HELLO"],
                [np.array([[[0, 0], [4, 0], [4, 8], [0, 8]]], dtype=np.float32)],
                ["HELLO"],
                [0.75],
                [True],
            )

            def fake_cached_entry(_refresh_dataset, index):
                seen_indices.append(index)
                if index == 1:
                    with dataset._request_cv:
                        dataset._pending_request = request_two
                return payload

            with patch.object(dataset, "_cache_indices", return_value=[0, 1, 2]), patch.object(
                dataset,
                "_build_cached_entry",
                side_effect=fake_cached_entry,
            ):
                dataset._cache_cursor = 1
                dataset._refresh_cache(request_one)
                self.assertEqual(dataset.cache_metrics()["cursor"], 2)
                with dataset._request_cv:
                    dataset._pending_request = None
                dataset._refresh_cache(request_two)

            self.assertEqual(seen_indices[:4], [1, 2, 0, 1])
            metrics = dataset.cache_metrics()
            self.assertEqual(metrics["known_entries"], 3)
            self.assertEqual(metrics["last_refreshed_index"], 1)
            self.assertEqual(metrics["active_refresh_version"], 2)
            self.assertGreater(metrics["refreshed_entries_per_minute"], 0.0)
            dataset.close()

    def test_prefill_starts_continuous_background_refresh_when_async_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(
                tmpdir,
                pseudo_cache_overrides={"async_updates": True},
            )
            teacher = _TinyTeacher()
            versions = []
            second_refresh_seen = threading.Event()
            release_refresh = threading.Event()
            versions_lock = threading.Lock()

            def fake_refresh(request) -> None:
                with versions_lock:
                    versions.append(request.version)
                    call_count = len(versions)
                dataset._last_refresh_version = request.version
                if call_count >= 2:
                    second_refresh_seen.set()
                    release_refresh.wait(timeout=2.0)

            with patch.object(dataset, "_refresh_cache", side_effect=fake_refresh):
                message = dataset.synchronize_teacher(
                    teacher,
                    torch.device("cpu"),
                    wait=True,
                )
                self.assertTrue(second_refresh_seen.wait(timeout=2.0))
                self.assertIn("pseudo-cache prefilled", message)
                with versions_lock:
                    self.assertGreaterEqual(len(versions), 2)
                    self.assertEqual(versions[:2], [1, 1])
                release_refresh.set()
            dataset.close()

    def test_async_refresh_uses_new_teacher_version_on_next_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = _build_dataset(
                tmpdir,
                pseudo_cache_overrides={"async_updates": True},
            )
            teacher = _TinyTeacher()
            seen_version_two = threading.Event()
            release_version_two = threading.Event()

            def fake_refresh(request) -> None:
                dataset._last_refresh_version = request.version
                if request.version == 2:
                    seen_version_two.set()
                    release_version_two.wait(timeout=2.0)
                    return
                time.sleep(0.01)

            with patch.object(dataset, "_refresh_cache", side_effect=fake_refresh):
                dataset.synchronize_teacher(
                    teacher,
                    torch.device("cpu"),
                    wait=True,
                )
                dataset.synchronize_teacher(
                    teacher,
                    torch.device("cpu"),
                    wait=False,
                )
                self.assertTrue(seen_version_two.wait(timeout=2.0))
                release_version_two.set()
            dataset.close()
