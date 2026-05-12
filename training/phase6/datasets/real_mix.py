from __future__ import annotations

import atexit
import hashlib
import os
import pickle
import re
import sys
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from training.common.evaluation import EvalSample
from training.phase6.paths import craft_root

_CRAFT_ROOT = craft_root()
if str(_CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRAFT_ROOT))

from data.dataset import CraftBaseDataset
from data.pseudo_label.make_charbox import PseudoCharBoxBuilder


def _cfg_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        value = config.get(key)
        return default if value is None else value
    return getattr(config, key, default)


def _clean_word(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "").strip())


def _order_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        rect = cv2.minAreaRect(pts)
        pts = cv2.boxPoints(rect).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    sums = pts.sum(axis=1)
    start = int(np.argmin(sums))
    pts = np.roll(pts, -start, axis=0)
    # Ensure top-left, top-right, bottom-right, bottom-left ordering.
    if pts[1, 1] > pts[3, 1]:
        pts = np.asarray([pts[0], pts[3], pts[2], pts[1]], dtype=np.float32)
    return pts.astype(np.float32)


def _is_valid_quad(points: np.ndarray, min_side: float = 1.0) -> bool:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    widths = (
        np.linalg.norm(pts[0] - pts[1]),
        np.linalg.norm(pts[2] - pts[3]),
    )
    heights = (
        np.linalg.norm(pts[0] - pts[3]),
        np.linalg.norm(pts[1] - pts[2]),
    )
    return max(widths) >= min_side and max(heights) >= min_side


def _read_rgb_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    try:
        with Image.open(path) as pil_image:
            return np.asarray(pil_image.convert("RGB"))
    except Exception as exc:
        raise FileNotFoundError(f"Unable to read image: {path}") from exc


class RealMixPseudoLabelDataset(CraftBaseDataset):
    def __init__(
        self,
        *,
        samples: list[EvalSample],
        dataset_name: str,
        output_size: int,
        data_dir: str,
        saved_gt_dir: str | None,
        mean: Any,
        variance: Any,
        gauss_init_size: int,
        gauss_sigma: float,
        enlarge_region: Any,
        enlarge_affinity: Any,
        aug: Any,
        vis_test_dir: str,
        vis_opt: bool,
        sample: int,
        watershed_param: Any,
        pseudo_vis_opt: bool,
        do_not_care_label: list[str],
    ) -> None:
        super().__init__(
            output_size,
            data_dir,
            saved_gt_dir,
            mean,
            variance,
            gauss_init_size,
            gauss_sigma,
            enlarge_region,
            enlarge_affinity,
            aug,
            vis_test_dir,
            vis_opt,
            sample,
        )
        self.samples = samples
        self.dataset_name = dataset_name
        self.do_not_care_label = list(do_not_care_label)
        self.pseudo_vis_opt = pseudo_vis_opt
        self.pseudo_charbox_builder = PseudoCharBoxBuilder(
            watershed_param,
            vis_test_dir,
            pseudo_vis_opt,
            self.gaussian_builder,
        )
        self.img_names = [
            f"{item.raw.get('dataset_name', dataset_name)}:{item.sample_id}"
            for item in samples
        ]
        self.init_sample_index()

    def update_model(self, net: torch.nn.Module) -> None:
        self.net = net

    def update_device(self, gpu: int) -> None:
        self.gpu = gpu

    def sample_metadata(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        return {
            "dataset_name": str(sample.raw.get("dataset_name", self.dataset_name)),
            "sample_index": index,
            "sample_id": sample.sample_id,
            "image_path": str(sample.image_path),
        }

    def _read_raw_sample(
        self,
        index: int,
    ) -> tuple[str, np.ndarray, np.ndarray, list[str]]:
        sample = self.samples[index]
        image = _read_rgb_image(Path(sample.image_path))
        height, width = image.shape[:2]

        word_bboxes: list[np.ndarray] = []
        words: list[str] = []
        for annotation in sample.annotations:
            points = np.asarray(annotation.points, dtype=np.float32)
            if points.size == 0:
                continue
            quad = _order_quad(points)
            quad[:, 0] = np.clip(quad[:, 0], 0, max(width - 1, 0))
            quad[:, 1] = np.clip(quad[:, 1], 0, max(height - 1, 0))
            word = _clean_word(annotation.text)
            if (
                annotation.ignore
                or word in self.do_not_care_label
                or not word
                or not _is_valid_quad(quad)
            ):
                word = self.do_not_care_label[0]
            word_bboxes.append(quad)
            words.append(word)

        return (
            self.img_names[index],
            image,
            np.asarray(word_bboxes, dtype=np.float32).reshape(-1, 4, 2),
            words,
        )

    def load_data(self, index: int):
        img_name, image, word_bboxes, words = self._read_raw_sample(index)
        confidence_mask = np.ones((image.shape[0], image.shape[1]), np.float32)
        word_level_char_bbox = []
        do_care_words = []
        horizontal_text_bools = []

        for i in range(len(word_bboxes)):
            if words[i] in self.do_not_care_label:
                cv2.fillPoly(confidence_mask, [np.int32(word_bboxes[i])], 0)
                continue
            (
                pseudo_char_bbox,
                confidence,
                horizontal_text_bool,
            ) = self.pseudo_charbox_builder.build_char_box(
                self.net,
                self.gpu,
                image,
                word_bboxes[i],
                words[i],
                img_name=img_name,
            )
            cv2.fillPoly(confidence_mask, [np.int32(word_bboxes[i])], confidence)
            do_care_words.append(words[i])
            word_level_char_bbox.append(pseudo_char_bbox)
            horizontal_text_bools.append(horizontal_text_bool)

        return (
            image,
            word_level_char_bbox,
            do_care_words,
            confidence_mask,
            horizontal_text_bools,
        )

    def make_gt_score(self, index: int):
        (
            image,
            word_level_char_bbox,
            words,
            confidence_mask,
            horizontal_text_bools,
        ) = self.load_data(index)
        img_h, img_w, _ = image.shape
        if not word_level_char_bbox:
            region_score = np.zeros((img_h, img_w), dtype=np.float32)
            affinity_score = np.zeros((img_h, img_w), dtype=np.float32)
            all_affinity_bbox = []
        else:
            region_score = self.gaussian_builder.generate_region(
                img_h,
                img_w,
                word_level_char_bbox,
                horizontal_text_bools,
            )
            affinity_score, all_affinity_bbox = self.gaussian_builder.generate_affinity(
                img_h,
                img_w,
                word_level_char_bbox,
                horizontal_text_bools,
            )
        return (
            image,
            region_score,
            affinity_score,
            confidence_mask,
            word_level_char_bbox,
            all_affinity_bbox,
            words,
        )


@dataclass
class _PseudoRefreshRequest:
    version: int
    state_dict: dict[str, torch.Tensor]
    device: str


class AsyncPseudoLabelRealMixDataset(RealMixPseudoLabelDataset):
    def __init__(self, *, pseudo_cache: Any | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        pseudo_cache = pseudo_cache or {}
        self._cache_enabled = bool(_cfg_get(pseudo_cache, "enabled", False))
        self._prefill_before_training = bool(
            _cfg_get(pseudo_cache, "prefill_before_training", True)
        )
        self._async_updates = bool(_cfg_get(pseudo_cache, "async_updates", True))
        self._refresh_device_override = _cfg_get(pseudo_cache, "refresh_device", None)
        default_cache_dir = Path(kwargs["vis_test_dir"]).parent / "pseudo_cache"
        self._cache_dir = Path(str(_cfg_get(pseudo_cache, "cache_dir", default_cache_dir)))
        self._cache_lock = threading.Lock()
        self._request_cv = threading.Condition()
        self._stop_requested = False
        self._pending_request: _PseudoRefreshRequest | None = None
        self._refresh_thread: threading.Thread | None = None
        self._last_refresh_version = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_cursor = 0
        self._active_refresh_version = 0
        self._last_refreshed_index = -1
        self._refresh_entries_written = 0
        self._refresh_started_at = time.monotonic()
        self._cache_known_versions: dict[str, int] = {}
        self._confidence_value_sum = 0.0
        self._confidence_value_count = 0
        self._fallback_confidence_count = 0
        self._completed_refresh_passes = 0
        self._dataset_kwargs = dict(kwargs)
        if self._cache_enabled:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            if self._async_updates:
                self._ensure_refresh_thread()
            atexit.register(self.close)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_request_cv"] = None
        state["_refresh_thread"] = None
        state["_pending_request"] = None
        state["_cache_lock"] = None
        state["_stop_requested"] = False
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._request_cv = threading.Condition()
        self._pending_request = None
        self._refresh_thread = None
        self._stop_requested = False

    def close(self) -> None:
        if self._refresh_thread is None:
            return
        with self._request_cv:
            self._stop_requested = True
            self._request_cv.notify_all()
        self._refresh_thread.join()
        self._refresh_thread = None

    def cache_metrics(self) -> dict[str, Any]:
        with self._cache_lock:
            reference_version = max(
                self._active_refresh_version,
                self._last_refresh_version,
            )
            known_versions = list(self._cache_known_versions.values())
            known_entries = len(known_versions)
            if known_entries and reference_version:
                version_ages = [
                    max(reference_version - int(version), 0)
                    for version in known_versions
                ]
                mean_version_age = sum(version_ages) / float(known_entries)
                max_version_age = max(version_ages)
            else:
                mean_version_age = 0.0
                max_version_age = 0
            elapsed_minutes = max(
                (time.monotonic() - self._refresh_started_at) / 60.0,
                1e-9,
            )
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "last_refresh_version": self._last_refresh_version,
                "active_refresh_version": self._active_refresh_version,
                "cursor": self._cache_cursor,
                "last_refreshed_index": self._last_refreshed_index,
                "known_entries": known_entries,
                "mean_version_age": mean_version_age,
                "max_version_age": max_version_age,
                "refreshed_entries": self._refresh_entries_written,
                "refreshed_entries_per_minute": (
                    self._refresh_entries_written / elapsed_minutes
                ),
                "completed_refresh_passes": self._completed_refresh_passes,
                "confidence_mean": (
                    self._confidence_value_sum / float(self._confidence_value_count)
                    if self._confidence_value_count
                    else 0.0
                ),
                "fallback_fraction": (
                    self._fallback_confidence_count
                    / float(self._confidence_value_count)
                    if self._confidence_value_count
                    else 0.0
                ),
            }

    def synchronize_teacher(
        self,
        net: torch.nn.Module,
        device: torch.device,
        *,
        wait: bool,
    ) -> str | None:
        self.update_model(net)
        self.update_device(device.index if device.index is not None else 0)
        if not self._cache_enabled:
            return None

        request = _PseudoRefreshRequest(
            version=self._last_refresh_version + 1,
            state_dict=self._clone_state_dict(net),
            device=self._resolve_refresh_device(device),
        )
        if wait and self._prefill_before_training:
            self._refresh_cache(request)
            return (
                "pseudo-cache prefilled "
                f"version={request.version} entries={len(self._cache_indices())} "
                f"device={request.device}"
            )
        if self._async_updates:
            self._schedule_refresh(request)
            return (
                "pseudo-cache refresh scheduled "
                f"version={request.version} device={request.device}"
            )
        self._refresh_cache(request)
        return (
            "pseudo-cache refreshed "
            f"version={request.version} entries={len(self._cache_indices())} "
            f"device={request.device}"
        )

    def load_data(self, index: int):
        if not self._cache_enabled:
            return super().load_data(index)

        img_name, image, word_bboxes, words = self._read_raw_sample(index)
        cache_entry = self._read_cache_entry(index)
        if cache_entry is None:
            with self._cache_lock:
                self._cache_misses += 1
            (
                _img_name,
                cached_word_bboxes,
                _words,
                word_level_char_bbox,
                do_care_words,
                confidence_values,
                horizontal_text_bools,
            ) = self._build_pseudo_label_payload(index)
            confidence_mask = self._build_confidence_mask(
                image.shape[:2],
                cached_word_bboxes,
                _words,
                confidence_values,
            )
            self._write_cache_entry(
                index,
                {
                    "img_name": _img_name,
                    "word_level_char_bbox": [
                        np.asarray(box, dtype=np.float32) for box in word_level_char_bbox
                    ],
                    "do_care_words": list(do_care_words),
                    "confidence_values": [float(value) for value in confidence_values],
                    "horizontal_text_bools": [
                        bool(value) for value in horizontal_text_bools
                    ],
                    "version": self._last_refresh_version,
                },
            )
            return (
                image,
                word_level_char_bbox,
                do_care_words,
                confidence_mask,
                horizontal_text_bools,
            )

        with self._cache_lock:
            self._cache_hits += 1
        word_level_char_bbox = [
            np.asarray(box, dtype=np.float32)
            for box in cache_entry["word_level_char_bbox"]
        ]
        do_care_words = list(cache_entry["do_care_words"])
        horizontal_text_bools = [
            bool(value) for value in cache_entry["horizontal_text_bools"]
        ]
        confidence_values = [float(value) for value in cache_entry["confidence_values"]]
        confidence_mask = self._build_confidence_mask(
            image.shape[:2],
            word_bboxes,
            words,
            confidence_values,
        )
        return (
            image,
            word_level_char_bbox,
            do_care_words,
            confidence_mask,
            horizontal_text_bools,
        )

    def _ensure_refresh_thread(self) -> None:
        if self._refresh_thread is not None and self._refresh_thread.is_alive():
            return
        self._refresh_thread = threading.Thread(
            target=self._refresh_loop,
            name="phase6-real-mix-pseudo-cache",
            daemon=True,
        )
        self._refresh_thread.start()

    def _schedule_refresh(self, request: _PseudoRefreshRequest) -> None:
        self._ensure_refresh_thread()
        with self._request_cv:
            self._pending_request = request
            self._request_cv.notify_all()

    def _refresh_loop(self) -> None:
        request: _PseudoRefreshRequest | None = None
        while True:
            with self._request_cv:
                while True:
                    if self._stop_requested:
                        return
                    if self._pending_request is not None:
                        request = self._pending_request
                        self._pending_request = None
                        break
                    if request is not None:
                        break
                    self._request_cv.wait()
            self._refresh_cache(request)

    def _refresh_cache(self, request: _PseudoRefreshRequest) -> None:
        refresh_dataset = RealMixPseudoLabelDataset(**self._dataset_kwargs)
        teacher = self._build_teacher_model(request)
        refresh_dataset.update_model(teacher)
        teacher_device = next(teacher.parameters()).device
        refresh_dataset.update_device(
            teacher_device.index if teacher_device.type == "cuda" else 0
        )
        indices = self._cache_indices()
        if not indices:
            return
        started_at = time.monotonic()
        total_indices = len(indices)
        print(
            f"[{datetime.now(timezone.utc).isoformat()}] "
            f"pseudo-cache refresh start version={request.version} "
            f"entries={total_indices} device={request.device}",
            flush=True,
        )
        with self._cache_lock:
            start_cursor = self._cache_cursor % len(indices)
            self._active_refresh_version = request.version
        completed_pass = True
        skipped_entries = 0
        for offset in range(len(indices)):
            position = (start_cursor + offset) % len(indices)
            index = indices[position]
            with self._request_cv:
                if self._stop_requested:
                    completed_pass = False
                    print(
                        f"[{datetime.now(timezone.utc).isoformat()}] "
                        f"pseudo-cache refresh stopped version={request.version} "
                        f"entries={offset}/{total_indices}",
                        flush=True,
                    )
                    return
                if (
                    self._pending_request is not None
                    and self._pending_request.version > request.version
                ):
                    completed_pass = False
                    print(
                        f"[{datetime.now(timezone.utc).isoformat()}] "
                        f"pseudo-cache refresh superseded version={request.version} "
                        f"entries={offset}/{total_indices}",
                        flush=True,
                    )
                    return
            existing_entry = self._read_cache_entry(index)
            if (
                existing_entry is not None
                and int(existing_entry.get("version", 0)) >= request.version
            ):
                skipped_entries += 1
                with self._cache_lock:
                    self._cache_cursor = (position + 1) % len(indices)
                    self._last_refreshed_index = int(index)
                completed_entries = offset + 1
                if completed_entries == 1 or completed_entries % 250 == 0:
                    elapsed = max(time.monotonic() - started_at, 1e-9)
                    rate = completed_entries / elapsed
                    print(
                        f"[{datetime.now(timezone.utc).isoformat()}] "
                        f"pseudo-cache refresh progress version={request.version} "
                        f"entries={completed_entries}/{total_indices} "
                        f"skipped={skipped_entries} rate={rate:.2f}/s "
                        f"cursor={self._cache_cursor}",
                        flush=True,
                    )
                continue
            (
                img_name,
                word_bboxes,
                words,
                word_level_char_bbox,
                do_care_words,
                confidence_values,
                horizontal_text_bools,
            ) = self._build_cached_entry(refresh_dataset, index)
            self._write_cache_entry(
                index,
                {
                    "img_name": img_name,
                    "word_level_char_bbox": [
                        np.asarray(box, dtype=np.float32) for box in word_level_char_bbox
                    ],
                    "do_care_words": list(do_care_words),
                    "confidence_values": [float(value) for value in confidence_values],
                    "horizontal_text_bools": [
                        bool(value) for value in horizontal_text_bools
                    ],
                    "version": request.version,
                    "word_count": len(words),
                    "bbox_count": len(word_bboxes),
                },
            )
            with self._cache_lock:
                self._cache_cursor = (position + 1) % len(indices)
                self._last_refreshed_index = int(index)
                self._refresh_entries_written += 1
            completed_entries = offset + 1
            if completed_entries == 1 or completed_entries % 250 == 0:
                elapsed = max(time.monotonic() - started_at, 1e-9)
                rate = completed_entries / elapsed
                print(
                    f"[{datetime.now(timezone.utc).isoformat()}] "
                    f"pseudo-cache refresh progress version={request.version} "
                    f"entries={completed_entries}/{total_indices} "
                    f"skipped={skipped_entries} rate={rate:.2f}/s "
                    f"cursor={self._cache_cursor}",
                    flush=True,
                )
        if completed_pass:
            with self._cache_lock:
                self._last_refresh_version = request.version
                self._completed_refresh_passes += 1
            elapsed = max(time.monotonic() - started_at, 1e-9)
            print(
                f"[{datetime.now(timezone.utc).isoformat()}] "
                f"pseudo-cache refresh done version={request.version} "
                f"entries={total_indices} skipped={skipped_entries} "
                f"rate={total_indices / elapsed:.2f}/s",
                flush=True,
            )

    def _build_teacher_model(self, request: _PseudoRefreshRequest) -> torch.nn.Module:
        teacher = deepcopy(self.net)
        target_device = torch.device(request.device)
        teacher.load_state_dict(request.state_dict, strict=False)
        teacher.to(target_device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        return teacher

    def _resolve_refresh_device(self, device: torch.device) -> str:
        if self._refresh_device_override:
            return str(self._refresh_device_override)
        return str(device)

    def _clone_state_dict(
        self,
        net: torch.nn.Module,
    ) -> dict[str, torch.Tensor]:
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in net.state_dict().items()
        }

    def _cache_indices(self) -> list[int]:
        if self.sample != -1:
            candidate_indices = sorted(int(index) for index in self.idx)
        else:
            candidate_indices = list(range(len(self.samples)))
        seen_keys: set[str] = set()
        unique_indices: list[int] = []
        for index in candidate_indices:
            key = self._cache_key(index)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_indices.append(index)
        return unique_indices

    def _cache_key(self, index: int) -> str:
        sample = self.samples[index]
        dataset_name = str(sample.raw.get("dataset_name", self.dataset_name))
        stable_id = f"{dataset_name}:{sample.sample_id}:{sample.image_path}"
        digest = hashlib.sha1(stable_id.encode("utf-8")).hexdigest()[:20]
        return f"{dataset_name}-{digest}"

    def _cache_entry_path(self, index: int) -> Path:
        return self._cache_dir / f"{self._cache_key(index)}.pkl"

    def _read_cache_entry(self, index: int) -> dict[str, Any] | None:
        path = self._cache_entry_path(index)
        if not path.exists():
            return None
        try:
            with path.open("rb") as handle:
                entry = pickle.load(handle)
            self._record_cache_entry_version(index, entry)
            return entry
        except Exception:
            return None

    def _write_cache_entry(self, index: int, entry: dict[str, Any]) -> None:
        path = self._cache_entry_path(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".tmp.{os.getpid()}")
        with tmp_path.open("wb") as handle:
            pickle.dump(entry, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
        self._record_cache_entry_version(index, entry)
        self._record_confidence_values(entry)

    def _record_cache_entry_version(self, index: int, entry: dict[str, Any]) -> None:
        version = int(entry.get("version", 0))
        with self._cache_lock:
            self._cache_known_versions[self._cache_key(index)] = version

    def _record_confidence_values(self, entry: dict[str, Any]) -> None:
        values = [float(value) for value in entry.get("confidence_values", [])]
        if not values:
            return
        with self._cache_lock:
            self._confidence_value_sum += sum(values)
            self._confidence_value_count += len(values)
            self._fallback_confidence_count += sum(value <= 0.5 for value in values)

    def _build_pseudo_label_payload(self, index: int):
        img_name, image, word_bboxes, words = self._read_raw_sample(index)
        word_level_char_bbox = []
        do_care_words = []
        confidence_values = []
        horizontal_text_bools = []
        for i in range(len(word_bboxes)):
            if words[i] in self.do_not_care_label:
                continue
            (
                pseudo_char_bbox,
                confidence,
                horizontal_text_bool,
            ) = self.pseudo_charbox_builder.build_char_box(
                self.net,
                self.gpu,
                image,
                word_bboxes[i],
                words[i],
                img_name=img_name,
            )
            word_level_char_bbox.append(pseudo_char_bbox)
            do_care_words.append(words[i])
            confidence_values.append(float(confidence))
            horizontal_text_bools.append(horizontal_text_bool)
        return (
            img_name,
            word_bboxes,
            words,
            word_level_char_bbox,
            do_care_words,
            confidence_values,
            horizontal_text_bools,
        )

    def _build_cached_entry(
        self,
        refresh_dataset: RealMixPseudoLabelDataset,
        index: int,
    ):
        img_name, image, word_bboxes, words = refresh_dataset._read_raw_sample(index)
        word_level_char_bbox = []
        do_care_words = []
        confidence_values = []
        horizontal_text_bools = []
        for i in range(len(word_bboxes)):
            if words[i] in refresh_dataset.do_not_care_label:
                continue
            (
                pseudo_char_bbox,
                confidence,
                horizontal_text_bool,
            ) = refresh_dataset.pseudo_charbox_builder.build_char_box(
                refresh_dataset.net,
                refresh_dataset.gpu,
                image,
                word_bboxes[i],
                words[i],
                img_name=img_name,
            )
            word_level_char_bbox.append(pseudo_char_bbox)
            do_care_words.append(words[i])
            confidence_values.append(float(confidence))
            horizontal_text_bools.append(horizontal_text_bool)
        return (
            img_name,
            word_bboxes,
            words,
            word_level_char_bbox,
            do_care_words,
            confidence_values,
            horizontal_text_bools,
        )

    def _build_confidence_mask(
        self,
        image_shape: tuple[int, int],
        word_bboxes: np.ndarray,
        words: list[str],
        confidence_values: list[float],
    ) -> np.ndarray:
        confidence_mask = np.ones(image_shape, np.float32)
        care_index = 0
        for i in range(len(word_bboxes)):
            if words[i] in self.do_not_care_label:
                cv2.fillPoly(confidence_mask, [np.int32(word_bboxes[i])], 0)
                continue
            if care_index >= len(confidence_values):
                raise ValueError("Cache entry does not match real-mix ground truth layout.")
            cv2.fillPoly(
                confidence_mask,
                [np.int32(word_bboxes[i])],
                float(confidence_values[care_index]),
            )
            care_index += 1
        return confidence_mask


class StaticPseudoLabelRealMixDataset(AsyncPseudoLabelRealMixDataset):
    """Real-mix dataset backed by a fixed pseudo-label cache.

    Phase 6 uses this for the non-DDI real data: a teacher fills the cache once
    before training, then workers only read cached heatmap ingredients. Missing
    entries are treated as a setup error so the train loop cannot silently fall
    back to online teacher/student pseudo-labeling.
    """

    def __init__(self, *, pseudo_cache: Any | None = None, **kwargs: Any) -> None:
        pseudo_cache = dict(pseudo_cache or {})
        pseudo_cache["enabled"] = True
        pseudo_cache["prefill_before_training"] = True
        pseudo_cache["async_updates"] = False
        self._require_prefilled_cache = bool(
            _cfg_get(pseudo_cache, "require_prefilled_cache", True)
        )
        self._static_prefilled = False
        super().__init__(pseudo_cache=pseudo_cache, **kwargs)

    def synchronize_teacher(
        self,
        net: torch.nn.Module,
        device: torch.device,
        *,
        wait: bool,
    ) -> str | None:
        self.update_model(net)
        self.update_device(device.index if device.index is not None else 0)
        if self._static_prefilled:
            return (
                "static pseudo-cache already available "
                f"version={self._last_refresh_version}"
            )

        request = _PseudoRefreshRequest(
            version=max(self._last_refresh_version + 1, 1),
            state_dict=self._clone_state_dict(net),
            device=self._resolve_refresh_device(device),
        )
        self._refresh_cache(request)
        self._static_prefilled = True
        return (
            "static pseudo-cache prefilled "
            f"version={request.version} entries={len(self._cache_indices())} "
            f"device={request.device}"
        )

    def load_data(self, index: int):
        if not self._cache_enabled:
            raise RuntimeError("Static pseudo-label real mix requires cache_enabled=true.")

        img_name, image, word_bboxes, words = self._read_raw_sample(index)
        cache_entry = self._read_cache_entry(index)
        if cache_entry is None:
            with self._cache_lock:
                self._cache_misses += 1
            if self._require_prefilled_cache:
                raise RuntimeError(
                    "Missing static pseudo-label cache entry for "
                    f"{img_name}. Run prefill before training."
                )
            return super().load_data(index)

        with self._cache_lock:
            self._cache_hits += 1
        word_level_char_bbox = [
            np.asarray(box, dtype=np.float32)
            for box in cache_entry["word_level_char_bbox"]
        ]
        do_care_words = list(cache_entry["do_care_words"])
        horizontal_text_bools = [
            bool(value) for value in cache_entry["horizontal_text_bools"]
        ]
        confidence_values = [float(value) for value in cache_entry["confidence_values"]]
        confidence_mask = self._build_confidence_mask(
            image.shape[:2],
            word_bboxes,
            words,
            confidence_values,
        )
        return (
            image,
            word_level_char_bbox,
            do_care_words,
            confidence_mask,
            horizontal_text_bools,
        )
