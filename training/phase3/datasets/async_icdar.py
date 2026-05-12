from __future__ import annotations

import atexit
import os
import pickle
import re
import sys
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from training.phase3.paths import craft_root

_CRAFT_ROOT = craft_root()
if str(_CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRAFT_ROOT))

from data.dataset import CustomDataset


@dataclass
class _PseudoRefreshRequest:
    version: int
    state_dict: dict[str, torch.Tensor]
    device: str


def _cfg_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class AsyncPseudoLabelIcdarDataset(CustomDataset):
    def __init__(
        self,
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
        watershed_param,
        pseudo_vis_opt,
        do_not_care_label,
        pseudo_cache: Any | None = None,
    ):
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
            watershed_param,
            pseudo_vis_opt,
            do_not_care_label,
        )
        pseudo_cache = pseudo_cache or {}
        self._cache_enabled = bool(_cfg_get(pseudo_cache, "enabled", False))
        self._prefill_before_training = bool(
            _cfg_get(pseudo_cache, "prefill_before_training", True)
        )
        self._async_updates = bool(_cfg_get(pseudo_cache, "async_updates", True))
        self._refresh_device_override = _cfg_get(pseudo_cache, "refresh_device", None)
        default_cache_dir = Path(vis_test_dir).parent / "pseudo_cache"
        cache_dir = _cfg_get(pseudo_cache, "cache_dir", default_cache_dir)
        self._cache_dir = Path(str(cache_dir))
        self._word_crop_cache_enabled = bool(
            _cfg_get(pseudo_cache, "word_crop_cache_enabled", False)
        )
        word_crop_cache_dir = _cfg_get(
            pseudo_cache,
            "word_crop_cache_dir",
            self._cache_dir.parent / "word_crop_cache",
        )
        self._word_crop_cache_dir = Path(str(word_crop_cache_dir))
        self._word_crop_target_height = int(
            _cfg_get(pseudo_cache, "word_crop_target_height", 128)
        )
        self._word_crop_max_width = int(
            _cfg_get(pseudo_cache, "word_crop_max_width", 512)
        )
        self._word_crop_min_confidence = float(
            _cfg_get(pseudo_cache, "word_crop_min_confidence", 1.0)
        )
        self._word_crop_random_horizontal_offset = bool(
            _cfg_get(pseudo_cache, "word_crop_random_horizontal_offset", False)
        )
        self._word_crop_supervise_padding = bool(
            _cfg_get(pseudo_cache, "word_crop_supervise_padding", False)
        )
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
        self._cache_known_versions: dict[int, int] = {}
        self._confidence_value_sum = 0.0
        self._confidence_value_count = 0
        self._fallback_confidence_count = 0
        self._completed_refresh_passes = 0
        self._dataset_kwargs = {
            "output_size": output_size,
            "data_dir": data_dir,
            "saved_gt_dir": saved_gt_dir,
            "mean": mean,
            "variance": variance,
            "gauss_init_size": gauss_init_size,
            "gauss_sigma": gauss_sigma,
            "enlarge_region": enlarge_region,
            "enlarge_affinity": enlarge_affinity,
            "aug": aug,
            "vis_test_dir": vis_test_dir,
            "vis_opt": vis_opt,
            "sample": sample,
            "watershed_param": watershed_param,
            "pseudo_vis_opt": pseudo_vis_opt,
            "do_not_care_label": do_not_care_label,
        }
        if self._cache_enabled:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            if self._word_crop_cache_enabled:
                self._word_crop_cache_base_dir().mkdir(parents=True, exist_ok=True)
                self._word_crop_manifest_dir().mkdir(parents=True, exist_ok=True)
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
            if self._async_updates:
                self._schedule_refresh(request)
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

    def load_data(self, index):
        if not self._cache_enabled:
            return super().load_data(index)

        img_name, image, word_bboxes, words = self._load_raw_sample(index)
        cache_entry = self._read_cache_entry(index)
        if cache_entry is None:
            with self._cache_lock:
                self._cache_misses += 1
            (
                _img_name,
                payload_image,
                cached_word_bboxes,
                _words,
                word_level_char_bbox,
                do_care_words,
                confidence_values,
                horizontal_text_bools,
            ) = self._build_pseudo_label_payload(index)
            confidence_mask = self._build_confidence_mask(
                image.shape[:2], cached_word_bboxes, words, confidence_values
            )
            entry = {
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
            }
            self._write_cache_entry(index, entry)
            self._write_word_crop_cache_entries(
                index,
                payload_image,
                cached_word_bboxes,
                _words,
                entry,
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
            image.shape[:2], word_bboxes, words, confidence_values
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
            name="phase3-pseudo-cache",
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
        refresh_dataset = self._build_refresh_dataset()
        teacher = self._build_teacher_model(request)
        refresh_dataset.update_model(teacher)
        teacher_device = next(teacher.parameters()).device
        refresh_dataset.update_device(
            teacher_device.index if teacher_device.type == "cuda" else 0
        )
        indices = self._cache_indices()
        if not indices:
            return
        with self._cache_lock:
            start_cursor = self._cache_cursor % len(indices)
            self._active_refresh_version = request.version
        completed_pass = True
        for offset in range(len(indices)):
            position = (start_cursor + offset) % len(indices)
            index = indices[position]
            with self._request_cv:
                if self._stop_requested:
                    completed_pass = False
                    return
                if (
                    self._pending_request is not None
                    and self._pending_request.version > request.version
                ):
                    completed_pass = False
                    return
            (
                img_name,
                image,
                word_bboxes,
                words,
                word_level_char_bbox,
                do_care_words,
                confidence_values,
                horizontal_text_bools,
            ) = self._build_cached_entry(refresh_dataset, index)
            entry = {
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
            }
            self._write_cache_entry(index, entry)
            self._write_word_crop_cache_entries(
                index,
                image,
                word_bboxes,
                words,
                entry,
            )
            with self._cache_lock:
                self._cache_cursor = (position + 1) % len(indices)
                self._last_refreshed_index = int(index)
                self._refresh_entries_written += 1
        if completed_pass:
            with self._cache_lock:
                self._last_refresh_version = request.version
                self._completed_refresh_passes += 1

    def _build_refresh_dataset(self) -> CustomDataset:
        return CustomDataset(**self._dataset_kwargs)

    def _build_teacher_model(
        self, request: _PseudoRefreshRequest
    ) -> torch.nn.Module:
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
        self, net: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in net.state_dict().items()
        }

    def _cache_indices(self) -> list[int]:
        if self.sample != -1:
            return sorted(int(index) for index in self.idx)
        return list(range(len(self.img_names)))

    def _cache_entry_path(self, index: int) -> Path:
        return self._cache_dir / f"{index:06d}.pkl"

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

    def _word_crop_cache_base_dir(self) -> Path:
        return (
            self._word_crop_cache_dir
            / "icdar2015_word"
            / (
                f"h{self._word_crop_target_height}_w{self._word_crop_max_width}"
                f"_pad{int(self._word_crop_supervise_padding)}"
                f"_off{int(self._word_crop_random_horizontal_offset)}"
            )
        )

    def _word_crop_manifest_dir(self) -> Path:
        return self._word_crop_cache_base_dir() / "manifest"

    def _word_crop_manifest_path(self, index: int) -> Path:
        return self._word_crop_manifest_dir() / f"{int(index):06d}.pkl"

    def _word_crop_cache_path(
        self,
        image_index: int,
        word_index: int,
        version: int,
    ) -> Path:
        cache_key = f"img{int(image_index)}_word{int(word_index)}"
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", cache_key)
        safe_version = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"v{int(version)}")
        return self._word_crop_cache_base_dir() / f"{safe_key}_{safe_version}.pkl"

    def _write_word_crop_arrays(
        self,
        path: Path,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        metadata: dict[str, Any],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(
            f".tmp.{os.getpid()}.{threading.get_ident()}.pkl"
        )
        image, region_score, affinity_score, confidence_mask = arrays
        payload = {
            "image": image,
            "region_score": region_score,
            "affinity_score": affinity_score,
            "confidence_mask": confidence_mask,
            "metadata": dict(metadata),
        }
        with tmp_path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)

    def _write_word_crop_manifest(
        self,
        index: int,
        entries: list[dict[str, Any]],
    ) -> None:
        path = self._word_crop_manifest_path(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        with tmp_path.open("wb") as handle:
            pickle.dump(entries, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)

    def _write_word_crop_cache_entries(
        self,
        index: int,
        image: np.ndarray,
        word_bboxes: np.ndarray,
        words: list[str],
        entry: dict[str, Any],
    ) -> None:
        if not self._word_crop_cache_enabled:
            return

        from training.phase3.datasets.adapters import _build_word_crop_arrays

        version = int(entry.get("version", 0))
        char_boxes_by_word = entry.get("word_level_char_bbox", [])
        do_care_words = list(entry.get("do_care_words", []))
        confidence_values = [
            float(value) for value in entry.get("confidence_values", [])
        ]
        manifest_entries: list[dict[str, Any]] = []
        care_index = 0
        for raw_index in range(len(word_bboxes)):
            if words[raw_index] in self.do_not_care_label:
                continue
            if (
                care_index >= len(confidence_values)
                or care_index >= len(char_boxes_by_word)
                or care_index >= len(do_care_words)
            ):
                break
            confidence = float(confidence_values[care_index])
            if confidence >= self._word_crop_min_confidence:
                char_boxes = np.asarray(
                    char_boxes_by_word[care_index],
                    dtype=np.float32,
                )
                if len(char_boxes) > 0:
                    cache_path = self._word_crop_cache_path(
                        index,
                        care_index,
                        version,
                    )
                    word_bbox = np.asarray(word_bboxes[raw_index], dtype=np.float32)
                    metadata = {
                        "source_image_index": int(index),
                        "raw_word_index": int(raw_index),
                        "word_index": int(care_index),
                        "word": str(do_care_words[care_index]),
                        "word_crop_valid": True,
                        "word_crop_confidence": confidence,
                        "pseudo_cache_version": version,
                        "cache_path": str(cache_path),
                        "char_boxes": char_boxes.copy(),
                        "word_bbox": word_bbox.copy(),
                        "horizontal_text_bool": bool(
                            entry.get("horizontal_text_bools", [True])[care_index]
                            if care_index < len(entry.get("horizontal_text_bools", []))
                            else True
                        ),
                    }
                    if not cache_path.exists():
                        arrays = _build_word_crop_arrays(
                            image=image,
                            word_bbox=word_bbox,
                            char_boxes=char_boxes,
                            word=str(do_care_words[care_index]),
                            gaussian_builder=self.gaussian_builder,
                            target_height=self._word_crop_target_height,
                            max_width=self._word_crop_max_width,
                            mean=self.mean,
                            random_horizontal_offset=(
                                self._word_crop_random_horizontal_offset
                            ),
                            supervise_padding=self._word_crop_supervise_padding,
                        )
                        self._write_word_crop_arrays(
                            cache_path,
                            arrays,
                            metadata=metadata,
                        )
                    manifest_entries.append(metadata)
            care_index += 1
        self._write_word_crop_manifest(index, manifest_entries)

    def _record_cache_entry_version(self, index: int, entry: dict[str, Any]) -> None:
        version = int(entry.get("version", 0))
        with self._cache_lock:
            self._cache_known_versions[int(index)] = version

    def _record_confidence_values(self, entry: dict[str, Any]) -> None:
        values = [float(value) for value in entry.get("confidence_values", [])]
        if not values:
            return
        with self._cache_lock:
            self._confidence_value_sum += sum(values)
            self._confidence_value_count += len(values)
            self._fallback_confidence_count += sum(value <= 0.5 for value in values)

    def _load_raw_sample(self, index: int):
        img_name = self.img_names[index]
        img_path = os.path.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_gt_box_path = os.path.join(
            self.img_gt_box_dir, "gt_%s.txt" % os.path.splitext(img_name)[0]
        )
        word_bboxes, words = self.load_img_gt_box(img_gt_box_path)
        return img_name, image, word_bboxes, words

    def _build_pseudo_label_payload(self, index: int):
        img_name, image, word_bboxes, words = self._load_raw_sample(index)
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
                self.net, self.gpu, image, word_bboxes[i], words[i], img_name=img_name
            )
            word_level_char_bbox.append(pseudo_char_bbox)
            do_care_words.append(words[i])
            confidence_values.append(float(confidence))
            horizontal_text_bools.append(horizontal_text_bool)

        return (
            img_name,
            image,
            word_bboxes,
            words,
            word_level_char_bbox,
            do_care_words,
            confidence_values,
            horizontal_text_bools,
        )

    def _build_cached_entry(
        self,
        refresh_dataset: CustomDataset,
        index: int,
    ):
        img_name = refresh_dataset.img_names[index]
        img_path = os.path.join(refresh_dataset.img_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_gt_box_path = os.path.join(
            refresh_dataset.img_gt_box_dir,
            "gt_%s.txt" % os.path.splitext(img_name)[0],
        )
        word_bboxes, words = refresh_dataset.load_img_gt_box(img_gt_box_path)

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
            image,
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
        word_bbox_copy = word_bboxes.copy()
        for i in range(len(word_bboxes)):
            if words[i] in self.do_not_care_label:
                cv2.fillPoly(confidence_mask, [np.int32(word_bbox_copy[i])], 0)
                continue
            if care_index >= len(confidence_values):
                raise ValueError("Cache entry does not match ICDAR ground-truth layout.")
            cv2.fillPoly(
                confidence_mask,
                [np.int32(word_bbox_copy[i])],
                float(confidence_values[care_index]),
            )
            care_index += 1
        return confidence_mask
