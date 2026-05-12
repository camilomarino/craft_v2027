from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

from .interfaces import DetectorModel, WordBoxPrediction


@dataclass
class EvalAnnotation:
    points: Any
    text: str | None = None
    ignore: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSample:
    image_path: str | Path
    annotations: list[EvalAnnotation]
    sample_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class PolygonIoUEvaluator:
    evaluator_name = "polygon_iou"

    def __init__(
        self, iou_constraint: float = 0.5, area_precision_constraint: float = 0.5
    ) -> None:
        self.iou_constraint = iou_constraint
        self.area_precision_constraint = area_precision_constraint

    def evaluate_image(
        self, gt: list[dict[str, Any]], pred: list[dict[str, Any]]
    ) -> dict[str, Any]:
        def safe_polygon(points: Any) -> Polygon | None:
            points_array = np.asarray(points, dtype=np.float32)
            if points_array.ndim != 2 or points_array.shape[0] < 3 or points_array.shape[1] != 2:
                return None
            try:
                polygon = Polygon(points_array)
            except (TypeError, ValueError):
                return None
            if not polygon.is_valid or not polygon.is_simple:
                return None
            return polygon

        def polygon_intersection(p_d: Any, p_g: Any) -> float:
            return Polygon(p_d).intersection(Polygon(p_g)).area

        def polygon_union(p_d: Any, p_g: Any) -> float:
            return Polygon(p_d).union(Polygon(p_g)).area

        def polygon_iou(p_d: Any, p_g: Any) -> float:
            return polygon_intersection(p_d, p_g) / polygon_union(p_d, p_g)

        recall = 0.0
        precision = 0.0
        det_matched = 0
        iou_mat = np.empty([1, 1])
        gt_polygons = []
        det_polygons = []
        gt_pol_points = []
        det_pol_points = []
        gt_dont_care_indices = []
        det_dont_care_indices = []
        pairs = []
        evaluation_log = ""

        for sample_gt in gt:
            points = sample_gt["points"]
            dont_care = sample_gt["ignore"]
            polygon = safe_polygon(points)
            if polygon is None:
                continue
            gt_polygons.append(points)
            gt_pol_points.append(points)
            if dont_care:
                gt_dont_care_indices.append(len(gt_polygons) - 1)

        evaluation_log += "GT polygons: " + str(len(gt_polygons))
        evaluation_log += (
            " (" + str(len(gt_dont_care_indices)) + " don't care)\n"
            if len(gt_dont_care_indices) > 0
            else "\n"
        )

        for sample_pred in pred:
            points = sample_pred["points"]
            polygon = safe_polygon(points)
            if polygon is None:
                continue

            det_polygons.append(points)
            det_pol_points.append(points)
            if gt_dont_care_indices:
                for dont_care_index in gt_dont_care_indices:
                    dont_care_polygon = gt_polygons[dont_care_index]
                    intersected_area = polygon_intersection(dont_care_polygon, points)
                    pd_dimensions = polygon.area
                    precision = (
                        0 if pd_dimensions == 0 else intersected_area / pd_dimensions
                    )
                    if precision > self.area_precision_constraint:
                        det_dont_care_indices.append(len(det_polygons) - 1)
                        break

        evaluation_log += "DET polygons: " + str(len(det_polygons))
        evaluation_log += (
            " (" + str(len(det_dont_care_indices)) + " don't care)\n"
            if len(det_dont_care_indices) > 0
            else "\n"
        )

        if gt_polygons and det_polygons:
            output_shape = [len(gt_polygons), len(det_polygons)]
            iou_mat = np.empty(output_shape)
            gt_rect_mat = np.zeros(len(gt_polygons), np.int8)
            det_rect_mat = np.zeros(len(det_polygons), np.int8)
            for gt_num in range(len(gt_polygons)):
                for det_num in range(len(det_polygons)):
                    iou_mat[gt_num, det_num] = polygon_iou(
                        det_polygons[det_num],
                        gt_polygons[gt_num],
                    )

            for gt_num in range(len(gt_polygons)):
                for det_num in range(len(det_polygons)):
                    if (
                        gt_rect_mat[gt_num] == 0
                        and det_rect_mat[det_num] == 0
                        and gt_num not in gt_dont_care_indices
                        and det_num not in det_dont_care_indices
                        and iou_mat[gt_num, det_num] > self.iou_constraint
                    ):
                        gt_rect_mat[gt_num] = 1
                        det_rect_mat[det_num] = 1
                        det_matched += 1
                        pairs.append({"gt": gt_num, "det": det_num})
                        evaluation_log += f"Match GT #{gt_num} with Det #{det_num}\n"

        num_gt_care = len(gt_polygons) - len(gt_dont_care_indices)
        num_det_care = len(det_polygons) - len(det_dont_care_indices)
        if num_gt_care == 0:
            recall = float(1)
            precision = float(0) if num_det_care > 0 else float(1)
        else:
            recall = float(det_matched) / num_gt_care
            precision = 0 if num_det_care == 0 else float(det_matched) / num_det_care

        hmean = (
            0
            if (precision + recall) == 0
            else 2.0 * precision * recall / (precision + recall)
        )

        return {
            "precision": precision,
            "recall": recall,
            "hmean": hmean,
            "pairs": pairs,
            "iouMat": [] if len(det_polygons) > 100 else iou_mat.tolist(),
            "gtPolPoints": gt_pol_points,
            "detPolPoints": det_pol_points,
            "gtCare": num_gt_care,
            "detCare": num_det_care,
            "gtDontCare": gt_dont_care_indices,
            "detDontCare": det_dont_care_indices,
            "detMatched": det_matched,
            "evaluationLog": evaluation_log,
        }

    def combine_results(self, results: list[dict[str, Any]]) -> dict[str, float]:
        num_global_care_gt = 0
        num_global_care_det = 0
        matched_sum = 0
        for result in results:
            num_global_care_gt += result["gtCare"]
            num_global_care_det += result["detCare"]
            matched_sum += result["detMatched"]

        method_recall = (
            0 if num_global_care_gt == 0 else float(matched_sum) / num_global_care_gt
        )
        method_precision = (
            0 if num_global_care_det == 0 else float(matched_sum) / num_global_care_det
        )
        method_hmean = (
            0
            if method_recall + method_precision == 0
            else 2
            * method_recall
            * method_precision
            / (method_recall + method_precision)
        )
        return {
            "precision": method_precision,
            "recall": method_recall,
            "hmean": method_hmean,
        }


class LineCoverageEvaluator:
    evaluator_name = "line_coverage"

    def __init__(
        self,
        *,
        pred_inside_constraint: float = 0.5,
        line_horizontal_coverage_constraint: float = 0.25,
        area_precision_constraint: float = 0.5,
    ) -> None:
        self.pred_inside_constraint = pred_inside_constraint
        self.line_horizontal_coverage_constraint = line_horizontal_coverage_constraint
        self.area_precision_constraint = area_precision_constraint

    def _safe_polygon(self, points: Any) -> Polygon | None:
        points_array = np.asarray(points, dtype=np.float32)
        if (
            points_array.ndim != 2
            or points_array.shape[0] < 3
            or points_array.shape[1] != 2
        ):
            return None
        try:
            polygon = Polygon(points_array)
        except (TypeError, ValueError):
            return None
        if not polygon.is_valid or polygon.area <= 0:
            return None
        return polygon

    @staticmethod
    def _merged_interval_length(intervals: list[tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        merged = []
        for start, end in sorted(intervals):
            if end <= start:
                continue
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)
        return float(sum(end - start for start, end in merged))

    def evaluate_image(
        self, gt: list[dict[str, Any]], pred: list[dict[str, Any]]
    ) -> dict[str, Any]:
        gt_polygons: list[Polygon] = []
        gt_points: list[Any] = []
        gt_dont_care_indices: list[int] = []
        for sample_gt in gt:
            polygon = self._safe_polygon(sample_gt["points"])
            if polygon is None:
                continue
            gt_polygons.append(polygon)
            gt_points.append(sample_gt["points"])
            if sample_gt["ignore"]:
                gt_dont_care_indices.append(len(gt_polygons) - 1)

        det_polygons: list[Polygon] = []
        det_points: list[Any] = []
        det_dont_care_indices: list[int] = []
        for sample_pred in pred:
            polygon = self._safe_polygon(sample_pred["points"])
            if polygon is None:
                continue
            det_index = len(det_polygons)
            det_polygons.append(polygon)
            det_points.append(sample_pred["points"])
            for dont_care_index in gt_dont_care_indices:
                dont_care_polygon = gt_polygons[dont_care_index]
                overlap = dont_care_polygon.intersection(polygon).area / polygon.area
                if overlap > self.area_precision_constraint:
                    det_dont_care_indices.append(det_index)
                    break

        matched_det_indices: set[int] = set()
        pairs: list[dict[str, Any]] = []
        matched_gt = 0
        for gt_index, gt_polygon in enumerate(gt_polygons):
            if gt_index in gt_dont_care_indices:
                continue
            min_x, _min_y, max_x, _max_y = gt_polygon.bounds
            gt_width = max(float(max_x - min_x), 1e-6)
            intervals: list[tuple[float, float]] = []
            gt_matched_dets: list[int] = []
            for det_index, det_polygon in enumerate(det_polygons):
                if det_index in det_dont_care_indices:
                    continue
                intersection = gt_polygon.intersection(det_polygon)
                if intersection.is_empty:
                    continue
                inside_ratio = intersection.area / det_polygon.area
                if inside_ratio < self.pred_inside_constraint:
                    continue
                det_min_x, _det_min_y, det_max_x, _det_max_y = det_polygon.bounds
                intervals.append((max(float(det_min_x), min_x), min(float(det_max_x), max_x)))
                gt_matched_dets.append(det_index)
                matched_det_indices.add(det_index)

            horizontal_coverage = self._merged_interval_length(intervals) / gt_width
            if horizontal_coverage >= self.line_horizontal_coverage_constraint:
                matched_gt += 1
                for det_index in gt_matched_dets:
                    pairs.append({"gt": gt_index, "det": det_index})

        num_gt_care = len(gt_polygons) - len(gt_dont_care_indices)
        num_det_care = len(det_polygons) - len(det_dont_care_indices)
        precision = 0 if num_det_care == 0 else len(matched_det_indices) / num_det_care
        recall = 0 if num_gt_care == 0 else matched_gt / num_gt_care
        hmean = (
            0
            if precision + recall == 0
            else 2.0 * precision * recall / (precision + recall)
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "hmean": float(hmean),
            "pairs": pairs,
            "iouMat": [],
            "gtPolPoints": gt_points,
            "detPolPoints": det_points,
            "gtCare": num_gt_care,
            "detCare": num_det_care,
            "gtDontCare": gt_dont_care_indices,
            "detDontCare": det_dont_care_indices,
            "detMatched": len(matched_det_indices),
            "gtMatched": matched_gt,
            "evaluationLog": (
                f"GT lines: {len(gt_polygons)} ({len(gt_dont_care_indices)} don't care)\n"
                f"DET polygons: {len(det_polygons)} ({len(det_dont_care_indices)} don't care)\n"
                f"Matched GT lines: {matched_gt}\n"
                f"Matched DET polygons: {len(matched_det_indices)}\n"
            ),
        }

    def combine_results(self, results: list[dict[str, Any]]) -> dict[str, float]:
        num_global_care_gt = 0
        num_global_care_det = 0
        matched_gt_sum = 0
        matched_det_sum = 0
        for result in results:
            num_global_care_gt += result["gtCare"]
            num_global_care_det += result["detCare"]
            matched_gt_sum += result.get("gtMatched", 0)
            matched_det_sum += result["detMatched"]

        recall = (
            0 if num_global_care_gt == 0 else float(matched_gt_sum) / num_global_care_gt
        )
        precision = (
            0
            if num_global_care_det == 0
            else float(matched_det_sum) / num_global_care_det
        )
        hmean = (
            0
            if recall + precision == 0
            else 2.0 * recall * precision / (recall + precision)
        )
        return {
            "precision": precision,
            "recall": recall,
            "hmean": hmean,
        }


def evaluator_for_dataset(dataset_name: str) -> PolygonIoUEvaluator | LineCoverageEvaluator:
    normalized = dataset_name.lower().strip()
    if normalized in {"berruti", "berrutti"}:
        return LineCoverageEvaluator()
    return PolygonIoUEvaluator()


def annotations_to_dicts(annotations: list[EvalAnnotation]) -> list[dict[str, Any]]:
    return [
        {
            "points": np.asarray(annotation.points),
            "text": annotation.text,
            "ignore": annotation.ignore,
        }
        for annotation in annotations
    ]


def word_predictions_to_dicts(
    predictions: list[WordBoxPrediction],
) -> list[dict[str, Any]]:
    normalized = []
    for prediction in predictions:
        normalized.append(
            {
                "points": np.asarray(prediction.box),
                "text": prediction.text or "###",
                "ignore": False,
            }
        )
    return normalized


def load_rgb_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def evaluate_samples(
    model: DetectorModel,
    samples: list[EvalSample],
    *,
    device: torch.device | str | None = None,
    canvas_size: int = 1280,
    mag_ratio: float = 1.5,
    evaluator: PolygonIoUEvaluator | None = None,
) -> dict[str, float]:
    evaluator = evaluator or PolygonIoUEvaluator()
    results = []
    for sample in samples:
        image = load_rgb_image(sample.image_path)
        predictions, _outputs, _info = model.predict_image_word_boxes(
            image,
            device=device,
            canvas_size=canvas_size,
            mag_ratio=mag_ratio,
        )
        gt = annotations_to_dicts(sample.annotations)
        pred = word_predictions_to_dicts(predictions)
        results.append(evaluator.evaluate_image(gt, pred))
    return evaluator.combine_results(results)
