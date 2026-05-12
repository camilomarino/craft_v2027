from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from training.common.evaluation import (
    EvalAnnotation,
    EvalSample,
    LineCoverageEvaluator,
    PolygonIoUEvaluator,
    evaluate_samples,
    evaluator_for_dataset,
)
from training.common.interfaces import (
    DetectorModel,
    EvalImageInfo,
    ModelBatch,
    ModelOutputs,
    WordBoxPrediction,
)
from training.common.postprocessing import HeatmapWordPostprocessConfig


class DummyEvalDetector(DetectorModel):
    model_name = "dummy_eval_detector"

    def __init__(self) -> None:
        super().__init__()
        self.postprocess_config = HeatmapWordPostprocessConfig(
            text_threshold=0.5,
            link_threshold=0.3,
            low_text=0.3,
            min_component_size=1,
            output_stride=1,
        )

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        char = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        affinity = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        char[:, :, 2:6, 2:6] = 0.9
        affinity[:, :, 2:6, 2:6] = 0.8
        return ModelOutputs(char_heatmap=char, affinity_heatmap=affinity)

    def prepare_eval_batch(
        self, image, *, device=None, canvas_size=1280, mag_ratio=1.5
    ):
        tensor = (
            torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        )
        if device is not None:
            tensor = tensor.to(device)
        return (
            ModelBatch(images=tensor),
            EvalImageInfo(
                ratio_w=1.0,
                ratio_h=1.0,
                original_height=int(image.shape[0]),
                original_width=int(image.shape[1]),
                heatmap_height=int(image.shape[0]),
                heatmap_width=int(image.shape[1]),
            ),
        )

    def predict_word_boxes(self, outputs: ModelOutputs, batch: ModelBatch):
        outputs.word_boxes = [
            [
                WordBoxPrediction(
                    box=np.array(
                        [[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.float32
                    ),
                    score=0.9,
                    raw={"source": "test_exact_box"},
                )
            ]
        ]
        return outputs.word_boxes

    def load_from_checkpoint(
        self, path: str | Path, map_location=None, strict: bool = True
    ):
        return {}

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step=None,
        optimizer_state=None,
        scaler_state=None,
        extra=None,
    ):
        return None


class CommonEvaluationTests(unittest.TestCase):
    def test_evaluate_samples_runs_against_common_detector_contract(self) -> None:
        model = DummyEvalDetector()
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            cv2.imwrite(str(image_path), image)
            sample = EvalSample(
                image_path=image_path,
                annotations=[
                    EvalAnnotation(
                        points=np.array(
                            [[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.float32
                        ),
                        text="###",
                        ignore=False,
                    )
                ],
            )
            metrics = evaluate_samples(
                model, [sample], device="cpu", evaluator=PolygonIoUEvaluator()
            )
        self.assertAlmostEqual(metrics["hmean"], 1.0)

    def test_evaluate_samples_skips_degenerate_ground_truth_annotations(self) -> None:
        model = DummyEvalDetector()
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            cv2.imwrite(str(image_path), image)
            sample = EvalSample(
                image_path=image_path,
                annotations=[
                    EvalAnnotation(
                        points=np.array([[2, 2]], dtype=np.float32),
                        text="#",
                        ignore=True,
                    ),
                    EvalAnnotation(
                        points=np.array(
                            [[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.float32
                        ),
                        text="###",
                        ignore=False,
                    ),
                ],
            )
            metrics = evaluate_samples(
                model, [sample], device="cpu", evaluator=PolygonIoUEvaluator()
            )
        self.assertAlmostEqual(metrics["hmean"], 1.0)

    def test_line_coverage_evaluator_matches_word_boxes_inside_line(self) -> None:
        evaluator = LineCoverageEvaluator(
            pred_inside_constraint=0.5,
            line_horizontal_coverage_constraint=0.25,
        )
        result = evaluator.evaluate_image(
            gt=[
                {
                    "points": np.array(
                        [[0, 0], [100, 0], [100, 20], [0, 20]], dtype=np.float32
                    ),
                    "text": "A LINE",
                    "ignore": False,
                }
            ],
            pred=[
                {
                    "points": np.array(
                        [[5, 5], [35, 5], [35, 15], [5, 15]], dtype=np.float32
                    ),
                    "text": "",
                    "ignore": False,
                },
                {
                    "points": np.array(
                        [[45, 5], [80, 5], [80, 15], [45, 15]], dtype=np.float32
                    ),
                    "text": "",
                    "ignore": False,
                },
            ],
        )

        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["hmean"], 1.0)

    def test_evaluator_for_dataset_uses_line_coverage_for_berrutti(self) -> None:
        self.assertIsInstance(evaluator_for_dataset("berrutti"), LineCoverageEvaluator)
        self.assertIsInstance(evaluator_for_dataset("berruti"), LineCoverageEvaluator)
        self.assertIsInstance(evaluator_for_dataset("icdar2015"), PolygonIoUEvaluator)


if __name__ == "__main__":
    unittest.main()
