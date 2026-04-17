from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training.common.interfaces import DetectorModel, ModelBatch, ModelOutputs
from training.common.postprocessing import HeatmapWordPostprocessConfig


class DummyHeatmapDetector(DetectorModel):
    model_name = "dummy_heatmap_detector"

    def __init__(self) -> None:
        super().__init__()
        self.postprocess_config = HeatmapWordPostprocessConfig(
            text_threshold=0.5,
            link_threshold=0.3,
            low_text=0.3,
            min_component_size=1,
            output_stride=2,
        )
        self.bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        char = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
        affinity = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
        char[:, :, 1:3, 1:3] = 0.9
        affinity[:, :, 1:3, 1:3] = 0.8
        return ModelOutputs(char_heatmap=char, affinity_heatmap=affinity)

    def load_from_checkpoint(
        self, path: str | Path, map_location=None, strict: bool = True
    ) -> dict[str, object]:
        payload = torch.load(path, map_location=map_location)
        self.load_state_dict(payload["model"], strict=strict)
        return payload

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int | None = None,
        optimizer_state=None,
        scaler_state=None,
        extra=None,
    ) -> None:
        torch.save(
            {"model": self.state_dict(), "step": step, "extra": extra or {}}, path
        )


class CommonPostprocessingTests(unittest.TestCase):
    def test_default_predict_word_boxes_uses_shared_heatmap_postprocess(self) -> None:
        model = DummyHeatmapDetector()
        outputs = model.forward_eval(ModelBatch(images=torch.randn(1, 3, 8, 8)))

        predictions = model.predict_word_boxes(
            outputs, ModelBatch(images=torch.randn(1, 3, 8, 8))
        )

        self.assertEqual(len(predictions), 1)
        self.assertEqual(len(predictions[0]), 1)
        self.assertEqual(
            predictions[0][0].box.tolist(),
            [[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0]],
        )

    def test_detector_contract_exposes_checkpoint_methods(self) -> None:
        model = DummyHeatmapDetector()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "dummy.pth"
            model.save_checkpoint(path, step=3, extra={"family": "dummy"})
            payload = model.load_from_checkpoint(path, map_location="cpu")

        self.assertEqual(payload["step"], 3)


if __name__ == "__main__":
    unittest.main()
