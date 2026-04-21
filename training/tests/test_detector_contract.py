from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.common.interfaces import (
    DetectorModel,
    EvalImageInfo,
    ModelBatch,
    ModelOutputs,
)
from training.common.postprocessing import HeatmapWordPostprocessConfig
from training.craft.src.craftlab.models.craft_base import CraftBaseModel
from training.craft_modern.models import CraftPhase2Model


class ContractDummyDetector(DetectorModel):
    model_name = "contract_dummy_detector"

    def __init__(self) -> None:
        super().__init__()
        self.postprocess_config = HeatmapWordPostprocessConfig(
            text_threshold=0.5,
            link_threshold=0.3,
            low_text=0.3,
            min_component_size=1,
            output_stride=2,
        )
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        char = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
        affinity = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
        char[:, :, 1:3, 1:3] = 0.9
        affinity[:, :, 1:3, 1:3] = 0.8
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
                ratio_w=2.0,
                ratio_h=3.0,
                original_height=int(image.shape[0] * 3),
                original_width=int(image.shape[1] * 2),
                heatmap_height=int(image.shape[0]),
                heatmap_width=int(image.shape[1]),
            ),
        )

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


class DetectorContractMixin:
    def make_model(self) -> DetectorModel:
        raise NotImplementedError

    def make_batch(self) -> ModelBatch:
        raise NotImplementedError

    def test_forward_eval_exposes_both_heatmaps(self) -> None:
        model = self.make_model()
        outputs = model.forward_eval(self.make_batch())
        self.assertIsInstance(outputs.char_heatmap, torch.Tensor)
        self.assertIsInstance(outputs.affinity_heatmap, torch.Tensor)
        self.assertEqual(outputs.char_heatmap.ndim, 4)
        self.assertEqual(outputs.affinity_heatmap.ndim, 4)
        self.assertEqual(outputs.char_heatmap.shape[1], 1)
        self.assertEqual(outputs.affinity_heatmap.shape[1], 1)

    def test_predict_word_boxes_uses_common_path(self) -> None:
        model = self.make_model()
        batch = self.make_batch()
        outputs = model.forward_eval(batch)
        grouped = model.predict_word_boxes(outputs, batch)
        self.assertEqual(grouped, outputs.word_boxes)
        self.assertEqual(len(grouped), outputs.char_heatmap.shape[0])

    def test_checkpoint_roundtrip_exists(self) -> None:
        model = self.make_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pth"
            model.save_checkpoint(checkpoint_path, step=7, extra={"source": "contract"})
            payload = model.load_from_checkpoint(checkpoint_path, map_location="cpu")
        self.assertIn("source", payload.get("extra", {"source": None}))


class DummyDetectorContractTests(DetectorContractMixin, unittest.TestCase):
    def make_model(self) -> DetectorModel:
        return ContractDummyDetector()

    def make_batch(self) -> ModelBatch:
        return ModelBatch(images=torch.randn(1, 3, 8, 8))

    def test_predict_image_word_boxes_scales_boxes_back_to_original_image(self) -> None:
        model = self.make_model()
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        predictions, _outputs, image_info = model.predict_image_word_boxes(
            image, device="cpu"
        )
        self.assertEqual((image_info.ratio_w, image_info.ratio_h), (2.0, 3.0))
        self.assertEqual(len(predictions), 1)
        self.assertEqual(
            predictions[0].box.tolist(),
            [[0.0, 0.0], [12.0, 0.0], [12.0, 18.0], [0.0, 18.0]],
        )


class CraftBaseContractTests(DetectorContractMixin, unittest.TestCase):
    def make_model(self) -> DetectorModel:
        return CraftBaseModel(pretrained=False)

    def make_batch(self) -> ModelBatch:
        return ModelBatch(images=torch.randn(1, 3, 64, 64))


class CraftPhase2ContractTests(DetectorContractMixin, unittest.TestCase):
    def make_model(self) -> DetectorModel:
        return CraftPhase2Model(pretrained=False)

    def make_batch(self) -> ModelBatch:
        return ModelBatch(images=torch.randn(1, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
