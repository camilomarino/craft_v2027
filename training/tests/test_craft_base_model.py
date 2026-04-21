from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.common.checkpoints import build_checkpoint_payload
from training.common.interfaces import EvalImageInfo, ModelBatch, ModelOutputs
from training.craft.loss.mseloss import Maploss_v2
from training.craft.src.craftlab.models.craft_base import (
    CraftBaseModel,
    CraftPostprocessConfig,
)


class CraftBaseModelTests(unittest.TestCase):
    def test_forward_eval_returns_required_heatmaps(self) -> None:
        model = CraftBaseModel(pretrained=False)
        batch = ModelBatch(images=torch.randn(1, 3, 64, 64))
        outputs = model.forward_eval(batch)

        self.assertEqual(tuple(outputs.char_heatmap.shape), (1, 1, 32, 32))
        self.assertIsNotNone(outputs.affinity_heatmap)
        self.assertEqual(tuple(outputs.affinity_heatmap.shape), (1, 1, 32, 32))

    def test_predict_word_boxes_returns_grouped_list(self) -> None:
        model = CraftBaseModel(pretrained=False)
        batch = ModelBatch(
            images=torch.randn(1, 3, 64, 64),
            metadata=[{"heatmap_height": 4, "heatmap_width": 4}],
        )
        outputs = ModelOutputs(
            char_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
            affinity_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
        )
        with patch(
            "training.common.postprocessing.group_word_boxes_from_heatmaps",
            return_value=[
                {
                    "box": np.array(
                        [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]],
                        dtype=np.float32,
                    ),
                    "score": 0.8,
                    "raw": {"source": "common_heatmap_grouping"},
                }
            ],
        ):
            predictions = model.predict_word_boxes(outputs, batch)

        self.assertEqual(len(predictions), 1)
        self.assertIsInstance(predictions[0], list)

    def test_predict_character_boxes_not_implemented_for_baseline(self) -> None:
        model = CraftBaseModel(pretrained=False)
        batch = ModelBatch(images=torch.randn(1, 3, 64, 64))
        outputs = model.forward_eval(batch)

        with self.assertRaises(NotImplementedError):
            model.predict_character_boxes(outputs, batch)

    def test_predict_word_boxes_uses_legacy_postprocess_by_default(self) -> None:
        model = CraftBaseModel(
            pretrained=False,
            postprocess=CraftPostprocessConfig(
                text_threshold=0.75,
                link_threshold=0.2,
                low_text=0.5,
                poly=False,
                output_stride=2,
            ),
        )
        batch = ModelBatch(
            images=torch.randn(1, 3, 8, 8),
            metadata=[{"heatmap_height": 2, "heatmap_width": 3}],
        )
        outputs = ModelOutputs(
            char_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
            affinity_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
        )
        with patch(
            "training.common.postprocessing.group_word_boxes_from_heatmaps",
            return_value=[
                {
                    "box": np.array(
                        [[2.0, 2.0], [6.0, 2.0], [6.0, 4.0], [2.0, 4.0]],
                        dtype=np.float32,
                    ),
                    "score": 0.9,
                    "raw": {
                        "source": "common_heatmap_grouping",
                    },
                }
            ],
        ) as mocked:
            predictions = model.predict_word_boxes(outputs, batch)

        mocked.assert_called_once()
        self.assertEqual(len(predictions[0]), 1)
        self.assertEqual(
            predictions[0][0].box.tolist(),
            [[2.0, 2.0], [6.0, 2.0], [6.0, 4.0], [2.0, 4.0]],
        )
        self.assertEqual(
            predictions[0][0].raw["source"],
            "common_heatmap_grouping",
        )

    def test_predict_image_word_boxes_scales_legacy_boxes_back_to_image_space(self) -> None:
        model = CraftBaseModel(
            pretrained=False,
            postprocess=CraftPostprocessConfig(),
        )
        outputs = ModelOutputs(
            char_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
            affinity_heatmap=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
        )
        image_info = EvalImageInfo(
            ratio_w=1.5,
            ratio_h=2.0,
            original_height=12,
            original_width=18,
            heatmap_height=4,
            heatmap_width=4,
        )

        with patch.object(
            model,
            "prepare_eval_batch",
            return_value=(ModelBatch(images=torch.zeros((1, 3, 4, 4))), image_info),
        ), patch.object(
            model,
            "forward_eval",
            return_value=outputs,
        ), patch(
            "training.common.postprocessing.group_word_boxes_from_heatmaps",
            return_value=[
                {
                    "box": np.array(
                        [[2.0, 2.0], [4.0, 2.0], [4.0, 6.0], [2.0, 6.0]],
                        dtype=np.float32,
                    ),
                    "score": 0.9,
                    "raw": {"source": "common_heatmap_grouping"},
                }
            ],
        ):
            predictions, _outputs, _info = model.predict_image_word_boxes(
                np.zeros((4, 4, 3), dtype=np.uint8),
                device="cpu",
            )

        self.assertEqual(
            predictions[0].box.tolist(),
            [[3.0, 4.0], [6.0, 4.0], [6.0, 12.0], [3.0, 12.0]],
        )

    def test_wrapper_checkpoint_roundtrip(self) -> None:
        model = CraftBaseModel(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "craft_base.pth"
            model.save_checkpoint(path, step=11)

            restored = CraftBaseModel(pretrained=False)
            payload = restored.load_from_checkpoint(path, map_location="cpu")
            self.assertEqual(payload["iter"], 11)

    def test_build_batch_and_compute_training_loss(self) -> None:
        model = CraftBaseModel(pretrained=False)
        batch = model.build_batch(
            torch.randn(1, 3, 64, 64),
            torch.rand(1, 32, 32),
            torch.rand(1, 32, 32),
            torch.ones(1, 32, 32),
        )
        outputs = model.forward_train(batch)
        loss = model.compute_loss(
            outputs,
            batch,
            Maploss_v2(),
            neg_rto=3,
            n_min_neg=8,
        )

        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(loss.ndim, 0)
        self.assertIn("total", outputs.losses)

    def test_loads_legacy_family_only_checkpoint(self) -> None:
        model = CraftBaseModel(pretrained=False)
        state = model.base_module().state_dict()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "legacy_family_only.pth"
            torch.save({"craft": state, "iter": 5}, path)

            restored = CraftBaseModel(pretrained=False)
            payload = restored.load_from_checkpoint(path, map_location="cpu")
            self.assertEqual(payload["iter"], 5)

    def test_loads_plain_model_checkpoint_payload(self) -> None:
        source = CraftBaseModel(pretrained=False)
        plain_payload = build_checkpoint_payload(
            model_state=source.base_module().state_dict(),
            step=13,
            model_family="craft",
            family_state_key="craft",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "plain_model_payload.pth"
            torch.save(plain_payload, checkpoint_path)

            restored = CraftBaseModel(pretrained=False)
            payload = restored.load_from_checkpoint(checkpoint_path, map_location="cpu", strict=True)

            self.assertEqual(payload["step"], 13)
            self.assertGreater(len(restored.base_module().state_dict()), 0)


if __name__ == "__main__":
    unittest.main()
