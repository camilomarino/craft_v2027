from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.common.evaluation import PolygonIoUEvaluator
from training.craft.config.load_config import ConfigNode
from training.craft.eval import main_eval
from training.craft.src.craftlab.models.craft_base import CraftBaseModel


class CraftEvalTests(unittest.TestCase):
    def test_main_eval_applies_eval_thresholds_to_live_model(self) -> None:
        model = CraftBaseModel(pretrained=False)
        config = ConfigNode(
            {
                "dataset_name": "custom_data",
                "test_data_dir": "/tmp/unused",
                "text_threshold": 0.75,
                "link_threshold": 0.2,
                "low_text": 0.5,
                "poly": False,
                "canvas_size": 1280,
                "mag_ratio": 1.5,
                "cuda": False,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "training.craft.eval.load_eval_samples",
            return_value=[],
        ), patch(
            "training.craft.eval.evaluate_samples",
            return_value={"precision": 0.0, "recall": 0.0, "hmean": 0.0},
        ) as mocked_eval, patch(
            "torch.cuda.device_count",
            return_value=1,
        ), patch(
            "torch.cuda.current_device",
            return_value=0,
        ), patch(
            "torch.cuda.set_device",
        ):
            main_eval(
                model_path=None,
                backbone="vgg",
                config=config,
                evaluator=PolygonIoUEvaluator(),
                result_dir=tmpdir,
                buffer=None,
                model=model,
                mode=None,
            )

        self.assertEqual(model.postprocess_config.text_threshold, 0.75)
        self.assertEqual(model.postprocess_config.link_threshold, 0.2)
        self.assertEqual(model.postprocess_config.low_text, 0.5)
        mocked_eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
