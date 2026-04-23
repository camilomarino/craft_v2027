from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training.common import build_model_from_family, load_model_for_eval
from training.common.interfaces import DetectorModel
from training.craft.src.craftlab.models import CraftBaseModel
from training.craft_modern.config.load_config import ConfigNode, load_config


class CommonModelLoaderTests(unittest.TestCase):
    def test_build_model_from_family_returns_craft_base(self) -> None:
        config = ConfigNode(
            {
                "text_threshold": 0.75,
                "link_threshold": 0.2,
                "low_text": 0.5,
                "poly": False,
            }
        )
        model = build_model_from_family("craft_base", config)
        self.assertIsInstance(model, DetectorModel)
        self.assertEqual(model.model_name, "craft_base")
        self.assertEqual(model.postprocess_config.text_threshold, 0.75)

    def test_build_model_from_family_returns_craft_phase2(self) -> None:
        config = ConfigNode(load_config("phase2/synth_smoke"))
        model = build_model_from_family("craft_phase2", config)
        self.assertIsInstance(model, DetectorModel)
        self.assertEqual(model.model_name, "craft_phase2")

    def test_load_model_for_eval_restores_checkpoint(self) -> None:
        source = CraftBaseModel(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "craft_base_eval.pth"
            source.save_checkpoint(checkpoint_path, step=4)
            restored = load_model_for_eval(
                "craft_base",
                config=ConfigNode(
                    {
                        "text_threshold": 0.7,
                        "link_threshold": 0.4,
                        "low_text": 0.4,
                        "poly": False,
                    }
                ),
                checkpoint_path=str(checkpoint_path),
                map_location="cpu",
                strict=True,
            )
        self.assertIsInstance(restored, DetectorModel)
        self.assertEqual(restored.model_name, "craft_base")

    def test_load_model_for_eval_moves_model_to_requested_device(self) -> None:
        source = CraftBaseModel(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "craft_base_eval_device.pth"
            source.save_checkpoint(checkpoint_path, step=1)
            restored = load_model_for_eval(
                "craft_base",
                config=ConfigNode(
                    {
                        "text_threshold": 0.7,
                        "link_threshold": 0.4,
                        "low_text": 0.4,
                        "poly": False,
                    }
                ),
                checkpoint_path=str(checkpoint_path),
                map_location="cpu",
                strict=True,
                device=torch.device("cpu"),
            )
        self.assertEqual(next(restored.parameters()).device.type, "cpu")

    def test_load_model_for_eval_prefers_ema_shadow_when_present(self) -> None:
        source = CraftBaseModel(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "craft_base_eval_ema.pth"
            payload = {
                "model": source.base_module().state_dict(),
                "ema_state": {
                    "decay": 0.999,
                    "shadow": {
                        name: torch.zeros_like(tensor)
                        for name, tensor in source.state_dict().items()
                    },
                },
            }
            torch.save(payload, checkpoint_path)
            restored = load_model_for_eval(
                "craft_base",
                config=ConfigNode(
                    {
                        "text_threshold": 0.7,
                        "link_threshold": 0.4,
                        "low_text": 0.4,
                        "poly": False,
                    }
                ),
                checkpoint_path=str(checkpoint_path),
                map_location="cpu",
                strict=True,
            )
        first_param = next(restored.parameters()).detach()
        self.assertTrue(torch.count_nonzero(first_param) == 0)
