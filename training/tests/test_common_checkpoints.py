from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training.common.checkpoints import (
    build_checkpoint_payload,
    get_model_state,
    load_checkpoint,
    save_checkpoint,
    strip_module_prefix,
)


class CommonCheckpointTests(unittest.TestCase):
    def test_strip_module_prefix(self) -> None:
        state = {"module.conv.weight": torch.ones(1), "module.conv.bias": torch.zeros(1)}
        normalized = strip_module_prefix(state)
        self.assertEqual(list(normalized.keys()), ["conv.weight", "conv.bias"])

    def test_build_checkpoint_payload_keeps_backward_compatibility(self) -> None:
        payload = build_checkpoint_payload(
            model_state={"conv.weight": torch.ones(1)},
            step=9,
            model_family="craft",
            family_state_key="craft",
        )
        self.assertEqual(payload["iter"], 9)
        self.assertEqual(payload["step"], 9)
        self.assertIn("model", payload)
        self.assertIn("craft", payload)

    def test_save_and_load_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ckpt.pth"
            save_checkpoint(
                path,
                model_state={"module.conv.weight": torch.ones(1)},
                step=7,
                model_family="craft",
                family_state_key="craft",
            )
            payload = load_checkpoint(path, map_location="cpu")
            state = get_model_state(payload)
            self.assertEqual(payload["iter"], 7)
            self.assertIn("conv.weight", state)


if __name__ == "__main__":
    unittest.main()
