from __future__ import annotations

import unittest
from unittest.mock import patch

from training.craft_modern.train import (
    apply_overrides,
    configure_runtime,
    parse_override_assignment,
)


class CraftModernTrainTests(unittest.TestCase):
    def test_parse_override_assignment_parses_nested_key_and_yaml_value(self) -> None:
        path, value = parse_override_assignment("train.max_steps=25000")
        self.assertEqual(path, ["train", "max_steps"])
        self.assertEqual(value, 25000)

    def test_apply_overrides_updates_nested_values(self) -> None:
        config = {
            "train": {"device": "cpu", "max_steps": 1},
            "eval": {"enabled": False},
        }

        apply_overrides(
            config,
            [
                "train.device=cuda:0",
                "train.max_steps=16",
                "eval.enabled=true",
                "train.resume_checkpoint=null",
            ],
        )

        self.assertEqual(config["train"]["device"], "cuda:0")
        self.assertEqual(config["train"]["max_steps"], 16)
        self.assertTrue(config["eval"]["enabled"])
        self.assertIsNone(config["train"]["resume_checkpoint"])

    def test_apply_overrides_creates_missing_nested_mapping(self) -> None:
        config = {}
        apply_overrides(config, ["runtime.vis_test_dir=/tmp/vis"])
        self.assertEqual(config["runtime"]["vis_test_dir"], "/tmp/vis")

    def test_parse_override_assignment_rejects_missing_equals(self) -> None:
        with self.assertRaises(ValueError):
            parse_override_assignment("train.max_steps")

    def test_configure_runtime_sets_file_system_sharing_strategy(self) -> None:
        with patch(
            "training.craft_modern.train.torch.multiprocessing.set_sharing_strategy"
        ) as set_strategy:
            configure_runtime()
        set_strategy.assert_called_once_with("file_system")

    def test_configure_runtime_ignores_repeated_strategy_error(self) -> None:
        with patch(
            "training.craft_modern.train.torch.multiprocessing.set_sharing_strategy",
            side_effect=RuntimeError("already set"),
        ):
            configure_runtime()
