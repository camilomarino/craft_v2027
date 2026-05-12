from __future__ import annotations

import unittest
from unittest.mock import patch

from training.phase2.eval import apply_overrides, main, parse_override_assignment


class CraftModernEvalTests(unittest.TestCase):
    def test_parse_override_assignment_parses_nested_key_and_yaml_value(self) -> None:
        path, value = parse_override_assignment("eval.max_samples=25")
        self.assertEqual(path, ["eval", "max_samples"])
        self.assertEqual(value, 25)

    def test_apply_overrides_updates_nested_values(self) -> None:
        config = {
            "train": {"device": "cpu"},
            "eval": {"dataset_name": "icdar2015", "root": "/tmp/data"},
        }

        apply_overrides(
            config,
            [
                "eval.dataset_name=synthtext",
                "eval.root=/tmp/synth",
                "eval.split=full",
            ],
        )

        self.assertEqual(config["eval"]["dataset_name"], "synthtext")
        self.assertEqual(config["eval"]["root"], "/tmp/synth")
        self.assertEqual(config["eval"]["split"], "full")

    def test_main_applies_eval_overrides_before_loading_samples(self) -> None:
        config_data = {
            "train": {"device": "cpu", "strict_checkpoint_load": True},
            "eval": {
                "dataset_name": "icdar2015",
                "root": "/tmp/icdar",
                "split": "test",
                "canvas_size": 1280,
                "mag_ratio": 1.5,
            },
        }
        fake_samples = ["sample"]

        with patch("training.phase2.eval.load_config", return_value=config_data):
            with patch("training.phase2.eval.load_model_for_eval") as load_model:
                with patch(
                    "training.phase2.eval.load_eval_samples",
                    return_value=fake_samples,
                ) as load_samples:
                    with patch(
                        "training.phase2.eval.evaluate_samples",
                        return_value={"hmean": 0.1, "precision": 0.2, "recall": 0.3},
                    ) as evaluate:
                        with patch(
                            "training.phase2.eval.evaluator_for_dataset"
                        ) as evaluator_for_dataset:
                            with patch(
                                "sys.argv",
                                [
                                    "prog",
                                    "--yaml=phase2/synth_full",
                                    "--checkpoint=/tmp/model.pth",
                                    "--set=eval.dataset_name=synthtext",
                                    "--set=eval.root=/tmp/synth",
                                    "--set=eval.split=full",
                                ],
                            ):
                                exit_code = main()

        self.assertEqual(exit_code, 0)
        load_model.assert_called_once()
        load_samples.assert_called_once_with(
            "synthtext",
            root="/tmp/synth",
            split="full",
            max_samples=0,
        )
        evaluate.assert_called_once()
        evaluator_for_dataset.assert_called_once_with("synthtext")
