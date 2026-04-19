from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CRAFT_ROOT = REPO_ROOT / "training" / "craft"
CRAFT_SRC = CRAFT_ROOT / "src"
if str(CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(CRAFT_ROOT))
if str(CRAFT_SRC) not in sys.path:
    sys.path.insert(0, str(CRAFT_SRC))

from train import compute_synth_batch_size, resolve_config_copy_paths


def _load_yaml(relative_path: str) -> dict:
    with open(REPO_ROOT / relative_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class LegacyPaperReproTests(unittest.TestCase):
    def test_compute_synth_batch_size_never_returns_zero(self) -> None:
        self.assertEqual(compute_synth_batch_size(1, 5), 1)
        self.assertEqual(compute_synth_batch_size(5, 5), 1)
        self.assertEqual(compute_synth_batch_size(10, 5), 2)

    def test_paper_icdar2015_config_enables_synthtext_mixing(self) -> None:
        config = _load_yaml("training/craft/config/baseline/icdar2015_paper_repro.yaml")
        self.assertEqual(
            config["train"]["ckpt_path"].split("/")[-1], "CRAFT_clr_amp_50000.pth"
        )
        self.assertTrue(config["train"]["use_synthtext"])
        self.assertEqual(config["train"]["synth_ratio"], 5)
        self.assertEqual(config["train"]["batch_size"], 5)
        self.assertEqual(config["train"]["end_iter"], 25000)
        self.assertEqual(
            config["test"]["trained_model"].split("/")[-1], "CRAFT_clr_amp_25000.pth"
        )

    def test_paper_icdar2015_experiment_has_train_and_eval_stages(self) -> None:
        experiment = _load_yaml(
            "training/craft/config/experiments/paper_icdar2015_repro.yaml"
        )
        self.assertEqual(experiment["name"], "paper_icdar2015_repro")
        self.assertEqual(len(experiment["train_stages"]), 1)
        self.assertEqual(
            experiment["train_stages"][0]["config"], "baseline/icdar2015_paper_repro"
        )
        self.assertEqual(
            experiment["eval_stage"]["config"], "baseline/icdar2015_paper_repro"
        )

    def test_absolute_yaml_paths_resolve_to_named_copy(self) -> None:
        source, copied = resolve_config_copy_paths(
            REPO_ROOT / "training" / "craft" / "config",
            "/tmp/icdar2015_paper_repro_resume",
            "/tmp/results_dir",
        )
        self.assertEqual(str(source), "/tmp/icdar2015_paper_repro_resume.yaml")
        self.assertEqual(copied, "/tmp/results_dir/icdar2015_paper_repro_resume.yaml")
