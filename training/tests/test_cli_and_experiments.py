from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class CliAndExperimentTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'training' / 'craft' / 'src'}",
        }
        return subprocess.run(
            [sys.executable, "-m", "craftlab", *args],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )

    def test_train_list_contains_known_experiments(self) -> None:
        result = self._run_cli("train", "list")
        self.assertIn("baseline_v1", result.stdout)
        self.assertIn("smoke_baseline", result.stdout)
        self.assertIn("paper_icdar2015_repro", result.stdout)
        self.assertIn("paper_icdar2015_repro_smoke", result.stdout)

    def test_eval_dry_run_resolves_baseline(self) -> None:
        result = self._run_cli(
            "eval", "run", "baseline_v1", "--dry-run", "--skip-validate"
        )
        self.assertIn("baseline_v1:icdar2015_eval", result.stdout)

    def test_eval_dry_run_resolves_paper_repro(self) -> None:
        result = self._run_cli(
            "eval", "run", "paper_icdar2015_repro", "--dry-run", "--skip-validate"
        )
        self.assertIn("paper_icdar2015_repro:icdar2015_eval_paper", result.stdout)

    def test_cli_help_lists_top_level_commands(self) -> None:
        result = self._run_cli("--help")
        self.assertIn("dataset", result.stdout)
        self.assertIn("train", result.stdout)
        self.assertIn("eval", result.stdout)

    def test_dataset_list_contains_original_craft_paper_datasets(self) -> None:
        result = self._run_cli("dataset", "list")
        for dataset_name in (
            "synthtext",
            "icdar2013",
            "icdar2015",
            "icdar2017_mlt",
            "msra_td500",
            "totaltext",
            "ctw1500",
        ):
            self.assertIn(dataset_name, result.stdout)


if __name__ == "__main__":
    unittest.main()
