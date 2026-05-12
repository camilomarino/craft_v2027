from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.craft.src.craftlab.datasets import list_datasets, validate_dataset


class DatasetRegistryTests(unittest.TestCase):
    def test_list_datasets_covers_original_craft_paper_set(self) -> None:
        names = {spec.name for spec in list_datasets()}
        self.assertEqual(
            names,
            {
                "ctw1500",
                "ddi100",
                "icdar2013",
                "icdar2015",
                "icdar2017_mlt",
                "msra_td500",
                "synthtext",
                "totaltext",
            },
        )

    def test_validate_dataset_reports_missing_expected_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "test_images").mkdir()
            with patch(
                "training.craft.src.craftlab.datasets.dataset_root",
                return_value=root,
            ):
                status = validate_dataset("totaltext")

        self.assertFalse(status["ok"])
        self.assertTrue(
            any("train_images" in problem for problem in status["problems"])
        )

    def test_validate_dataset_accepts_complete_canonical_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for dirname in ("train_images", "train_gts", "test_images", "test_gts"):
                (root / dirname).mkdir()
            with patch(
                "training.craft.src.craftlab.datasets.dataset_root",
                return_value=root,
            ):
                status = validate_dataset("msra_td500")

        self.assertTrue(status["ok"])

    def test_validate_ddi100_reports_missing_split_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "books").mkdir()
            with patch(
                "training.craft.src.craftlab.datasets.ddi100_root",
                return_value=root,
            ):
                status = validate_dataset("ddi100")

        self.assertFalse(status["ok"])
        self.assertTrue(
            any("train.pickle" in problem for problem in status["problems"])
        )
