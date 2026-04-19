from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.craft.src.craftlab.datasets import (
    DownloadSource,
    _download_from_sources,
    _prepare_manual_dataset,
    _source_candidates_for_dataset,
)


class DatasetPrepareTests(unittest.TestCase):
    def test_source_candidates_use_env_override(self) -> None:
        with patch.dict(
            os.environ,
            {"TOTALTEXT_SOURCE_URLS": "https://one.example/a.zip,https://two.example/b.zip"},
            clear=False,
        ):
            candidates = _source_candidates_for_dataset("totaltext")

        self.assertEqual(
            candidates,
            (
                DownloadSource(label="env_1", url="https://one.example/a.zip"),
                DownloadSource(label="env_2", url="https://two.example/b.zip"),
            ),
        )

    def test_download_from_sources_falls_back_after_failure(self) -> None:
        calls: list[str] = []

        def fake_download(archive_path: Path, *, url: str, curl_config=None) -> None:
            calls.append(url)
            if "fail" in url:
                raise RuntimeError("boom")
            archive_path.write_bytes(b"ok")

        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "dataset.zip"
            with patch(
                "training.craft.src.craftlab.datasets._download_archive",
                side_effect=fake_download,
            ):
                source = _download_from_sources(
                    archive_path,
                    sources=(
                        DownloadSource(label="official", url="https://fail.example/data.zip"),
                        DownloadSource(label="fallback", url="https://ok.example/data.zip"),
                    ),
                )

        self.assertEqual(source.label, "fallback")
        self.assertEqual(
            calls,
            ["https://fail.example/data.zip", "https://ok.example/data.zip"],
        )

    def test_prepare_manual_dataset_prefers_stage_dir_over_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stage_dir = root / "stage"
            stage_dir.mkdir(parents=True)
            for dirname in ("train_images", "train_gts", "test_images", "test_gts"):
                (stage_dir / dirname).mkdir()
            archive_path = root / "archive.zip"
            archive_path.write_bytes(b"fake")
            output_dir = root / "output"
            manifests_dir = root / "manifests"
            manifests_dir.mkdir()

            with patch.dict(
                os.environ,
                {
                    "TOTALTEXT_STAGE_DIR": str(stage_dir),
                    "TOTALTEXT_ARCHIVE_PATH": str(archive_path),
                },
                clear=False,
            ):
                with patch(
                    "training.craft.src.craftlab.datasets.dataset_root",
                    return_value=output_dir,
                ), patch(
                    "training.craft.src.craftlab.datasets.data_root",
                    return_value=root,
                ), patch(
                    "training.craft.src.craftlab.datasets._copy_canonical_dataset"
                ) as copy_dataset, patch(
                    "training.craft.src.craftlab.datasets._extract_archive"
                ) as extract_archive:
                    _prepare_manual_dataset("totaltext")

        extract_archive.assert_not_called()
        copy_dataset.assert_called_once()
        self.assertEqual(copy_dataset.call_args.kwargs["source_root"], stage_dir)
